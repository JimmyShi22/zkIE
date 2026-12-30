"""Research composition reusing the original wide integer kernels."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import importlib.util,sys,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
def load(name,path):
    s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
c=load('census18','research/step4218-numeric-census/census.py')
metrics=load('metrics20','research/step4220-rotated-layernorm/metrics.py')
def dump(path,x):Path(path).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def sha(path):return c.sha(path)

def block(x,p,exp,gt,obs,prob_bits=15):
    """Research graph composition, shared kernels; only the residual order changes.

    Both residual orders are evaluated in wide integers and checked at every
    layer. Lower probability precision is restricted by the runner to block11.
    """
    assert int(exp[-1]) == 1 << prob_bits, "probability table/instance precision mismatch"
    length=len(x);saved={}
    def stage(name,v,f):
        v=c.compact(v);obs(name,v,f);saved[name]=v;return v
    stage('input',x,12)
    l1=stage('ln1',c.layer_norm(x,p['g1'],p['b1'],'ln1',obs),12)
    qkv=stage('qkv',c.add(c.matmul(l1,p['wq']),c.mul(p['bq'],4096)),24)
    q,k,v=[qkv[:,j*768:(j+1)*768].reshape(length,12,64).transpose(1,0,2) for j in range(3)]
    for n,t in [('q',q),('k',k),('v',v)]:stage(n,t,24)
    score=stage('score',c.matmul(q,k.transpose(0,2,1)),51)
    prob=stage('probability',c.softmax(score,exp,obs),prob_bits)
    assert not np.any(prob[:,np.triu_indices(length,1)[0],np.triu_indices(length,1)[1]])
    context=stage('context',c.matmul(prob,v),24+prob_bits)
    concat=context.transpose(1,0,2).reshape(length,768)
    pf=36+prob_bits;shift=pf-12
    # Original FP32 bias is exactly representable at all four scales. Assert
    # this instead of introducing a second static-weight rounding operation.
    bd=1<<(51-pf);assert not np.any(p['bo']%bd)
    op=stage('attention_projection',c.add(c.matmul(concat,p['wo']),p['bo']//bd),pf)
    old=stage('old_promoted_residual',c.add(c.mul(x,1<<shift),op),pf)
    rounded=stage('attention_q12',c.rescale(op,shift),12)
    shared=stage('shared',c.add(x,rounded),12)
    assert np.array_equal(shared,c.rescale(old,shift)), 'residual1 translation'
    l2=stage('ln2',c.layer_norm(shared,p['g2'],p['b2'],'ln2',obs),12)
    fc=stage('fc',c.add(c.matmul(l2,p['wf']),c.mul(p['bf'],4096)),24)
    grid=stage('gelu.grid',c.rescale(fc,12),12)
    gelu=stage('gelu',c.add(c.mul(np.maximum(grid,0),4),gt[np.asarray(np.minimum(np.abs(grid),5*4096),dtype=np.int64)]),14)
    projection=stage('projection',c.add(c.matmul(gelu,p['wp']),c.mul(p['bp'],16384)),26)
    m=stage('mlp',c.rescale(projection,14),12)
    out=stage('output',c.add(shared,m),12)
    assert np.array_equal(out,c.rescale(c.add(c.mul(shared,1<<14),projection),14)), 'residual2 translation'
    return out,saved
