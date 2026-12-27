#!/usr/bin/env python3
"""Independent integer reference for reciprocal LN1 -> GPT-2 Block0 -> reciprocal LN2.

All inputs are pre-existing captured/quantized fixtures. This program does not
invoke the Rust implementation or any prover. Bounds below only establish that
this sample's NumPy int64 matmuls are exact, not a universal proof bound.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
for name in ('input','ln1','qkv-weight','qkv-bias','table','projection-weight','projection-bias','ln2-gamma','ln2-beta','out'):
    p.add_argument('--'+name,type=Path,required=True)
p.add_argument('--model-output',type=Path);p.add_argument('--capture',type=Path);p.add_argument('--reciprocal-fraction',type=int,default=19,choices=range(12,20))
a=p.parse_args(); L,T,H,D,N=60,64,12,64,768

def load(path,shape):
    x=np.fromfile(path,dtype='<i8')
    if x.size!=math.prod(shape):raise ValueError(('shape',str(path),x.size,shape))
    return x.reshape(shape)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def safe_matmul(x,y,label):
    if x.dtype!=np.int64 or y.dtype!=np.int64:raise ValueError('dtype')
    bound=int(np.max(np.abs(x)))*int(np.max(np.sum(np.abs(y),axis=0,dtype=np.int64)))
    if bound>=2**63:raise OverflowError((label,'sample envelope',bound))
    return x@y
x=load(a.input,(64,N));ln1=load(a.ln1,(64,N))[:L]
w=load(a.qkv_weight,(N,3*N));b=load(a.qkv_bias,(3*N,))
qkv=safe_matmul(ln1,w,'qkv')+b*(1<<12)
q=qkv[:,:N].reshape(L,H,D).transpose(1,0,2)
k=qkv[:,N:2*N].reshape(L,H,D).transpose(1,0,2)
v=qkv[:,2*N:].reshape(L,H,D).transpose(1,0,2)
scores=np.zeros((H,L,L),dtype=np.int64)
for h in range(H):scores[h]=safe_matmul(q[h],k[h].T,'score')
table=load(a.table,((16<<14)+1,));prob=np.zeros((H,L,L),dtype=np.int64);one=1<<15;step=1<<37
for h in range(H):
    for i in range(L):
        row=scores[h,i,:i+1];maximum=int(row.max())
        def evaluate(offset):
            delta=row-maximum-offset*step;base=np.floor_divide(delta,step);rem=delta-base*step
            index=base+((rem>step//2)|((rem==step//2)&((base&1)==1)))
            if np.any(index>0):raise ValueError('positive lookup')
            return np.where(index<-(16<<14),0,table[np.maximum(index+(16<<14),0)])
        lo,hi=0,16<<14
        while lo<hi:
            mid=(lo+hi)//2
            if int(evaluate(mid).sum())<=one:hi=mid
            else:lo=mid+1
        z=evaluate(lo)
        if not 0<=one-int(z.sum())<=68:raise ValueError('normalization tolerance')
        prob[h,i,:i+1]=z
context=np.empty((H,L,D),dtype=np.int64)
for h in range(H):context[h]=safe_matmul(prob[h],v[h],'attention value')
concat=context.transpose(1,0,2).reshape(L,N)
wo=load(a.projection_weight,(N,N));bo=load(a.projection_bias,(N,))
projected=safe_matmul(concat,wo,'output projection')
if int(np.max(np.abs(projected)))+int(np.max(np.abs(bo)))>=2**63:raise OverflowError('sample bias addition')
projected+=bo
residual=projected+x[:L]*(1<<39)
if int(np.max(np.abs(projected)))+int(np.max(np.abs(x[:L])))*(1<<39)>=2**63:raise OverflowError('sample residual addition')
gamma=load(a.ln2_gamma,(N,));beta=load(a.ln2_beta,(N,));output=np.zeros((T,N),dtype='<i8')
for r in range(L):
    row=list(map(int,residual[r]));mean,ra=divmod(sum(row),N);center=[v-mean for v in row];ss=sum(v*v for v in center)
    variance=100000*(N*ss-ra*ra)+N*N*(1<<102);target=100000*N*N*(1<<(102+2*a.reciprocal_fraction))
    inv=math.isqrt(target//variance)
    if inv<=0 or not inv*inv*variance<=target<(inv+1)*(inv+1)*variance:raise ValueError('reciprocal')
    for j,z in enumerate(center):output[r,j]=((z*inv//(1<<(39+a.reciprocal_fraction)))*int(gamma[j]))//4096+int(beta[j])
a.out.mkdir(parents=True,exist_ok=True)
for name,arr in [('qkv',qkv),('scores',scores),('probability',prob),('context',context),('projection',projected),('residual',residual),('output',output)]:
    np.asarray(arr,dtype='<i8').tofile(a.out/(name+'.i64le'))
report={'status':'independent integer sample reference; not a proof or universal bound','valid_tokens':L,'padded_tokens':T-L,
        'sources':{name:digest(getattr(a,name)) for name in ('input','ln1','qkv_weight','qkv_bias','table','projection_weight','projection_bias','ln2_gamma','ln2_beta')},
        'output_sha256':digest(a.out/'output.i64le')}
if a.model_output:
    actual=load(a.model_output,(T,N));report['model_equal']=bool(np.array_equal(actual,output));report['different_elements']=int(np.count_nonzero(actual!=output));report['model_output_sha256']=digest(a.model_output)
if a.capture:
    with np.load(a.capture) as capture:native=capture['layer0.ln2.output'][0,:L].astype(np.float64)
    err=np.abs(output[:L].astype(np.float64)/4096-native).ravel()
    report['capture_sha256']=digest(a.capture);report['fp32_abs_error']={'max':float(err.max()),'mean':float(err.mean()),'p99':float(np.quantile(err,.99)),'p999':float(np.quantile(err,.999))}
(a.out/'reference.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if a.model_output and not report['model_equal']:raise SystemExit('model output differs')
