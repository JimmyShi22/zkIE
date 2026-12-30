"""Frozen standard orthogonal static fusion; no data-driven adjustment."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from common.orthogonal import rotate
from common.rotated import raw,quantize,zero_rms,head_parameters,integer_heads
from common.gpt2 import parameters
MODES=['unrotated','r1','r1r2','r1r2r3']

def hadamard(n):
    if n<1 or n&(n-1):raise ValueError('power of two required')
    h=np.ones((1,1))
    while len(h)<n:h=np.block([[h,h],[h,-h]])
    return h/np.sqrt(n)
H64=hadamard(64)

def heads(x):
    a=np.asarray(x);assert a.shape[-1]==768
    return (a.reshape(*a.shape[:-1],12,64)@H64).reshape(a.shape)

def fuse(state,layer,mode):
    if mode not in MODES:raise ValueError('unknown frozen mode')
    key=f'h.{layer}.';get=lambda k:raw(state,key+k)
    if mode=='unrotated':return None,parameters(state,layer)
    # Compose real transforms first. Encode only after all three static fusions.
    r=rotate(np.eye(768));wq=get('attn.c_attn.weight');bq=get('attn.c_attn.bias')
    wf=get('mlp.c_fc.weight');bf=get('mlp.c_fc.bias')
    fp=dict(wq=r.T@(get('ln_1.weight')[:,None]*wq),bq=get('ln_1.bias')@wq+bq,
        wf=r.T@(get('ln_2.weight')[:,None]*wf),bf=get('ln_2.bias')@wf+bf,
        wo=rotate(get('attn.c_proj.weight')),bo=rotate(get('attn.c_proj.bias')),
        wp=rotate(get('mlp.c_proj.weight')),bp=rotate(get('mlp.c_proj.bias')))
    if mode in ['r1r2','r1r2r3']:
        for j in [0,1]:
            fp['wq'][:,j*768:(j+1)*768]=heads(fp['wq'][:,j*768:(j+1)*768])
            fp['bq'][j*768:(j+1)*768]=heads(fp['bq'][j*768:(j+1)*768])
    if mode=='r1r2r3':
        fp['wq'][:,1536:]=heads(fp['wq'][:,1536:]);fp['bq'][1536:]=heads(fp['bq'][1536:])
        fp['wo']=heads(fp['wo'].T).T
    pf=48 if layer==11 else 51
    ip={k:quantize(v,pf if k=='bo' else 12) for k,v in fp.items()}
    ip.update(g1=None,b1=None,g2=None,b2=None,bo_fraction_bits=pf)
    return fp,ip

def float_run(ids,params,head):
    import torch,math
    t=lambda a:torch.from_numpy(np.ascontiguousarray(a))
    def rms(x):
        z=x.clone();z[:,0]=0
        return z/torch.sqrt((z*z).sum(-1,keepdim=True)/768+1e-5)
    x=t(head['embedding'][ids]+head['position'][:len(ids)]);hidden=[]
    mask=torch.tril(torch.ones((len(ids),len(ids)),dtype=torch.bool))
    for p in params:
        qkv=rms(x)@t(p['wq'])+t(p['bq'])
        q,k,v=[qkv[:,j*768:(j+1)*768].reshape(len(ids),12,64).transpose(0,1) for j in range(3)]
        prob=torch.softmax(((q@k.transpose(-1,-2))/8).masked_fill(~mask,-float('inf')),-1)
        context=(prob@v).transpose(0,1).reshape(len(ids),768)
        shared=x+context@t(p['wo'])+t(p['bo'])
        fc=rms(shared)@t(p['wf'])+t(p['bf']);gelu=.5*fc*(1+torch.tanh(math.sqrt(2/math.pi)*(fc+.044715*fc**3)))
        x=shared+gelu@t(p['wp'])+t(p['bp']);hidden.append(x.numpy().copy())
    l=rms(x)[-1:]
    fused=(l@t(head['fused_weight'])+t(head['fused_bias']))[0].numpy()
    tied=((l@t(head['tied_transform'])+t(head['tied_bias']))@t(head['embedding']).T)[0].numpy()
    return hidden,fused,tied
