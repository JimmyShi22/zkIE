#!/usr/bin/env python3
"""Independent direct-quantized Softmax and downstream precision comparison."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from safetensors import safe_open
p=argparse.ArgumentParser()
for name in ['scores','qkv','weights','capture','tables','out']:
 p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(1<<20),b''):h.update(x)
 return h.hexdigest()
if sha(a.weights)!='248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707' or sha(a.capture)!='d92acb6c0d6a53db8f963ddc676ec33ff3c84354f1d78f1f4e1b1fe8c3cc9ec5':raise ValueError('fixture digest')
if sha(a.scores)!='1f790f72d24afffd96b396b105c5d20138c28cd52b79a05f051f2fde00562503' or sha(a.qkv)!='87afd4259a472eaf6ee2b890c4e19e06a0d01666c32afab3929d3c881a873818':raise ValueError('integer fixture digest')
table_manifest=json.loads((a.tables/'tables.json').read_text())
bits=[10,11,12,13,14,15,16,17,18,20]
H,L,T,D=12,60,64,64
scores=np.fromfile(a.scores,dtype='<i8').reshape(H,T,T)[:,:L,:L]
qkv=np.fromfile(a.qkv,dtype='<i8').reshape(L,2304)
vq=qkv[:,1536:].reshape(L,H,D).transpose(1,0,2)
with np.load(a.capture) as z:
 p_native=z['layer0.softmax.output'][0,:,:L,:L].astype(np.float64)
 score_native=z['layer0.softmax.input'][0,:,:L,:L].astype(np.float64)
 c_native=z['layer0.attn.c_proj.input'][0,:L].astype(np.float64)
 y_native=z['layer0.attn.c_proj.output'][0,:L].astype(np.float64)
with safe_open(a.weights,framework='np') as f:
 w=f.get_tensor('h.0.attn.c_proj.weight').astype(np.float64)
 b=f.get_tensor('h.0.attn.c_proj.bias').astype(np.float64)
wq=np.rint(w*4096).astype(np.int64)
shape=(H,L,L)
valid=np.broadcast_to(np.tril(np.ones((L,L),dtype=bool)),shape)
score_float=scores.astype(np.float64)/2**51
masked=np.where(valid,score_float,-np.inf)
e=np.exp(masked-masked.max(axis=-1,keepdims=True))
p_high=e/e.sum(axis=-1,keepdims=True)
v=vq.astype(np.float64)/2**24
c_high=(p_high@v).transpose(1,0,2).reshape(L,768)
y_high=c_high@w+b
def stats(v):
 v=np.abs(np.asarray(v)).reshape(-1)
 return {'max':float(v.max()),'mean':float(v.mean()),'p99':float(np.quantile(v,.99)),'p999':float(np.quantile(v,.999)),'sum_abs':float(v.sum())}
def tolerance(f,t):return ((2*(1<<f)+(1<<14)-1)//(1<<14))+t
def rne(q):
 div=1<<37
 base=np.floor_divide(q,div)
 r=q-base*div
 return base+((r>div//2)|((r==div//2)&((base&1)==1)))
a.out.mkdir(parents=True,exist_ok=True)
data={'source':{'score':sha(a.scores),'qkv':sha(a.qkv),'weights':sha(a.weights),'capture':sha(a.capture)},
      'valid_probability_elements':int(valid.sum()),'upstream':{
       'score_q51_vs_native':stats((score_float-score_native)[valid]),
       'probability_q51_vs_native':stats((p_high-p_native)[valid]),
       'context_q51_p_vq24_vs_native':stats(c_high-c_native),
       'projection_q51_p_vq24_original_weights_vs_native':stats(y_high-y_native)},'candidates':{}}
center=(2**64-2**32)//2
weight_l1=np.abs(wq).sum(axis=0,dtype=np.int64)
for f in bits:
 table_path=a.tables/f'exp-q14-q{f}.i64le'
 if sha(table_path)!=table_manifest[str(f)]['sha256']:raise ValueError(('table digest',f))
 table=np.fromfile(table_path,dtype='<i8')
 if len(table)!=(16<<14)+1:raise ValueError('table shape')
 one=1<<f
 pout=np.zeros(shape,dtype=np.int64)
 cs=np.zeros((H,L),dtype=np.int64)
 for h in range(H):
  for i in range(L):
   row=scores[h,i,:i+1]
   maximum=int(row.max())
   def evaluate(offset):
    idx=rne(row-maximum-(offset<<37))
    if np.any(idx>0):raise ValueError('positive lookup')
    return np.where(idx < -(16<<14),0,table[np.maximum(idx+(16<<14),0)])
   lo,hi=0,16<<14
   while lo<hi:
    mid=(lo+hi)//2
    if int(evaluate(mid).sum())<=one:hi=mid
    else:lo=mid+1
   vals=evaluate(lo)
   if one-int(vals.sum())>tolerance(f,T):raise ValueError(('tolerance',f,h,i))
   pout[h,i,:i+1]=vals
   cs[h,i]=maximum+(lo<<37)
 cf=pout.astype(np.float64)/one
 context=pout@vq
 context64=np.zeros((H,T,D),dtype=np.int64);context64[:,:L,:]=context
 ctx_float=context.transpose(1,0,2).reshape(L,768).astype(np.float64)/(2**(f+24))
 # Exact integer projection (Python arbitrary-precision arithmetic).
 x=context.transpose(1,0,2).reshape(L,768).astype(object)
 biasq=np.rint(b*2**(f+36)).astype(np.int64)
 projected=x@wq.astype(object)+biasq.astype(object)
 limit=np.iinfo(np.int64)
 if any(int(x)<limit.min or int(x)>limit.max for x in projected.flat):raise ValueError(('sample exceeds i64',f))
 projected=np.asarray(projected,dtype=np.int64)
 y=projected.astype(np.float64)/2**(f+36)
 same_context_fp=ctx_float@w+b
 same_ctx_qw=ctx_float@(wq.astype(np.float64)/4096)+b
 padp=np.zeros((H,T,T),dtype=np.int64);padp[:,:L,:L]=pout
 padout=np.zeros((T,768),dtype=np.int64);padout[:L]=projected
 path=a.out/f'q{f}';path.mkdir(exist_ok=True)
 for name,arr in [('weight-q12.i64le',wq),('probability-padded.i64le',padp),('context.i64le',context64),
                  ('projection.i64le',padout),('bias.i64le',biasq)]:
  np.asarray(arr,dtype='<i8').tofile(path/name)
 domains={}
 for t in (16,64,512):
  tol=tolerance(f,t);cb=(one+tol)*(1<<27)
  qb=np.rint(b*2**(f+36)).astype(np.int64)
  bound=max(cb*int(weight_l1[k])+abs(int(qb[k])) for k in range(768))
  residual=1<<(f+39)
  domains[str(t)]={'tolerance':tol,'tolerance_valid':tol<one//2,
      'context_bound':cb,'projection_bound':bound,'margin':center-bound,
      'residual_conditional_bound':bound+residual,'residual_margin':center-bound-residual,
      'natural_field_safe':bound<center,'residual_conditional_safe':bound+residual<center}
 delta=(pout[valid]==0)
 dropped=np.where((pout==0)&valid,p_high,0)
 dropped_context=(dropped@v).transpose(1,0,2).reshape(L,768)
 result={'fraction_bits':f,'table_sha256':sha(a.tables/f'exp-q14-q{f}.i64le'),
  'probability_vs_q51_softmax':stats((cf-p_high)[valid]),
  'probability_end_to_end_vs_native':stats((cf-p_native)[valid]),
  'context_added_vs_high':stats(ctx_float-c_high),
  'context_end_to_end_vs_native':stats(ctx_float-c_native),
  'projection_added_vs_high':stats(y-y_high),
  'projection_softmax_effect_same_original_weight':stats((ctx_float-c_high)@w),
  'projection_weight_q12_vs_same_context':stats(same_ctx_qw-same_context_fp),
  'projection_end_to_end_vs_native':stats(y-y_native),
  'normalization_abs_max':float(np.max(np.abs(cf.sum(axis=-1)-1))),
  'normalization_abs_mean':float(np.mean(np.abs(cf.sum(axis=-1)-1))),
  'normalization_deviation_distribution':stats(cf.sum(axis=-1)-1),
  'max_probability_row_l1':float(np.max(np.abs(cf-p_high).sum(axis=-1))),
  'zero_count':int(delta.sum()),'zero_ratio':float(delta.mean()),
  'discarded_high_probability_mass':float(p_high[valid][delta].sum()),
  'discarded_native_probability_mass':float(p_native[valid][delta].sum()),
  'discarded_tail_weighted_context':stats(dropped_context),
  'domains':domains,'projection_fraction_bits':f+36,
  'output_sha256':sha(path/'projection.i64le'),'probability_sha256':sha(path/'probability-padded.i64le')}
 data['candidates'][str(f)]=result
 (a.out/'results.json').write_text(json.dumps(data,indent=2)+'\n')
 print('numeric complete',f,flush=True)
print(json.dumps(data,indent=2))
