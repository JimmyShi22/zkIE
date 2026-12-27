"""Independent integer RNE/LN2/MLP/Block reference, with old-floor comparison."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from safetensors import safe_open
p=argparse.ArgumentParser()
for k in ('residual','weights','capture','table','old_ln2','old_fc','old_gelu','old_projection','out'):
 p.add_argument('--'+k.replace('_','-'),required=True,type=Path)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rne(x,shift):
 x=np.asarray(x,dtype=np.int64);s=1<<shift;q=x//s;r=x%s
 return q+((r>s//2)|((r==s//2)&((q%2)!=0)))
def stats(x):
 x=np.asarray(x,dtype=float).ravel();v=np.abs(x)
 return dict(mean=float(v.mean()),max=float(v.max()),p99=float(np.quantile(v,.99)),p999=float(np.quantile(v,.999)),rmse=float(np.sqrt(np.mean(x*x))))
def save(name,v):v.astype('<i8').tofile(a.out/(name+'.i64le'))
res=np.fromfile(a.residual,dtype='<i8').reshape(64,768)
assert sha(a.residual)=='f61def46690eb258c3da7c0ec64590d5309f977ee5f6201107746bc38672f0a6'
assert sha(a.weights)=='248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707'
assert sha(a.capture)=='d92acb6c0d6a53db8f963ddc676ec33ff3c84354f1d78f1f4e1b1fe8c3cc9ec5'
with safe_open(a.weights,framework='np') as f:
 weights={k:f.get_tensor('h.0.'+k).astype(float) for k in ['ln_2.weight','ln_2.bias','mlp.c_fc.weight','mlp.c_fc.bias','mlp.c_proj.weight','mlp.c_proj.bias']}
wi={k:np.rint(v*4096).astype(np.int64) for k,v in weights.items()}
x=rne(res,39);assert np.all(x>=-(1<<18)) and np.all(x<(1<<18))
ln=np.zeros((64,768),dtype=np.int64)
for row in range(64):
 vals=[int(v) for v in x[row]];mean=sum(vals)//768;v=[z-mean for z in vals]
 q=sum(z*z for z in v)+128849;b=464943848//max(math.isqrt(q)+1,64)
 for j in range(768):ln[row,j]=((v[j]*b)//4096*int(wi['ln_2.weight'][j]))//4096+int(wi['ln_2.bias'][j])
# Global certified scheme-A bound, not observed magnitudes.
ln_bound=1881728;assert np.max(np.abs(ln))<=ln_bound
fc_bound=max(ln_bound*int(v)+abs(int(b))*4096 for v,b in zip(np.abs(wi['mlp.c_fc.weight']).sum(axis=0),wi['mlp.c_fc.bias']))
assert fc_bound<2**63
fc=ln@wi['mlp.c_fc.weight']+wi['mlp.c_fc.bias']*4096
grid=rne(fc,12);table=np.fromfile(a.table,dtype='<i8')
gelu=4*np.maximum(grid,0)+table[np.minimum(np.abs(grid),5*4096)]
gelu_bound=((fc_bound+4095)//4096)*4+6*16384
projection_bound=max(gelu_bound*int(v)+abs(int(b))*16384 for v,b in zip(np.abs(wi['mlp.c_proj.weight']).sum(axis=0),wi['mlp.c_proj.bias']))
assert projection_bound<(2**64-2**32)//2
proj=gelu@wi['mlp.c_proj.weight']+wi['mlp.c_proj.bias']*16384
m=rne(proj,14);out=x+m
stages={'shared-q12':x,'ln2-q12':ln,'fc-q24':fc,'gelu-q14':gelu,'projection-q26':proj,'mlp-q12':m,'output-q12':out}
for name,v in stages.items():
 v=v.copy();v[60:]=0;save(name,v)
old=[np.fromfile(p,dtype='<i8').reshape(v.shape) for p,v in [(a.old_ln2,ln),(a.old_fc,fc),(a.old_gelu,gelu),(a.old_projection,proj)]]
native=np.load(a.capture)
fp=native['layer0.block.output'].reshape(-1,768)[:60].astype(float)
native_res=native['layer0.ln2.input'].reshape(-1,768)[:60].astype(float)
native_proj=native['layer0.mlp.c_proj.output'].reshape(-1,768)[:60].astype(float)
quant=out[:60].astype(float)/4096
late=res[:60].astype(float)/(1<<51)+proj[:60].astype(float)/(1<<26)
native_ln=native['layer0.ln2.output'].reshape(-1,768)[:60].astype(float)
raw=res[:60].astype(float)/(1<<51)
real_ln=(raw-raw.mean(axis=1,keepdims=True))/np.sqrt(((raw-raw.mean(axis=1,keepdims=True))**2).mean(axis=1,keepdims=True)+1e-5)
real_ln=real_ln*weights['ln_2.weight']+weights['ln_2.bias']
real_fc=real_ln@weights['mlp.c_fc.weight']+weights['mlp.c_fc.bias']
real_g=.5*real_fc*(1+np.tanh(np.sqrt(2/np.pi)*(real_fc+.044715*real_fc**3)))
offline=raw+real_g@weights['mlp.c_proj.weight']+weights['mlp.c_proj.bias']
r=dict(status='Independent numerical reference; not a proof acceptance report',valid_elements=46080,padded_elements=3072,
 provenance={k:sha(getattr(a,k)) for k in ('residual','weights','capture','table')},
 errors=dict(end_to_end=stats(quant-fp),first_rescale=stats(x[:60]/4096-raw),
 second_rescale=stats(m[:60]/4096-proj[:60]/(1<<26)),sum_rounding_effect=stats(quant-late),
 unquantized_skip_same_projection=stats(late-fp),offline_no_early_rescale_float_chain=stats(offline-fp),
 difference_from_offline_no_early_rescale=stats(quant-offline),
 upstream_residual=stats(raw-native_res),upstream_projection=stats(proj[:60]/(1<<26)-native_proj),
 fp32_addition_reference=stats(native_res+native_proj-fp)),
 floor_to_rne={name:dict(changed=int(np.count_nonzero(v[:60]!=oldv[:60])),error=stats((v[:60]-oldv[:60])/(1<<frac))) for name,v,oldv,frac in zip(['ln2','fc','gelu','projection'],[ln,fc,gelu,proj],old,[12,24,14,26])},
 old_floor_offline_block=dict(status='offline composition only; historical proof ended at Q26 c_proj',
 error_vs_native=stats((res[:60]//(1<<39)+rne(old[3][:60],14))/4096-fp),
 new_minus_old=stats(quant-(res[:60]//(1<<39)+rne(old[3][:60],14))/4096)),
 first_rescale_changed=int(np.count_nonzero(x[:60]!=res[:60]//(1<<39))),
 capacity=dict(ln_bound=ln_bound,fc_bound=fc_bound,gelu_bound=gelu_bound,projection_bound=projection_bound,
 rounded_projection_bound=(projection_bound+(1<<14)-1)//(1<<14),output_bound=(1<<18)+(projection_bound+(1<<14)-1)//(1<<14),
 buckets=[16,64,512],rounding_error_per_conversion=2**-13),
 files={p.name:sha(p) for p in a.out.glob('*.i64le')})
(a.out/'numerics.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r,indent=2))
