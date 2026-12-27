"""Capture a pinned GPT-2 forward pass; no integer/proof implementation imports."""
import argparse, hashlib, json, os
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
p=argparse.ArgumentParser();p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--token-manifest',type=Path,required=True);p.add_argument('--length',type=int,required=True);p.add_argument('--bucket',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
import numpy as np,torch,transformers
from transformers import GPT2Model
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert a.snapshot.name=='607a30d783dfa663caf39e06633721c8d4cfcd7e'
assert sha(a.snapshot/'model.safetensors')=='248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707'
m=json.loads(a.token_manifest.read_text());case=next(c for c in m['cases'] if c['name']=='random_0_512');ids=case['tokens'][:a.length];assert len(ids)==a.length<=a.bucket
assert not a.out.exists();a.out.mkdir(parents=True)
torch.set_num_threads(1);torch.set_num_interop_threads(1)
model=GPT2Model.from_pretrained(str(a.snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,attn_implementation='eager',dtype=torch.float32).eval()
arrays={};handles=[]
def bind(mod,name):
 def hook(_,inp,out):
  arrays[name+'.input']=inp[0].detach().cpu().numpy().copy()
  arrays[name+'.output']=(out[0] if isinstance(out,tuple) else out).detach().cpu().numpy().copy()
 handles.append(mod.register_forward_hook(hook))
b=model.h[0]
for name,mod in [('block',b),('ln1',b.ln_1),('ln2',b.ln_2),('attn.c_attn',b.attn.c_attn),('attn.c_proj',b.attn.c_proj),('mlp.c_fc',b.mlp.c_fc),('mlp.act',b.mlp.act),('mlp.c_proj',b.mlp.c_proj)]:bind(mod,'layer0.'+name)
with torch.inference_mode():model(input_ids=torch.tensor([ids]),use_cache=False)
for h in handles:h.remove()
np.savez(a.out/'native.npz',**arrays)
x=np.zeros((a.bucket,768),dtype='<i8');x[:a.length]=np.rint(arrays['layer0.block.input'].reshape(a.length,768).astype(float)*4096).astype('<i8');assert x.min()>=-32768 and x.max()<32768;x.tofile(a.out/'input-q12.i64le')
manifest=dict(checkpoint=a.snapshot.name,weights=sha(a.snapshot/'model.safetensors'),length=a.length,bucket=a.bucket,tokens=ids,threads=1,torch=torch.__version__,transformers=transformers.__version__,capture='same unmodified eager FP32 forward hooks',files={p.name:sha(p) for p in a.out.iterdir() if p.is_file()})
(a.out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest['files']))
