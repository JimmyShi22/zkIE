#!/usr/bin/env python3
"""One numeric-only full-chain comparison of the two embedding quantization orders."""
import argparse,json,time
from pathlib import Path
import numpy as np
from census import capture,parameters,quantize,block,Observer,layer_norm,matmul,errors,sha,WEIGHTS_SHA

def main():
    p=argparse.ArgumentParser();p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--exp-table',type=Path,required=True);p.add_argument('--gelu-table',type=Path,required=True);a=p.parse_args()
    import torch
    from transformers import GPT2Model
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert sha(a.snapshot/'model.safetensors')==WEIGHTS_SHA
    model=GPT2Model.from_pretrained(str(a.snapshot),local_files_only=True,trust_remote_code=False,
         use_safetensors=True,attn_implementation='eager',dtype=torch.float32).eval()
    state=model.state_dict();base=a.evidence/'census/prior-random-500';ids=np.load(base/'tokens.npy').tolist()
    fp,final_fp,logits_fp=capture(model,ids);x=quantize(fp[0]['block.input'][0])
    exp=np.fromfile(a.exp_table,dtype='<i8');gt=np.fromfile(a.gelu_table,dtype='<i8')
    out=a.evidence/'embedding-after-add';out.mkdir(exist_ok=True);obs=Observer('after-add-500',out)
    rows=[];start=time.monotonic()
    for i in range(12):
        obs.layer=i;x,_=block(x,parameters(state,i),exp,gt,obs,fp[i])
        shared=np.load(base/('hidden-'+str(i)+'.npy'))
        rows.append(dict(layer=i,changed=int(np.count_nonzero(x!=shared)),
                         max_integer_difference=int(np.max(np.abs(x-shared))),
                         versus_shared=errors((x.astype(float)-shared)/4096),
                         versus_native=errors(x/4096-fp[i]['block.output'][0])))
        fp[i].clear();print('embedding comparison layer',i,flush=True)
    final=layer_norm(x,quantize(state['ln_f.weight'].numpy()),quantize(state['ln_f.bias'].numpy()))
    logits=matmul(final[-1:],quantize(state['wte.weight'].numpy()).T)[0]
    shared_logits=np.load(base/'logits-q24.npy');iq=np.argsort(-logits,kind='stable');fq=np.argsort(-logits_fp,kind='stable')
    result=dict(case='prior-random-500',order='FP32 WTE+WPE sum, then Q12 RNE (historical Block0 input)',
        layers=rows,logits_vs_native=errors(logits/(1<<24)-logits_fp),
        logits_vs_shared=errors((logits.astype(float)-shared_logits)/(1<<24)),
        top1_integer=int(iq[0]),top1_fp32=int(fq[0]),top1_agrees=bool(iq[0]==fq[0]),
        seconds=time.monotonic()-start)
    np.save(out/'logits-q24.npy',logits);(out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
