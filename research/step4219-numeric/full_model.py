#!/usr/bin/env python3
"""Research-only rotated residual basis, with explicit inverse basis at LayerNorm.

Reuse the .18 entire Block arithmetic function. This candidate intentionally adds
basis encoding/decoding rounding and statically re-encodes projection parameters;
it is NOT the existing deterministic integer model and NOT an RMSNorm rewrite.
"""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import argparse,hashlib,importlib.util,json,sys,time
from pathlib import Path
import numpy as np
from rotation import rotate,quantize_units,stats
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('census18',ROOT/'research/step4218-numeric-census/census.py')
census=importlib.util.module_from_spec(spec);spec.loader.exec_module(census)


def converted_parameters(state,layer):
    p=census.parameters(state,layer)
    # Only residual-stream producers change output basis. Q/K/V and MLP hidden
    # basis remain original; their learned parameters and lookup semantics stay.
    for key in ['wo','bo','wp','bp']:
        p[key]=quantize_units(rotate(p[key]))
    return p


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--snapshot',type=Path,required=True)
    ap.add_argument('--census',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--exp-table',type=Path,required=True);ap.add_argument('--gelu-table',type=Path,required=True)
    ap.add_argument('--only',default='');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    assert census.sha(args.snapshot/'model.safetensors')==census.WEIGHTS_SHA
    import torch
    from transformers import GPT2Model
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    model=GPT2Model.from_pretrained(str(args.snapshot),local_files_only=True,trust_remote_code=False,
        use_safetensors=True,attn_implementation='eager',dtype=torch.float32).eval()
    state=model.state_dict();params=[converted_parameters(state,i) for i in range(12)]
    wte=census.quantize(state['wte.weight'].numpy());wpe=census.quantize(state['wpe.weight'].numpy())
    # One source WTE Q12; transformed embedding storage and original head storage
    # are different encodings. Do not claim one physical static table is enough.
    wte_r=quantize_units(rotate(wte));wpe_r=quantize_units(rotate(wpe))
    gf=census.quantize(state['ln_f.weight'].numpy());bf=census.quantize(state['ln_f.bias'].numpy())
    exp=np.fromfile(args.exp_table,dtype='<i8');gelu=np.fromfile(args.gelu_table,dtype='<i8')
    assert len(exp)==196609 and len(gelu)==20481
    original_layer_norm=census.layer_norm
    def adapted_ln(x,g,b,name,observer):
        decoded=quantize_units(rotate(x,inverse=True))
        observer(name+'.decoded_input',decoded,12)
        return original_layer_norm(decoded,g,b,name,observer)
    census.layer_norm=adapted_ln
    results=[]
    for case in sorted(args.census.iterdir()):
        if not (case/'tokens.npy').exists():continue
        if args.only and case.name not in args.only.split(','):continue
        dest=args.out/case.name;dest.mkdir(exist_ok=True)
        if (dest/'summary.json').exists():
            results.append(json.loads((dest/'summary.json').read_text()));continue
        start=time.monotonic();ids=np.load(case/'tokens.npy').tolist();obs=census.Observer(case.name,dest)
        native,_,fp_logits=census.capture(model,ids)
        x=census.add(wte_r[ids],wpe_r[:len(ids)]);layers=[]
        for i,p in enumerate(params):
            obs.layer=i;x,stages=census.block(x,p,exp,gelu,obs)
            original=np.load(case/f'hidden-{i}.npy');decoded=rotate(x,inverse=True)
            fp=native[i]['block.output'].reshape(x.shape)
            layers.append(dict(layer=i,rotated=stats(x),decoded=stats(quantize_units(decoded)),
                error_vs_original_integer=census.errors((decoded-original)/4096),
                error_vs_native_fp32=census.errors(decoded/4096-fp)))
            np.save(dest/f'hidden-{i}.npy',x)
            print(case.name,'layer',i,'bits',layers[-1]['rotated']['signed_bits'],'seconds',round(time.monotonic()-start,3),flush=True)
            del stages;native[i].clear()
        obs.layer=12;final=adapted_ln(x,gf,bf,'final_ln',obs)
        logits=census.matmul(final[-1:],wte.T)[0];original=np.load(case/'logits-q24.npy')
        savedfp=np.load(case/'logits-fp32.npy');assert np.array_equal(savedfp,fp_logits),'FP32 replay changed'
        iq=np.argsort(-logits,kind='stable');fq=np.argsort(-fp_logits,kind='stable');oq=np.argsort(-original,kind='stable')
        result=dict(case=case.name,length=len(ids),layers=layers,
            logits_error_vs_native=census.errors(logits.astype(float)/(1<<24)-fp_logits),
            logits_error_vs_original_integer=census.errors((logits.astype(float)-original)/(1<<24)),
            top1_integer=int(iq[0]),top1_original=int(oq[0]),top1_fp32=int(fq[0]),top1_agrees=bool(iq[0]==fq[0]),
            topk_overlap={str(k):len(set(iq[:k])&set(fq[:k]))/k for k in [5,10,50]},
            max_rotated_signed_bits=max(r['rotated']['signed_bits'] for r in layers),seconds=time.monotonic()-start)
        np.save(dest/'logits-q24.npy',logits);obs.save()
        (dest/'summary.json').write_text(json.dumps(result,indent=2)+'\n');results.append(result)
    manifest=dict(mode='Q3 tensor H256 residual basis; explicit inverse+nearest-even Q12 before SchemeA LN',
        source_files={str(p.relative_to(ROOT)):census.sha(p) for p in [Path(__file__),Path(__file__).with_name('rotation.py'),ROOT/'research/step4218-numeric-census/census.py',ROOT/'research/common/numeric.py']},
        checkpoint=args.snapshot.name,weights_sha256=census.WEIGHTS_SHA,compute_threads=1,results=results)
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('complete',len(results),flush=True)
if __name__=='__main__':main()
