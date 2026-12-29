#!/usr/bin/env python3
"""Conditional static integer intervals; never derive contracts from samples."""
import argparse,json,math,sys
from pathlib import Path
import numpy as np
from census import parameters,quantize,CENTER,bits,matmul


def main():
    p=argparse.ArgumentParser();p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    from safetensors.torch import load_file
    state=load_file(a.snapshot/'model.safetensors');n=768;scale=4096
    width_rows=[]
    for b in [16,19,20,21,22,23,24,25,26,27]:
        span=(1<<b)-1
        variance=(n*span*span+3)//4+n+128849
        sqrt_bits=((variance.bit_length()+1)//2)*2
        scaled_abs=(1<<(b-1))*(1<<39)
        width_rows.append(dict(input_bits=b,input_interval=[-(1<<(b-1)),(1<<(b-1))-1],
            mean_sum_abs=n*(1<<(b-1)),centered_abs=span,radicand_upper=variance,
            minimum_sqrt_bits=variance.bit_length(),even_sqrt_bits=sqrt_bits,
            radicand_fits_goldilocks_center=variance<=CENTER,
            q12_to_q51_abs=scaled_abs,alignment_fits_goldilocks_center=scaled_abs<=CENTER,
            remaining_center_before_attention_projection=CENTER-scaled_abs,
            scale_lower=464943848//max(math.isqrt(variance)+1,64)))
    z=(464943848+4095)//4096
    def ln_bound(g,b):return np.asarray([(z*abs(int(gi))+4095)//4096+abs(int(bi)) for gi,bi in zip(g,b)],dtype=np.int64)
    def linear(b,w,bias):return matmul(np.asarray(b).reshape(1,-1),np.abs(w))[0].astype(object)+np.abs(bias).astype(object)
    layers=[]
    # Producer intervals reset at each LN via its actual affine weights; residual
    # skip accumulation does not reset. These bounds can be loose, not claims that
    # the current production range contracts admit every bounded vector.
    wte=quantize(state['wte.weight'].numpy());wpe=quantize(state['wpe.weight'].numpy())
    hidden=np.max(np.abs(wte),axis=0).astype(object)+np.max(np.abs(wpe),axis=0).astype(object)
    embedding_upper=max(map(int,hidden))
    for i in range(12):
        c=parameters(state,i);l1=ln_bound(c['g1'],c['b1']);qkv=linear(l1,c['wq'],c['bq']*4096)
        q,k,v=[qkv[j*768:(j+1)*768] for j in range(3)]
        score=max(sum(int(q[h*64+d])*int(k[h*64+d]) for d in range(64)) for h in range(12))
        # Inference's deterministic C search yields sum P <= 32768. This is an
        # inference interval, NOT a blanket bound for every proof-accepted witness.
        context=v*32768;op=linear(context,c['wo'],c['bo']);residual=hidden*(1<<39)+op
        shared=(residual+(1<<38))//(1<<39)
        l2=ln_bound(c['g2'],c['b2']);fc=linear(l2,c['wf'],c['bf']*4096)
        grid=(fc+2048)//4096
        # G(x)=4 ReLU(grid)+correction; table correction is <=0 and its
        # absolute magnitude is below 4096 Q14 units. Conservative both signs.
        gelu=grid*4+4096;projection=linear(gelu,c['wp'],c['bp']*16384)
        output=shared+(projection+8192)//16384
        per={name:int(max(map(int,b))) for name,b in [('input',hidden),('ln1',l1),('q',q),('k',k),('v',v),
             ('context',context),('attention_projection',op),('residual1',residual),('shared_q12',shared),
             ('ln2',l2),('fc',fc),('gelu',gelu),('mlp_projection',projection),('output_q12',output)]}
        per['score']=int(score)
        layers.append(dict(layer=i,absolute_upper=per,signed_bits={k:bits(-v,v) for k,v in per.items()},
            qkv_consumer_implied={'q_signed29':max(q)<2**28,'k_signed29':max(k)<2**28,'v_signed28':max(v)<2**27},
            goldilocks_center_fits={k:v<=CENTER for k,v in per.items()}))
        hidden=output
    gf=quantize(state['ln_f.weight'].numpy());bf=quantize(state['ln_f.bias'].numpy())
    final=ln_bound(gf,bf);logits=linear(final,wte.T,np.zeros(len(wte),dtype=np.int64))
    result=dict(status='conditional arithmetic intervals; no proof/security evaluation',goldilocks_center=CENTER,
        assumptions=['Scheme A mean/scale arithmetic with nonzero scale and correct integer execution',
                     'Actual frozen per-layer Q12 weights and biases; attention bias Q51',
                     'P nonnegative and deterministic inference row sum <=32768; proof tolerance is separate',
                     'GELU frozen correction-table absolute maximum <=4096 Q14 units, checked separately',
                     'No wrap in wide reference; bounds exceeding field capacity are NOT production acceptance'],
        input_widths=width_rows,embedding_abs_upper=int(embedding_upper),layers=layers,
        final_ln_abs_upper=int(max(final)),lm_head_q24_abs_upper=int(max(logits)),
        weight_census=[dict(name=k,shape=list(v.shape),q12_min=int(quantize(v.numpy()).min()),q12_max=int(quantize(v.numpy()).max()),q12_signed_bits=bits(int(quantize(v.numpy()).min()),int(quantize(v.numpy()).max()))) for k,v in state.items()],
        original_block0_producer_bound=210054178464,
        original_bound_implies_signed24=210054178464<2**23)
    def native(o):
        if isinstance(o,np.generic):return o.item()
        raise TypeError(type(o).__name__)
    a.out.write_text(json.dumps(result,indent=2,default=native)+'\n')

if __name__=='__main__':main()
