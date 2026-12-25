#!/usr/bin/env python3
"""Offline numerical study, not the production compute or a proof."""
import argparse, hashlib, json, math
from decimal import Decimal, localcontext, ROUND_HALF_EVEN, ROUND_FLOOR, ROUND_CEILING
from fractions import Fraction
from pathlib import Path
import numpy as np

SCORE_HASH = "1f790f72d24afffd96b396b105c5d20138c28cd52b79a05f051f2fde00562503"
CAPTURE_HASH = "d92acb6c0d6a53db8f963ddc676ec33ff3c84354f1d78f1f4e1b1fe8c3cc9ec5"
S = 1 << 51
R = 1 << 20

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def decimal_bounds_exp(x):
    with localcontext() as c:
        c.prec=80; c.rounding=ROUND_HALF_EVEN
        y=x.exp()
        return y.next_minus(), y.next_plus()
def exp_table(bits):
    scale=1 << bits
    out=np.empty(16*scale+1, dtype=np.int64)
    with localcontext() as c:
        c.prec=100
        for k in range(-16*scale,1):
            lo,hi=decimal_bounds_exp(Decimal(k)/Decimal(scale))
            a=int((lo*R).to_integral_value(rounding=ROUND_HALF_EVEN))
            b=int((hi*R).to_integral_value(rounding=ROUND_HALF_EVEN))
            if a!=b: raise ArithmeticError(f"uncertified exp rounding: {bits} {k}")
            out[k+16*scale]=a
    return out

def zero_cut(bits):
    # 2*atanh(1/3), positive remainder bounded by a geometric tail.
    n=60
    lo=sum((Fraction(2,(2*j+1)*3**(2*j+1)) for j in range(n)),Fraction(0))
    hi=lo+Fraction(2, (2*n+1)*3**(2*n+1))*Fraction(9,8)
    a=(-21*(1<<bits)*hi).__floor__(); b=(-21*(1<<bits)*lo).__floor__()
    if a!=b: raise ArithmeticError("ln2 interval does not determine cutoff")
    return a

def common_c_and_reference(score):
    c=np.zeros((12,64),dtype=np.int64); pref=np.zeros((12,64,64),dtype=np.float64)
    with localcontext() as ctx:
        ctx.prec=100
        for h in range(12):
            for row in range(64):
                xs=[int(v) for v in score[h,row,:row+1]]; m=max(xs)
                exps=[decimal_bounds_exp(Decimal(x-m)/Decimal(S)) for x in xs]
                with localcontext() as down:
                    down.prec=80; down.rounding=ROUND_FLOOR
                    sl=sum((a for a,_ in exps),Decimal(0))
                with localcontext() as up:
                    up.prec=80; up.rounding=ROUND_CEILING
                    sh=sum((b for _,b in exps),Decimal(0))
                with localcontext() as near:
                    near.prec=80; near.rounding=ROUND_HALF_EVEN
                    ll=sl.ln().next_minus(); lh=sh.ln().next_plus()
                with localcontext() as down:
                    down.prec=80; down.rounding=ROUND_FLOOR
                    cl=Decimal(m)+ll*Decimal(S)
                with localcontext() as up:
                    up.prec=80; up.rounding=ROUND_CEILING
                    ch=Decimal(m)+lh*Decimal(S)
                a=int(cl.to_integral_value(rounding=ROUND_HALF_EVEN));b=int(ch.to_integral_value(rounding=ROUND_HALF_EVEN))
                if a!=b: raise ArithmeticError(f"uncertified C rounding {h} {row}")
                c[h,row]=a
                den=(sl+sh)/2
                for j,(lo,hi) in enumerate(exps): pref[h,row,j]=float(((lo+hi)/2)/den)
    return c,pref

def rne(x,shift):
    d=1<<shift; q,r=divmod(int(x),d)
    return q+int(r>d//2 or (r==d//2 and (q&1)!=0))

def fixed_c(score, table):
    # One common Q14/Q20 C-selection table for all final EXP index settings.
    # q is the smallest nonnegative integer with row sum <= 2^20.
    bits=14; scale=1<<bits; step=1<<(51-bits)
    out=np.empty((12,64),dtype=np.int64)
    for h in range(12):
        for row in range(64):
            xs=[int(v) for v in score[h,row,:row+1]]; m=max(xs)
            def row_sum(q):
                c=m+q*step; total=0
                for x in xs:
                    k=rne(x-c,51-bits)
                    if k>0: raise ValueError("positive C-selection index")
                    if k >= -16*scale: total+=int(table[k+16*scale])
                return total
            lo=0;hi=16*scale
            if row_sum(hi)>R: raise ValueError("C-search upper bound")
            while lo<hi:
                mid=(lo+hi)//2
                if row_sum(mid)<=R: hi=mid
                else: lo=mid+1
            if row_sum(lo)>R or (lo>0 and row_sum(lo-1)<=R): raise ValueError("C-selection minimality")
            out[h,row]=m+lo*step
    return out

def stats(a):
    a=np.abs(np.asarray(a,dtype=np.float64).ravel())
    return {"count":int(a.size),"max":float(a.max()),"mean":float(a.mean()),"p99":float(np.quantile(a,.99)),"p999":float(np.quantile(a,.999))}

def main():
    p=argparse.ArgumentParser();p.add_argument("--scores",type=Path,required=True);p.add_argument("--capture",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if sha(a.scores)!=SCORE_HASH or sha(a.capture)!=CAPTURE_HASH: raise ValueError("fixture SHA256 mismatch")
    score=np.fromfile(a.scores,dtype="<i8").reshape(12,64,64)
    with np.load(a.capture) as data:
        native_p=data["layer0.softmax.output"][0].astype(np.float64)
        native_x=data["layer0.softmax.input"][0].astype(np.float64)
        v=data["layer0.attn.c_attn.v"][0].reshape(64,12,64).transpose(1,0,2).astype(np.float64)
    valid=np.tril(np.ones((64,64),dtype=bool));ideal_c,reference=common_c_and_reference(score)
    common_table=exp_table(14);c=fixed_c(score,common_table)
    c.astype("<i8").tofile(a.out/"C-q51.i64le")
    result={"fixture":{"score_sha256":sha(a.scores),"capture_sha256":sha(a.capture),"c_sha256":sha(a.out/"C-q51.i64le"),"valid_count":12*int(valid.sum()),"masked_count":12*int((~valid).sum()),"c_quantization":"M + q*2^-14 in Q51; q minimal with Q14/Q20 table row sum <= 1, common across candidates","ideal_c_abs_error_max":float(np.max(np.abs(c.astype(np.float64)/S-ideal_c.astype(np.float64)/S)))},"upstream_vs_native_probability":stats((reference-native_p)[:,valid]),"score_vs_native_valid":stats((score.astype(np.float64)/S-native_x)[:,valid]),"candidates":{}}
    for bits in [10,12,14]:
        table=common_table if bits==14 else exp_table(bits);cut=zero_cut(bits);scale=1<<bits
        assert table[cut+16*scale]==0 and table[cut+1+16*scale]>0
        tp=a.out/f"exp-q{bits}-q20.i64le";table.astype("<i8").tofile(tp)
        out=np.zeros((12,64,64),dtype=np.int64); zero=0; tail=0; minz=0; maxz=-10**9
        for h in range(12):
            for i in range(64):
                for j in range(i+1):
                    z=rne(int(score[h,i,j])-int(c[h,i]),51-bits)
                    minz=min(minz,z);maxz=max(maxz,z)
                    if z>0: raise ValueError(f"above upper table bound {bits} {z}")
                    if z < -16*scale: p=0;tail+=1
                    else:p=int(table[z+16*scale])
                    out[h,i,j]=p;zero+=int(p==0)
        assert not np.any(out[:,~valid])
        op=a.out/f"P-q{bits}-q20.i64le";out.astype("<i8").tofile(op)
        cand=out.astype(np.float64)/R;new=cand-reference;total=cand-native_p
        rowsum=np.sum(cand,axis=2)
        att=np.matmul(new,v);att_native=np.matmul(total,v)
        delta=2**(-bits-1);sel_delta=2**-15;sel_step=2**-14; eps=64*2**-21
        gmax=(1+eps)*math.exp(sel_delta);gmin=math.exp(-sel_step-sel_delta)*(1-eps)
        row_bound=max(gmax-1,1-gmin)+gmax*math.expm1(delta)+eps
        result["candidates"][str(bits)]={"table_entries":int(table.size),"table_padding":int(1<<(int(table.size)-1).bit_length()),"table_sha256":sha(tp),"output_sha256":sha(op),"zero_cut_grid":cut,"min_index":minz,"max_index":maxz,"zero_count":zero,"below_table_count":tail,"lost_reference_mass":float(reference[(out==0)&valid[None,:,:]].sum()),"softmax_new_error":stats(new[:,valid]),"end_to_end_error":stats(total[:,valid]),"max_row_l1":float(np.abs(new).sum(axis=2).max()),"max_row_sum_deviation":float(np.abs(rowsum-1).max()),"new_attention_v":stats(att),"end_to_end_attention_v":stats(att_native),"conditional_row_bound":row_bound,"c_selection_common_table":"Q14 input/Q20 output"}
    (a.out/"results.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))
if __name__=="__main__":main()
