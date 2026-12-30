"""Conditional static integer arithmetic bounds from encoded research weights."""
import math
import numpy as np
from no_inverse import SCALE_NUMERATOR
CENTER=((1<<64)-(1<<32))//2
COORD_BOUND=math.ceil(SCALE_NUMERATOR/4096)
NORM_BOUND=math.ceil(SCALE_NUMERATOR/4096+28)  # 28 >= sqrt(767)

def ceil_sqrt(n):
    r=math.isqrt(int(n));return r+(r*r<n)

def normalized_linear(w,b,align):
    w=np.asarray(w);out=[];l1=[]
    for i in range(w.shape[1]):
        col=list(map(int,w[:,i]));bias=abs(int(b[i]))*align
        box=COORD_BOUND*sum(abs(v) for v in col)+bias
        ball=NORM_BOUND*ceil_sqrt(sum(v*v for v in col))+bias
        out.append(min(box,ball));l1.append(box)
    return out,l1

def weighted_linear(w,b,align,input_bounds):
    return [sum(int(input_bounds[j])*abs(int(w[j,k])) for j in range(w.shape[0]))+abs(int(b[k]))*align for k in range(w.shape[1])]

def analyze_layer(p,i):
    qkv,box=normalized_linear(p['wq'],p['bq'],4096)
    q,k,v=[qkv[j*768:(j+1)*768] for j in range(3)]
    scores=[sum(q[h*64+d]*k[h*64+d] for d in range(64)) for h in range(12)]
    context=[n*32768 for n in v]
    op=weighted_linear(p['wo'],p['bo'],1,context)
    fc,_=normalized_linear(p['wf'],p['bf'],4096)
    grid=[(n+2048)//4096 for n in fc]
    # Conservatively |table|<=2^14 and existing nonnegative linear part<=4*grid.
    gelu=[4*n+(1<<14) for n in grid]
    mlp=weighted_linear(p['wp'],p['bp'],16384,gelu)
    return dict(layer=i,normalized_coordinate_bound=COORD_BOUND,normalized_l2_bound=NORM_BOUND,
        q_bound=max(q),k_bound=max(k),v_bound=max(v),qkv_box_bound=max(box),qkv_tightened_bound=max(qkv),
        score_by_head=scores,score_bound=max(scores),score_fits_center=max(scores)<=CENTER,
        attention_projection_bound=max(op),projection_fits_center=max(op)<=CENTER,
        fc_bound=max(fc),mlp_projection_bound=max(mlp),mlp_fits_center=max(mlp)<=CENTER,
        residual_by_input_width={str(b):dict(aligned_skip=(1<<(b-1))*(1<<39),
            sum_plus_offset=(1<<(b-1))*(1<<39)+max(op)+(1<<38),
            fits_center=(1<<(b-1))*(1<<39)+max(op)+(1<<38)<=CENTER) for b in [21,22,23,24,25]},
        premise='exact defined zero-RMS; actual encoded weights; P>=0 and each Q15 row sum<=32768',
        interpretation='sufficient bound only; failed test is not an impossibility result')
