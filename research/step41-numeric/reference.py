#!/usr/bin/env python3
"""Independent integer replay of the Step 4.1 numerical-only experiment."""
import argparse
import math
import subprocess

SCALE = 256
GELU = [0, 0, -1, -3, -6, -14, -41, -39, 0, 89, 215, 370, 506, 637, 767, 896, 1024]
MASK = (1 << 64) - 1

def nearest(n, d):
    if d <= 0:
        raise ValueError("divisor")
    q, r = divmod(abs(n), d)
    if 2 * r > d or (2 * r == d and q & 1):
        q += 1
    return -q if n < 0 else q

class Generator:
    def __init__(self, seed):
        self.state = seed
    def matrix(self, rows, columns):
        result = []
        for _ in range(rows):
            row = []
            for _ in range(columns):
                self.state = (self.state * 6364136223846793005 + 1442695040888963407) & MASK
                row.append(((self.state >> 32) % 65) - 32)
            result.append(row)
        return result

def norm(matrix,gamma,beta):
    out = []
    for row in matrix:
        mean = nearest(sum(row), len(row))
        variance = nearest(sum((n-mean)**2 for n in row), len(row))
        den = math.isqrt(variance+256)
        out.append([nearest(nearest((n-mean)*SCALE, den)*gamma[i],SCALE)+beta[i] for i,n in enumerate(row)])
    return out

def dense(x, weights, bias):
    return [[nearest(sum(a*b for a,b in zip(row, weight)), SCALE)
              + bias[i] for i,weight in enumerate(weights)] for row in x]

def plus(a, b):
    return [[x+y for x,y in zip(left,right)] for left,right in zip(a,b)]

def activation(x):
    if x <= -1024: return 0
    if x >= 1024: return x
    index, offset = divmod(x+1024, 128)
    return nearest(GELU[index]*(128-offset) + GELU[index+1]*offset, 128)

def attention(q,k,v):
    table=[65536]
    for _ in range(128):
        table.append(nearest(table[-1]*61566,65536))
    out = [[0]*4 for _ in range(3)]
    for h in range(2):
        for i in range(3):
            scores=[nearest(sum(q[i][2*h+p]*k[j][2*h+p] for p in range(2)),
                            math.isqrt(2*SCALE*SCALE)) for j in range(i+1)]
            maximum=max(scores)
            terms=[0 if maximum-z>2048 else table[nearest(maximum-z,16)] for z in scores]
            probabilities=[nearest(t*SCALE,sum(terms)) for t in terms]
            for p in range(2):
                out[i][2*h+p]=nearest(sum(probabilities[j]*v[j][2*h+p] for j in range(i+1)),SCALE)
    return out

def reference(seed, external=None):
    gen=Generator(seed)
    generated=gen.matrix(3,4)
    x=generated if external is None else external
    wq,wk,wv,wo=(gen.matrix(4,4) for _ in range(4))
    w1=gen.matrix(16,4)
    w2=gen.matrix(4,16)
    vec=lambda n:gen.matrix(1,n)[0]
    g1=[SCALE+x for x in vec(4)]; n1=vec(4)
    g2=[SCALE+x for x in vec(4)]; n2=vec(4)
    bq,bk,bv,bo=vec(4),vec(4),vec(4),vec(4)
    bf,b2=vec(16),vec(4)
    ln1=norm(x,g1,n1)
    q,k,v=(dense(ln1,w,b) for w,b in ((wq,bq),(wk,bk),(wv,bv)))
    a=attention(q,k,v)
    proj=dense(a,wo,bo)
    r1=plus(x,proj)
    ln2=norm(r1,g2,n2)
    expansion=dense(ln2,w1,bf)
    act=[[activation(x) for x in row] for row in expansion]
    mlp=dense(act,w2,b2)
    y=plus(r1,mlp)
    return dict(input=x,layernorm1=ln1,q=q,k=k,v=v,attention=a,projection=proj,
                residual1=r1,layernorm2=ln2,expansion=expansion,gelu=act,
                mlp_projection=mlp,output=y)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("binary")
    parser.add_argument("--seeds",type=int,default=100)
    args=parser.parse_args()
    for seed in range(args.seeds):
        external=Generator(seed ^ 0x9e3779b97f4a7c15).matrix(3,4)
        for custom in (None,external):
            command=[args.binary,str(seed)]
            if custom is not None:
                command.extend(str(v) for row in custom for v in row)
            output=subprocess.check_output(command,text=True,stderr=subprocess.DEVNULL)
            observed={name:list(map(int,values)) for name,*values in
                      (line.split() for line in output.splitlines())}
            expected={name:[v for row in rows for v in row]
                      for name,rows in reference(seed,custom).items()}
            if expected != observed:
                raise AssertionError((seed,custom,expected,observed))
    print(f"{args.seeds} seeds, generated and independent inputs; {args.seeds*26} stage vectors exactly match")

if __name__ == "__main__":
    main()
