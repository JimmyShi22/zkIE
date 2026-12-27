"""Same-input rounding attribution on frozen 4.2.12 baseline intermediates.
No complete inference or proof is run. Auxiliary LN values and Softmax C are
recovered deterministically from frozen inputs; baseline outputs are checked.
"""
import argparse,csv,hashlib,json,math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--numeric',type=Path,required=True)
p.add_argument('--fixtures',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
files={}
def load(path,shape):
 files[str(path.name)]=hashlib.sha256(path.read_bytes()).hexdigest()
 return np.fromfile(path,dtype='<i8').reshape(shape)
def stage(name,shape=(64,768)):return load(a.numeric/(name+'.i64le'),shape)
rows=[]
def count(name,x,s,old):
 x=np.asarray(x,dtype=np.int64).ravel();d=1<<s;q=x//d;r=x%d
 even=(r==d//2)&(q%2==0);upper=r>=d//2
 old_y=q if old=='Floor' else q+((r>d//2)|((r==d//2)&(q%2!=0)))
 new_y=q+upper;diff=new_y-old_y
 assert np.all((diff==0)|(diff==1))
 assert np.array_equal(diff!=0, upper if old=='Floor' else even)
 rows.append(dict(site=name,old=old,new='half-offset',shift=s,effective_elements=x.size,
                  even_floor_quotient_half_ties=int(even.sum()),
                  all_half_ties=int((r==d//2).sum()),upper_half_remainders=int(upper.sum()),
                  changed_integers=int(np.count_nonzero(diff)),
                  delta_when_changed=1))
 return old_y.reshape(x.shape)
f=json.loads((Path(__file__).resolve().parents[2]/'models/gpt2-124m-block/tests/fixtures/batch64-q12.json').read_text())
g1=np.array(f['G'],dtype=np.int64);b1=np.array(f['beta'],dtype=np.int64)
g2=load(a.fixtures/'ln2/gamma-q12.i64le',(768,));b2=load(a.fixtures/'ln2/beta-q12.i64le',(768,))
x=load(a.fixtures/'qkv/validation-X.i64le',(64,768))
def ln(label,x,g,b,expected):
 num=np.empty((60,768),dtype=np.int64)
 for i in range(60):
  values=list(map(int,x[i]));mean=sum(values)//768;v=[t-mean for t in values]
  aux=464943848//max(math.isqrt(sum(t*t for t in v)+128849)+1,64)
  num[i]=[t*aux for t in v]
 z=count(label+'.normalize',num,12,'Floor').reshape(60,768)
 y=count(label+'.affine',z*g,12,'Floor').reshape(60,768)+b
 assert np.array_equal(y,expected[:60]),label
ln('ln1',x,g1,b1,stage('ln1'))
shared=stage('shared')
assert np.array_equal(count('shared_residual',stage('residual')[:60],39,'RNE').reshape(60,768),shared[:60])
ln('ln2',shared,g2,b2,stage('ln2'))
fc=stage('fc',(64,3072))
count('gelu_input',fc[:60],12,'RNE')
proj=stage('projection')
assert np.array_equal(count('mlp_output',proj[:60],14,'RNE').reshape(60,768),stage('mlp')[:60])
score=stage('score',(12,64,64));prob=stage('probability',(12,64,64))
table=load(a.fixtures/'exp-q14-q15.i64le',(-1,));s=37;d=1<<s;deltas=[]
def rne(v):
 q=v//d;r=v%d
 return q+((r>d//2)|((r==d//2)&(q%2!=0)))
for h in range(12):
 for i in range(60):
  values=score[h,i,:i+1];mx=int(values.max());lo=0;hi=16<<14
  def at(k):return table[np.maximum(rne(values-(mx+k*d))+(16<<14),0)]
  while lo<hi:
   mid=(lo+hi)//2
   if int(at(mid).sum())<=32768:hi=mid
   else:lo=mid+1
  assert np.array_equal(at(lo),prob[h,i,:i+1])
  deltas.extend((values-(mx+lo*d)).tolist())
count('softmax_shift',deltas,37,'RNE')
order=['ln1.normalize','ln1.affine','softmax_shift','shared_residual','ln2.normalize','ln2.affine','gelu_input','mlp_output']
rows.sort(key=lambda r:order.index(r['site']))
with (a.out/'rounding-attribution.csv').open('w') as out:
 w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(a.out/'rounding-attribution.json').write_text(json.dumps(dict(
 basis='Frozen baseline_rne inputs at each site; effective elements only',
 scope='Local same-input comparison, not end-to-end causal MAE attribution',
 baseline_reconstruction_checks='LN1, shared, LN2, MLP rounded output and Softmax EXP output exact',
 files=files,rows=rows),indent=2)+'\n')
print(json.dumps(rows,indent=2))
