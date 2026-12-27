"""Independent complete integer Block comparison; no prover code imports."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--fixtures',type=Path,required=True);p.add_argument('--capture',type=Path,required=True);p.add_argument('--gelu-table',type=Path,required=True);p.add_argument('--fc',type=Path,required=True);p.add_argument('--projection',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
def load(p,shape):return np.fromfile(p,dtype='<i8').reshape(shape)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(x):
 x=np.asarray(x,dtype=float).ravel();v=np.abs(x)
 return dict(signed_mean=float(x.mean()),mean=float(v.mean()),max=float(v.max()),p99=float(np.quantile(v,.99)),p999=float(np.quantile(v,.999)),rmse=float(np.sqrt(np.mean(x*x))))
input=load(a.fixtures/'qkv/validation-X.i64le',(64,768))
wq=load(a.fixtures/'qkv/validation-W.i64le',(768,2304));bq=load(a.fixtures/'qkv/validation-B.i64le',(2304,))
wo=load(a.fixtures/'projection/weight-q12.i64le',(768,768));bo=load(a.fixtures/'projection/bias.i64le',(768,))
wf=load(a.fc/'weight-q12.i64le',(768,3072));bf=load(a.fc/'bias-q12.i64le',(3072,))
wp=load(a.projection/'weight-q12.i64le',(3072,768));bp=load(a.projection/'bias-q12.i64le',(768,))
native=np.load(a.capture)
# Independent static quantization agrees with the existing authenticated weights.
g1=np.rint(native['layer0.ln1.gamma'].reshape(768).astype(float)*4096).astype(np.int64) if 'layer0.ln1.gamma' in native else None
fixture=json.loads((Path(__file__).resolve().parents[2]/'models/gpt2-124m-block/tests/fixtures/batch64-q12.json').read_text())
g1=np.array(fixture['G'],dtype=np.int64);b1=np.array(fixture['beta'],dtype=np.int64)
g2=load(a.fixtures/'ln2/gamma-q12.i64le',(768,));b2=load(a.fixtures/'ln2/beta-q12.i64le',(768,))
exp=load(a.fixtures/'exp-q14-q15.i64le',(-1,));gt=load(a.gelu_table,(-1,))
fp=native['layer0.block.output'].reshape(-1,768)[:60].astype(float)
all_results={};all_stages={}
for mode in ['baseline_rne','floor','nearest_up']:
 conversions={}
 def cv(x,s,name,ln=False):
  x=np.asarray(x,dtype=np.int64);d=1<<s;q=x//d;r=x%d
  kind='floor' if ln and mode=='baseline_rne' else mode
  if kind=='baseline_rne': y=q+((r>d//2)|((r==d//2)&((q%2)!=0)))
  elif kind=='nearest_up':y=q+(r>=d//2)
  else:y=q
  valid=slice(0,60)
  conversions[name]=dict(elements=int(x[valid].size),ties=int(np.count_nonzero(r[valid]==d//2)),error=stats((y[valid]*d-x[valid]).astype(float)/(d*4096)))
  return y
 def ln(x,g,b,label):
  centered=np.empty_like(x);scale=np.empty((64,1),dtype=np.int64)
  for row in range(64):
   vals=list(map(int,x[row]));m=sum(vals)//768;v=[z-m for z in vals];q=sum(z*z for z in v)+128849
   centered[row]=v;scale[row,0]=464943848//max(math.isqrt(q)+1,64)
  z=cv(centered*scale,12,label+'.normalize',True)
  return cv(z*g,12,label+'.affine',True)+b
 l1=ln(input,g1,b1,'ln1');qkv=l1@wq+bq*4096
 q,k,v=[qkv[:,i*768:(i+1)*768].reshape(64,12,64).transpose(1,0,2) for i in range(3)]
 score=q@k.transpose(0,2,1)
 prob=np.zeros((12,64,64),dtype=np.int64);cs=np.zeros((12,64),dtype=np.int64)
 s=37;d=1<<s
 def idx(delta):
  q=delta//d;r=delta%d
  if mode=='floor':return q
  if mode=='nearest_up':return q+(r>=d//2)
  return q+((r>d//2)|((r==d//2)&((q%2)!=0)))
 for h in range(12):
  for row in range(60):
   data=score[h,row,:row+1];mx=int(data.max());lo=0;hi=16<<14
   def at(n):
    index=idx(data-(mx+n*d))
    assert np.max(index)<=0
    return exp[np.maximum(index+(16<<14),0)]
   while lo<hi:
    mid=(lo+hi)//2
    if int(at(mid).sum())<=32768:hi=mid
    else:lo=mid+1
   cs[h,row]=mx+lo*d;prob[h,row,:row+1]=at(lo)
 delta_errors=[];ties=0
 for h in range(12):
  for row in range(60):
   delta=score[h,row,:row+1]-cs[h,row];grid=idx(delta);ties+=int(np.count_nonzero(delta%d==d//2));delta_errors.extend(((grid*d-delta).astype(float)/(d*(1<<14))).tolist())
 conversions['softmax']=dict(elements=len(delta_errors),ties=ties,error=stats(delta_errors))
 context=prob@v
 concat=context.transpose(1,0,2).reshape(64,768)
 op=concat@wo+bo
 residual=input*(1<<39)+op
 shared=cv(residual,39,'shared')
 l2=ln(shared,g2,b2,'ln2')
 fc=l2@wf+bf*4096;grid=cv(fc,12,'gelu')
 gelu=4*np.maximum(grid,0)+gt[np.minimum(np.abs(grid),5*4096)]
 proj=gelu@wp+bp*16384;m=cv(proj,14,'mlp');out=shared+m
 stages=dict(ln1=l1,qkv=qkv,score=score,probability=prob,context=context,residual=residual,shared=shared,ln2=l2,fc=fc,gelu=gelu,projection=proj,mlp=m,output=out)
 target=a.out/mode;target.mkdir(exist_ok=True)
 for name,x in stages.items():
  y=x.copy()
  if y.shape[0]==64:y[60:]=0
  elif y.shape[0]==12:y[:,60:]=0
  y.astype('<i8').tofile(target/(name+'.i64le'))
 all_stages[mode]=stages
 all_results[mode]=dict(status='offline independent integers only',conversions=conversions,fp32_block=stats(out[:60]/4096-fp),probability_row_sum_max=int(np.max(np.abs(prob[:,:60].sum(axis=2)-32768))),files={f.name:sha(f) for f in target.glob('*.i64le')})
 # Baseline must match every already saved executable-path reference.
 if mode=='baseline_rne':
  mapping={'shared':'shared-q12','ln2':'ln2-q12','fc':'fc-q24','gelu':'gelu-q14','projection':'projection-q26','mlp':'mlp-q12','output':'output-q12'}
  all_results[mode]['baseline_exact']={}
  for key,file in mapping.items():
   expected=load(a.baseline/(file+'.i64le'),stages[key].shape)
   actual=stages[key].copy();actual[60:]=0
   count=int(np.count_nonzero(actual!=expected));all_results[mode]['baseline_exact'][key]=count
   assert count==0,(key,count,int(np.max(np.abs(actual-expected))))
for mode in ['floor','nearest_up']:
 all_results[mode]['versus_baseline']={}
 for name,f in [('ln1',12),('qkv',24),('score',51),('probability',15),('context',39),('residual',51),('shared',12),('ln2',12),('fc',24),('gelu',14),('projection',26),('mlp',12),('output',12)]:
  x=all_stages[mode][name];old=all_stages['baseline_rne'][name]
  valid=(slice(None),slice(0,60)) if x.shape[0]==12 else slice(0,60)
  all_results[mode]['versus_baseline'][name]=dict(changed=int(np.count_nonzero(x[valid]!=old[valid])),error=stats((x[valid].astype(float)-old[valid].astype(float))/(1<<f)))
(a.out/'comparison.json').write_text(json.dumps(all_results,indent=2)+'\n')
print(json.dumps({k:v['fp32_block'] for k,v in all_results.items()},indent=2))
