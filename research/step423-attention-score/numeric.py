"""Independent Q24 integer reference and native score comparison.

Inputs are existing captured artifacts; this script does not change inference.
The upper triangle of the captured Softmax input is masked and is excluded.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('--qkv',type=Path,required=True,help='captured-input Q24 fused projection, little-endian i64')
p.add_argument('--native-qkv',type=Path,required=True,help='prior comparison npz containing native_Y')
p.add_argument('--native-capture',type=Path,required=True,help='same-inference capture npz')
p.add_argument('--out',type=Path,required=True)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
y=np.fromfile(a.qkv,dtype='<i8').reshape(64,2304)
q=y[:,:768].reshape(64,12,64).transpose(1,0,2).copy()
k=y[:,768:1536].reshape(64,12,64).transpose(1,0,2).copy()
assert 64*int(np.abs(q).max())*int(np.abs(k).max()) <= np.iinfo(np.int64).max, "reference accumulator may overflow"
s=np.matmul(q,k.transpose(0,2,1))
z=np.load(a.native_qkv);f=z['native_Y'];fq=f[:,:768].reshape(64,12,64).transpose(1,0,2);fk=f[:,768:1536].reshape(64,12,64).transpose(1,0,2)
reconstructed=np.matmul(fq,fk.transpose(0,2,1)).astype(np.float32)/np.float32(8)
native=np.load(a.native_capture)['layer0.softmax.input'][0]
valid=np.tril(np.ones((64,64),dtype=bool)); scaled=s.astype(np.float64)/2**51
def stats(x):
    return {'count':int(x.size),'max':float(x.max()),'mean':float(x.mean()),'p50':float(np.percentile(x,50)),'p90':float(np.percentile(x,90)),'p99':float(np.percentile(x,99)),'p999':float(np.percentile(x,99.9))}
for name,data in [('q',q),('k',k),('score',s)]: data.astype('<i8').tofile(a.out/(name+'.i64le'))
result={'q_abs_max_integer':int(np.abs(q).max()),'k_abs_max_integer':int(np.abs(k).max()),'raw_score_abs_max_integer':int(np.abs(s).max()),
        'q_integer_range':[int(q.min()),int(q.max())], 'k_integer_range':[int(k.min()),int(k.max())],
        'raw_score_integer_range':[int(s.min()),int(s.max())], 'scaled_score_real_range':[float(scaled.min()),float(scaled.max())],
        'q_real_abs':stats(np.abs(q.astype(np.float64)/2**24)), 'k_real_abs':stats(np.abs(k.astype(np.float64)/2**24)),
        'raw_score_real_abs':stats(np.abs(s.astype(np.float64)/2**48)), 'scaled_score_real_abs':stats(np.abs(scaled)),
        'offline_reconstructed_fp32_all':stats(np.abs(scaled-reconstructed.astype(np.float64))),
        'native_captured_softmax_input_valid_causal_entries':stats(np.abs(scaled[:,valid]-native[:,valid].astype(np.float64))),
        'native_note':'same-inference captured FP32 Softmax input on valid causal entries; masked upper triangle excluded',
        'range_note':'observations are not authenticated bounds'}
for name in ['q.i64le','k.i64le','score.i64le']: result[name+'_sha256']=hashlib.sha256((a.out/name).read_bytes()).hexdigest()
for name,path in [('qkv_input',a.qkv),('native_qkv',a.native_qkv),('native_capture',a.native_capture)]: result[name+'_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
(a.out/'numeric.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
