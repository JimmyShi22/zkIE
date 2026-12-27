#!/usr/bin/env python3
"""Summarize captured real-model logs; scoped timings overlap and are not additive."""
import ast,csv,re,sys
from pathlib import Path
root=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
rows=[];scoped=[]
def val(line,key):
 m=re.search(r'(?:^| )'+re.escape(key)+r'=([0-9.]+)(ns|us|µs|ms|s)',line)
 if not m: raise ValueError(('missing time',key))
 return float(m.group(1))*{'ns':1e-9,'us':1e-6,'µs':1e-6,'ms':1e-3,'s':1}[m.group(2)]
def seq(line,key):
 return ast.literal_eval(line.split(key+'=',1)[1].split(' dag=',1)[0])
for bits in (10,11,12,13,14,15):
 lines=(root/f'q{bits}'/'model.log').read_text().splitlines()
 def find(s):
  return next(line for line in lines if s in line)
 commit=find('independent_bucket_commit=');inf=find('independent_bucket_inference=')
 prove=find('independent_bucket_prove=');verify=find('independent_bucket_verify=')
 metrics={name:(count,ns) for name,count,ns in seq(prove,'metrics')}
 node=dict(seq(find('node_timings='),'node_timings'))
 vnode=dict(seq(find('verifier_node_timings='),'verifier_node_timings'))
 row={'probability_bits':bits,'commit_s':val(commit,'independent_bucket_commit'),
      'inference_s':val(inf,'independent_bucket_inference'),'prove_s':val(prove,'independent_bucket_prove'),
      'verify_s':val(verify,'independent_bucket_verify'),
      'proof_bytes':int(re.search(r'proof_bytes=(\d+)',verify).group(1)),
      'commitments_prove':metrics['pcs_commit'][0],'openings_prove':metrics['pcs_open'][0],
      'range_prove':metrics['range_prove'][0],'sumcheck_product_prove':metrics['product_sumcheck_prove'][0],
      'sumcheck_linear_prove':metrics['linear_sumcheck_prove'][0],
      'peak_rss_kib':int(find('measurement_peak_rss_kib=').split('=')[1]),
      'cpu_percent':float(find('measurement_cpu_percent=').split('=')[1])}
 for key in ['output_projection_prove','attention_value_prove','softmax_prove','score_prove']:
  row[key+'_s']=node[key]/1e9
 for key in ['output_projection_verify','attention_value_verify','softmax_verify','score_verify']:
  row[key+'_s']=vnode[key]/1e9
 rows.append(row)
 for phase in ('prove','verify'):
  for scope,metric,count,ns in seq(find(phase+'_scopes='),phase+'_scopes'):
   scoped.append({'bits':bits,'phase':phase,'scope':scope,'metric':metric,'count':count,'nanoseconds':ns})
with (out/'performance.csv').open('w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");writer.writeheader();writer.writerows(rows)
with (out/'scoped-metrics.csv').open('w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(scoped[0]),lineterminator="\n");writer.writeheader();writer.writerows(scoped)
w,h=680,340;left,right,top,bottom=70,20,20,55
ymax=max(r['prove_s'] for r in rows)*1.12
x=lambda b:left+(b-10)/5*(w-left-right)
y=lambda v:top+(1-v/ymax)*(h-top-bottom)
s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">',f'<rect width="{w}" height="{h}" fill="white"/>',f'<path d="M {left} {top} V {h-bottom} H {w-right}" fill="none" stroke="#333"/>']
for i in range(6):
 v=ymax*i/5;s.append(f'<text x="{left-8}" y="{y(v)+4}" text-anchor="end" font-size="11">{v:.1f}</text><path d="M {left} {y(v)} H {w-right}" stroke="#ddd"/>')
for r in rows:s.append('<text x="{}" y="{}" text-anchor="middle" font-size="12">{}</text>'.format(x(r['probability_bits']),h-bottom+20,r['probability_bits']))
s.append('<polyline points="{}" fill="none" stroke="#215f9a" stroke-width="2"/>'.format(" ".join("{:.1f},{:.1f}".format(x(r['probability_bits']),y(r['prove_s'])) for r in rows)))
for r in rows:s.append('<circle cx="{}" cy="{}" r="4" fill="#215f9a"/>'.format(x(r['probability_bits']),y(r['prove_s'])))
s.append(f'<text x="{w/2}" y="{h-10}" text-anchor="middle" font-size="13">Probability fractional bits</text><text x="15" y="150" transform="rotate(-90 15 150)" text-anchor="middle" font-size="13">Full Prove seconds</text></svg>')
(out/'precision-cost.svg').write_text("\n".join(s)+"\n")
