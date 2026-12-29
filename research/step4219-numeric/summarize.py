#!/usr/bin/env python3
"""Export aggregate CSV/JSON from internal evidence; no raw tokens/weights/hidden."""
import argparse,csv,hashlib,json
from pathlib import Path

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def csvwrite(p,rows):
    if not rows:return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    frozen=json.loads((a.evidence/'frozen-rotation.json').read_text())['records'];rows=[]
    for r in frozen:
        o=r['original'];q=r['rotated_q12']
        rows.append(dict(case=r['case'],layer=r['layer'],original_min=o['min'],original_max=o['max'],original_bits=o['signed_bits'],original_outside_signed21=o['outside_signed']['21'],original_outside_signed23=o['outside_signed']['23'],original_outside_signed24=o['outside_signed']['24'],rotated_min=q['min'],rotated_max=q['max'],rotated_bits=q['signed_bits'],original_p99=o['abs_p99'],rotated_p99=q['abs_p99'],original_p999=o['abs_p999'],rotated_p999=q['abs_p999'],original_p9999=o['abs_p9999'],rotated_p9999=q['abs_p9999'],original_max_coordinate=json.dumps(o['max_coordinate']),rotated_max_coordinate=json.dumps(q['max_coordinate']),rotated_outside_signed21=q['outside_signed']['21'],inverse_max_error_units=r['inverse_max_error_units'],quantized_inverse_max_error_units=r['quantized_inverse_max_error_units']))
    csvwrite(a.out/'frozen-layers.csv',rows)
    csvwrite(a.out/'target-channels.csv',[dict(case=r['case'],layer=r['layer'],channel=int(c),**v) for r in frozen for c,v in r['original_target_channels'].items()])
    manifest=json.loads((a.evidence/'full/manifest.json').read_text());case_rows=[];layer_rows=[]
    for r in manifest['results']:
        e=r['logits_error_vs_native'];d=r['logits_error_vs_original_integer']
        case_rows.append(dict(case=r['case'],length=r['length'],rotated_bits=r['max_rotated_signed_bits'],mae=e['mae'],max=e['max'],p99=e['p99'],p999=e['p999'],rmse=e['rmse'],signed_mean=e['signed_mean'],mae_vs_original_integer=d['mae'],max_vs_original_integer=d['max'],top1=r['top1_integer'],original_top1=r['top1_original'],fp32_top1=r['top1_fp32'],top1_agrees=r['top1_agrees'],top5=r['topk_overlap']['5'],top10=r['topk_overlap']['10'],top50=r['topk_overlap']['50'],seconds=r['seconds']))
        for q in r['layers']:
            layer_rows.append(dict(case=r['case'],layer=q['layer'],rotated_min=q['rotated']['min'],rotated_max=q['rotated']['max'],rotated_bits=q['rotated']['signed_bits'],decoded_bits=q['decoded']['signed_bits'],fp32_mae=q['error_vs_native_fp32']['mae'],fp32_max=q['error_vs_native_fp32']['max'],integer_mae=q['error_vs_original_integer']['mae'],integer_max=q['error_vs_original_integer']['max']))
    csvwrite(a.out/'full-cases.csv',case_rows);csvwrite(a.out/'full-layers.csv',layer_rows)
    stages={}
    for path in sorted((a.evidence/'full').glob('*/census.json')):
        for r in json.loads(path.read_text())['ranges']:
            name=r['stage']
            if name not in stages:stages[name]=dict(stage=name,fraction_bits=r['fraction_bits'],min=r['min'],max=r['max'],signed_bits=r['signed_bits'],exceeds_i64=False,exceeds_goldilocks_center=False)
            q=stages[name];q['min']=min(q['min'],r['min']);q['max']=max(q['max'],r['max']);q['signed_bits']=max(q['signed_bits'],r['signed_bits'])
            q['exceeds_i64']|=r['exceeds_i64'];q['exceeds_goldilocks_center']|=r['exceeds_goldilocks_center']
    csvwrite(a.out/'full-stage-maxima.csv',list(stages.values()))
    manifest['results']=[{k:v for k,v in r.items() if k!='layers'} for r in manifest['results']]
    (a.out/'full-provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for name in ['frozen-pins.json','residual-check.json']:(a.out/name).write_bytes((a.evidence/name).read_bytes())
    evidence=[]
    for path in sorted(a.evidence.rglob('*')):
        if path.is_file() and a.out not in path.parents and path.name != 'aggregate.log':evidence.append(dict(path=str(path.relative_to(a.evidence)),bytes=path.stat().st_size,sha256=sha(path)))
    (a.out/'evidence-manifest.json').write_text(json.dumps(evidence,indent=2)+'\n')
    summary=dict(frozen_records=len(rows),full_cases=len(case_rows),full_layers=len(layer_rows),top1_agree=sum(r['top1_agrees'] for r in case_rows),frozen_max_bits=max(r['rotated_bits'] for r in rows),full_max_bits=max(r['rotated_bits'] for r in layer_rows))
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))
if __name__=='__main__':main()
