#!/usr/bin/env python3
"""Publish aggregate census only. Never copy raw inputs, weights or activations."""
import argparse,csv,json
from pathlib import Path
from collections import defaultdict


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((a.evidence/'census/manifest.json').read_text())
    ranges=[];errors=[];contracts=[];by_stage=defaultdict(list);by_case=[]
    for case in manifest['case_summaries']:
        data=json.loads((a.evidence/'census'/case['case']/'census.json').read_text())
        for r in data['ranges']:
            row={k:v for k,v in r.items() if k not in ['shape','outside_width']}
            row['shape']='x'.join(map(str,r['shape']))
            row.update({'outside_signed'+k:v for k,v in r['outside_width'].items()});ranges.append(row)
            by_stage[(r['layer'],r['stage'])].append(r)
        errors.extend(data['errors']);contracts.extend(data['contracts'])
        row={k:case[k] for k in ['case','length','numeric_bucket','padding','seconds','top1_integer','top1_fp32','top1_agrees']}
        row.update(case['logits_error']);row.update({'top'+k+'_overlap':v for k,v in case['topk_overlap'].items()})
        row.update({'embedding_order_changed':case['embedding']['changed_vs_quantize_after_fp32_add'],
                    'embedding_order_max_integer_difference':case['embedding']['max_integer_difference']});by_case.append(row)
    # Quantiles are per-case (ranges.csv), never falsely pooled by averaging them.
    maxima=[]
    for (layer,stage),rs in sorted(by_stage.items()):
        maxima.append(dict(layer=layer,stage=stage,min=min(r['min'] for r in rs),max=max(r['max'] for r in rs),
            max_signed_bits=max(r['signed_bits'] for r in rs),suggested_sample_bits=max(r['signed_bits'] for r in rs)+2,
            cases_exceeding_i64=sum(r['exceeds_i64'] for r in rs),
            cases_exceeding_goldilocks_center=sum(r['exceeds_goldilocks_center'] for r in rs),
            **{'outside_signed'+str(b):sum(r['outside_width'][str(b)] for r in rs) for b in [16,19,20,21,22,23,24]}))
    for name,rows in [('ranges',ranges),('errors',errors),('contracts',contracts),('cases',by_case),('stage-maxima',maxima)]:write_csv(a.out/(name+'.csv'),rows)
    hidden=[r for r in ranges if r['stage'] in ['input','shared','output','final_ln.output']]
    violations=[r for r in contracts if r['violations']]
    summary=dict(cases=len(by_case),range_records=len(ranges),error_records=len(errors),
                 top1_agreement=sum(c['top1_agrees'] for c in by_case)/len(by_case),
                 topk_mean_overlap={str(k):sum(c['top'+str(k)+'_overlap'] for c in by_case)/len(by_case) for k in [5,10,50]},
                 maximum_hidden_signed_bits=max(r['signed_bits'] for r in hidden),
                 hidden_min=min(r['min'] for r in hidden),hidden_max=max(r['max'] for r in hidden),
                 input_contract_failures=len(violations),
                 exceeding_i64_records=sum(r['exceeds_i64'] for r in ranges),
                 exceeding_goldilocks_records=sum(r['exceeds_goldilocks_center'] for r in ranges),
                 prior_block0_exact=next(c['baseline_check'] for c in manifest['case_summaries'] if c['case']=='prior-random-500'),
                 note='Empirical census only; zero padding implicit; no proof or formal multilayer graph run')
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    # Paths are relative, hashes and aggregate results public; all raw NPY remains internal.
    (a.out/'provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (a.out/'capacity.json').write_text((a.evidence/'capacity.json').read_text())
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
