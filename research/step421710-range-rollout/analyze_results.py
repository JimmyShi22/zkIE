import csv,json,re,pathlib,hashlib,sys
root=pathlib.Path('research/step421710-range-rollout');out=root/'results';prior=pathlib.Path('research/step42178-chunk-range/results')
def rows(p):return list(csv.DictReader(p.open()))
a=rows(prior/'model-results.csv')[0];b=rows(out/'model-results.csv')[0]
groups=rows(out/'opening-layouts.csv');dyn=groups[1:];native=sum(int(x['native_elements']) for x in dyn);physical=sum(int(x['physical_elements']) for x in dyn)
metrics=['commit_s','inference_s','prove_s','verify_s','proof_bytes','normal_peak_kib','committed_polynomials','prove_pcs_commit_count','prove_pcs_open_count','prove_pcs_commit_s','prove_pcs_open_s','prove_range_prove_count','prove_range_prove_s','prove_merge_prove_count','prove_merge_prove_s','prove_fraction_tree_prove_count','prove_fraction_tree_prove_s','prove_fraction_layer_sumcheck_prove_count','claims','physical_requests','prove_pow_grind_count','prove_pow_grind_s','registered_source_copy_bytes']
with (out/'comparison.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['metric','step42178','step421710']);w.writerows((k,a[k],b[k]) for k in metrics);w.writerow(['dynamic_native_elements',474956800,native]);w.writerow(['dynamic_physical_elements',478150656,physical]);w.writerow(['dynamic_padding_elements',3193856,physical-native])
log=(pathlib.Path(sys.argv[1])/'final512-cap26-90-17.log').read_text();line=next(l for l in log.splitlines() if l.startswith('serialization_categories='));cats={k:int(v) for k,v in re.findall(r'(\w+): (\d+)',line)};assert sum(cats.values())==int(b['proof_bytes'])
with (out/'serialization-bytes.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['category','bytes','fraction']);w.writerows((k,v,v/int(b['proof_bytes'])) for k,v in cats.items());w.writerow(['total',sum(cats.values()),1])
na={x['name']:float(x['seconds']) for x in rows(prior/'node-timings.csv') if x['phase']=='node_timings'};nb={x['name']:float(x['seconds']) for x in rows(out/'node-timings.csv') if x['phase']=='node_timings'}
names=['global_witness_commit','qkv_direct_ln_prove','qkv_direct_linear_prove','operand_tensor_ranges_prove','score_tensor_prove','softmax_prove','attention_value_prove','output_projection_prove','ln2_rescale_range_prove','ln2_relation_prove','mlp_prove','gelu_prove','mlp_output_prove','mlp_rescale_prepare_prove','residual2_reduce_prove','pcs_batch_prove']
with (out/'node-comparison.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['timer','step42178_seconds','step421710_seconds']);w.writerows((k,na.get(k,''),nb.get(k,'')) for k in names)
print('native',native,'physical',physical,'reduction',474956800-native,'RSS GiB',int(b['normal_peak_kib'])/1048576)
print('Prove savings',float(a['prove_s'])-float(b['prove_s']),'percent',100*(1-float(b['prove_s'])/float(a['prove_s'])))
print('V increase',100*(float(b['verify_s'])/float(a['verify_s'])-1))
for k in names:print(k,na.get(k),nb.get(k))
print(cats)
