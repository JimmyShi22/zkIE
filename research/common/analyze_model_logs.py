# Read saved log records; does not generate or verify proofs.
import pathlib,re,ast,json,csv,hashlib,sys
r=pathlib.Path(sys.argv[1]);out=r/'derived';out.mkdir(exist_ok=True)
def sec(s):
 m=re.fullmatch(r'([\d.]+)(ns|µs|us|ms|s)',s);return float(m[1])*{'s':1,'ms':1e-3,'µs':1e-6,'us':1e-6,'ns':1e-9}[m[2]]
def csvwrite(name,rows):
 if rows:
  with (out/name).open('w') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
rows=[];nodes=[];scopes=[];groups=[];checks=[];allmetrics=[];opening_scopes=[]
for f in sorted(r.glob('final*-*-*.log')):
 if '-replay' in f.stem:continue
 case=f.stem;s=f.read_text();row={'case':case};metrics={}; static_members=0; static_collecting=True
 for l in s.splitlines():
  if static_collecting and l.startswith('pcs_static_global_group='):static_members+=int(re.search(r'members=(\d+)',l)[1])
  if l.startswith('independent_bucket_commit='):
   static_collecting=False;row['static_logical_polynomials']=static_members
  if ' dag=ProofDagId(' in l:
   row['dag_hex']=bytes(ast.literal_eval(l.split(' dag=ProofDagId(',1)[1].rstrip(')'))).hex()
  if l.startswith('verifier_init='):row['verifier_init_s']=sec(l.split('=',1)[1].split(' ',1)[0])
  m=re.match(r'independent_bucket_(commit|inference|prove|verify)=([^ ]+)',l)
  if m:
   row[m[1]+'_s']=sec(m[2]);mm=re.search('metrics=(.*)$',l)
   if mm:metrics[m[1]]=ast.literal_eval(mm[1])
  if l.startswith('independent_bucket_verify='):row['proof_bytes']=int(re.search(r'proof_bytes=(\d+)',l)[1])
  if l.startswith(('node_timings=','verifier_node_timings=')):
   for name,ns in ast.literal_eval(l.split('=',1)[1].split(' dag=',1)[0]):nodes.append(dict(case=case,phase=l.split('=',1)[0],name=name,seconds=ns/1e9))
  if l.startswith(('prove_scopes=','verify_scopes=')):
   for scope,event,n,ns in ast.literal_eval(l.split('=',1)[1]):scopes.append(dict(case=case,scope=scope,event=event,count=n,seconds=ns/1e9))
  if l.startswith('memory_stage=after_verify_before_controls'):
   row['normal_peak_kib']=int(re.search(r'VmHWM:.*?(\d+) kB',l)[1])
  if l.startswith('pcs_engine_prove='):
   for k in ['global_seal_rounds','claims','physical_requests','batches','immediate','stacked_groups','stacked_polynomials','committed_polynomials','reused_commitments','registered_source_copy_bytes']:
    m=re.search(r'\b'+k+r': (\d+)',l)
    if m:row[k]=int(m[1])
   row['late_sources']=re.search(r'late_sources: (\[.*?\])',l)[1]
   layouts=ast.literal_eval(l.split('layouts: ',1)[1].rsplit(' }',1)[0].split(', opening_scopes:',1)[0])
   scope_data=ast.literal_eval(l.split('opening_scopes: ',1)[1].rsplit(' }',1)[0].split(', batch_proof_bytes:',1)[0].replace('true','True').replace('false','False'))
   m=re.search(r'batch_proof_bytes: Some\((\d+)\)',l)
   if m:row['serialized_batch_vector_bytes']=int(m[1])
   for i,(dynamic,v,requests,ns) in enumerate(scope_data):
    opening_scopes.append(dict(case=case,group=i,scope='dynamic_request' if dynamic else 'published_static',variables=v,requests=requests,native_open_s=ns/1e9))
   for label,flag in [('dynamic',True),('static',False)]:
    row[label+'_actual_opening_groups']=sum(d==flag for d,v,n,ns in scope_data)
    row[label+'_native_open_s']=sum(ns for d,v,n,ns in scope_data if d==flag)/1e9
   for i,(v,shapes,requests) in enumerate(layouts):
    native=sum((1<<n)*c for n,c in shapes);physical=1<<v
    groups.append(dict(case=case,group=i,variables=v,tables=len(shapes),native_elements=native,physical_elements=physical,padding=physical-native,padding_fraction=(physical-native)/physical,requests=requests,native_shapes=json.dumps(shapes)))
  if l.startswith(('stage_reference_equal=','gelu_independent_reference_equal=','proof_mutation_controls=','pcs_parameter_binding_controls=','block_io_contract=','selected_ln2_controls','exp_clip_instance_binding=','pcs_stacking_policy_binding=')):
   checks.append(dict(case=case,check=l))
 for phase,items in metrics.items():
  for name,n,ns in items:
   allmetrics.append(dict(case=case,phase=phase,event=name,count=n,seconds=ns/1e9))
   if name in ['pcs_commit','pcs_open','pcs_verify_open','range_prove','merge_prove','fraction_tree_prove','fraction_layer_sumcheck_prove','product_sumcheck_prove','mul_reduction_prove','linear_sumcheck_prove','lookup_query_inverse_commit','lookup_table_inverse_commit','lookup_multiplicity_commit','pcs_prover_data_clone','pcs_evaluation_copy','pow_grind','pow_grind_nonzero']:
    row[phase+'_'+name+'_count']=n;row[phase+'_'+name+'_s']=ns/1e9
 meta=r/(case+'.json')
 if meta.exists():
  j=json.loads(meta.read_text());row.update(test_exit=j['exit'],whole_test_peak_kib=j['maxrss_kib'],whole_test_cpu_percent=j['cpu_percent'],whole_test_seconds=j['elapsed_seconds'])
 rows.append(row)
# Union keys for partial and final logs.
if rows:
 keys=list(dict.fromkeys(k for row in rows for k in row));rows=[{k:row.get(k,'') for k in keys} for row in rows]
csvwrite('opening-scopes.csv',opening_scopes);csvwrite('metrics.csv',allmetrics);csvwrite('model-results.csv',rows);csvwrite('node-timings.csv',nodes);csvwrite('protocol-scopes.csv',scopes);csvwrite('opening-layouts.csv',groups);csvwrite('functional-checks.csv',checks)
print(json.dumps(rows,indent=2))

