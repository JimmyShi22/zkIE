"""Parse saved component logs only; never executes a prover or changes a proof."""
import ast,csv,json,pathlib,re,sys
root=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
def write(name,rows):
 if rows:
  with (out/name).open('w') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
rows=[];metrics=[];scopes=[];categories=[];groups=[]
for p in sorted(root.glob('real-*.log')):
 lines=p.read_text().splitlines();line=next(l for l in lines if l.startswith('component '));case=p.stem
 row={'case':case}
 for k,v in re.findall(r'(\w+)=([\d.]+)(?= |$)',line.split(' metrics=')[0]):row[k]=float(v) if '.' in v else int(v)
 for k in ['committed_polynomials','stacked_groups','global_seal_rounds','batches','claims','physical_requests','immediate']:
  row[k]=int(re.search(r'\b'+k+r': (\d+)',line)[1])
 meta=json.loads(p.with_suffix('.json').read_text());row.update(exit=meta['exit'],maxrss_kib=meta['maxrss_kib'],whole_process_cpu_percent=meta['cpu_percent'])
 row['padding_elements']=row['physical']-row['native'];row['native_bytes']=row['native']*8
 row['auxiliary_logical_polynomials']=row['committed_polynomials']-2
 rows.append(row)
 for name,n,ns in ast.literal_eval(line.split('metrics=',1)[1].split(' counts=',1)[0]):metrics.append(dict(case=case,event=name,count=n,seconds=ns/1e9))
 detail=next(l for l in lines if l.startswith('categories='))
 cat=dict(case=case,**{k:int(v) for k,v in re.findall(r'(\w+): (\d+)',detail.split(' scopes=')[0])})
 assert sum(v for k,v in cat.items() if k!='case')==row['bytes'];categories.append(cat)
 for scope,event,n,ns in ast.literal_eval(detail.split(' scopes=',1)[1]):scopes.append(dict(case=case,scope=scope,event=event,count=n,seconds=ns/1e9))
 layouts=ast.literal_eval(line.split('layouts: ',1)[1].split(', opening_scopes:',1)[0])
 for i,(v,shapes,req) in enumerate(layouts):
  native=sum((1<<n)*c for n,c in shapes);groups.append(dict(case=case,group=i,variables=v,logical_polynomials=sum(c for n,c in shapes),native_elements=native,physical_elements=1<<v,padding=(1<<v)-native,requests=req))
write('components.csv',rows);write('component-metrics.csv',metrics);write('component-scopes.csv',scopes);write('component-bytes.csv',categories);write('component-groups.csv',groups)
print(json.dumps(rows,indent=2))
