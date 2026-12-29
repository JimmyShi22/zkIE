"""Read existing component logs; never executes a prover."""
import csv,json,pathlib,re,sys
root=pathlib.Path(sys.argv[1]); out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
rows=[]
for p in sorted(root.glob('*.log')):
 text=p.read_text()
 if not text.startswith('virtual '):continue
 row={'case':p.stem}
 row.update({k:float(v) if '.' in v else int(v) for k,v in re.findall(r'(\w+)=([\d.]+)(?= |$)',text.split(' metrics=')[0])})
 meta=json.loads(p.with_suffix('.json').read_text());row.update(exit=meta['exit'],maxrss_kib=meta['maxrss_kib'],process_wall=meta['elapsed_seconds'])
 rows.append(row)
with (out/'components.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(rows,indent=2))
