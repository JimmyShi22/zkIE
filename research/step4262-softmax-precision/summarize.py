#!/usr/bin/env python3
"""Write a compact CSV and self-contained SVG from the numerical evidence."""
import csv, json, sys
from pathlib import Path
p=Path(sys.argv[1]); dest=Path(sys.argv[2]); dest.mkdir(parents=True,exist_ok=True)
d=json.loads(p.read_text())["candidates"]
keys=["probability_vs_q51_softmax","probability_end_to_end_vs_native","context_added_vs_high","context_end_to_end_vs_native","projection_added_vs_high","projection_softmax_effect_same_original_weight","projection_weight_q12_vs_same_context","projection_end_to_end_vs_native","discarded_tail_weighted_context","normalization_deviation_distribution"]
columns=["bits","zero_count","zero_ratio","discarded_high_probability_mass","discarded_native_probability_mass","normalization_abs_max","max_probability_row_l1","t64_margin","t512_margin"]+[k+"_"+m for k in keys for m in ["max","mean","p99","p999","sum_abs"]]
rows=[]
for f,c in sorted(d.items(),key=lambda x:int(x[0])):
 row={k:c[k] for k in columns if k in c};row["bits"]=int(f)
 row["t64_margin"]=c["domains"]["64"]["margin"];row["t512_margin"]=c["domains"]["512"]["margin"]
 for k in keys:
  for m in ["max","mean","p99","p999","sum_abs"]:row[k+"_"+m]=c[k][m]
 rows.append(row)
with (dest/"numeric-summary.csv").open("w",newline="") as out:
 w=csv.DictWriter(out,fieldnames=columns,lineterminator="\n");w.writeheader();w.writerows(rows)
w,h=760,390;left,right,top,bottom=85,25,25,60
series=[("Probability vs integer-score reference", "probability_vs_q51_softmax_mean", "#215f9a"),("Projection vs native FP32", "projection_end_to_end_vs_native_mean", "#ba4d27")]
ymax=max(r[key] for _,key,_ in series for r in rows)*1.12
x=lambda b:left+(b-10)/10*(w-left-right)
y=lambda v:top+(1-v/ymax)*(h-top-bottom)
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',f'<rect width="{w}" height="{h}" fill="white"/>',f'<path d="M {left} {top} V {h-bottom} H {w-right}" fill="none" stroke="#333"/>']
for i in range(6):
 value=ymax*i/5;yy=y(value);svg.append(f'<text x="{left-7}" y="{yy+4}" text-anchor="end" font-size="11">{value:.4g}</text><path d="M {left} {yy} H {w-right}" stroke="#ddd"/>')
for b in range(10,21):svg.append(f'<text x="{x(b)}" y="{h-bottom+20}" text-anchor="middle" font-size="11">{b}</text>')
for name,key,color in series:
 points=" ".join("{:.1f},{:.1f}".format(x(r["bits"]),y(r[key])) for r in rows)
 svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
 for r in rows:svg.append('<circle cx="{}" cy="{}" r="3" fill="{}"/>'.format(x(r["bits"]),y(r[key]),color))
svg.append(f'<text x="{w/2}" y="{h-12}" text-anchor="middle" font-size="13">Direct EXP output fractional bits</text><text x="110" y="42" fill="#215f9a" font-size="12">Probability vs integer-score reference</text><text x="110" y="59" fill="#ba4d27" font-size="12">Projection vs native FP32</text><text x="20" y="210" transform="rotate(-90 20 210)" text-anchor="middle" font-size="12">Mean absolute error (different quantities)</text></svg>')
(dest/"precision-error.svg").write_text("\n".join(svg)+"\n")
