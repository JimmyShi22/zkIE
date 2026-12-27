#!/usr/bin/env python3
"""Exact static integer envelope; observations are deliberately not inputs."""
import json
p=(1<<64)-(1<<32)+1
center=(p-1)//2
score=1<<60
rows=[]
for bits in (28,29,30):
    operand=1<<(bits-1)
    product=operand*operand
    dot=64*product
    rows.append(dict(signed_operand_bits=bits,operand_abs=operand,product_abs=product,
        dot_abs=dot,score_contract_abs=score,equality_difference_abs=dot+score,
        centered_max=center,accepted_capacity=dot+score<=center,
        explicit_score_range_needed=dot>score))
assert rows[0]['accepted_capacity'] and rows[1]['accepted_capacity']
assert not rows[2]['accepted_capacity']
intervals=[(-score,-score+(1<<62)-1),(score-(1<<62)+1,score)]
assert max(x[0] for x in intervals)==-score
assert min(x[1] for x in intervals)==score
assert all(-center<=lo<=hi<=center for lo,hi in intervals)
print(json.dumps(dict(field_order=p,buckets=[16,64,512],inner_dimension=64,
    precision=dict(q=24,k=24,score=51),ranges=rows,score_intervals=intervals),indent=2))
