#!/usr/bin/env python3
"""Export deepest-scope measurements; validate PCS totals for every phase."""
import ast
import csv
import sys

lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
def single(prefix):
    matches = [line for line in lines if line.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"expected one {prefix!r}, got {len(matches)}")
    return matches[0]

rows = []
for phase in ("commit", "inference", "prove", "verify"):
    scopes = ast.literal_eval(single(phase + "_scopes=").split("=", 1)[1])
    if phase == "inference":
        totals = ast.literal_eval(single("inference_metrics=").split("=", 1)[1])
    else:
        prefix = "independent_bucket_" + phase + "="
        line = single(prefix)
        totals = ast.literal_eval(line.split("metrics=", 1)[1])
    totals = {event: count for event, count, _ in totals}
    for event in ("pcs_commit", "pcs_open", "pcs_verify_open"):
        actual = sum(count for _, name, count, _ in scopes if name == event)
        if actual != totals[event]:
            raise ValueError(f"{phase} {event}: scope sum {actual} != total {totals[event]}")
    rows.extend((phase, scope, event, count, nanos) for scope, event, count, nanos in scopes)
with open(sys.argv[2], "w", newline="", encoding="utf-8") as out:
    writer = csv.writer(out)
    writer.writerow(("phase", "deepest_scope", "event", "count", "inclusive_nanoseconds"))
    writer.writerows(rows)
print(f"{len(rows)} scoped event rows; PCS counts reconcile in all four phases")
