"""Collect existing logs only; no model execution or proof regeneration."""
import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location(
    "baseline_logs", Path(__file__).parents[1] / "step4216-single-block/collect_results.py")
parser = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parser)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("evidence", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    data = {}
    for bucket in (64, 512):
        for version, root, label in (
            ("before", a.baseline, "final64-model-2" if bucket == 64 else "final512-model"),
            ("after", a.evidence, f"final{bucket}-model"),
        ):
            row = parser.parse(root, label)
            text = (root / row["log"]).read_text()
            row["reference_elements"] = int(re.search(r"^reference_equal=(\d+)", text, re.M)[1])
            row["replay_exit"] = int((root / f"final{bucket}-replay.exit").read_text())
            data[f"T{bucket}_{version}"] = row
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "results.json").write_text(json.dumps(data, indent=2) + "\n")
    for file, keys in [
        ("operators.csv", ["node_timings", "verifier_node_timings"]),
        ("scopes.csv", ["commit_scopes", "prove_scopes", "verify_scopes"]),
        ("protocols.csv", ["commit_metrics", "prove_metrics", "verify_metrics"]),
    ]:
        with (a.output / file).open("w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["case", "group", "metric", "values"])
            for case, row in data.items():
                for key in keys:
                    for item in row[key]:
                        w.writerow([case, key, item[0], json.dumps(item[1:])])
    components=[]
    for line in (a.evidence / "component-compare.log").read_text().splitlines():
        m=re.match(r"joint_rescale variables=(\d+) repeat=(\d+) variant=(\d+) prove=([\d.]+) verify=([\d.]+) bytes=(\d+) metrics=(.*)",line)
        if m:
            components.append(dict(variables=int(m[1]),repeat=int(m[2]),variant=int(m[3]),
                                   prove_s=float(m[4]),verify_s=float(m[5]),proof_bytes=int(m[6]),
                                   metrics=ast.literal_eval(m[7])))
    (a.output / "components.json").write_text(json.dumps(components,indent=2)+"\n")
    files={}
    for path in sorted(a.evidence.rglob("*")):
        if path.is_file() and (path.name == "verifier-test-bin" or path.suffix in (".log",".json",".exit",".bin",".i64le",".sh",".txt",".bundle",".py",".sha256")):
            h=hashlib.sha256()
            with path.open("rb") as f:
                for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
            files[str(path.relative_to(a.evidence))]=dict(bytes=path.stat().st_size,sha256=h.hexdigest())
    (a.output / "artifact-hashes.json").write_text(json.dumps(files,indent=2)+"\n")
    for case,row in data.items():
        print(case,{k:row[k] for k in ("commit_s","inference_s","prove_s","verify_s","proof_bytes","normal_hwm_kib","replay_exit")})
if __name__=="__main__":
    main()
