"""Summarize existing fixed-configuration logs; never runs a proof."""
import argparse
import csv
import importlib.util
import json
import re
import sys
sys.dont_write_bytecode = True
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "baseline_logs", Path(__file__).parents[1] / "step4216-single-block/collect_results.py")
parser = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parser)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline_evidence", type=Path)
    p.add_argument("evidence", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = {"32/10": parser.parse(args.baseline_evidence, "final64-model-2")}
    data["32/10"]["status"] = "reused_full_model_baseline"
    for pair, label in [("90/17", "model-90"), ("128/20", "model-128")]:
        text = (args.evidence / (label + ".log")).read_text()
        if "test result: ok" in text:
            data[pair] = parser.parse(args.evidence, label)
            data[pair]["status"] = "passed"
        else:
            data[pair] = {"status": "failed", "log": label + ".log",
                          "errors": re.findall(r"whir_configuration_rejected[^\n]+", text),
                          "exit": int((args.evidence / (label + ".exit")).read_text())}
    for pair, row in data.items():
        if "prove_s" in row:
            root = args.baseline_evidence if pair == "32/10" else args.evidence
            text = (root / row["log"]).read_text()
            row["reference_elements"] = int(re.search(r"^reference_equal=(\d+)", text, re.M)[1])
    baseline = data["32/10"]
    for pair, row in data.items():
        if "prove_s" in row:
            row["prove_ratio"] = row["prove_s"] / baseline["prove_s"]
            row["proof_size_ratio"] = row["proof_bytes"] / baseline["proof_bytes"]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(data, indent=2) + "\n")
    with (args.output / "operators.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["configuration", "phase", "metric", "value"])
        for pair, row in data.items():
            for phase, key in [("prover", "node_timings"), ("verifier", "verifier_node_timings")]:
                for name, value in row.get(key, []):
                    w.writerow([pair, phase, name, value])
    with (args.output / "pcs.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["configuration", "phase", "metric", "count", "nanoseconds"])
        for pair, row in data.items():
            for phase in ["commit", "prove", "verify"]:
                for name, count, ns in row.get(phase + "_metrics", []):
                    if name.startswith("pcs_"):
                        w.writerow([pair, phase, name, count, ns])
    print(json.dumps({pair: {k: v for k, v in row.items() if k in
          ["status", "commit_s", "inference_s", "prove_s", "verify_s", "proof_bytes", "errors"]}
          for pair, row in data.items()}, indent=2))


if __name__ == "__main__":
    main()
