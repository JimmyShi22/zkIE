"""Summarize saved Model logs. Does not execute a model or regenerate a proof."""
import argparse
import ast
import csv
import json
import re
from pathlib import Path


def array(text):
    return ast.literal_eval(text[:text.index("]") + 1])


def seconds(text):
    m = re.fullmatch(r"([0-9.]+)(ns|µs|us|ms|s)", text)
    return float(m[1]) * {"ns": 1e-9, "µs": 1e-6, "us": 1e-6, "ms": 1e-3, "s": 1}[m[2]]


def parse(root, label):
    text = (root / (label + ".log")).read_text()
    if "test result: ok" not in text:
        raise ValueError("not a successful test log: " + label)
    result = {"log": label + ".log"}
    for phase in ["commit", "inference", "prove", "verify"]:
        m = re.search(r"independent_bucket_" + phase + r"=([^ \n]+)([^\n]*)", text)
        result[phase + "_s"] = seconds(m[1])
        if "metrics=" in m[2]:
            result[phase + "_metrics"] = array(m[2].split("metrics=", 1)[1])
        if "proof_bytes=" in m[2]:
            result["proof_bytes"] = int(re.search(r"proof_bytes=(\d+)", m[2])[1])
    for name in ["commit_domains", "prove_domains", "verify_domains",
                 "commit_scopes", "prove_scopes", "verify_scopes",
                 "node_timings", "verifier_node_timings"]:
        m = re.search(r"(?:^| )" + name + r"=(.*)$", text, re.M)
        result[name] = array(m[1]) if m else []
    for kind, stage in [("normal", "after_verify_before_controls"),
                        ("including_controls", "after_negative_controls")]:
        line = next((line for line in text.splitlines() if "memory_stage=" + stage in line), "")
        m = re.search(r"VmHWM:.*?(\d+) kB", line)
        result[kind + "_hwm_kib"] = int(m[1]) if m else None
    m = re.search(r"dag=ProofDagId\((\[[^]]+\])\)", text)
    result["dag_hex"] = bytes(ast.literal_eval(m[1])).hex() if m else None
    result["stage_comparisons"] = re.findall(r"stage_reference_equal=(\S+) elements=(\d+)", text)
    result["reference_elements"] = int(re.search(r"reference_equal=(\d+)", text)[1])
    result["mutation_controls"] = int(re.search(r"proof_mutation_controls=(\d+)", text)[1])
    result["rounding_controls"] = int(re.search(r"instance_rounding_binding_controls=(\d+)", text)[1])
    result["process"] = json.loads((root / (label + ".json")).read_text())
    result["process"].pop("command", None)  # Exact internal command remains in the hashed raw log.
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("evidence", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    labels = {
        "T64_before": "range-adapted64-model",
        "T64_after": "final64-model-2",
        "T512_before": "range-adapted512-model",
        "T512_after": "final512-model",
    }
    data = {case: parse(args.evidence, label) for case, label in labels.items()}
    (args.output / "results.json").write_text(json.dumps(data, indent=2) + "\n")
    for kind, header in [
        ("counters", ["case", "phase", "metric", "count", "nanoseconds"]),
        ("scopes", ["case", "phase", "scope", "metric", "count", "nanoseconds"]),
        ("domains", ["case", "phase", "mle_variables", "commit_count", "commit_ns",
                     "open_count", "open_ns", "verify_count", "verify_ns"]),
        ("nodes", ["case", "phase", "metric", "value"]),
    ]:
        with (args.output / ("comparison-" + kind + ".csv")).open("w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            for case, row in data.items():
                if kind == "nodes":
                    for phase, key in [("prover", "node_timings"), ("verifier", "verifier_node_timings")]:
                        w.writerows([case, phase, *entry] for entry in row[key])
                else:
                    suffix = {"counters": "metrics", "scopes": "scopes", "domains": "domains"}[kind]
                    for phase in ["commit", "prove", "verify"]:
                        w.writerows([case, phase, *entry] for entry in row[phase + "_" + suffix])
    for case, row in data.items():
        print(case, {key: row[key] for key in ["commit_s", "inference_s", "prove_s", "verify_s", "proof_bytes"]})


if __name__ == "__main__":
    main()
