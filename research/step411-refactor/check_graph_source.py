#!/usr/bin/env python3
"""Compare relocated composable source with the preserved old Git object."""
from pathlib import Path
import re
import subprocess

BASE = "f609a4247f2fc9dce9f344fc4afc8004d24bf08c"
original = subprocess.check_output(
    ["git", "show", f"{BASE}:crates/zkie-graph/src/composable.rs"], text=True
)
module = Path("crates/zkie-graph/src/composable.rs")
source = module.read_text()
parts = re.findall(r'include!\("([^"]+)"\);', source)
relocated = "".join(source.splitlines(keepends=True)[:12])
relocated += "".join((module.parent / name).read_text() for name in parts)
aliases = {
    "q8_exp_research": "exp_q8", "q8_gelu_research": "gelu_q8",
    "variable_rne_research": "rounded_division", "isqrt_research": "integer_sqrt",
    "pair_max_research": "pair_max", "range8_research": "range8",
    "logup_research": "logup", "linear_research": "linear_relation",
    "product_research": "product_relation", "rne512_research": "rne512",
    "rescale_exp_research": "rescale_exp", "max_research": "maximum",
    "max_exp_research": "maximum_exp", "normalize_research": "normalize",
    "softmax_proof_research": "softmax_proof", "dot_research": "dot_relation",
    "exp_tail_research": "exp_tail", "product512_research": "product512",
    "linear512_research": "linear512", "link512_research": "link512",
}
for before, after in aliases.items():
    original = original.replace(f"crate::{before}::", f"crate::{after}::")
if re.sub(r"\s+", "", original) != re.sub(r"\s+", "", relocated):
    raise SystemExit("source differs after alias and whitespace normalization")
print(f"source matches {BASE} after alias and whitespace normalization")
