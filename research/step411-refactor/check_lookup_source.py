#!/usr/bin/env python3
"""Compare indexed lookup protocol text after extracting the opening boundary."""
from pathlib import Path
import re
import subprocess

BASE = "f609a4247f2fc9dce9f344fc4afc8004d24bf08c"
old = subprocess.check_output(
    ["git", "show", f"{BASE}:crates/zkie-graph/src/logup_research.rs"], text=True
)
old = old[old.index("type MulProof="):old.index("#[cfg(test)]")]
new = Path("crates/zkie-core/src/protocols/logup_indexed.rs").read_text()
new = new[new.index("type MulProof="):]
start = new.index("impl Proof {")
end = new.index("pub struct Roots", start)
new = new[:start] + new[end:]
new = new.replace("OpeningRole", "DataKind")
new = new.replace("boundary:&impl OpeningBoundary,", "")
new = new.replace("boundary.open(", "whir_open(").replace("boundary.verify(", "whir_verify(")
new = new.replace("open(boundary,", "open(").replace("check(boundary,", "check(")
new = new.replace("boolean_product(boundary,", "boolean_product(")
if re.sub(r"\s+", "", old) != re.sub(r"\s+", "", new):
    raise SystemExit("protocol source differs after boundary normalization")
print(f"protocol matches {BASE} after boundary and whitespace normalization")
