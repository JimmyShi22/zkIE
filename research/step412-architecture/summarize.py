import re
import sys
from pathlib import Path
pattern=re.compile(r"test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored; (\d+) measured; (\d+) filtered out")
path=Path(sys.argv[1])
matches=pattern.findall(path.read_text(errors="replace"))
totals=[sum(int(row[i]) for row in matches) for i in range(1,6)]
print(f"suites={len(matches)} passed={totals[0]} failed={totals[1]} ignored={totals[2]} measured={totals[3]} filtered={totals[4]}")
if not matches or any(row[0]!="ok" for row in matches) or totals[1] or totals[2] or totals[4]:
    raise SystemExit(1)
