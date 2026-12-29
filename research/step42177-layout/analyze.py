"""Historical command shim; parse saved logs without generating proofs."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).resolve().parents[1]/"common/analyze_model_logs.py"), run_name="__main__")
