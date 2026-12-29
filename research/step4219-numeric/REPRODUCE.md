# Reproduce inside the authorized evidence environment

Use the .18 pinned Python environment (NumPy2.4.6, Torch2.9.1 CPU,
Transformers5.24.1), one compute/BLAS thread. No manager or proof process is
started by these scripts. Obtain the normal resource lease before execution.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s research/step4219-numeric -p test_numeric.py -v
python research/step4219-numeric/frozen_census.py \
  --census "$CENSUS18/census" --out "$EVIDENCE19/numeric"
python research/step4219-numeric/full_model.py \
  --snapshot "$GPT2_SNAPSHOT" --census "$CENSUS18/census" \
  --exp-table "$EXP_Q14_Q15_CLIP12" --gelu-table "$GELU_Q12_Q14_C5" \
  --out "$EVIDENCE19/numeric/full"
python research/step4219-numeric/residual_check.py \
  --input "$CAPTURE500/input-q12.i64le" \
  --residual "$REFERENCE500/mixed/residual.i64le" \
  --shared "$REFERENCE500/mixed/shared-q12.i64le" \
  --out "$EVIDENCE19/numeric/residual-check.json"
python research/step4219-numeric/summarize.py \
  --evidence "$EVIDENCE19/numeric" --out research/step4219-numeric/results
```

`full_model.py --only prose-13` selects a case for a small numerical smoke run.
Existing summary files are reused; use a new output directory for a different
source/configuration. Frozen cases, full .18 inputs, checkpoint and all table
pins are inherited from the .18 evidence; raw data remain inside the test
machine. Published output contains aggregate measurements and evidence hashes,
not weights, tokens, or hidden tensors. See results provenance for the actual
executed file hashes; a later documentation commit is not the execution source.
