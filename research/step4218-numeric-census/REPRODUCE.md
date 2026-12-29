# Reproduce the numeric census

Use an authorized machine lease. No proof generation is involved. The original
checkpoint is the locally cached `openai-community/gpt2` snapshot
`607a30d783dfa663caf39e06633721c8d4cfcd7e`; its complete safetensors SHA256 is
`248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`.
The exact prior EXP/GELU tables and 500-token capture/reference remain in the
internal stage archives. See `results/provenance.json` for table/source hashes,
versions, token/output-file hashes and aggregate case results. Raw arrays and
weights are not committed.

Set `SNAPSHOT`, `EXP_TABLE`, `GELU_TABLE`, `BASELINE_MANIFEST`,
`BASELINE_REFERENCE`, `BASELINE_INPUT`, `EVIDENCE` to the preserved local paths.
With the existing NumPy/PyTorch/Transformers environment:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python research/step4218-numeric-census/test_numeric.py
python research/step4218-numeric-census/census.py \
  --snapshot "$SNAPSHOT" --exp-table "$EXP_TABLE" --gelu-table "$GELU_TABLE" \
  --baseline-manifest "$BASELINE_MANIFEST" \
  --baseline-reference "$BASELINE_REFERENCE" --baseline-input "$BASELINE_INPUT" \
  --out "$EVIDENCE/census"
python research/step4218-numeric-census/capacity.py \
  --snapshot "$SNAPSHOT" --out "$EVIDENCE/capacity.json"
python research/step4218-numeric-census/embedding_compare.py \
  --snapshot "$SNAPSHOT" --exp-table "$EXP_TABLE" --gelu-table "$GELU_TABLE" \
  --evidence "$EVIDENCE"
python research/step4218-numeric-census/summarize.py \
  --evidence "$EVIDENCE" --out research/step4218-numeric-census/results
```

The driver reuses completed case summaries in the selected output directory.
Use a fresh directory for an independent rerun. `--only prior-random-500` runs
the archived Block0 13-stage exact comparison and one full 12-layer case first.
Other case names are listed in `cases.csv`. Text templates and truncation rules
are in `census.py`; no random-token sequence is newly synthesized in this round.

`ranges.csv` gives exact min/max and signed widths plus float64 quantiles of
absolute integer values (divide by `2**fraction_bits` for real units).
`errors.csv` compares dequantized integers with same-input native eager FP32
boundaries. Quantiles are per case; `stage-maxima.csv` does not pretend that
averaged quantiles are a pooled population quantile. `capacity.json` is separate
conditional interval arithmetic, not a sample-derived production contract.

Padding is implicit canonical zero storage outside the active length; numerical
attention executes active causal rows only. No production T1024 graph or formal
multi-layer entry point exists or is claimed. Full-model orchestration is research;
its Block0 kernels are checked against the archived actual-entry-point outputs.

For saved Hidden State extrema and first overflow coordinates (no inference):

```sh
python research/step4218-numeric-census/locations.py --evidence "$EVIDENCE" \
  --out research/step4218-numeric-census/results/hidden-locations.csv
```
