# Step 4.2.7 reproduction

See DESIGN.md and REPORT.md for assumptions, measurements and limitations.
The single captured request uses GPT-2 124M Block 0, 60 valid tokens/T64,
Q14 EXP input, Q15 probability, Q24 V, Q39 Context, Q12 projection weights
and Q51 output. The formal entry is Gpt2Block.

Generate the independent residual output from the original Q12 input, the
previously reproduced Q15 projection and the native capture:

```sh
python3 research/step427-residual/reference.py \
  --input "$ZKIE_INPUT" --projection "$ZKIE_PROJECTION_REFERENCE" \
  --capture "$ZKIE_NATIVE_CAPTURE" --out "$ZKIE_REFERENCE_DIR"
```

NumPy is required. The script validates fixture digests, uses exact integer
addition, records the valid/padded output, and compares with the native
LN2 input only as an offline residual reference.

For the full model set `ZKIE_EVIDENCE`, `ZKIE_QKV_DIR`,
`ZKIE_SOFTMAX_NUMERIC`, `ZKIE_SOFTMAX_TABLE`,
`ZKIE_PROJECTION_NUMERIC`, `ZKIE_REFERENCE60`, `CARGO_TARGET_DIR`
and the offline Cargo environment. Set `ZKIE_CROSS_BITS`,
`ZKIE_CROSS_TABLE`, and `ZKIE_CROSS_NUMERIC` to an independently
configured Q14 peer to include cross-precision proof rejection. Run
`research/step427-residual/run.sh` under the approved 16-CPU lease.
It measures the actual Gpt2Block entry, saves the proof and commitment,
verifies them in a fresh process, checks T16/T512 commit/inference,
and tests the bound precision identity. It does not generate a T512 proof.

The table, captures, static weights and intermediate Q15 projection are
large external fixtures; their provenance and digests are preserved in the
previous precision report and the JSON evidence. Execute ordinary workspace
tests and Debug/Release test-target compilation as documented in REPORT.md.
