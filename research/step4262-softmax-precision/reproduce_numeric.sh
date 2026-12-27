#!/usr/bin/env bash
# Inputs are the previously captured integer score/QKV and the native capture.
set -euo pipefail
: "${ZKIE_EVIDENCE:?Set evidence destination}"
: "${ZKIE_SCORE_REFERENCE:?Set captured score file}"
: "${ZKIE_QKV_REFERENCE:?Set independently generated QKV file}"
: "${ZKIE_GPT2_WEIGHTS:?Set original safetensors file}"
: "${ZKIE_NATIVE_CAPTURE:?Set native capture npz}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 research/step4262-softmax-precision/generate_tables.py --out "$ZKIE_EVIDENCE/tables"
python3 research/step4262-softmax-precision/numeric.py --scores "$ZKIE_SCORE_REFERENCE" --qkv "$ZKIE_QKV_REFERENCE" --weights "$ZKIE_GPT2_WEIGHTS" --capture "$ZKIE_NATIVE_CAPTURE" --tables "$ZKIE_EVIDENCE/tables" --out "$ZKIE_EVIDENCE/numeric"
