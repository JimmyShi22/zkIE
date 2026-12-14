# GPT-2 attention sampling

This is a research input sampler, not a proof or an implementation of Softmax
verification. It only uses the frozen local official snapshot and checks the
actual weight and configuration bytes before loading. The token file and its
digest must be explicitly supplied. The known 16-token input is a limited
"The sky is" continuation, not a representative natural-language corpus.

Under a separate coordinator grant, for example:

```sh
PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
  /path/to/python -B research/gpt2-attention/capture_attention.py \
  --snapshot /path/to/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e \
  --tokens /path/to/tokens_i32.bin \
  --tokens-sha256 REPLACE_WITH_TOKEN_SHA256 \
  --output-dir /path/to/NEW_TASK_OWNED_OUTPUT_DIR \
  --threads 2 --seed 0
```

Use a hard process memory/time limit and exact lease cleanup around the command;
this example does not itself grant CPU or enforce a lease. All caches are
redirected beneath the new output directory; the venv, snapshot and token files
are read-only. The script requires 2–128 tokens and 1–4 compute threads.

The wrapper calls the original PyTorch softmax, observing its actual input and
result only when its immediate caller is the installed GPT-2 eager attention
function. It rejects any execution that does not produce exactly 12 matching
layer calls, each with expected heads, shape, float32 dtype, causal masking, and
valid probability rows. If the runtime uses another attention path, sampling
fails rather than substituting recomputed scores. It saves the original tensor
pairs and a manifest; raw masked positions are not mixed into the unmasked
score ranges. This script has only undergone static inspection until a
coordinator-approved run confirms it against the installed library.
