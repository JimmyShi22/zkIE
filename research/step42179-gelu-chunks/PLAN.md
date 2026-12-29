# Step 4.2.17.9 — GELU Chunk Range

Baseline: 0aacac39. Keep integer computation, sign reuse, clipping, lookup and all range intervals unchanged.

1. Compare existing bit and generic chunk protocols on saved real T512 GELU trace-derived columns, including retained sign bits.
2. Adopt only measured beneficial instance strategies, preserving global witness registration and configuration binding.
3. Run local tests; commit this stage before general rollout. One final full-model/Workspace regression follows both stages.

Core owns generic range representation; Graph owns GELU composition; Models freeze strategy. Research exports no production API. Existing human binding Review remains open.
