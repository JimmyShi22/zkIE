# Test evidence

- Locked offline workspace regression: 127 passed, 0 failed, 0 ignored.
  The raw log SHA-256 is
  `7880e72797d3e48a63d7da48b3e379ad635467902225abef85db9302eb11e556`.
- After adding two more boundary assertions in the numeric test, the final
  focused run passed all five numeric tests. Its raw log SHA-256 is
  `222b799464113c0f7b474d2b113cb2982d60543f4d71ac1a1e346741763e29db`.
- Independent Python replay: 1,000 weight seeds, each tested with the generated
  input and a separately generated input, 26,000 stage-vector comparisons.
  Results and the hash manifest are included alongside this file.
- The sample benchmark is one debug inference with node timing. It does not
  include commitment, proving, verification, or a memory measurement.

These are functional regression results, not complete Step 4.1 acceptance.
