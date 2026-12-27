# Step 4.1.1 refactor evidence

Baseline commit: `f609a4247f2fc9dce9f344fc4afc8004d24bf08c`;
baseline tree: `7945ce80f764b264997efe16d71f329bc91ac6b8`.
The pre-v1.3 parent is `5ccc4345a1df86038c69823f10bbe50d74e8d41b`.
The 34-commit interval is linear and contains the v1.3 migration, integer
models, and Step 4.1 evidence. The original full-history bundle was restored
into an independent bare repository and checked with `git fsck`:
SHA-256 `f248dc442b153f8329271642ad41530cbe0b162b7a7f7ee2d29694c864c383b2`.
The bundle and its backup ref remain in the authorized environment; they are not
published as extra branches.

The source comparison scripts read the old commit object. After history
squashing, restore the old bundle into a private repository or private ref
before using them. They compare text after documented alias or opening-boundary
normalization; they are not a substitute for semantic proof or tests.

The prior 63,471,114-byte proof was verified by the refactored verifier with
the same approved ProofDAGId. Its SHA-256 is
`6529b4125a4a70d345dfaea20db3f4d3fad5cfc93e38fb6e8783f60e9e6c0933`.
That compatibility verification ran concurrently with regression work and is
not a performance measurement.

The fixed Q8 full block still supports only the explicitly validated 3-token,
4-hidden, 2-head, 16-MLP-width, 256-lane experimental configuration. The
integer POCs use the common Engine Model contract. Historical native/Hint models
remain isolated in the research crate for old tests and examples. Packed
axis-width alternatives have numerical tests but not full-model acceptance.
The mmap storage API requires the caller to ensure that its file is immutable
for the lifetime of the mapping; generated weights do not yet use a file.

Full workspace regression, isolated four-stage measurement, new saved-proof
verification, and final tree verification are reported separately.


An intermediate workspace run completed its compiled code tests but failed
the Engine doctest: the mmap dependency and source were changed while that
run was in progress, so rustdoc saw the new source with the old dependency
list. This was an invalid mixed-source run, not evidence for the final tree.
The sanitized log is retained as `intermediate-workspace-failure.txt`;
the original log SHA-256 is
`008d81af5631c17b757f5664cc9d801b67006f1cf0df3817f6e136b15313911e`.
Subsequent acceptance runs use a frozen source tree.
