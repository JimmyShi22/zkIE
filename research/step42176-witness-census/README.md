# Witness census and wire accounting

This is test-only measurement, not a PCS/serialization optimization. It never
emits a replacement proof. Existing human binding Review remains separate.

Use the archived v34 fixture environment on a manager-approved machine. Set
`ZKIE_MAX_STACKED_VARIABLES=26`, `ZKIE_PCS_SECURITY=90`, `ZKIE_PCS_POW=17`,
`ZKIE_PCS_THREADS=64`, `ZKIE_BLOCK_LENGTH=500`. Preserve all fixture paths and
hashes from the previous v34 archive. Set these explicit destinations:

```sh
export ZKIE_CENSUS_OUT="$EVIDENCE/data"
export ZKIE_CENSUS_PROOF26="$ARCHIVE/final512-cap26-90-17/proof.bin"
export ZKIE_CENSUS_PROOF30="$ARCHIVE/final512-cap30-90-28/proof.bin"
# published_fixture() also requires the archived weight/table/reference variables.
export ZKIE_PUBLISHED_PROOF="$ZKIE_CENSUS_PROOF26"
unset ZKIE_CENSUS_BASE_ONLY
cargo test --release -p zkie-gpt2-124m-block --all-features --lib \
  witness_census_tests -- --ignored --nocapture --test-threads=1
cargo test --release -p zkie-graph --all-features --lib \
  saved_graph_field_census -- --ignored --nocapture
python3 research/step42176-witness-census/test_analyze.py
```

The first command uses actual `Gpt2Block::commit` and `inference`, then the same
six existing collection calls in `collect_dynamic`. The observer fails if any
proving, opening or dynamic physical commitment is attempted. It checks the
L500 output against the archived integer reference and checks every registered
logical ID/part/domain against the saved v34 manifest. It repeats L500 and uses
two windows of that real capture: tokens 1..499 (L499), and prefix L488. All are
T512. These windows are not independent prompts. `ZKIE_CENSUS_BASE_ONLY=1` skips
the three additional samples; it was used to repair missing metadata without
repeating completed content comparisons.

`source_metadata_encoding` is a non-ignored ordinary parser unit test. The
expensive fixture tests are explicitly ignored in normal runs and invoked above;
no previously existing test was changed or ignored.

Create `$PROOF_DIR/cap26/proof.bin` and `cap30/proof.bin` as read-only references
to the existing archives, then run:

```sh
python3 research/step42176-witness-census/analyze.py \
  --data "$ZKIE_CENSUS_OUT" --proof-dir "$PROOF_DIR" \
  --categories research/step42175-opening-receipts/v34-results/serialization-bytes.csv \
  --out "$EVIDENCE/derived"
```

The categories file is the already measured disjoint v34 accounting. The script
asserts the actual proof hash and byte size, full typed-path coverage of known
dynamic views, and exact category/field totals. Current Model and nested Graph
proofs are decoded and reserialized identically, without verification or changes
to their bytes. Dynamic commitment encodings are matched exactly, not guessed by
fixed root length. Metadata dictionaries use a stated 4-byte reference and their
own storage overhead; they are numeric estimates only.

Only `derived` aggregate CSV/JSON files should be published. Keep `data`, saved
proofs, Graph blob extracts, fixtures and logs in the internal evidence archive.
The latter contains public commitment metadata but is intentionally not copied
into Git. Raw witness values are held only during sampling and are not written.
The census RSS includes its own observation buffers and is not a prover benchmark.
