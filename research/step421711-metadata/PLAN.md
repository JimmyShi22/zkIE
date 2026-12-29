# Step 4.2.17.11

Baseline: 510505730f4955f9aaedd52dd546329e730aa855. Preserve .10 source, fixtures and saved proof.

1. Correct Graph archive category recognition using its version constant; recount the existing proof without running a new baseline.
2. Inspect disjoint field sizes. Implement transport-only metadata representation with strict version isolation, canonical round trip and malformed-reference tests. Canonical in-memory serialization and verification remain unchanged.
3. Freeze source, run Workspace regression and one real L500/T512 WHIR90/cap26/PoW17 PCS64 model plus saved-proof independent replay. Compare integer stages, negatives, bytes, timing and memory.
4. Publish report and code to Draft PR56, preserve outstanding human binding review, release manager lease.

Directory check: Models owns its archive envelope; Engine owns logical registry metadata transport; Core owns existing layout dictionary. Research measurement is test-only. No mathematical protocol or Node interface changes.

Completed on frozen source 0ad98e562a4978fc07b68068e5ad749874f56b60: corrected saved-proof census, metadata/View archive, Workspace384/0/58, fmt/Release, one real L500/T512 C/I/P/V, fresh and converted-old independent replay. Report-only delivery follows; prior human binding Review remains.
