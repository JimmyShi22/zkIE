# Step 4.2.17.6 — read-only census

Baseline: `de6831c846714404f6240f44c86540e8917ad1c6` (v34 production).
Architecture checked: Gist v1.6 revision `652088e0d25cb87623e2688a5bf69d307acbcc7f`, workspace architecture, directory inventory and development guide.

1. Reuse saved v34 cap26/17 and cap30/28 proof archives and fixture pins.
2. Test-only observer runs the real Block Commit/Inference entry and the existing six forward-registration calls. Compare original L500 registration IDs/domains to the saved proof manifest; sample a repeat and two real-capture windows. No Prove call.
3. Count canonical values, exact whole-column/chunk equality, native domains and role provenance. Keep raw values in process memory only.
4. Use current decoders read-only to inspect saved Model and nested Graph encodings. Attribute View/root/layout and manifest bytes without changing codecs. Offline dictionary/bin simulations do not produce proofs or establish binding equivalence.
5. Publish aggregate CSVs, test code, report and reproducible commands. No production optimization, default changes or binding review. Preserve previous human Review item. Push the same Draft PR and release the manager lease.

Completed: saved-file accounting, exact-ID/domain census, repeat/window sampling,
content/storage simulations, typed wire attribution, targeted tests and default
Release check. No full proof rerun. Results and limitations are in REPORT.md.
Manager explicitly confirmed RELEASED; existing binding Review remains open.
