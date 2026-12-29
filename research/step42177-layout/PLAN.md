# Step 4.2.17.7 — layout storage and wire dictionary

Baseline ad7b42bca329c2d9f9916485bbeaafb5a2c981d2. Checked Gist v1.6
652088e0d25cb87623e2688a5bf69d307acbcc7f, workspace, inventory and guide.

Keep canonical commitment/layout encoding for all computation and transcripts.
Use shared immutable layout ownership and a separately versioned proof archive
with one deterministic layout dictionary, including nested Graph proof blobs.
Validate dictionary indices, layout shapes, envelope versions and complete reads.
Do not change protocol labels, model configuration, defaults or binding rules.

Targeted codec/compatibility tests precede Workspace and two final L500/T512
90-bit runs, cap26/17 and cap30/28, PCS64. Save independent replay and exact byte
accounting; compare integers/padding to v34. Human binding Review remains separate.
After acceptance and push, proceed to .8 component comparisons on the same branch.

Completed .7: frozen-source Workspace and both requested Model/replay runs passed.
See REPORT.md and results. Push this stage before starting .8.
