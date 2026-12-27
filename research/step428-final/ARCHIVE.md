# LayerNorm experiment archive

The production GPT-2 model uses the original independent Rescale + LayerNorm
path (A). The B and D model-specific implementations and their experimental
Graph relations, examples and tests are retained under the archive directories;
they are not production modules or current Workspace test targets. They are
historical source snapshots, not standalone buildable modules at their new
paths. The original buildable source, commands and reports remain in Git at
`90df1c39faafdaf5cf3af62aa912771da6a51b10` and preceding commits.
See `research/step428-ln2/ABD-REPORT.md`,
`research/step4281-ln-opt/REPORT.md`, and
`research/step4282-layernorm-e/REPORT.md` for A/B/D/E evidence. E was a
mathematical and numerical investigation, not a full model proof.
Generic lower-level Core protocols are retained for reuse.
