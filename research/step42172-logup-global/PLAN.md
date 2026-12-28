# Step 4.2.17.2 — LogUp GKR and global PCS collection

Base: `e671ce95ce75f1036677f674417c5ec413c0e19f`; PR #56, existing development branch. No merge, new model stage, operator parallelism or automatic DAG scheduler.

| Work | State / acceptance evidence |
|---|---|
| Read v1.6, workspace/physical directory rules and pinned reference source | Done; reference hashes and independent implementation provenance in DESIGN.md |
| Native heterogeneous fraction-tree LogUp | Implemented; component/terminal-binding negatives pass; four final Model cases and separate replays passed |
| Saved forward trace and canonical witness registration | Implemented; no Node interface changes; preserved conflict/request-isolation checks |
| Global dynamic seal and static publication registry | Implemented; publication rebuild and wrong-parameter early rejection corrected; four final cases: one dynamic seal, zero late sources, zero immediate openings |
| Actual-trace stacking cap measurements | Done: 13 actual-trace cap runs; cap-components.csv and selected-group-members.csv |
| Memory ownership | Shared view retrieval improved; registry consumes buffers; some scalar recoding/backend copies remain and must be disclosed |
| Final Workspace/fmt/Release and four real Model/replay cases | Passed on c03a185a: Workspace357/0/53, fmt, Debug/Release targets, four real Model proofs/replays |
| Report, directory audit, append-only architecture results, PR push | Report and directory audit complete; publication/push/release tracked in the handoff; preserve unmerged Review status |

Final cases: L60/T64 and L500/T512, each WHIR target 32/10 and 90/17; PCS64, other work serial, same input/weights/precision/masks. Parameter targets do not establish whole-system security. Each case must compare all saved reference stages/output/padding, execute negative controls and replay its saved proof in a separate process. Record measured executable commit/tree separately from later documentation commits.

Opening and commitment reductions must be measured separately. Fraction-tree layers and denominators are transient protocol data, not newly committed tensors. A dynamic preparation seal is not a claim that one physical root is optimal, nor that all historical standalone adapters were rewritten. Keep all non-adopted or failed intermediate runs distinctly labelled.
