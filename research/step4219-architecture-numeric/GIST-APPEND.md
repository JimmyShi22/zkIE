
## Step 4.2.19 — Single-Block organization and isolated numeric research

The formal real-model API remains `model::block::Gpt2Block`. Keep one Model
implementation and organize its private types, builder, commitment, compute,
prove, verify, publication and serialization modules by responsibility. Move
archival readers, research statistics and benchmark/negative helpers behind
explicit test/research features, outside the production lifecycle. Pure source
moves preserve current protocol identifiers, v39 serialization, model/DAG
identity and Transcript inputs; module names are not a reason to change them.

Whole-Block tests use model-purpose names rather than fixed token counts chosen
at runtime. Keep fixture, lifecycle, replay and contract checks distinct, retain
all existing assertions, and document old-to-new entry points. Historical
commands/results remain tied to their recorded source revision. Shared offline
numeric/fixture/benchmark utilities belong in `research/common`, never formal
production exports. Reduced POC models retain their regression role.

Architecture-only acceptance and full-model numerical experiments are separate
stages and commits. The former replays existing v39 proofs and compares real
single-Block outputs; the latter may study orthogonal basis changes and integer
rounding offline without changing production model semantics or generating a
new-scheme proof. Observed width reductions are not authenticated range
contracts. Historical reports and pending human binding review remain intact.
