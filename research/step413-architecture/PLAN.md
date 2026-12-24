# Step 4.1.3 plan and baseline audit

Baseline: 6429025015f3f1cb823dd6e53ea914fbba26dbc0. This work retains the reduced fixed-Q8 GPT-2 Block and its complete Model proof; it does not cover Step 4.2, production parameters or precision optimization. Historical research reports remain intact.

| Stage | Baseline finding and work | Acceptance |
| --- | --- | --- |
| Audit | LegacyModel, native Hint execution, legacy models and old opening-only POC audits remain; Hint also serves offline calibration. | Remove formal legacy paths and redundant entry points while retaining offline calibration, historical reports and valuable tests. |
| Node configuration | NumericPort and CompiledSpec bind metadata, but Block uses fixed Q8 literals and shared parameters. | Central model-owned, instance-specific complete typed configuration; compile-time validation and immutable frozen execution spec; explicitly reject unsupported configurations and unproved conversions. Bind all effective parameters to ProofDAGId. |
| Representative configurable model | Existing arithmetic and composite Graph need real execution under more than one precision, not metadata alone. | Two effective precision settings independently run Commit, Inference, Prove, Verify; detect invalid domain, missing/incompatible config and cross-configuration proofs. |
| Core and Graph | Range/multipoint have fixed-size and backend assumptions; Graph retains include blocks and packed shape assumptions. | Consolidate safe reusable interfaces, explicit errors on unsupported external settings, retain mathematical relations, document remaining backend/layout limits. |
| Engine | Observed dispatch bypasses Scheduler; graph relations use Rc. | Ordinary and observed execution share replaceable Scheduler abstraction; preserve ordering and failure behavior, document parallelism boundary. |
| Model regression | Legacy POCs use opening-only checks; only Model and complete claim closure are acceptable retained execution paths. | Preserve shared/multipoint/virtual/merge and negative tests, independently replay integer stages; run full block and independently verify saved proof. |
| Final acceptance | Prior single-sample baseline: Prove 397.423175967 s, Verify 47.669863112 s, proof 63,471,114 B, peak 591,240 KiB. | Freeze final source, run full workspace and isolated same-scope benchmark; record counts, data hashes, old/new ProofDAGId and compatibility, exact configuration and limitations. Release coordinator grant. |

Configuration changes that alter numerical semantics or Graph identity require a newly approved verifier configuration, not an automatically trusted identity. Sample extrema and static interval propagation do not themselves authenticate runtime ranges. Historical proof compatibility is tested where applicable, never purchased by dropping constraints.

Implementation and measured-code acceptance are recorded in [RESULTS.md](RESULTS.md). The exact report commit is checked by a separate final workspace run before delivery.
