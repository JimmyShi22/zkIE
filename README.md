# zkIE V2 research workspace

This workspace contains a deterministic integer proof graph and a real GPT-2
124M single Block, with Q12 public input/output and independently approved
T16/T64/T512 buckets. The unique production entry is `Gpt2Block`.
Reduced Q8/arithmetic models remain regression fixtures. Complete twelve-layer
numeric inference is offline research, not a production multi-layer proof.
Experimental backend security targets do not establish whole-system security.

- [Tensor LayerNorm design](research/step421-tensor/DESIGN.md), [results](research/step421-tensor/RESULTS.md)
- [Workspace architecture and directory inventory](docs/architecture/workspace.md)
- [Development guide](docs/development/guide.md)
- [Historical research index](docs/archive/README.md)
- [Module ownership plan and results](research/step421-modules/PLAN.md)
- [Earlier structure reorganization](research/step421-structure/PLAN.md)
- [Node precision configuration](docs/node-precision.md)
- [Adding a Model](docs/v13-adding-model.md)
- [Step 4.1.4 plan](research/step414-architecture/PLAN.md), [results](research/step414-architecture/RESULTS.md)
- [Step 4.1.3 plan](research/step413-architecture/PLAN.md), [results](research/step413-architecture/RESULTS.md)
- [Prior Step 4.1.2 evidence](research/step412-architecture/RESULTS.md)

Run on a provisioned Linux development host with the required Rust
dependencies available:

```sh
cargo test --release --locked --offline --workspace --no-run
bash research/step421-tensor/reproduce.sh OUTPUT_DIRECTORY
```

The focused reproduction covers the current real-input LayerNorm and affected protocols; historical long regressions are reserved for stage gates. The Block crate contains the saved-proof verifier and independent integer
reference entry points. Historical reports describe earlier source revisions;
use the commit recorded by a report when reproducing a historical command.
Native Hint files and calibration research are offline quality evidence, not
inputs to the deterministic proof-mode execution.

The real [GPT-2 124M Block](models/gpt2-124m-block/README.md) includes both
residual additions and the full attention/MLP chain. Current formal Model/replay
commands are in the [entry-point map](research/step4219-architecture-numeric/REPRODUCE.md).
The [v39 report](research/step421711-metadata/REPORT.md) records real L500/T512
proof evidence; the [full-model census](research/step4218-numeric-census/REPORT.md)
records separate numerical findings. Historical milestones below retain their
original source-specific scope.

The [PCS execution and directory study](research/step4241-pcs/PLAN.md) records the configurable PCS worker pool and the serial and parallel measurements.

Step 4.2.4.2 Softmax relation, accuracy, Model measurements and reproduction: [report](research/step4242-softmax/REPORT.md), [error bound](research/step4242-softmax/ERROR-BOUND.md), and [reproduction](research/step4242-softmax/REPRODUCE.md).

Step 4.2.4.2 cleanup and full workspace regression: [report](research/step4242-cleanup/REPORT.md).

Historical Step 4.2.4.3 fixed tensor buckets and unified publication (superseded by the independent-bucket policy): [architecture](docs/architecture/tensor-shape.md), [plan](docs/development/step4243-v15-plan.md), [report](research/step4243-v15/REPORT.md), and [reproduction](research/step4243-v15/REPRODUCE.md).

Step 4.2.4.4 uses independent bucket commitments and native tensor domains: see [architecture](docs/architecture/tensor-shape.md), [plan](research/step4244-buckets-logup/PLAN.md), and [report](research/step4244-buckets-logup/REPORT.md).

Step 4.2.4.4 structure-only closeout uses the unified real Block entry and retains independent buckets: [plan](research/step4244-buckets-logup/ARCHITECTURE-FINISH-PLAN.md), [reproduction](research/step4244-buckets-logup/REPRODUCE-ARCHITECTURE.md), [results](research/step4244-buckets-logup/ARCHITECTURE-FINISH-REPORT.md).

The real GPT-2 Block has one formal Model lifecycle and request-bound witness context; independent component tests use test adapters. See [single-model plan](research/step4244-buckets-logup/SINGLE-MODEL-PLAN.md) and [results](research/step4244-buckets-logup/SINGLE-MODEL-REPORT.md).

Step 4.2.8 consolidates production LayerNorm A with configured LN1/LN2 and a separate Rescale: [report](research/step428-final/REPORT.md), [experiment archive](research/step428-final/ARCHIVE.md).


Workspace ownership and extension locations are documented in [the architecture guide](docs/architecture/workspace.md); historical experiments are indexed in [research](research/README.md).

Current single-Block finalization: [Step 4.2.14 report](research/step4214-block-finalization/REPORT.md). LN product conversions use Floor; external requantization uses nearest ties toward positive infinity. Q12 I/O does not by itself guarantee next-layer range compatibility; no multilayer execution is included.
