# v34 fixed-configuration benchmark status

Historical stopped run. The subsequent authorized test-only adaptation and successful two-case run are recorded in [V34-REPORT.md](V34-REPORT.md); the original failure record below is retained unchanged.

2026-12-29. **Incomplete: existing Workspace regression failed before either model benchmark started.** This delivery contains records only; no implementation, test, default configuration or protocol changes. PR #56 remains Draft and must not be treated as accepted. Receipt-binding human review remains separate and unresolved.

## Frozen source and environment

- Tested commit: `8f2d77d0c86469d94bb2a10aeab58bac6f3c52ef`.
- Tested tree: `b8a72ab258dd7610a59655543228916f790e8bdd`; clean before and after execution.
- Release, CPU 0–63, planned PCS64, target90, existing parallel grinding. Planned cases were real GPT-2 Block0 L500/T512, cap26/PoW17 followed by cap30/PoW28. Inputs and weights were not changed.
- Rust toolchain `1.97.1-x86_64-unknown-linux-gnu`, build jobs12. Workspace tests used one test thread; build CPU consumption is not evidence of model PCS utilization.
- Manager granted exclusive resources at 16:03:44 +08:00 and explicitly confirmed RELEASED at approximately 16:19, independently confirming no task compute remained. Internal evidence and previous archives were retained.

## Actual execution

```sh
cargo fmt --all -- --check
taskset -c 0-63 cargo test --workspace --all-features --release --locked --offline -- --test-threads=1
```

| Check | Actual result | Wall time | Peak RSS |
|---|---|---:|---:|
| fmt | exit0 | 0.926333s | 105652 KiB |
| Workspace Release tests | exit101; partial run | 36.681805s | 946112 KiB |

Across 34 completed test-target summaries: **104 passed, 1 failed, 6 ignored**. These are partial counts, not a Workspace pass; subsequent targets were not executed. Release compilation within this command succeeded, but the separately planned default-feature Release target compilation was not reached. No ignored test was newly marked or unignored.

Failure: `crates/zkie-engine/tests/pcs_terminal.rs:403:78`, test `compact_requests_preserve_barriers_and_reject_changed_obligations`:

```text
called `Result::unwrap()` on an `Err` value: Custom("legacy opening format")
test result: FAILED. 7 passed; 1 failed; 0 ignored
error: test failed, to rerun pass `-p zkie-engine --test pcs_terminal`
```

The existing test obtains legacy bytes using `research_legacy_bytes()` at line388, then calls ordinary `bincode::deserialize` at line403. The v34 normal reader rejects that old format. This is a recorded format/test-entry mismatch, not a finding about cryptographic binding. No test or decoder was changed to bypass the failure; this benchmark-only task stopped at that failure.

## Requested measurements not obtained

| Case | C/I/P/V | Independent saved-proof replay | New byte categories / model RSS / PCS / PoW |
|---|---|---|---|
| T512 L500 cap26/17 target90 | Not started | Not started | Unavailable |
| T512 L500 cap30/28 target90 | Not started | Not started | Unavailable |

No new proof file was generated. Consequently final Model entrypoint execution, integer/intermediate equality, Mask/Padding checks, full model negative controls, physical opening counts, serialization category sums and shares, padding ratio and current performance comparison remain unverified. No model benchmark CPU/RSS figure can be inferred from the build/test measurements above. Earlier candidate results are historical and cannot substitute for these v34 runs.

Historical comparison remains in [Step4.2.17.4](../step42174-capacity-pow/REPORT.md): cap30/28 proof 16,492,581 bytes, P435.928384015s/V3.326601266s; cap26/17 P246.842945234s/V1.547259887s/proof5,612,736 bytes used the earlier serial-grinding baseline. No new ratio or claimed reduction is reported. Format isolation changes and prior format-only tests are documented in [FORMAT-COMPATIBILITY.md](FORMAT-COMPATIBILITY.md); they are not full-model acceptance.

## Evidence and reproduction

Internal archive label: `zkie-step42175-v34-evidence`. Raw files include `source.json`, `hardware.txt`, `manager-grant.txt`, `acceptance.py`, `acceptance-launch.log`, `fmt.log/json/exit`, `workspace.log/json/exit`, `STOP.txt` and prepared case configuration/fixture-pin records. No large/private archive data is uploaded. The manager release confirmation records the same archive and tested source. See [V34-EVIDENCE.sha256](V34-EVIDENCE.sha256) for original-file checksums.

On an authorized machine with the existing dependency cache, checkout the exact tested commit and run the commands above to reproduce this regression result. There is no new proof to replay. Any future fix or rerun requires a separate scope decision; this report neither performs nor proposes a binding-mechanism assessment.

Directory check: records remain under the existing Research directory; the directory inventory is updated. No production module, architecture, Gist, or implementation was changed. The final report-only commit is intentionally distinct from the tested source SHA above.
