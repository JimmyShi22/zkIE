# V2 framework: initial structural slice

This is the first reviewable increment, not a completed proof framework.

- `zkie-core` defines preliminary transcript and opening-verifier boundaries;
  it provides no cryptographic implementation.
- `zkie-graph` checks endpoint existence, port direction and edge kind,
  Claim endpoint kinds, transcript destinations, duplicate edges, and cycles
  in the combined Claim/Transcript dependency graph. Structural validation
  does not authenticate claims, enforce protocol soundness, validate active
  edge semantics, or prove the model relation.
- `zkie-engine` declares the shared Model operation contract. It does not yet
  implement inference, trace reuse, proving, verification, or a whitelist.

## Verification

On the Linux development machine, `cargo test --workspace --offline --jobs 1`
compiled the three crates and passed four graph unit tests. The tests cover a
valid acyclic dependency graph, a mixed-edge cycle, bad endpoints and duplicate
edges, and invalid node-kind combinations. No external dependencies were used.
The test ran under a dedicated coordinator grant and was released after success.
`cargo fmt` was unavailable on the machine; formatting was not verified.

## Remaining work

Precision, actual DataNode and OpNode interfaces and execution, active/inactive
Claim semantics, verifier-owned claim and transcript binding, reviewed
ProofDAGId selection, multi-token proof organization, component implementations,
benchmark instrumentation, and optional node logs remain to be implemented and
validated. A successful structural check alone must never be treated as an
accepted proof. Phase I core framework acceptance remains outstanding.

## Transcript 端口结构约束

依据 v1.2 §4.3 和 §5.3，算子最多各有一个 Transcript 输入和输出端口，每个端口可连多条边；这不实现 Transcript 聚合，也不认证挑战或证明关系。新增测试同时覆盖多入、多出和重复端口拒绝。命令 `timeout 180 cargo test --workspace --offline --jobs 1 -- --test-threads=1` 在测试机通过：5 个图结构测试通过，其他 crate 和文档测试通过。管理员明确许可单任务使用预留容量，并确认同 token 于 2026-12-14 02:09:55 +08:00 RELEASE。
