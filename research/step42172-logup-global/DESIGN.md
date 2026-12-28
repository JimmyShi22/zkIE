# Step 4.2.17.2 candidate design and verification obligations

Base: e671ce95ce75f1036677f674417c5ec413c0e19f. This document describes a candidate under development, not completed Model acceptance. The prior inverse implementation remains reproducible at that commit. Model arithmetic, integer precision, masks, padding, WHIR parameters and operator scheduling are unchanged.

## Fraction tree

The Core fraction tree uses the recurrence N'=NL DR+NR DL, D'=DL DR. Its leaves are (-1, compressed query denominator) or (multiplicity, compressed table denominator). Query and table keep their native, possibly different domains. No tree layer or inverse polynomial receives a PCS commitment.

Before compression/shift challenges, the outer relation binds the original index, value, table, multiplicity and optional endpoint flag roots, domain sizes, valid prefix, endpoint and request configuration. The table context explicitly receives the same compression/shift challenges and the query fraction root; it uses its own backend domain for openings.

At each layer, a fresh transcript scalar mixes the numerator and denominator claims. A cubic Sumcheck proves EQ(r,x) times NL DR+NR DL+alpha DL DR. Its terminal four child values are absorbed before the child-fold challenge. Adjacent child pairing is LSB-first: the fold challenge is prepended to the Sumcheck point. The next layer reduces the resulting numerator and denominator claims; the final claims must be authenticated against the original source polynomials. A tree verifier alone does not authenticate leaves.

Both root denominators must be nonzero. Since the tree denominator is the product of its leaf denominators, the authenticated tree enforces nonzero leaf denominators. The outer verifier checks Nq Dt+Nt Dq=0 as well as both nonzero denominators; numerator zero alone is not acceptance. A zero challenge denominator is rejected, not silently replaced or retried with an unbound challenge. Query leaf numerator is checked against the public constant -1; table numerator is opened against the previously committed multiplicity.

Tagged lookup keeps the existing compressed valid-prefix and endpoint columns. Verifier computes their table MLEs from the approved prefix and endpoint; query flag claims are opened against the originally bound flag. Caller-owned range, mask, padding and upstream claim obligations remain unchanged. This design does not replace the outer lookup multiset argument or its existing field/challenge assumptions with a whole-system security claim.

The serialized heterogeneous relation and its transcript change. The candidate Model uses proof wire v32, model-definition v19 and a new DAG salt. Old proofs require their archived verifier. No compatibility with the previous wire is asserted.

## Global collection work remaining

Current forward traces retain integer tensors but not every protocol bit tensor or multiplicity. Existing synchronous commit calls return physical roots immediately; merely raising the stacking cap cannot combine calls across operators. The required next integration is a request-owned witness catalogue populated from existing Compute traces, with canonical instance/role/part identities and immutable data or deterministic generation recipes. Registration must not trigger physical commitment. The Engine must seal compatible ready groups before their earliest dependent challenge, and Prove must resolve the already registered slots rather than repeat computation or commit again.

Core owns generic witness/PCS capabilities; Graph supplies protocol roles and relation-owned witness generation; Engine owns collection, sealing, request isolation and resources. Models only compose their instances. The existing Node compute/prove/verify interface remains unchanged. A second full speculative proof traversal is not an acceptable substitute for forward witness collection. Different sources must never be merged based only on equal bytes. Static publication reuse and dynamic request namespaces remain separate.

The catalogue integration, full logical-ID coverage, static global stacking, globally tuned caps and final four Model runs are not completed by the fraction-tree component work. These require separate tests and evidence before any completion claim.

## Reference provenance

Public design reference, read at commit `f79de4324971855517f98f1bad96be33ed87d058`:

- [circuit.rs](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/zkml/src/lookup/logup_gkr/circuit.rs)
- [prover.rs](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/zkml/src/lookup/logup_gkr/prover.rs)
- [verifier.rs](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/zkml/src/lookup/logup_gkr/verifier.rs)
- [lookup/context.rs](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/zkml/src/lookup/context.rs)
- [paper](https://eprint.iacr.org/2026/1112)

The reference organizes batched fraction circuits and collects lookup witnesses before commitment. This implementation is independently written using zkIE's existing CubicField, equality polynomial and PCS boundary; it uses separate native-domain query/table trees and existing zkIE tagged lookup semantics, not the reference's expression machinery or multi-instance circuit implementation. No reference source, translated source, vendored package or dependency is included. Cargo metadata and the reference README/LICENSE give differing licensing signals; the [pinned LICENSE](https://github.com/Lagrange-Labs/deep-prove/blob/f79de4324971855517f98f1bad96be33ed87d058/LICENSE) has custom terms. This provenance note is not a legal conclusion.
