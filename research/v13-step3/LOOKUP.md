# Indexed Lookup component experiment

This is an unaudited LogUp-style fixed-size component, not a Softmax or
Model proof. It binds three verifier-selected WHIR commitments: a 256-element
index vector, a value vector, and a 256-entry static table. A prover commits
to multiplicities before sampling pair-compression and denominator challenges.
It then commits inverse columns; randomized product reductions and authenticated
openings check inverse relations. Two Sumcheck reductions compare the inverse
sums and authenticate their terminal evaluations.

The test covers a full table, repeated queries, incorrect values and changed
commitments. All 256 table entries are legal: no padding, index masks,
out-of-table branch, range proof, or integer rescaling is implemented.
A separate integration test uses an actual 256-entry EXP table at index
fraction bits 4 and output fraction bits 22, with integer zero cutoff -256.
The table SHA-256 is
1570044862c57eb26127b30ec7097c2fe0d3c15469f3283c868acb823c05b07e;
an 80-digit mpmath.iv interval audit checks each rounded entry and both cutoff
neighbors. The lookup proof does not itself certify EXP or constrain the
cutoff branch. It only authenticates table membership of index/value pairs.

The proof uses Goldilocks and WHIR research parameters (32 security bits,
10 proof-of-work bits); it has not undergone independent protocol review,
makes no zero-knowledge or production-security claim, and has no serialized
proof-size measurement. In particular it is not connected to the signed
range component, shared C, rounding, normalization, other DataNodes or a
complete Model. Zero denominators cause proving to return an error.

```sh
cargo test --offline --locked -p zkie-graph logup_research
cargo test --offline --locked -p zkie-graph --test exp_lookup_research
python research/v13-step3/certify_table.py --a 4 --b 22 --output "$TABLE_DIR"
```
