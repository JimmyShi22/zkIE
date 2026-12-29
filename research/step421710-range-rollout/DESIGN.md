# Configured exact range representation

The existing interval remains `minimum <= x < minimum + 2^width`. The existing
16-bit implementation decomposes `x-minimum` into consecutive chunks, with the
last chunk's exact remaining width. Its lookup uses that exact valid prefix,
not all 65536 rows when fewer bits are required. The public identity table and
existing tagged LogUp GKR are reused. No interval, precision, floor/nearest
rule, Mask, Padding, security parameter, or field-capacity check is changed.

For an already committed input, use the existing affine reconstruction. For a
Virtual input, use Core's existing virtual affine-column relation and return
its evaluation to the caller. The caller merges it with all other consumers
and closes it against the same producer. This avoids introducing a commitment
to the original input just to change its range representation. There is no
second range protocol or model-specific proof implementation.

## Selection and retained paths

- GELU: .9 selected mixed signed quotient (low16 lookup, high16 retained bits)
  and chunk ranges for remainder/index/tail. Existing sign projection consumes
  bit15 of the retained high chunk, preserving original bit31.
- Q/K: signed29 whole-tensor virtual ranges; V: signed28 virtual range.
- Shared Q51→Q12 and final Q26→Q12: virtual quotient ranges and committed
  remainder ranges use the selected strategy, with the original source-claim
  affine relation. No new quotient/output commitment.
- LN1/LN2: large normalization/affine power-of-two conversion columns use the
  same Core configured relation; native-row mean/division/sqrt/A/B retain Bits.
  The small-domain component comparison is slower with chunks, so it is not
  generalized indiscriminately.
- Softmax .8 mixed remainder/endpoint and tail-low paths remain unchanged.
  Small row bounds and two-bit tail-high/gap remain Bit paths. Their bit
  requirements and low width do not justify a new 16-bit table query.

The public range table remains a single identified request-scoped source,
reused across operators by existing Engine registration. It retains PCS and
public-value obligations. Publication-level caching would change lifecycle
policy and is not necessary for this measured rollout; no such change is made.

Existing instance configurations carry Strategy. Forward registration and
Prove use matching logical source/range-column identities. Models freeze
operand/output/LN/GELU choices in definition/configuration, and the verifier
rejects mismatches. No global strategy override, content-based identity merger,
new Node method, scheduling change or operator parallelism.

## Wire and review boundary

Model v38 and Graph canonical13/archive14 isolate the changed range enums.
Prior saved proofs remain replayable using their pinned source archives, not
through a relaxed current decoder. Unchanged numerical relations keep their
integer rules. Functional boundary/configuration/negative tests and complete
Model replay are regression evidence; they do not resolve the separately
pending human cryptographic binding Review.
