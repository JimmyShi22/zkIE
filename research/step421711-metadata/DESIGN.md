# Transport changes and boundaries

Production mathematical configuration, proof protocol, Node/DAG interfaces and
canonical field encodings remain unchanged. v39 is a Model archive version.

- Engine owns a manifest byte dictionary. Request namespace and slot are stored
  once, then referenced. Digest owners use binary32 with an exact-text fallback.
- `Representation.frozen` is reconstructed only when its complete original
  `(source, backend key, Shape)` tuple round-trips exactly and the Shape equals
  that member's existing root layout. Otherwise its opaque bytes are retained.
- Shared source prefixes use lossless byte-prefix coding. References point only
  backward, have checked lengths, and decoded dictionaries reject duplicates and
  unused entries. Expansion remains bounded by the existing 8 GiB archive limit.
- A global-ready event is omitted only if recomputing it with the existing
  canonical Backend Key and ordered IDs yields exactly the original string.
  Other event strings remain explicit.
- Core can replace an exact Commitment View with its manifest group/table index.
  The original root/layout/configuration stays in the manifest; unmatched/static
  Views remain explicit. This is transport aliasing, not logical ID deduplication.
- Canonical serde outside the explicit archive scopes is unchanged. Graph blobs
  are decoded back to their original canonical bytes. The v38 research reader is
  explicit and not a fallback in the production v39 entry point.

No new proof obligation is removed; no changes are made to GKR, Lookup, PCS
mathematics or configuration defaults. Ordinary serialization/regression tests
are not a cryptographic binding audit. The earlier manual Review item remains.

P0 correction: archive v14 had been tested against literal v12 by the statistics
adapter. The existing proof's total never changed; only nested category labels
were wrong. Graph now exports ARCHIVE_VERSION, used by both writer and counter.
