# Evidence index

Portable labels within the retained internal evidence directory; no private host paths are published. Large artifacts are not committed.

| Label | Bytes | SHA256 |
|---|---:|---|
| source-freeze-final.txt | 82 | 6caa4a4d9ab7b6a3ea2e55a723a5fd6d9c1a53afbf72befe3eacafa1a87b98fa |
| measured-source.json | 304 | b4acfc730a77981a091f42801e84dc9003eff38e15a3b78fa1a8729f84df520f |
| measured-model-test | 6132640 | 5d4d321ad3a716a9f691acd019f4f8c416e92828062a82cdb981294dcdff654c |
| final/proof.bin | 18322178 | 588eb8950978bf5d8df00db49a2073e4dad2e21c9e2a16a2625944f14e2a83a3 |
| final/publication.bin | 2902 | d3fd2d844d9a2850c850abe8fbb9a6c2529f0d45cdbafddcddebbff3211576b0 |
| final/publication-id.bin | 32 | 071582d543e401b86e7e13f451b1b434671ccf4ef75309e48ed1d00e1bf765d1 |
| final-model.log | 65018 | 4960c2d25b984f9076cae9bb235e2b1272afce557ffc7c168e1ed456c48ce013 |
| final-model.json | 408 | 30fd6c5ff736516e12794dca22a00e0e66310392eb81fd23756fc4b249513bb5 |
| independent-verifier.log | 308 | 76702e8d7973ee885ef7f6e5c1d5f845023504f814ee30ce36df8c8651e9a30a |
| old-rne-rejected.log | 162 | fbe6e9a36e912f31b40f236b1b1d2ed4f817271cf8401ebbc66babc13b4ea309 |
| buckets-basic.log | 740 | f7f42c3c32019dc6f59a9961a6ab410eb11e7f59fdfa6d0ca9cd1a26093db0e3 |
| workspace-release-pass.log | 77267 | 409864ef0455ce7148772fcdb75ad9b9d7f1a5097ab64942e79b0a78b5394fc3 |
| workspace-summary.json | 70 | d9be1d5f77cf7a01543862eca98aba85450792f4612b64d5358c14094d05aa4e |
| debug-targets.log | 35533 | a7c8d1a6ec8c0bf6507d7a489c52944140b3c86e58deb6a56282f0996ad0a45c |
| default-release-targets.log | 36262 | f7de88eabeb219a0e0371c8cb02615f9520645e975bbfa958444a8765b08a926 |
| fmt.log | 0 | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| replay/input-l60-q12.i64le | 368640 | 34793034df147d4e8b6b254c97bdf856044b730b3b633b0e241bbad8e5206b5d |
| replay/output-t64-q12.i64le | 393216 | 12aa02a3f08d3fa51653f93fe4f4ca34bb908a3db1e99699036694b403021f0b |
| replay/manifest.json | 15530 | cf9b4ff187f99e29126ecb9e5e869a1ccec1d739f187849aa38a82d2f549f0ae |
| replay/checksums.sha256 | 9364 | 44f5557c1287b5c14ecabd5de854b4fdf0850956ff8addf6b6e1b1b416098164 |
| replay/verify-existing.sh | 1555 | 657725df38598a99dc96e36d17867209a312ee4ce327ba648ecac5e979514d5a |
| numeric/rounding-attribution.json | 3972 | d177a6061157375e23019691733465c60b42ec177920bfcdb32b73899328e646 |

Model checkpoint: openai-community/gpt2 revision 607a30d783dfa663caf39e06633721c8d4cfcd7e. The replay manifest pins safetensors, captured input, quantized weights/tables and all verifier inputs. Old RNE proof and archived Floor evidence remain separate. Measured source/tree are recorded in REPORT.md; final delivery receipt additionally binds the documentation commit. Compiler logs are compilation evidence, not runtime tests.
