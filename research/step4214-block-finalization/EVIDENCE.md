# Evidence index

Portable labels in retained internal evidence storage. Large proof/data/binary files stay outside Git.

| Label | Bytes | SHA256 |
|---|---:|---|
| final-source.txt | 82 | 3e29872c283dc3218da13cb26d730f53e2292e2c847dca79818e7c2e96a5cfc1 |
| final-build.log | 4707 | e956cf1caa8d6917de8b4831b71c99817eb5ac8ef1cd639d91d7edff848b3e5b |
| final-build.exit | 2 | 9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa |
| final/model-tests | 6129096 | bb92c20f7a578b6e2b4f3d88a616c4e7c7c672d5bc9f48097404c942f8b42738 |
| final/proof.bin | 16795158 | fd3e6469ef5fe065df1ab10f30054762d99060e301ae05a058c82b50fe795ad2 |
| final/publication.bin | 2902 | eb825640efd406ebbd3a28610787f61ccaea4effbf28f65ac4c726fcf94e7005 |
| final/publication-id.bin | 32 | 140816c370ffedf352680bde02bddd2d5efb8800b121c0e8f6edd3e650d9303d |
| final-model.log | 65442 | 728eb1c3a7ff8b57bd54a2e1d5ce6de807adea56195f2fc8cb28b9c314e5c552 |
| final-model.json | 407 | 5609ef3cae75a59fe5e3a03763f958126ed56a558ac2de284697d80baf1f62b7 |
| final-independent.log | 308 | 518c8093356ad41263dcc21aea5cd95112d731c3f6bd9b97b63784753fcdc070 |
| final-independent.json | 413 | e53663454b6ee9ad403e85ecf33e57452177007be2098324309d42aeb2de9b33 |
| final-buckets.log | 740 | de49bc12f8a886f52bfbb9fc21a8146c4f73bef6b0ce122c93d1e169644a4cde |
| final-buckets.json | 410 | 8b4fd21cae20de87f2a97d1d9c56d666e0e608dd47c4df3064605e70c7e827dc |
| workspace-release.log | 78011 | 9ebfd03196c2775ba30e41773acfb4fcf42289ce7662b744afbd873fc569bd47 |
| workspace-release.json | 406 | 0bbb7aed8b01396186bd5825ab70961d199afe531f22fad43c01eea9565fa2d7 |
| workspace-summary.json | 80 | 5d78e874c9d0aaf593ae102aa2d26cb7b66c1ac00c654210375fb72e3342988a |
| debug-targets.log | 35880 | 6500ec391867cdfc0d993f8613d4653826bb779de54f6bb651a581461609ea23 |
| release-default-targets.log | 36515 | cbd91c5c0a07fee76f55b41f5493b20218bff856706780c099e7b6c271120c9c |
| fmt-final.log | 0 | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| replay/input-l60-q12.i64le | 368640 | 34793034df147d4e8b6b254c97bdf856044b730b3b633b0e241bbad8e5206b5d |
| replay/output-t64-q12.i64le | 393216 | 3bf637c2390039872f64f7492e915e558ce640d97d47a5107fd77e6bf3f007da |
| replay/manifest.json | 13841 | ceb9b6860b9b4f2226923d4b566fa90a3e768387ff4d33d39ee22ae72f250d02 |
| replay/checksums.sha256 | 8152 | cb87557ea4178bda5183617270f7bcbd3859dc5432077c1f3f48cf4231661495 |
| replay/verify-existing.sh | 277 | 1cec7c2b7e033debe58080daa6c7b2e099bb603a86fae7489bdee1468f40760b |

Checkpoint: openai-community/gpt2@607a30d783dfa663caf39e06633721c8d4cfcd7e. Safetensors SHA256: 248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707. Capture SHA256: d92acb6c0d6a53db8f963ddc676ec33ff3c84354f1d78f1f4e1b1fe8c3cc9ec5.

Internal replay manifest pins all verifier fixture files, input/output, length/bucket, publication/trusted identity, binary/source and table/weight assets. Original RNE, old Floor splice, uniform-Floor offline and half-offset proof records remain independently labeled. No old evidence was overwritten. Raw intermediate error logs are retained internally. The source bundle and final delivery receipt are added after the report commit.
