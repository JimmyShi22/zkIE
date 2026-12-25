# Reproduction

Use the authorized original GPT-2 block-0 fixture files described in the
Step 4.2.4.3 reproduction notes. Set ZKIE_QKV_DIR to the captured X/W/B
directory, ZKIE_SOFTMAX_NUMERIC to the EXP tables directory, ZKIE_SCORE_FILE
to the earlier Q51 score file and ZKIE_EVIDENCE to a writable evidence
directory. Keep the large fixture, saved proof and publication in the
authorized evidence store. Do not substitute different inputs silently.

Run `bash research/step4244-buckets-logup/reproduce.sh` on the approved
test host. The script independently rebuilds the unpadded 60-row reference,
runs Debug test-target compilation and the ordinary Release workspace tests,
then runs the real Q14/Q20 60-row Model, separate-process saved-proof verifier,
16/512 bucket construction/inference checks and lookup boundary tests. It
records logs and hashes. PCS uses 16 threads in the fixture; CPU affinity can
be overridden with ZKIE_CPUSET. The 32-bit security and 10-bit PoW settings
are research parameters, not production parameters. The 512 bucket test is
inference only and does not claim a complete proof.

The script does not upload data or modify the remote repository. Compare the
source commit, lockfile, fixture hashes and hardware/build settings before
comparing performance with another run. Ignored historical long tests remain
ignored unless explicitly selected above.
