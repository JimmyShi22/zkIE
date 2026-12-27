# Prior RNE implementation
The accepted RNE model, source, tables and replay assets remain pinned to commit
5e0e6d57e42eaa8dfe9c6b05d4fc11761655875e and research/step4212-second-residual/REPORT.md.
Use git show <commit>:<path> for the former Core division/nearest_even.rs,
division/nearest_even/virtual_output.rs, Graph rescale/nearest_even.rs and
causal_softmax/rne_score.rs. Their exact old proof format is not accepted by
the new model. Do not regenerate an old proof and call it the preserved proof.
The new dynamic conversion is nearest with ties toward positive infinity.
Static EXP and GELU table quantization is still nearest-even.
