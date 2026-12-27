# Step 4.2.5.1: virtual probability claim

Status: implementation and requested T64 validation completed; awaiting review. Baseline: 67864ca990dddba6ffb7b8f0866db279eafd70f5.

- Preserve integer computation, normalization, mask, precision, security and transcript binding.
- Route both Attention×V and row-sum probability claims through the generic multi-claim reduction and the pointwise producer. Do not independently commit or open the intermediate probability tensor in the full model.
- Preserve explicit closure of claims to EXP and mask, and test invalid claims, merge and omitted reduction.
- Check the actual GPT-2 Block entry point, independent integer reference and verifier, plus workspace ordinary tests. Compare the same 60-token input and execution configuration with the recorded baseline.
- Document actual coverage, counts, performance, limitations and other potential future optimizations. Release the allocated resources after verification.
