# Development errors retained in the raw archive

These are resolved test-authoring errors, not final acceptance failures.

- core-test.log: the first numeric test combined shift=1 with a 62-bit source
  and a large cutoff. Config correctly returned "clipped rescale field capacity";
  the test incorrectly unwrapped it. Valid combinations now derive input width
  as min(shift+25,62), while invalid-capacity cases remain rejection tests.
  core-test-2.log passes both tests.
- graph-lookup.log: E0308, the new test passed the rounding/precision arguments
  in the wrong order.
- graph-lookup-2.log: the next test call still interchanged clip magnitude and
  output precision, causing "softmax lookup input" (a table/configuration mismatch). Argument order
  was corrected. graph-lookup-3.log passes all three input precisions.
- The failed edit script before integration changed no Graph source. The first
  successful integration check is check-integrated.log.

The Score check remains by design, because the authenticated operand interval
does not imply the tighter existing Score interval. This is not an observed
test-machine, credential or permission failure.

The endpoint-marker/bit-reuse alternative is not implemented or measured here.
The delivered candidate retains explicit Delta and Index checks and records
their cost rather than reporting an unmeasured additional optimization.
