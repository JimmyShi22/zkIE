# Execution issues retained

Initial launcher exit127: `taskset: failed to execute /usr/bin/time: No such
file or directory`. No calibration/inference ran. Saved failed launcher logs;
removed only the external time wrapper. Python monotonic/resource measurements
remain. No shared environment modification or numerical change.

Tokenizer warns when constructing a long text past1024 tokens before selecting
its exact512/1024-token prefix. Generated inference inputs are checked <=1024;
this warning does not describe an executed overlength inference.
