# Deterministic Mul/AddMul model

This research Model uses the common Engine interface and complete composable
Claim routing. It supports explicitly configured bounded fixed-point input and
weight representations, exact addition and exact multiplication without
implicit rescaling. See `docs/node-precision.md` and the
`instance_precision` integration test.


This crate is retained as a historical regression model. The real-input GPT-2 Block entry point is in `models/gpt2-124m-block`.
