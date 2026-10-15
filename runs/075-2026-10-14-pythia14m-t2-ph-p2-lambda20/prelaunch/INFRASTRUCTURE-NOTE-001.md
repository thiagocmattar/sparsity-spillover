# Lambda20 transport CLI correction

During the final benchmark transport review, the prepared17_latency_transport.py
still restricted `--token` to historical5/10. Its transfer/verification functions
accept the sealed job path correctly; the CLI would reject20 before connecting.
This was missed in preparation and caught before benchmarking or a failed upload.

The original file participates in the training source identity and remains
unchanged. New27_latency_transport.py reuses its exact transfer, SHA verification,
setup and execution functions, with CLI choices10/20. Use27 for both benchmark
preparation and job push. It adds no scientific input/kernel/tolerance change.
The local mock checks the complete lambda20 push, verified job path, readiness
marker and connection closure without contacting a Pod.
