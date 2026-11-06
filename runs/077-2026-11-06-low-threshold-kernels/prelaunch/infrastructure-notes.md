# Run077 launch history

The user approved the concrete launch and explicitly retained the RTX5090
requirement when allocation was scarce. No alternative GPU is authorized for
the final scientific cohort. The workload remains the frozen 18-candidate
search, twelve checkpoints, seven graph modes and three process repeats.

Several Community/Secure allocation requests were rejected despite catalog
low stock. `allocation-attempts.json` retains those outcomes. The first owned
Pod, `r08ciy86fpro9y`, repeatedly failed before container startup because the
host could not mount `/run/nvidia-persistenced/socket`. Its logs were copied
locally and the Pod was deleted before any checkpoint upload. The provisional
GPU charge is about USD0.06; see `infrastructure-attempt-001/teardown.json`.

The replacement, `h4rfgwde1n8767`, is Secure RTX5090 at USD1.19/hour, with40GB
container disk and60GB persistent workspace in EU-RO-1. CLI3.1.0's `ssh info`
incorrectly reported no container even after REST v2 returned a running
container and its public TCP22 mapping. A pre-deletion state assertion stopped
the proposed retry; the healthy replacement was retained. Its stop task was
re-registered and read back with the original absolute deadline.

Direct SSH verified GPU UUID`GPU-b205002e-90c1-8333-806d-4cc4b112e733`,
32607MiB VRAM, driver595.91.07, Python3.12.3 and nvcc12.8.93. `nvcc` needs its
explicit CUDA path, already supplied by the unchanged setup script. The image
digest reported by the platform is
`sha256:0a360022e8de4375af99430f84e8b38951acc397252163a37ceac7204d01be35`.

`07_cloud.py` now falls back to the authoritative REST v2 port mapping and
checks the Pod identity before SSH. This infrastructure fix was committed as
`f8fd1729`; all257 CPU tests passed again. Kernels and config are unchanged.
The rebuilt archive is2,495,733,760bytes, SHA256
`3c58d07f6578717415cd3c416f38a5ddbfcffbcd5a29e1e977397218c9a80201`.
The receipt and full member inventory are retained.

Single-stream ingress measured about0.30MB/s. It was stopped and its received
prefix verified. `parallel_ingress.py` resumes the exact same archive over
eight independent connections, checks every range, then checks the assembled
archive and every member before starting the detached authoritative pipeline.
Slow connections reconnect from verified prefixes. Transfer retries do not
change scientific inputs. Progress and final receipts remain run-local.

Nsight Compute2025.1.1 is installed, but querying metrics returns
`ERR_NVGPUCTRPERM`; the host driver denies performance-counter access. Retained
support/list checks, padded work counters, PTX and CUPTI activity timings must
not be described as direct hardware MMA-instruction measurements. See
`ncu-metric-catalog.txt` and `profiler-availability.json`.

The stop deadline is01:52UTC on7November2026, unchanged by retries. Existing
network volumes were not changed. Final deletion requires verified local
retrieval of the agreed artifacts. No research result is established by these
infrastructure checks.
