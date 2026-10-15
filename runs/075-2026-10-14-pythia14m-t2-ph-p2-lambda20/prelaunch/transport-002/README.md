# Reference upload slowdown and cancelled stream retry

The original SFTP transfer initially reported0.07MiB/s, projecting an unacceptable
delay against the90-minute benchmark lease. A direct SSH-stdin retry was started
to a distinct `/tmp/run075-stream-references-001.tar`, using the exact closed
reference bundle; no scientific input changed and no second Pod was created.

The original transfer then recovered, completed318074880bytes, hash-verified and
started the single pinned setup/precompile pipeline. The initial stop selection
refused its two-process Python launcher/child tree; by the later selection that
original uploader had already completed. Its final average was1.9608MiB/s.

The duplicate stdin uploader was then cancelled by its exact scoped process
tree, after about28MiB and before full transfer, SHA verification, extraction or
any second setup/benchmark start. Its partial container-tmp file is not evidence.
Only the original SFTP deployment is used for measurements. The lambda20 job
upload subsequently averaged6.4176MiB/s. No kernel, tolerance, model or workload
change occurred. Preserve helper28 and this record as the infrastructure attempt.
