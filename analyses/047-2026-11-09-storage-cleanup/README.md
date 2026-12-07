# Storage cleanup, 9 November 2026

Administrative maintenance authorized by the user: clean as much as possible
without harming the scientific findings. This is not a new experiment.

Preserve all unique model checkpoints (including intermediate steps), optimizer
resume states, token caches, measured evidence, logs, source history and provenance.
Delete redundant transport containers only after checking their member contents;
retain any unique members before removing a container. Deduplicate immutable
binary artifacts without changing their paths or bytes. Record each operation.

The initial audit found approximately 639 GiB of file contents. These are logical
sizes; NTFS compression and filesystem allocation affect actual disk recovery.
The research index predates the completed Run077; this audit includes Run077.

The November journals in this directory record the removals, verification
results and exceptions from that pass. No final retention verification was
recorded for it.

On 7 December 2026 the research thread closed. The owner authorized deletion
of old trained models and checkpoints, superseding the November retention
request. Historical run manifests describe the files at retrieval time.
