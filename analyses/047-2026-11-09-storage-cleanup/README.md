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

## December closeout

The final Run077 research record and November audit were verified on GitHub
at `65d3efb7` before the local cleanup. The deletion inventory covered loose
files under `runs/`, `data/`, `tmp/`, `.tmp/` and `.pytest_tmp/`. Every selected
path was Git-ignored. Each selected file was checked against its recorded NTFS
identity, size and modification time before removal.

| Removed from this checkout | File paths | Logical bytes |
| --- | ---: | ---: |
| Model weights, including initialization and temporary copies | 2,274 | 235,996,122,316 |
| Optimizer, training and recovery states | 560 | 153,505,305,651 |
| Tokenized MiniPile training and validation streams | 2 | 5,969,620,336 |
| **Total** | **2,836** | **395,471,048,303** |

Drive free space rose from **274.35 GiB to 550.16 GiB**, a gain of **275.81 GiB**.
The logical total counts every file path. Accounting for hard links and NTFS
compression gives 275.80 GiB of file storage released. All 2,836 paths were
verified absent after deletion.

The code, manuscript, run reports, figures and committed measurements remain
in Git. The [submission supplement](../../suplementary.zip) matches the SHA-256
in the [packaging verification](../032-2026-09-21-reproduction-handoff/zip-verification.json).
Mixed-content transfer archives and ignored raw diagnostics were kept locally.
Re-evaluating a retired checkpoint requires another copy of its weights or
retraining. The token streams can be rebuilt from the pinned revisions in
[the data protocol](../../research/DATA.md).
