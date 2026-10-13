# Run073 migration recovery duration proposal

Status: **explicitly approved by the user within USD30**. Replacement provider
guard47400 is armed through21:11:48.050 UTC; prior guard56696 was scope-checked
and retired afterward. The approval is recorded in lease003.

The user restored funding and explicitly selected automatic GPU migration.
Migration maps original Pod `u2rf7ly40mkbt5` to `pyf3hlqp2x59wa`, same pinned
image, two A100-SXM4-80GB GPUs, 80GB persistent /workspace and USD3.58/hour.
The original host rejected GPU and CPU recovery. At proposal time migration was still copying
the volume; migration completed before the recovery started.
Thus the original remaining paid-time cutoff cannot safely accommodate a
step512 continuation (200 updates, roughly20min), diagnostics and retrieval.

Approved replacement cutoff of **21:11:48.050 UTC**, at most1.5 hours from
replacement creation at19:41:48.050 UTC. Expected recovery is another0.8-1.2h
from the proposal, including remaining migration, state inspection/restore,
unchanged final training, validation, sealing and download/hash checks.
RTX5090 execution is still0.5-1.5h expected after stock returns; availability
waiting adds unknown wall time without an idle benchmark Pod.

| Cost boundary | Ceiling/estimate USD |
|---|---:|
| Original training creation-to-stop, 5.732h at3.58/h | 20.52025 |
| Replacement migration+recovery, <=1.5h at3.58/h | 5.37000 |
| RTX5090, <=3h at1.19/h | 3.57000 |
| Running/stopped storage allowance | 0.20961 |
| Total duration-based ceiling estimate | 29.66986 |

The total incremental cap remains **USD30**. These are time/rate estimates,
not posted billing. They exclude unrelated pre-existing account resources.
No new paid transfer service, GPU-class fallback or network volume is proposed.

Implementation is committed as `23a43fef`: `24_recover_training.py` adapts the
original trainer's lifecycle, state restoration, inherited summaries and loop
start; the optimizer boundary, LR/data indexing, validation and diagnostics
remain unchanged. Four focused tests and242 bootstrap tests pass. A real14M
CPU zero-update restoration preserved all model parameters, AdamW moments and
scaler exactly. A100 CUDA RNG assignment is checked during actual restore.

Inspect the actual saved lambda5 artifacts after migration completes. Resume
from712 only if its full state and matching712-event prefix are complete;
otherwise use the complete512 state. Reject missing/corrupt/mismatched state,
nonfinite/skipped updates, different source/configuration/data identities or
an ETC beyond the guard. No fresh scientific-input revision or from-zero
fallback is included. Original interrupted attempts and suffix traces remain
retained; separate104/108 infrastructure attempts hold the selected complete
712-update trajectories and all final diagnostics. Timing summaries for those
trajectories exclude the stopped gap and discarded original suffix; cloud
cost accounting includes every running interval.

Retrieve both interrupted and completed attempts, all their checkpoints,
gradient traces, full validation/activation/weight/logical measurements,
preflights, control/environment logs and inventories. Each archive and member
gets local SHA/byte verification before installation and Pod deletion. Restore
the frozen RTX5090 K050 pipeline with same-lambda OL1 and Base references only
when its stock is available; precision, qualification and timing contracts
remain unchanged. Normal status checks sleep600sec; use a nearer completion
window or declared warning condition. Retain unverified volume evidence if a
guard fires; remove only this conversation's Pods after verified retrieval.


## Execution evidence after approval

[Inspection](inspection-lambda5-002.json) established Ph712 and P2512 complete
states. Ph diagnostics completed in104-20261013-201252-e2fe5ece, with full
validation loss5.211214034515019. Its archive/all120 members, including the
interrupted origin, are copied and verified locally. P2 restored512 on GPU1
and emitted successful resumed updates in108-20261013-202248-cc4611b3.
[26_verify_recovery.py](../26_verify_recovery.py) will select exactly one complete
attempt per condition and audit both retained origin inventories and inherited
training prefixes without changing the frozen original verifier.

RTX5090 tq17sqgmmc6vc1 was created after fresh Secure stock reads in EUR-NO-1
atUSD1.19/hour. [Its lease](lease-latency-001.json) runs at most3h from
20:22:44.693 UTC; provider guard59988 is armed. No GPU-class fallback or
qualification/timing-contract revision was made.


## Training closeout

Both lambda5 conditions completed; cohort/origin/prefix verification passed.
All652 archive members, including45 control files, are locally SHA/byte verified.
Model119/recovery29 snapshots remain retained. Both training Pods were deleted
and their absence confirmed at about20:48 UTC. The original17 transport bytes
were restored to satisfy the unchanged frozen source verifier; the transfer-only
optimization is isolated in27. Control sealing002/003 failed on import/relative
paths;004 passed, retaining the earlier failure logs. See
[training teardown](teardown-training-002.json) and
[complete canonical tables](../results/TRAINING-COMPLETE.md). RTX5090 evidence
continues under its original3h guard and the unchangedUSD30 cap.
