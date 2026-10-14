# Run074 recovery preparation and cost incident

The user subsequently approvedUSD4 additional; see approval-001.json and the
appended recovery-003 record. This folder preserves the initial incident and
recovery preparation. The four scientific conditions are unchanged and completed
712 updates; the remote pipeline exit was0 at the11:18:21 UTC status read.
Ph's two closed artifacts are already locally hash/scientific-verified.
P2 and closed control logs remain on the retained80GB Pod volume.

The local stop guard PID8920 is absent and its log contains only ARMED.
The precise process termination cause is unknown. The remote guard was
workload-only and could not stop provider billing. The owned Pod was stopped
at11:18:54 UTC, and a fresh MCP get-pod confirmedEXITED. Posted pod billing
wasUSD37.24050092021935, already aboveUSD25; billing is still incomplete.
No checkpoint storage was deleted. Foreign resources were not changed.

## Additional envelope subsequently approved

Try zero-GPU data rescue first using the documented GraphQL PodResumeInput;
MCP/RESTv2 and runpodctl2.15.0 do not expose a changed resume GPU count.
Zero-GPU host capacity and its actual rate must be verified; no CPU rate is
assumed. If unavailable, restart this same owned two-A100 Pod at its read-back
USD3.58/hour for at most30minutes (USD1.79 ceiling), solely to seal/copy/verify
the two P2 condition archives and closed control logs, then delete the Pod.
No additional scientific updates. Exact image and persistent venv remain retained.

Then execute the unchanged frozen K050 plan on one RTX5090 for at most1.5hours:
CommunityUSD.69/hour (liveLOW, CUDA13.0 capacity); SecureUSD1.19/hour fallback
(liveNONE), re-read before creation. Worst GPU ceiling1.79+1.785=USD3.575;
allowUSD.425 for storage/transfer/stop confirmation, so request at mostUSD4
additional to the already incurred charges. Expected completion45-90minutes
after approval, plus unavailable-host/RTX stock waiting.

Both lambda groups must be ready before RTX creation. All48 model snapshots,
12 resume states and previous diagnostics remain required. Use the already
implemented seal/retrieve/scientific/evidence audits. Delete each owned Pod
only after its complete inventory is copied and hash-verified locally.

## Stronger local stop execution

01_stop_owned.ps1 validates the exact owned id/name, suppresses raw Pod/env
output, stops only when needed, and reads backEXITED while retaining volume.
02_arm_guard.ps1 registers/read-backs a Windows Task Scheduler deadline,
outside the Codex process, with WakeToRun/StartWhenAvailable. No credentials
are written into the task or sent to the Pod.

Verification: both scripts parse; stopped-Pod idempotent read/confirmation
passed. A benign scheduled canary ran and was removed. The actual owned-Pod
scheduled idempotent guard ran at11:26:43 UTC with LastTaskResult0 and wrote
STOP_CONFIRMED at11:26:47 UTC; that probe task was removed. The new mechanism
still requires the workstation logged on/available; it is not a provider-side
budget guarantee. Original failed guard evidence is preserved unchanged.

Sources: local current CLIhelp, fresh MCP resource/billing/catalog reads,
[RunPod zero-GPU rescue](https://docs.runpod.io/pods/troubleshooting/zero-gpus),
[published GraphQL resume input](https://graphql-spec.runpod.io/#definition-PodResumeInput).
Live introspection is disabled and Pod stopAfter/terminateAfter getters are
not served. No provider-side stop capability is claimed from stale documentation.
