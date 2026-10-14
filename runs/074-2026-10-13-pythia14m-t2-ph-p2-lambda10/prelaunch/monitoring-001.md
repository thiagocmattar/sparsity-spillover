# Run074 launch monitoring

2026-10-13 23:55:02.040 UTC: created owned Pod udehawq4vwhvla in US-KS-2,
two A100-SXM4-80GB atUSD3.58/hour, approved five-hour fallback. Read-back
matches image, count, storage and price. Provider guard armed through
2026-10-14 04:55:02.040 UTC, preserving80GB /workspace at timeout.

Deployment62296cd76b28a553db6cef2c01253153372f90e1/source002 and random
initialization replay uploaded and SHA-verified. Detached remote guard and
pipeline started. Initial source upload4.74MiB/s; random replay8.67MiB/s.

2026-10-14 00:00:32 UTC: setup healthy;13 vendor wheels verified, no pipeline
exit; both A100s report81920MiB with zero GPU allocation during installation.
Scientific progress0/712 per condition; task loss and throughput unavailable
before preflight/training. Remaining full-task ETC about3-4hours, depending
on setup/cache and later RTX5090 stock. Next scheduled read00:10:32 UTC;
PowerShell Start-Sleep600 used, no intermediate remote status queries.

2026-10-14 00:11:11 UTC: pinned environment ready; validation cache published
with expected51cd758f... hash,338 blocks/500 documents/1444 tail tokens.
Train tokenization150016/1000000 documents in143.62seconds, about1044docs/s;
projected remaining cache13-15minutes. No pipeline failure. Scientific progress
0/712; task loss/training throughput unavailable. Refreshed full-task ETC
about3.25-3.5hours plus any RTX5090 stock wait. Next check after600seconds.

2026-10-14 00:21:37 UTC: cache790016/1000000 documents in775.06seconds;
about1019docs/s, projected remaining3-4minutes. Setup continues without
pipeline failure. No scientific update yet, loss/throughput unavailable.
Refreshed remaining ETC about3hours including benchmark/retrieval, plus stock wait.
The next scheduled read includes exact preflights and training boundary status.

2026-10-14 00:32:20 UTC: both canonical caches hash-verified. Ph preflight
startup exceeded the normal event interval. Read-only process/I/O inspection
showed active cache verification/checkpoint reads on the shared FUSE filesystem;
no process restart or scientific-input change was made. At00:34:40 both Ph
preflights passed (median5.7383s L1N/5.7428s OL1). A shortened300-second wait
covered the expected P2 preflight completion window.

2026-10-14 00:41:53 UTC: all four preflights passed; P2 medians5.8782s L1N
and5.8841s OL1. Scientific Ph training is running at16/712 OL1,15/712 L1N,
task losses9.372793/9.501857, throughput364451/365333 inputtokens/s.
No skipped updates. Both A100s use59083MiB/81920MiB at99-100% utilization.
Ph projected remaining67minutes, followed by the P2 wave (~70minutes),
completion diagnostics/checkpoints, retrieval and RTX5090 benchmark.
Refreshed full-task ETC2.75-3.25hours plus RTX5090 stock waiting.
Normal600-second monitoring resumes.
