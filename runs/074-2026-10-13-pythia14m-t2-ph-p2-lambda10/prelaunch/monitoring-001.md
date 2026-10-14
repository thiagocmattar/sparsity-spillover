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

2026-10-14 00:52:44 UTC: Ph129/712 OL1 and128/712 L1N; task losses
6.332336/6.597416, throughput364353/365910 inputtokens/s. No skipped updates;
GPU utilization98-100%. Ph training remaining56minutes; full-task remaining
2.5-3hours including P2 and benchmarks, plus any RTX5090 stock wait.

2026-10-14 01:03:09 UTC: Ph237/712 OL1 and236/712 L1N; current task losses
5.715374/5.959954, throughput365407/365705 inputtokens/s; no skipped updates.
Ph remaining46minutes. Full-task remaining about2.5hours plus RTX5090 stock wait.

2026-10-14 01:13:25 UTC: Ph344/712 OL1 and343/712 L1N; current task losses
5.438834/5.692626, throughput363581/365580 inputtokens/s; no skipped updates.
Ph remaining35minutes. Full-task remaining2.25-2.75hours plus stock wait.

2026-10-14 01:23:37 UTC: both Ph runs450/712; current task losses
5.338481 OL1/5.543056 L1N, throughput365017/365752 inputtokens/s, no skipped
updates. Ph remaining25minutes; full-task remaining2-2.5hours plus stock wait.

2026-10-14 01:33:50 UTC: both Ph runs556/712; current task losses
5.290010 OL1/5.475389 L1N, throughput362984/365895 inputtokens/s; no skipped
updates. Ph remaining15minutes; full-task remaining about2hours plus stock wait.

2026-10-14 01:44:05 UTC: both Ph runs663/712; current task losses
5.271901 OL1/5.459253 L1N, throughput365311/365612 inputtokens/s; no skipped
updates. Ph projected final update in281seconds. Shortened360-second wait
covers final validation/diagnostics/checkpoint publication. Full-task remaining
1.75-2.25hours plus stock wait. Finished Ph artifacts will be sealed and
retrieved while the unchanged P2 wave trains.

2026-10-14 01:50:22 UTC: both Ph conditions completed712/712 without skips.
Final training losses5.275977 OL1/5.462132 L1N, throughput365377/365934
inputtokens/s. P2 startup follows the first wave. Sealing only the two closed
Ph conditions permits retrieval during P2 training. Full-task remaining
1.75-2.25hours plus RTX5090 stock wait.

2026-10-14 01:54:21 UTC: both Ph seals exited0 (about940MB compressed each).
P2 had no published update yet; a read-only startup check at01:54:52 showed
both P2 processes alive with ~6.09GB read and FUSE request_wait_answer,
consistent with cache verification. No restart/input change was made.
Ph archives and62 files/condition then transferred and hash-verified locally;
both local scientific verifiers passed. Complete338-block canonical FP16
validation losses:5.222345250598072 OL1,5.392092577804475 L1N.

2026-10-14 02:06:22 UTC: P2 running114/712 OL1 and115/712 L1N; current
task losses6.432561/6.401838, throughput356018/357344 inputtokens/s; no skipped
updates. Both GPUs99-100% utilization. Remaining P2 training59minutes;
full-task remaining1.5-2hours plus RTX5090 stock wait. Ph artifacts remain
locally verified. Lambda5 job transport bundle sealed and input identities verified.

2026-10-14 02:16:45 UTC: both P2 runs220/712; current task losses
5.889548 OL1/5.891912 L1N, throughput356366/357037 inputtokens/s; no skipped
updates. P2 remaining48minutes; full-task remaining1.25-1.75hours plus stock wait.

2026-10-14 02:27:00 UTC: both P2 runs324/712; current task losses
5.724370 OL1/5.739858 L1N, throughput356291/356857 inputtokens/s; no skipped
updates. P2 remaining38minutes; full-task remaining1-1.5hours plus stock wait.

2026-10-14 02:37:20 UTC: both P2 runs429/712; current task losses
5.588483 OL1/5.607010 L1N, throughput356537/357252 inputtokens/s; no skipped
updates. P2 remaining28minutes; full-task remaining1-1.5hours plus stock wait.
