# Local storage preservation record — 2026-10-29

The user requested more free space while preserving research history for a
possible paper rebuttal and further experiments. The approved operation shared
byte-identical checkpoint payloads through NTFS hard links and made those shared
completed-run binaries read-only. Every original path and distinct byte sequence
was preserved; configs, manifests, metrics, optimizer histories, and observations
were not removed or rewritten.

## Measured outcome

- Recovered **87.801 GiB** from checkpoint deduplication.
- Completed **340 groups / 806 replacement paths**, with SHA-256 checks before
  replacement and after linking. Original data stayed in temporary backup links
  until each complete group passed; those backup links were then removed.
- Physical repository allocation changed from **621.850 GiB** to
  **534.051 GiB**, allowing for small new audit records.
- The earlier roughly 626.6 GiB figure summed allocations per path. Existing hard
  links caused about 4.72 GiB to be counted repeatedly. This record counts each
  `(volume/file identity)` once. It uses `GetCompressedFileSizeW` for file data;
  directory metadata, MFT overhead, and unrelated drive contents are outside scope.

After deduplication, summing allocation per path still gives about 625.9 GiB,
because linked names are counted repeatedly. Folder size displays can therefore
remain much larger than the unique allocation of 534.1 GiB; drive free space
reflects the recovered storage.

Before this operation, the inventory contained 2,143 `model.safetensors` files of
at least 1 MiB across 58 run folders, plus 507 `training_state.pt` files of at
least 1 MiB. These path counts include copies and repeated initializations, not
that many distinct scientific models. Smaller smoke/test binaries are additional.
The broad hash audit found 104.62 GiB of additional identical physical copies;
the approved 87.80 GiB operation was restricted to frozen run checkpoint paths.

Remaining physical data by type:

| Type | Physical allocation |
| --- | ---: |
| Model weight files | 144.3 GiB |
| Training states and other Torch binaries | 126.3 GiB |
| Tar/gzip archives | 237.4 GiB |

The remaining archives may overlap extracted files, but they have not all been
proved redundant. No new archive deletion was part of this operation. The prior
separately approved cleanup removed 13 verified Run019 transfer archives and left
its truncated archive in place.

## Preservation and use for new experiments

- All checkpoint paths remain directly readable. No unpacking or format
  conversion is required. Native safetensors access and Torch resume-state
  deserialization passed using Torch 2.11.0+cpu.
- Verification covered reads, shared-file write protection, and creating an
  independent writable copy. It did not execute a resumed optimizer step.
- New experiments should read the retained checkpoint/resume input and write
  outputs into their newly approved run folder. If independent writable bytes are
  needed, `shutil.copyfile(source, new_destination)` creates a separate file;
  verify its SHA-256 against the manifest. This was tested without modifying the
  retained source.
- Hard-linked names share file contents, timestamps, and attributes. Shared
  binaries are read-only to guard history. Per-path original timestamps and
  attributes are retained in the preservation manifest; event timestamps and
  checkpoint metadata remain in their original files. Distinct configurations
  and step records remain distinct even when their model bytes are identical.
- Splitting a shared path into an independent full copy requires additional disk
  space. The manifest supplies the original path, exact hash, file size, timestamp,
  and attributes. Any surviving linked name contains the full payload; removing
  one name does not remove the other names.
- Git excludes the actual checkpoint and recovery-state payloads. This versioned
  record is an inventory and procedure record, not a checkpoint backup. An
  independent verified backup remains valuable for rebuttal preservation.

## Stronger lossless compression pilot

Five bounded samples were compressed with XPRESS16K and LZX. SHA-256 matched the
original after each operation. Samples remain in LZX form at their existing paths.
This is a small sample, not a projected whole-repository saving.

| Sample | XPRESS16K bytes saved | LZX bytes saved |
| --- | ---: | ---: |
| 14M model | 6.51% | 7.16% |
| 31M model | 6.17% | 6.73% |
| 70M model | 6.59% | 7.33% |
| training resume state | 6.82% | 7.70% |
| small transfer tar | 34.61% | 38.35% |

For these sampled model/state files, LZX improved on XPRESS16K by less than one
percentage point of original size. Distinct floating-point checkpoints were not
quantized or pruned. Further large reductions should first verify archive overlap
or use a verified secondary storage copy rather than discard distinct checkpoints.

## Evidence

- [Preservation manifest](preservation-manifest.json): all shared checkpoint groups,
  paths, exact hashes, and original filesystem metadata.
- [Verification](verification.json): path/identity coverage and native-reader checks.
- [Compression pilot](compression-pilot.json): measured bytes, timing, and hashes.
- [Executed one-time procedure](executed-dedup-script.py.txt): archived source,
  originally executed from `tmp/repository-compression/`; not a reusable launcher.
- Full local audit and operation receipts remain in `tmp/repository-compression/`.

Windows semantics are documented in [Microsoft's hard-link documentation](https://learn.microsoft.com/en-us/windows/win32/fileio/hard-links-and-junctions)
and [compact reference](https://learn.microsoft.com/en-us/windows-server/administration/windows-commands/compact).
