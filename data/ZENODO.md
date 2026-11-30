# Full data record (Zenodo)

The raw data of the two routes' formal runs are deposited in one Zenodo record:

- **DOI: [10.5281/zenodo.24504873](https://doi.org/10.5281/zenodo.24504873)**, title
  "Bicycle-chain cultivation data", 100 files, 17,643,663,950 bytes (17.6 GB), released under
  CC BY 4.0 like this repository's curated data (see `../LICENSE-DATA`). The DOI is reserved
  and becomes resolvable when the record is published together with this repository.

Nothing in the record is needed to recompute the paper's numbers: the repository ships the
sufficient statistics (see `README.md`). The record holds the raw per-wave products, the logs
and the campaign's ledgers and traces.

## What the record holds

| Group | Files | Content |
|---|---|---|
| Notes | 4 | `_FILE_GUIDE.txt` (what each file is for; its part 2 is the data dictionary), `_RELEASE_NOTES.txt` (placeholders, changed files, what was kept), `_MANIFEST_parts_v1.tsv` (merge instructions and per-part sha256), `route1_zenodo_keys_v1.tsv` (file-name mapping of route 1) |
| Route 1 | 16 | The two 5e8-shot formal batches (seeds 20261111 and 20261112), seven files each: `_COMPLETE`, `acceptance_curve.png`, `curves.csv`, `manifest.json`, `run.log`, `summary.json`, `timing.jsonl`; plus the Linux acceptance report `acceptance_linux.json` and the batches' run note |
| Route 2 | 80 | `record-1_data.tar.part00` ... `part79` (219,704,192 bytes each): the full archive of the 5e10 GPU campaign |

Route-1 files are uploaded flat: a double underscore stands for the directory separator, so
`T__route1_T_l3_p0.001_R3_N500000000_seed20261111__curves.csv` is
`T/route1_T_l3_p0.001_R3_N500000000_seed20261111/curves.csv`; `route1_zenodo_keys_v1.tsv`
lists every file.

### The route-2 archive

Merge the parts and check the result:

```bash
cat record-1_data.tar.part* > record-1_data.tar          # Windows cmd: copy /b record-1_data.tar.part* record-1_data.tar
sha256sum record-1_data.tar   # 51ad4bfdc54aaadf5b751b808be7eaf090602820eea0c0e203bfab67208d4f31
```

The tar (17,576,335,360 bytes, 434,121 members) holds one directory per sampling machine,
`m0r/` and `m1n/`, each with the machine's ledger (`ledger.json`), its run log and
`runs/w<N>/` for every wave it sampled (`_COMPLETE`, `identity.json`, `manifest.json`,
`timing.jsonl`, `wave_reduced.npz`, `_work/result.npz`). Waves w0-w61035 (61,036 in total) are
split as w0-w30517 on `m0r` and w30518-w61035 on `m1n`; 75 waves were re-run once each
(41 on `m0r`, 34 on `m1n`), and each re-run sits in `runs/w<N>.r1/`; the machine ledgers list
these directories. Further members: the hourly monitoring history
of `m0r`, the environment manifest and the four retained-row closure-check files of `m1n`, the scheduling and monitoring traces with
a sampled re-run, and a snapshot of the production package that sampled the campaign.
`_FILE_GUIDE.txt` describes every member.

### Placeholders and language

Identifiers of machines, accounts, users and local paths are replaced in the record by
placeholder tokens such as `<host-m1n>`, `<user>` or `GPU-<uuid-N>`, except the identifiers
that `_RELEASE_NOTES.txt` lists as kept (among them container hostnames, kernel and platform
strings, GPU model, driver version and driver library name, and two host aliases inside
files whose bytes are pinned by a recorded checksum); numerical data are unchanged.
`_RELEASE_NOTES.txt` lists every placeholder and every changed file. The record's
documents and the comments of its code are in English, except in files whose bytes are pinned
by a recorded checksum or patch fingerprint; `_RELEASE_NOTES.txt` lists them. Data and log files keep the messages the tools wrote,
which are partly in Chinese; the data dictionary (part 2 of `_FILE_GUIDE.txt`) gives their
meaning.

## How the record maps to the shipped summaries

- `data/route1/<run>/{summary.json, manifest.json, curves.csv}` are the release editions of
  the record's files of the same run: `curves.csv` is byte-identical; in the two JSON files
  labels are translated, paths are made relative (the |Y> run's `p_init_status` points to
  `data/stage1/Y/...` and omits the md5 of the stage-1 summary it cites) and machine fields are
  redacted, with every numerical value unchanged. The record adds the run log, the timing trace, the acceptance plot and
  the completion marker.
- `data/route2/` is the release edition of the campaign's curated package: `stats/` and `tau/`
  are sufficient statistics from which the tau curves, P_block, 1-F and the Wilson intervals
  can be recomputed; `verify_curated.py` checks 24 anchors. `waves.csv` is the reader-facing table of the
  two ledgers. Each wave's `chunk_digest_sha` in it can be checked against the wave's products
  in the archive (`python -m route2production_gpu.tools.chunk_digest <wave dir>`), and the
  replay procedure of `route2production_gpu/docs/RUN.md` (step A6) reruns a wave from its
  public seed.
- Stage 1 has no raw data in the record. `data/stage1/` ships each run's manifest, summary and
  circuits; the noisy circuit `cult_noisy.stim` is regenerated by
  `steane_code_cultivation/run_formal.py`, which records its sha256 in the new run's manifest
  for comparison with the one pinned in the shipped `manifest.json`.

Not deposited: the per-chunk shards of the route-1 batches and the per-chunk logs of the
stage-1 batches (their summaries and settlement outputs are shipped), and the campaign plan of
route 2 (its reader-relevant content — seed rule, per-wave shots, retry/make-up
rules, stop conditions — is in `data/route2/README.md`, Sec. 1).

## Integrity

- `data/MANIFEST.sha256` lists the sha256 of every file under `data/`; the route-2 package
  carries its own `data/route2/MANIFEST.sha256`.
- `_MANIFEST_parts_v1.tsv` in the record gives the sha256 of every route-2 part and of the
  merged tar.
