# Recordings and flight logs on another machine

The data is git-ignored and too big for git: about 20 GB on 2026-12-13 (`data_bench/` 15 GB,
`logs/` sim ulogs 2.1 GB, real flight logs `~/Documents/log_bay` 2.6 GB). GitHub rejects files
over 100 MB and pushes over 2 GB, so it lives as assets of the release `data-bench` on
`origin` (private). Each entry is one `.tar.zst`, split into `.partNN` pieces of 1900 MB when
larger; `SHA256SUMS` lists every asset.

## On the cloud machine

Needs `gh` signed in to the repo (or `GH_TOKEN` set) and `zstd`.

```bash
scripts/data_fetch.sh --list                              # what is there, sizes
scripts/data_fetch.sh flight_20261212_1831 flight_20261212_2000 fclog
scripts/data_fetch.sh log_bay                             # real flight ulogs -> ./log_bay
scripts/data_fetch.sh --all                               # all ~20 GB
```

`data_bench/<entry>` unpacks into `data_bench/`, `logs` into `logs/`, `log_bay` into `./log_bay`
(on the laptop it is `~/Documents/log_bay`; pass that path where a doc names it). Fetch only what
the task needs: `rec_20261204_131232` alone is 5 GB.

## On the laptop, after new recordings

```bash
scripts/data_upload.sh                    # uploads every entry not yet on the release
scripts/data_upload.sh flight_20261214_x  # one data_bench entry
```

It skips assets already uploaded, so re-run it after an interruption. An entry whose upload broke
half way through its parts is also skipped: delete its parts on the release page first. It stages
one entry at a time in `/tmp` (the laptop disk had 17 GB free on 2026-12-13). A changed entry keeps
its old asset: delete the asset on the release, then upload again.
