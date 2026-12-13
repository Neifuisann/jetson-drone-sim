# Recordings and flight logs on another machine

The data is git-ignored and too big for git: about 20 GB on 2026-12-13 (`data_bench/` 15 GB,
`logs/` sim ulogs 2.1 GB, real flight logs `~/Documents/log_bay` 2.6 GB). GitHub rejects files
over 100 MB and pushes over 2 GB, so it lives as assets of the release `data-bench` on
`origin` (private). Each entry is one `.tar.zst`, split into `.partNN` pieces of 1900 MB when
larger; `SHA256SUMS` lists every asset.

**What is up (2026-12-13): the real flight ulogs only**, about 1.4 GB (580 MB compressed): `data_bench__fclog`
(33 Kakute ulogs, log67-log148, 784 MB) and `log_bay` (the `*.ulg` of `~/Documents/log_bay`,
640 MB, no SD card image). The bags (`rec_*`, `flight_2026*`, `belly`) stay on the laptop; upload
one with `scripts/data_upload.sh <entry>` when a cloud task needs it.

## On the cloud machine

Needs `gh` signed in to the repo (or `GH_TOKEN` set) and `zstd`.

```bash
scripts/data_fetch.sh --list                              # what is there, sizes
scripts/data_fetch.sh fclog log_bay                       # real flight ulogs -> data_bench/fclog, ./log_bay
scripts/data_fetch.sh --all                               # everything on the release
```

`data_bench/<entry>` unpacks into `data_bench/`, `logs` into `logs/`, `log_bay` into `./log_bay`
(on the laptop it is `~/Documents/log_bay`; pass that path where a doc names it). Fetch only what
the task needs: `rec_20261204_131232` alone is 5 GB.

## On the laptop, after new recordings

```bash
scripts/data_upload.sh --flights          # fclog + log_bay ulogs (re-run after new flights: see below)
scripts/data_upload.sh flight_20261214_x  # one data_bench entry
scripts/data_upload.sh --all              # every entry, ~20 GB
```

It skips assets already uploaded, so re-run it after an interruption. An entry whose upload broke
half way through its parts is also skipped: delete its parts on the release page first. It stages
one entry at a time in `/tmp` (the laptop disk had 17 GB free on 2026-12-13). A changed entry keeps
its old asset: delete the asset on the release, then upload again.
