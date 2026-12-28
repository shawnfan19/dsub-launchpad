# dsub_launchpad

Submit **Delphi** jobs to the **All of Us** Researcher Workbench (Google Batch via
`dsub`) with the **same CLI as the SLURM [`launchpad`](https://github.com/) `submit`
tool**, so the same muscle memory works on both platforms.

Sibling to `slurm_submit` — *not* a refactor of it. The SLURM tool is untouched.

```
dsubmit <script + args...> -- <launcher cfg...>
```

Everything before `--` is the script and its args (run as `python <that> $OVERRIDE`
inside the container); everything after `--` is OmegaConf dotlist config merged over
`DsubConfig` (with `config=file.yaml` for a config file).

## Why `dsub050` and the rest of the AoU plumbing

This wraps the AoU dsub workflow documented in the Delphi repo at
`installation/containers/dsub/README.md`. In particular it always uses the pinned
**`dsub050`** (0.5.0 — the Workbench default 0.5.2 fails every GPU job with exit 125
and no log), routes images through the `$ARTIFACT_REGISTRY_DOCKER_REPO` proxy, and
bakes the mandatory `--project / --user-project / --service-account / --network /
--subnetwork / --use-private-address` flags from your environment.

## Install

**On the Workbench.** A new Jupyter app starts with a blank disk (pip/pipx installs and
`~/.bashrc` don't survive app deletion), but workspace Git repositories are cloned into
`~/repos` of every app created after you attach them. So:

1. **Once per workspace:** attach this repo (and `delphi`) under *Apps → Git repositories*.
2. **Once per new app:**
   ```bash
   bash ~/repos/dsub-launchpad/workbench-setup.sh
   ```
   It pipx-installs the pinned `dsub050`/`dstat050`/`ddel050` (see *Why `dsub050`* above),
   patches its deleted helper-image pin (unpatched, every job dies in ~40s with no logs),
   editable-installs every Python package in `~/repos` (this one included), and adds
   `alias submit=dsubmit` to `~/.bashrc` so you type `submit`, same as SLURM. Safe to re-run.

`.env` is gitignored, so it is not in the clone; restore it yourself (e.g. from the
workspace bucket — which your collaborators can read, so mind the wandb key).

**On the SLURM cluster** (for `--dry` debugging only; coexists with the SLURM `submit`):
```bash
pip install -e /hps/software/users/birney/sfan/dsub_launchpad
```

## Same syntax across platforms

```bash
# cluster (SLURM)
submit apps/train-delphi-m4.py batch_size=128 -- time=5 memory=64  gpu_num=1 sweep.lr=lrs.yaml
# Workbench (dsub)   ← after `source .env`
submit apps/train-delphi-m4.py batch_size=128 -- time=5 gpu_num=1 sweep.lr=lrs.yaml
```
The only divergence is `memory=` → `machine_type=` (GCP predefined machine types couple
RAM:vCPU, so you pick a shape rather than a number). You rarely need it: `machine_type`
defaults to auto, derived from `gpu_type`+`gpu_num`, because GCP ties the two together —
`t4`/`v100` need the `n1` family, `a100` needs `a2-*`, `l4` needs `g2-*`, and on `a2`/`g2`
the machine type *is* the GPU count. `time`, `gpu`/`gpu_num`/`gpu_type`, `sweep.*`,
`overrides=`, `dry`, `job_name` are identical.

## Verify GCS access first (once per workspace)

Before trusting the launcher, prove the container can actually read/write `gs://` as your
pet service account. See `examples/verify-gcs.sh` for the one-shot job (submit it directly,
not via `dsubmit`). `VERIFY OK` ⇒ you're good. A READ/WRITE failure is an IAM grant on the
data/checkpoint bucket, not a launcher problem.

## How it works

- **Fan-out:** `sweep.<flag>=values.yaml|[inline,list]` and `overrides=file.yaml` (a list,
  or a dict of lists) are combined by `itertools.product` into **N independent `dsub050`
  jobs**. dsub has no positional passthrough, so each combo is injected as
  `--env OVERRIDE="k=v ..."` and the job runs `python <script> $OVERRIDE`.
- **I/O is fully GCS-native** (no `--input`/`--output` staging): every var declared in
  your `.env` is forwarded into the container via `--env` at its effective shell value
  (the file's own keys only — never the whole process environment), plus generic
  plumbing (`WANDB_MODE`, `PYTHONUNBUFFERED`). The launcher is payload-agnostic: job
  vars (`DELPHI_*`, ...) live in the `.env`, not in launcher flags. Reads come straight from
  `gs://` (AoU readers are cloudpathlib-native); checkpoints **and** training logs
  (wandb/tb) write straight to `gs://` from inside Delphi (`delphi/log.py`), so there is
  nothing to delocalize after the run.
- **`.env` defaults:** values are read from `.env` (default `./.env` then
  `~/repos/delphi/.env`, override with `env_file=`) using the same `setdefault` semantics
  as `delphi.env.load_env_file`, so it doesn't depend on your shell having sourced it.
- **Image / hash:** `image_repo:tag` (default `shawnclarkefan/delphi:latest`) is resolved
  to an immutable `@sha256` digest via the Docker Hub API at submit time
  (`resolve_digest=true`) — always-newest *and* reproducible / proxy-cache-safe. `image=`
  bypasses with an explicit ref. An empty tag is rejected (the bug that produces exit 125).
- **wandb / tensorboard:** Batch VMs have no internet, so `WANDB_MODE=offline` (+
  `WANDB_DIR=/tmp/wandb`) is injected. Delphi's logging backend (`delphi/log.py`
  `Logger.flush_to_gcs`) uploads to gs:// at the checkpoint cadence — mid-run and
  crash-safe: TB to `gs://$DELPHI_CKPT_DIR/<ckpt_dir>/tb/<run>/` (group-level, so
  `tensorboard --logdir <ckpt_dir>/tb` compares every run in the group), and the wandb
  offline dir to a single `gs://$DELPHI_CKPT_DIR/wandb/<offline-run>/` (wandb groups by
  project/name in its UI, so the on-disk location is just for bulk sync). The launcher no
  longer uploads after the run (it used to push the wandb dir on clean exit).
- **Logs:** `--logging` defaults to `gs://$GCP_BUCKET/logs` (override with `logging=`).
- **After submit:** fire-and-forget (no `--wait`); prints each job-id and a ready-to-paste
  monitor command. Check status with **`dqueue`** — a thin `dstat050` wrapper with the
  invariant AoU flags baked in (no args = a `squeue`-like table of your RUNNING jobs:
  JOB ID / NAME / STATUS / AGE; `dqueue failed` = only the jobs that failed; `dqueue all` =
  every status; `dqueue JOB_ID ...` = `--full` detail). When history gets long, trim the
  view: a bare number caps to the newest N (`dqueue all 20`) and `age=DUR` limits by recency
  (`dqueue failed age=1d`). `dqueue` applies status and age itself, because dsub 0.5.0
  ignores both on google-batch. See a job's output with **`dpeek JOB_ID`** — `gsutil cat` of its stdout log
  (`dpeek JOB_ID err|log` for stderr/combined; pipe to `tail`/`grep`). Or `wait=true` for a
  single blocking debug job.
- **RUNNING but no logs:** `dqueue` also shows RUNNING for a job that still waits for quota
  or a VM. **`dinfo JOB_ID`** prints Batch's own state (QUEUED / SCHEDULED / RUNNING), the
  machine, and the events in time order, which name the cause ("inadequate quotas",
  "STOCKOUT").
- **Killing jobs:** **`dkill JOB_ID ...`** (~ `scancel`). `dkill name=SUBSTR` kills every
  running job whose name matches and `dkill all` kills all of yours; both print the table
  first and prompt, since a sweep's GPU-hours can hide behind one substring. It calls the
  Batch API directly instead of `ddel050`, which waits for every VM to be torn down: `dkill`
  returns once Batch has accepted the deletes, so a job can stay RUNNING in `dqueue` for a
  while. It *deletes* the Batch job, so the job then disappears from `dqueue all` rather than
  showing as CANCELED. The GCS logs survive, so `dpeek JOB_ID` still works afterwards.
- **Clearing old jobs:** **`dclear older=7d`** deletes the Batch records of finished jobs
  submitted more than 7 days ago (`30m`, `12h`, `7d`, `1w`), never a running one; it prints
  the table and prompts first. Batch keeps no copy, so `dinfo` and `dqueue JOB_ID` stop
  working for them; logs and outputs in the bucket stay. Google documents an automatic
  clean-up after 60 days, but 113-day-old jobs were still listed on 2026-12-28.

## Dry run

`dry=true` prints the generated job script and the exact `dsub050` command(s) without
submitting (and tolerates a machine without the AoU env, for debugging on the cluster):

```bash
dsubmit apps/train-delphi-m4.py -- dry=true gpu_num=2 sweep.lr='[1e-3,1e-4]'   # → n1-standard-16
```

It's also the cheapest way to check what a GPU request resolves to before you queue it:

```bash
dsubmit train.py -- dry=true gpu_type=a100 gpu_num=2   # → machine:a2-highgpu-2g
dsubmit train.py -- dry=true gpu_type=a100 gpu_num=3   # → fails locally: valid gpu_num [1, 2, 4, 8, 16]
```

## Config reference (`DsubConfig`)

| Field | Default | Meaning |
|---|---|---|
| `time` | `0` (uncapped) | walltime hours → `--timeout`; **default omits it** (run to completion, dsub ~7-day cap). Set e.g. `time=24` to cap. |
| `gpu` / `gpu_num` / `gpu_type` | `true` / `1` / `t4` | `--accelerator-*`; `gpu_num>1` → `torchrun`. `gpu_type` ∈ `t4`, `v100`, `a100`, `a100-80gb`, `l4` |
| `machine_type` | auto | `--machine-type`, derived from `gpu_type`+`gpu_num` (see `GPUS` in `cli.py`); set it to override. A `gpu_num` with no matching GCP shape fails locally |
| `boot_disk_size` | `80` | GB; must fit the CUDA image + cloudpathlib cache |
| `image_repo` / `tag` / `resolve_digest` / `image` | `shawnclarkefan/delphi` / `latest` / `true` / – | image + digest pinning |
| `job_name` | script stem | `--name` |
| `overrides` / `sweep.*` | – | fan-out axes |
| `project` / `service_account` / `logging` | from env/`.env` | identity + log path (machinery vars; job vars are forwarded from `.env`, not flags) |
| `wandb_mode` | `offline` | `--env WANDB_MODE` |
| `wait` | `false` | block on the job (debug) |
| `dry` | `false` | print, don't submit |
| `env_file` | `./.env`, `~/repos/delphi/.env` | where to read defaults |
