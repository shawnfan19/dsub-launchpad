"""dsub_launchpad — submit Delphi jobs to AoU Google Batch via dsub.

Mirrors the `slurm_submit` (`submit`) CLI so the same muscle memory works on both
platforms:

    dsubmit <script + args...> -- <launcher cfg...>

Everything before ``--`` is the script and its args (run as ``python <that> $OVERRIDE``
inside the container); everything after ``--`` is OmegaConf dotlist config merged over
:class:`DsubConfig` (with ``config=file.yaml`` for a config file).

Sweeps fan out into N independent ``dsub050`` jobs, one per ``itertools.product`` combo;
each combo is injected as ``--env OVERRIDE="k=v ..."`` (dsub has no positional passthrough).
"""

import itertools
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import yaml
from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError

# gpu_type -> (dsub --accelerator-type value, {gpu count: machine type}).
# GCP couples the GPU to the machine type, in two different ways:
#   t4/v100 attach to n1-*, capped per GPU count (1 V100 caps at 12 vCPU, so the
#     ladder grows WITH the count -- n1-standard-16 is illegal with a single V100);
#   a100/l4 live on a2-*/g2-*, where the count is FIXED by the machine type.
# A count absent below does not exist in GCP (there is no a2-highgpu-3g).
# AoU's default-quota GPU is t4; a100 needs approved A100 quota in the workspace.
GPUS = {
    "t4": (
        "nvidia-tesla-t4",
        {1: "n1-standard-8", 2: "n1-standard-16", 4: "n1-standard-32"},
    ),
    "v100": (
        "nvidia-tesla-v100",
        {
            1: "n1-standard-8",
            2: "n1-standard-16",
            4: "n1-standard-32",
            8: "n1-standard-64",
        },
    ),
    "a100": (
        "nvidia-tesla-a100",
        {
            1: "a2-highgpu-1g",
            2: "a2-highgpu-2g",
            4: "a2-highgpu-4g",
            8: "a2-highgpu-8g",
            16: "a2-megagpu-16g",
        },
    ),
    "a100-80gb": (
        "nvidia-a100-80gb",  # note: no "-tesla-"; only us-central1-a/-c carry A2 Ultra
        {
            1: "a2-ultragpu-1g",
            2: "a2-ultragpu-2g",
            4: "a2-ultragpu-4g",
            8: "a2-ultragpu-8g",
        },
    ),
    "l4": (
        "nvidia-l4",
        {
            1: "g2-standard-8",  # -4 is also legal but halves the vCPU baseline
            2: "g2-standard-24",
            4: "g2-standard-48",
            8: "g2-standard-96",
        },
    ),
}
CPU_MACHINE_TYPE = "n1-standard-8"  # gpu=false / gpu_num=0
# ponytail: one ladder (n1-standard, 3.75 GB/vCPU) — cpu_num=/memory= pick the smallest
# size that fits both; use machine_type= for highmem/custom shapes if that ever hurts.
N1_STANDARD_VCPUS = (1, 2, 4, 8, 16, 32, 64, 96)
N1_GB_PER_VCPU = 3.75


@dataclass
class DsubConfig:
    # --- shared with slurm_submit RunConfig (same names => same syntax) ---
    dry: bool = False
    script_with_args: str = "apps/train-delphi-m4.py"
    overrides: Optional[str] = None
    time: float = 0.0  # walltime hours -> --timeout; 0 = uncapped (run to completion)
    job_name: Optional[str] = None  # -> --name (default: script stem)
    gpu: bool = True
    gpu_num: int = 1  # -> --accelerator-count (and torchrun --nproc-per-node if >1)
    gpu_type: str = "t4"  # -> --accelerator-type

    # --- dsub / AoU specific ---
    machine_type: Optional[str] = None  # None -> derived from gpu_type+gpu_num (GPUS)
    # CPU jobs only -> smallest n1-standard-* satisfying both (vCPU = hyperthread;
    # the container sees the whole VM, so os.cpu_count() == cpu_num)
    cpu_num: Optional[int] = None  # vCPUs
    memory: Optional[float] = None  # GB
    boot_disk_size: int = 80  # GB; must fit the CUDA image + cloudpathlib cache
    regions: str = "us-central1"
    wait: bool = False  # block until the (single) job finishes; for debugging

    # image + tag->digest resolution
    image: Optional[str] = (
        None  # explicit ref (repo:tag or repo@sha256); bypasses below
    )
    image_repo: str = "shawnclarkefan/delphi"
    tag: str = "latest"
    resolve_digest: bool = (
        True  # resolve repo:tag -> repo@sha256 (reproducible, cache-safe)
    )

    # GCS paths / identity (default from environment / .env, all overridable)
    project: Optional[str] = None  # default $GOOGLE_CLOUD_PROJECT
    service_account: Optional[str] = None  # default $GOOGLE_SERVICE_ACCOUNT_EMAIL
    logging: Optional[str] = None  # default gs://$GCP_BUCKET/logs
    wandb_mode: str = "offline"  # -> --env WANDB_MODE (Batch VMs have no internet)

    # AoU plumbing (constant per workspace; rarely overridden)
    network: str = "global/networks/network"
    subnetwork: str = "regions/us-central1/subnetworks/subnetwork"
    dsub_bin: str = "dsub050"  # the pinned 0.5.0; 0.5.2 breaks GPU jobs
    env_file: Optional[str] = None  # .env to read for defaults (acquisition mode B)


# --------------------------------------------------------------------------- #
# .env loading (acquisition mode B: don't depend on the submitter's shell)
# --------------------------------------------------------------------------- #
def load_env_file(env_file: Optional[str]) -> tuple[Optional[Path], list[str]]:
    """Populate os.environ from a .env, mirroring delphi.env.load_env_file semantics.

    os.environ wins on conflict (setdefault). Returns (file used or None, keys
    declared in that file). The key list drives which vars get forwarded into the
    container (see build_env_pairs): we forward the file's OWN keys, never the whole
    process environment, which holds PATH/HOME/... that would clobber the image.
    """
    if env_file:
        candidates = [Path(env_file).expanduser()]
    else:
        candidates = [Path.cwd() / ".env", Path.home() / "repos" / "delphi" / ".env"]
    for path in candidates:
        if not path.is_file():
            continue
        keys = []
        for raw in path.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
                value = value[1:-1]
            os.environ.setdefault(key, value)
            keys.append(key)
        return path, keys
    return None, []


# --------------------------------------------------------------------------- #
# image / digest resolution
# --------------------------------------------------------------------------- #
def dockerhub_digest(repo: str, tag: str) -> str:
    """Resolve a Docker Hub tag to its immutable @sha256 digest (public repos)."""
    url = f"https://hub.docker.com/v2/repositories/{repo}/tags/{tag}"
    try:
        with urllib.request.urlopen(url, timeout=20) as resp:
            data = json.load(resp)
    except Exception as e:  # noqa: BLE001 - surface a clear, actionable message
        raise RuntimeError(
            f"could not query Docker Hub for {repo}:{tag} ({e}). "
            "Repo private, tag missing, or no network?"
        )
    digest = data.get("digest")
    if not digest:
        raise RuntimeError(f"no digest for {repo}:{tag} (private repo or missing tag?)")
    return digest


def resolve_image(cfg: DsubConfig, dry: bool) -> str:
    """Build the fully-qualified --image ref, routed through the AoU proxy.

    With resolve_digest, the tag is pinned to an immutable @sha256 at submit time
    (always-newest + reproducible + proxy-cache-safe). We resolve in dry mode too
    so the printed command shows the real digest; if Docker Hub is unreachable, a
    real submit hard-fails (never silently ships a mutable tag) while --dry falls
    back to :tag with a note.
    """
    proxy = os.environ.get("ARTIFACT_REGISTRY_DOCKER_REPO")
    if not proxy:
        if not dry:
            raise SystemExit(
                "ARTIFACT_REGISTRY_DOCKER_REPO is not set — run inside the AoU Workbench."
            )
        proxy = (
            "${ARTIFACT_REGISTRY_DOCKER_REPO}"  # placeholder so --dry stays readable
        )

    if cfg.image:
        ref = cfg.image
    elif not cfg.tag:
        raise SystemExit(
            "empty image tag — set tag= or image= (this is the empty-tag bug)"
        )
    elif cfg.resolve_digest:
        try:
            ref = f"{cfg.image_repo}@{dockerhub_digest(cfg.image_repo, cfg.tag)}"
        except RuntimeError as e:
            if not dry:
                raise SystemExit(str(e))
            print(f"[dry] {e}")
            print(f"[dry] showing :{cfg.tag} (a real submit resolves it to @sha256)")
            ref = f"{cfg.image_repo}:{cfg.tag}"
    else:
        ref = f"{cfg.image_repo}:{cfg.tag}"

    return ref if ref.startswith(proxy) else f"{proxy}/{ref}"


# --------------------------------------------------------------------------- #
# sweep / override axes (copied semantics from slurm_submit)
# --------------------------------------------------------------------------- #
def flatten_sweep(node: dict, prefix: str = "") -> dict:
    flat = {}
    for k, v in node.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            flat.update(flatten_sweep(v, key))
        else:
            flat[key] = v
    return flat


def parse_sweep(flag: str, source) -> list[str]:
    if isinstance(source, str):
        with open(source, "r") as f:
            values = yaml.safe_load(f)
    elif isinstance(source, list):
        values = source
    else:
        raise ValueError(
            f"sweep.{flag} must be a YAML file path or an inline list, got: {source!r}"
        )
    if not isinstance(values, list) or len(values) == 0:
        raise ValueError(f"sweep values for '{flag}' must be a non-empty list")
    return [f"{flag}={'null' if v is None else v}" for v in values]


def build_axes(cfg: DsubConfig, sweeps: dict) -> list[str]:
    """Return the list of combined override strings (one per product combo)."""
    overrides = []
    if cfg.overrides is not None:
        with open(cfg.overrides, "r") as f:
            overrides = yaml.safe_load(f) or []

    axes = []
    if overrides:
        if isinstance(overrides, list):
            axes.append(overrides)
        elif isinstance(overrides, dict):
            for k, vs in overrides.items():
                if not isinstance(vs, list) or len(vs) == 0:
                    raise ValueError(
                        f"override values for '{k}' must be a non-empty list"
                    )
                axes.append([f"{k}={'null' if v is None else v}" for v in vs])
        else:
            raise ValueError(
                f"overrides file must be a list or dict, got {type(overrides)}"
            )

    for flag, source in sweeps.items():
        axes.append(parse_sweep(flag, source))

    if not axes:
        return [""]
    return [" ".join(str(t) for t in combo) for combo in itertools.product(*axes)]


# --------------------------------------------------------------------------- #
# command + script construction
# --------------------------------------------------------------------------- #
def sanitize_name(name: str) -> str:
    name = re.sub(r"[^a-z0-9-]", "-", name.lower()).strip("-") or "job"
    if not name[0].isalpha():
        name = "j-" + name
    return name[:50]


def parse_timeout(time_in_hours: float) -> str:
    return f"{int(round(time_in_hours * 3600))}s"


def build_job_script(cfg: DsubConfig, script_tokens: list[str]) -> str:
    """One script reused across all combos; per-combo args arrive via $OVERRIDE.

    Script-side tokens are shell-quoted so spaces/$VAR/$(...) etc. reach python
    literally; $OVERRIDE is intentionally left UNQUOTED so a multi-token sweep
    override word-splits into separate argv (the dsub analog of `sbatch "$@"`).
    """
    quoted = " ".join(shlex.quote(t) for t in script_tokens)
    launcher = (
        f"torchrun --standalone --nproc-per-node={cfg.gpu_num}"
        if cfg.gpu and cfg.gpu_num > 1
        else "python"
    )
    lines = [
        "#!/bin/bash",
        "set -e",
        "source /entrypoint.sh",  # cd /workspace/Delphi + GPU detect (no .env in container)
        f"{launcher} {quoted} ${{OVERRIDE:-}}",  # OVERRIDE unset (no sweep) -> empty
    ]
    # No post-run upload here: Delphi writes its own artifacts to gs:// *during*
    # the run -- checkpoints via the Checkpointer, and the logging backend
    # (delphi/log.py Logger.flush_to_gcs) pushes its wandb/tb run dir at the
    # checkpoint cadence (mid-run + crash-safe). A trailing snippet would only
    # fire on clean exit, so it has nothing left to do.
    return "\n".join(lines) + "\n"


def build_env_pairs(cfg: DsubConfig, project, env_keys=()) -> list[tuple[str, str]]:
    """Container env = every var the submitter's .env declares, at its EFFECTIVE
    value (os.environ; shell wins over the file) — never the whole process
    environment, which holds PATH/HOME/... that would clobber the image. The
    launcher is payload-agnostic: job vars (DELPHI_*, ...) belong in the .env;
    it owns only the resolved project and generic plumbing (wandb, buffering)."""
    pairs = {k: os.environ.get(k, "") for k in env_keys}
    pairs["GOOGLE_CLOUD_PROJECT"] = project
    # unbuffered stdout: training prints land in the gs:// log on dsub's
    # periodic --log-interval copies instead of waiting for the ~8 KB block
    # buffer (or process exit) to flush. stderr is already line-buffered.
    pairs["PYTHONUNBUFFERED"] = "1"
    if cfg.wandb_mode:
        pairs["WANDB_MODE"] = cfg.wandb_mode
        if cfg.wandb_mode == "offline":
            pairs["WANDB_DIR"] = "/tmp/wandb"
    return [(k, v) for k, v in pairs.items() if v]


def resolve_machine_type(cfg: DsubConfig) -> str:
    """machine_type=None -> derive it from gpu_type+gpu_num, else pass yours through.
    cpu_num=N / memory=GB (CPU jobs only) -> smallest n1-standard-* satisfying both.

    Batch rejects a mismatched pair server-side (n1-standard-8 + a100 is a 400), so
    deriving is the only way `gpu_type=a100` can work without also knowing GCP's
    machine-type ladder. An explicit machine_type is never second-guessed.
    """
    if cfg.gpu and cfg.gpu_num > 0 and cfg.gpu_type not in GPUS:
        raise SystemExit(f"unknown gpu_type={cfg.gpu_type!r}; known: {sorted(GPUS)}")
    if cfg.cpu_num is not None or cfg.memory is not None:
        if cfg.gpu and cfg.gpu_num > 0:
            raise SystemExit(
                "cpu_num=/memory= are not yet supported for GPU jobs (both are fixed by "
                "the GPU machine type); drop them or set gpu=false"
            )
        if cfg.machine_type:
            raise SystemExit("set either cpu_num=/memory= or machine_type=, not both")
        for n in N1_STANDARD_VCPUS:
            if n >= (cfg.cpu_num or 0) and n * N1_GB_PER_VCPU >= (cfg.memory or 0):
                return f"n1-standard-{n}"
        raise SystemExit(
            f"cpu_num={cfg.cpu_num} memory={cfg.memory} exceeds n1-standard-96 "
            f"(96 vCPU / {96 * N1_GB_PER_VCPU:g} GB); set machine_type= yourself"
        )
    if cfg.machine_type:
        return cfg.machine_type
    if not (cfg.gpu and cfg.gpu_num > 0):
        return CPU_MACHINE_TYPE
    machines = GPUS[cfg.gpu_type][1]
    if cfg.gpu_num not in machines:
        raise SystemExit(
            f"gpu_type={cfg.gpu_type} has no {cfg.gpu_num}-GPU machine type on GCP; "
            f"valid gpu_num: {sorted(machines)} (or set machine_type= yourself)"
        )
    return machines[cfg.gpu_num]


def build_dsub_command(
    cfg: DsubConfig,
    image: str,
    logging_path: str,
    project: str,
    service_account: str,
    env_pairs: list[tuple[str, str]],
    script_path: str,
) -> list[str]:
    cmd = [
        cfg.dsub_bin,
        "--provider",
        "google-batch",
        "--project",
        project,
        "--user-project",
        project,
        "--regions",
        cfg.regions,
        "--service-account",
        service_account,
        "--network",
        cfg.network,
        "--subnetwork",
        cfg.subnetwork,
        "--use-private-address",
        "--machine-type",
        cfg.machine_type,
        "--boot-disk-size",
        str(cfg.boot_disk_size),
        "--image",
        image,
        "--logging",
        logging_path,
    ]
    # time<=0 omits --timeout -> the job runs to completion (dsub default cap
    # ~7 days, plus AoU Batch quota). Set a generous time= for long training.
    if cfg.time and cfg.time > 0:
        cmd += ["--timeout", parse_timeout(cfg.time)]
    if cfg.job_name:
        cmd += ["--name", sanitize_name(cfg.job_name)]
    if cfg.gpu and cfg.gpu_num > 0:
        # Keep both flags even on a2-*/g2-*, where the machine type already implies
        # the GPU count: --accelerator-type is the ONLY thing that flips Batch's
        # installGpuDrivers (dsub 0.5.0 google_batch.py:761), so dropping it as
        # "redundant" yields a GPU VM with no NVIDIA driver. Verified against the
        # emitted proto -- Batch accepts a spec that matches the machine type.
        cmd += [
            "--accelerator-type",
            GPUS[cfg.gpu_type][0],
            "--accelerator-count",
            str(cfg.gpu_num),
        ]
    for key, value in env_pairs:
        cmd += ["--env", f"{key}={value}"]
    if cfg.wait:
        cmd += ["--wait"]
    cmd += ["--script", script_path]
    return cmd


def resolve_service_account(cfg: DsubConfig, dry: bool) -> str:
    if cfg.service_account:
        return cfg.service_account
    sa = os.environ.get("GOOGLE_SERVICE_ACCOUNT_EMAIL")
    if sa:
        return sa
    try:
        sa = subprocess.run(
            ["gcloud", "config", "get-value", "account"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        sa = ""
    if not sa and not dry:
        raise SystemExit(
            "no service account: set service_account=, $GOOGLE_SERVICE_ACCOUNT_EMAIL, "
            "or `gcloud config set account`."
        )
    return sa or "${GOOGLE_SERVICE_ACCOUNT_EMAIL}"


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    argv = sys.argv[1:]
    if "--" in argv:
        i = argv.index("--")
        script_args, launcher_args = argv[:i], argv[i + 1 :]
    else:
        script_args, launcher_args = argv, []

    default_cfg = OmegaConf.structured(DsubConfig)
    cli_cfg = OmegaConf.from_cli(launcher_args)

    if hasattr(cli_cfg, "config"):
        file_cfg = OmegaConf.load(cli_cfg.config)
        del cli_cfg.config
    else:
        file_cfg = OmegaConf.create({})

    sweeps = {}
    if hasattr(cli_cfg, "sweep"):
        if not OmegaConf.is_dict(cli_cfg.sweep):
            raise ValueError(
                "sweep expects sweep.<flag>=<values.yaml|[inline,list]>, "
                "e.g. sweep.lr=lrs.yaml"
            )
        sweeps = flatten_sweep(OmegaConf.to_object(cli_cfg.sweep))  # type: ignore
        raw_keys = {
            a[len("sweep.") :].split("=", 1)[0]
            for a in launcher_args
            if a.startswith("sweep.") and "=" in a
        }
        lost = raw_keys - set(sweeps)
        if lost:
            raise ValueError(
                f"conflicting sweep flags {sorted(lost)}: a sweep key cannot also be a "
                "prefix of another sweep key"
            )
        del cli_cfg.sweep

    try:
        cfg: DsubConfig = OmegaConf.to_object(
            OmegaConf.merge(default_cfg, file_cfg, cli_cfg)  # type: ignore
        )
    except ConfigKeyError as e:
        raise SystemExit(
            f"unknown config key ({e}). Note: sweep.* and config= must be passed "
            "on the CLI, not inside a config=file.yaml."
        )

    # Script tokens: prefer the positional list (preserves arg boundaries for
    # shell-quoting); otherwise split the script_with_args config string.
    if script_args:
        script_tokens = list(script_args)
        cfg.script_with_args = " ".join(script_args)
    else:
        script_tokens = shlex.split(cfg.script_with_args)
    if not script_tokens:
        raise SystemExit(
            "no script to run — pass a script before `--`, or set script_with_args="
        )
    if not cfg.job_name:
        cfg.job_name = Path(script_tokens[0]).stem
    # Resolve before the summary/dry printout so both show the machine type Batch gets.
    cfg.machine_type = resolve_machine_type(cfg)

    # Acquisition mode B: load .env ourselves so we don't depend on the shell.
    used, env_keys = load_env_file(cfg.env_file)
    if used:
        print(f"loaded env defaults from {used}")

    # Machinery vars: what the LAUNCHER itself needs, each an explicit os.environ
    # read (cfg flag wins). Job vars (DELPHI_*, ...) are not resolved here — they
    # are forwarded wholesale from the .env by build_env_pairs.
    project = cfg.project or os.environ.get("GOOGLE_CLOUD_PROJECT")

    # Default logs to the workspace's single bucket ($GCP_BUCKET/logs, next to
    # its data/ and ckpt/ prefixes), overridable via logging=.
    gcp_bucket = os.environ.get("GCP_BUCKET")
    logging_path = cfg.logging or (f"gs://{gcp_bucket}/logs" if gcp_bucket else None)

    if not cfg.dry:
        missing = [
            n
            for n, v in [
                ("project/GOOGLE_CLOUD_PROJECT", project),
                ("logging/GCP_BUCKET", logging_path),
            ]
            if not v
        ]
        if missing:
            raise SystemExit(
                "missing required values: "
                + ", ".join(missing)
                + ". `source .env` or pass env_file=/the matching flags."
            )
    else:  # keep --dry readable on a machine without the AoU env
        project = project or "${GOOGLE_CLOUD_PROJECT}"
        logging_path = logging_path or "gs://${GCP_BUCKET}/logs"

    # Invariant: both branches above guarantee these are set (dry -> placeholders,
    # non-dry -> raised on any missing). Narrow for the type checker.
    assert project and logging_path

    image = resolve_image(cfg, cfg.dry)
    service_account = resolve_service_account(cfg, cfg.dry)
    env_base = build_env_pairs(cfg, project, env_keys)
    print("container env (forwarded .env + plumbing):")
    for k, v in env_base:
        print(f"  {k}={v}")
    combos = build_axes(cfg, sweeps)

    script_text = build_job_script(cfg, script_tokens)
    tmp_dir = "/dev/shm" if os.path.exists("/dev/shm") else "."
    fd, script_path = tempfile.mkstemp(
        prefix="dsub_", suffix=".sh", dir=tmp_dir, text=True
    )
    with os.fdopen(fd, "w") as f:
        f.write(script_text)
    os.chmod(script_path, 0o755)
    print(f"job script written to {script_path}:")
    print("  " + script_text.replace("\n", "\n  ").rstrip())

    summary = (
        f"[image:{image.rsplit('/', 1)[-1]} machine:{cfg.machine_type} "
        f"gpu:{cfg.gpu_type if cfg.gpu else 'none'}x{cfg.gpu_num if cfg.gpu else 0} "
        f"time:{f'{cfg.time}h' if cfg.time and cfg.time > 0 else 'uncapped'}]"
    )
    print(f"{summary} {len(combos)} job(s)")

    job_ids = []
    try:
        for combo in combos:
            env_pairs = env_base + ([("OVERRIDE", combo)] if combo else [])
            cmd = build_dsub_command(
                cfg,
                image,
                logging_path,
                project,
                service_account,
                env_pairs,
                script_path,
            )
            label = f"  override: {combo}" if combo else "  (no sweep)"
            print(label)
            if cfg.dry:
                print("  " + " ".join(shlex.quote(c) for c in cmd))
                continue
            result = subprocess.run(cmd, capture_output=True, text=True)
            sys.stdout.write(result.stdout)
            if result.returncode != 0:
                sys.stderr.write(result.stderr)
                raise SystemExit(f"dsub failed (exit {result.returncode})")
            for line in result.stdout.splitlines():
                if "Launched job-id:" in line:
                    job_ids.append(line.split(":", 1)[1].strip())
    finally:
        if cfg.dry:
            print(f"(dry) job script kept at {script_path}")
        else:
            os.unlink(script_path)

    if job_ids:
        ids = " ".join(f"'{j}'" for j in job_ids)
        print(f"\nlaunched {len(job_ids)} job(s). Monitor:")
        print(
            f"  dstat050 --provider google-batch --project {project} "
            f"--location {cfg.regions} --jobs {ids} --status '*'"
        )


# --------------------------------------------------------------------------- #
# dqueue: dstat050 wrapper (sibling console script, ~ SLURM squeue / scontrol)
# --------------------------------------------------------------------------- #
def _dstat_base(project: str, region: str, user: str, status: str) -> list[str]:
    """The invariant AoU dstat050 invocation, minus the per-mode tail."""
    # ponytail: region hardcoded to the AoU default (matches the launcher's
    # `regions` default); add a flag if you ever submit to another region.
    return [
        "dstat050",
        "--provider", "google-batch",
        "--project", project,
        "--location", region,
        "--users", user,
        "--status", status,
    ]


def _fmt_duration(secs: float) -> str:
    """Compact age like SLURM: 1d2h / 3h4m / 5m6s / 7s. Clamps negatives to 0s."""
    secs = max(0, int(secs))
    d, secs = divmod(secs, 86400)
    h, secs = divmod(secs, 3600)
    m, s = divmod(secs, 60)
    if d:
        return f"{d}d{h}h"
    if h:
        return f"{h}h{m}m"
    if m:
        return f"{m}m{s}s"
    return f"{s}s"


def _fmt_age(create_time: str) -> str:
    """age = now - create-time. dstat serializes naive local-tz timestamps
    (`%Y-%m-%d %H:%M:%S.%f`), so a naive datetime.now() diff is correct."""
    try:
        t = datetime.strptime(create_time, "%Y-%m-%d %H:%M:%S.%f")
    except (ValueError, TypeError):
        return "?"
    return _fmt_duration((datetime.now() - t).total_seconds())


def _render_status_table(tasks: list[dict]) -> str:
    """One row per dstat task -> aligned JOB ID / NAME / STATUS / AGE table.
    (dstat's own text table omits the job-id you need to act on a job.)"""
    cols = ["JOB ID", "NAME", "STATUS", "AGE"]
    rows = [
        [
            str(t.get("job-id", "")),
            str(t.get("job-name", "")),
            str(t.get("status", "")),
            _fmt_age(t.get("create-time", "")),
        ]
        for t in tasks
    ]
    widths = [
        max(len(cols[i]), *(len(r[i]) for r in rows)) if rows else len(cols[i])
        for i in range(len(cols))
    ]
    fmt = lambda cells: "  ".join(c.ljust(w) for c, w in zip(cells, widths))
    return "\n".join([fmt(cols)] + [fmt(r) for r in rows])


def _parse_duration(text: str) -> timedelta:
    """`30m`, `12h`, `7d`, `1w` -> timedelta (the units dstat takes)."""
    units = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days", "w": "weeks"}
    match = re.fullmatch(r"(\d+)([smhdw])", text)
    if not match:
        raise SystemExit(f"bad duration {text!r}: use a number and s, m, h, d or w, e.g. 7d")
    return timedelta(**{units[match[2]]: int(match[1])})


def _list_jobs(
    project: str, user: str, status: str, age: Optional[str] = None
) -> list[dict]:
    """Your jobs, newest first, as dstat task dicts (job-id/job-name/status/create-time):
    those with this status ("*" = any), created within the last `age`.

    dsub 0.5.0 ignores dstat's --status and --age on google-batch and returns every job
    Batch still has, so both are applied here.
    """
    oldest = None if age is None else datetime.now() - _parse_duration(age)
    # job-id/status/create-time only exist under --full
    cmd = _dstat_base(project, "us-central1", user, status) + ["--full", "--format", "json"]
    print("+ " + " ".join(shlex.quote(c) for c in cmd), file=sys.stderr)
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        raise SystemExit(f"{cmd[0]} not found on PATH — is dsub050 installed?")
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        raise SystemExit(result.returncode)
    tasks = json.loads(result.stdout or "[]")
    if status != "*":
        tasks = [t for t in tasks if t["status"] == status]
    if oldest is not None:  # create-time is naive local time, as in _fmt_age
        tasks = [t for t in tasks if datetime.fromisoformat(t["create-time"]) >= oldest]
    return tasks


def dqueue():
    """`dqueue [JOB_ID ... | all | failed] [N] [age=DUR]` -- dstat050 for AoU Batch.

    - no args   -> table of your RUNNING jobs (JOB ID / NAME / STATUS / AGE), ~ squeue
    - `all`     -> same table, every status (history)
    - `failed`  -> same table, only jobs that failed, e.g. `dqueue failed age=1d`
    - `N`       -> cap to the N newest, e.g. `dqueue all 20`
    - `age=DUR` -> only jobs newer than DUR (30m, 12h, 7d, 1w)
    - JOB_ID..  -> those jobs in --full detail, ~ scontrol show job
    """
    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not project:
        raise SystemExit(
            "GOOGLE_CLOUD_PROJECT unset — run on the AoU Workbench (or `source .env`)."
        )
    user = os.environ.get("USER", "jupyter")

    # Pull the table knobs out of argv: a dsub job-id is never all-digits, so a
    # bare integer is unambiguously the top-N limit; age= mirrors the launcher's k=v.
    limit = age = None
    rest = []
    for a in sys.argv[1:]:
        if a.isdigit():
            limit = int(a)
        elif a.startswith("age="):
            age = a[len("age=") :]
        else:
            rest.append(a)
    ALL = ("all", "-a", "--all")
    ids = [a for a in rest if a not in ALL and a != "failed"]

    # Detail view: explicit job ids -> --full YAML, streamed (status=* so it
    # finds the job whatever state it's in). Mirrors dsubmit's monitor line.
    if ids:
        cmd = _dstat_base(project, "us-central1", user, "*") + ["--jobs", *ids, "--full"]
        print("+ " + " ".join(shlex.quote(c) for c in cmd), file=sys.stderr)
        try:
            os.execvp(cmd[0], cmd)  # replace process: stream output, propagate exit
        except FileNotFoundError:
            raise SystemExit(f"{cmd[0]} not found on PATH — is dsub050 installed?")

    # Table view
    if "failed" in rest:
        status, nothing = "FAILURE", "no failed jobs"
    elif any(a in ALL for a in rest):
        status, nothing = "*", "no jobs"
    else:
        status, nothing = "RUNNING", "no running jobs"
    tasks = _list_jobs(project, user, status, age)
    if not tasks:
        print(nothing)
        return
    print(_render_status_table(tasks[:limit]))
    if limit is not None and len(tasks) > limit:  # don't let a cap silently hide jobs
        print(f"(newest {limit} of {len(tasks)})", file=sys.stderr)


# --------------------------------------------------------------------------- #
# dinfo: what Batch itself says about a job (dstat calls a queued job RUNNING)
# --------------------------------------------------------------------------- #
def _render_batch_job(job: dict) -> str:
    """`gcloud batch jobs describe` JSON -> state, machine, events in time order."""
    status = job["status"]
    ran = _fmt_duration(float(status.get("runDuration", "0s").rstrip("s")))
    lines = [f"{status['state']}, run time {ran}"]
    for instance in job.get("allocationPolicy", {}).get("instances", []):
        policy = instance.get("policy", {})
        gpus = [f"{a['count']} x {a['type']}" for a in policy.get("accelerators", [])]
        lines.append(", ".join([policy.get("machineType", "?"), *gpus]))
    lines += ["", "events (UTC)"]
    # Batch lists events out of order; to the second is enough to sort them.
    for e in sorted(status.get("statusEvents", []), key=lambda e: e["eventTime"][:19]):
        text = re.sub(r" for job projects/\S+", "", e["description"])
        lines.append(f"{e['eventTime'][5:19].replace('T', ' ')}  {text}")
    return "\n".join(lines)


def dinfo() -> None:
    """`dinfo JOB_ID` -- why a job is (not) running, from `gcloud batch jobs describe`.

    dstat (so `dqueue`) shows RUNNING for a job that still waits for quota or a VM, and
    such a job has no logs for `dpeek`. Here the state is Batch's own: QUEUED, SCHEDULED
    or RUNNING, and the events name the cause ("inadequate quotas", "STOCKOUT").
    """
    if len(sys.argv) != 2:
        raise SystemExit("usage: dinfo JOB_ID")
    # dsub names the Batch job <job-id>-0-0
    name = sys.argv[1].removesuffix("-0-0") + "-0-0"
    cmd = [
        "gcloud", "batch", "jobs", "describe", name,
        "--location", "us-central1", "--format", "json",
    ]
    print("+ " + " ".join(shlex.quote(c) for c in cmd), file=sys.stderr)
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        raise SystemExit("gcloud not found on PATH — run on the AoU Workbench.")
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        raise SystemExit(result.returncode)
    print(_render_batch_job(json.loads(result.stdout)))


# --------------------------------------------------------------------------- #
# dpeek: stream a job's GCS log to the terminal (dsub ships no log viewer)
# --------------------------------------------------------------------------- #
_PEEK_STREAMS = {"out": "-stdout", "err": "-stderr", "log": ""}  # -> filename suffix


def _peek_uri(logging_dir: str, job_id: str, stream: str) -> str:
    """dsub's fixed log naming: <logging-dir>/<job-id>{-stdout,-stderr,}.log."""
    return f"{logging_dir.rstrip('/')}/{job_id}{_PEEK_STREAMS[stream]}.log"


def dpeek():
    """`dpeek JOB_ID [out|err|log] [logging=gs://...]` -- cat a job's GCS log.

    dsub has no log viewer; logs land at <logging>/<job-id>{,-stdout,-stderr}.log.
    Defaults to the stdout log (training output). Uses the workspace default log
    dir (gs://$GCP_BUCKET/logs) — the launcher's default; if you submitted with
    a non-default logging= path, pass the same logging=gs://... here.
    Pipe it like any cat: `dpeek JOB_ID | tail -50`, `dpeek JOB_ID | grep loss`.
    """
    logging_dir = None
    rest = []
    for a in sys.argv[1:]:
        if a.startswith("logging="):
            logging_dir = a[len("logging=") :]
        else:
            rest.append(a)
    if not rest:
        raise SystemExit("usage: dpeek JOB_ID [out|err|log] [logging=gs://...]")
    job_id, stream = rest[0], (rest[1] if len(rest) > 1 else "out")
    if stream not in _PEEK_STREAMS:
        raise SystemExit(
            f"unknown stream {stream!r}; use one of {'|'.join(_PEEK_STREAMS)}"
        )
    if not logging_dir:
        gcp_bucket = os.environ.get("GCP_BUCKET")
        if not gcp_bucket:
            raise SystemExit(
                "GCP_BUCKET unset — run on the Workbench (or `source .env`), "
                "or pass logging=gs://..."
            )
        logging_dir = f"gs://{gcp_bucket}/logs"
    cmd = ["gsutil", "cat", _peek_uri(logging_dir, job_id, stream)]
    print("+ " + " ".join(shlex.quote(c) for c in cmd), file=sys.stderr)
    try:
        os.execvp(cmd[0], cmd)  # stream the (possibly large/growing) log directly
    except FileNotFoundError:
        raise SystemExit("gsutil not found on PATH — run on the AoU Workbench.")


# --------------------------------------------------------------------------- #
# dkill: delete Batch jobs without waiting (sibling console script, ~ SLURM scancel)
# --------------------------------------------------------------------------- #
_BATCH_API = "https://batch.googleapis.com/v1"


def _access_token() -> str:
    """The active gcloud account's token, for calling the Batch API directly."""
    cmd = ["gcloud", "auth", "print-access-token"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        raise SystemExit("gcloud not found on PATH — run on the AoU Workbench.")
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        raise SystemExit(result.returncode)
    return result.stdout.strip()


def _delete_job(project: str, token: str, job_id: str) -> Optional[str]:
    """Ask Batch to delete one job: None once Batch accepts, else the reason it did not.

    Batch answers with a long-running operation and tears the VM down on its own time.
    ddel050 waits for that operation, job after job, which is what made dkill slow.
    """
    # dsub names the Batch job <job-id>-0-0
    name = job_id.removesuffix("-0-0") + "-0-0"
    request = urllib.request.Request(
        f"{_BATCH_API}/projects/{project}/locations/us-central1/jobs/{name}",
        method="DELETE",
        headers={"Authorization": f"Bearer {token}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60):
            return None
    except urllib.error.HTTPError as e:
        try:
            return f"{e.code} {json.loads(e.read())['error']['message']}"
        except (ValueError, KeyError, TypeError):
            return f"{e.code} {e.reason}"
    except OSError as e:  # no connection, or no answer in time
        return str(e)


def _confirm_delete(tasks: list[dict]) -> list[str]:
    """Show the jobs and ask; returns their ids, or exits unless the answer is yes."""
    ids = list(dict.fromkeys(str(t["job-id"]) for t in tasks))
    print(_render_status_table(tasks))
    # Irreversible (delete_job drops the resource), and a sweep's worth of GPU
    # hours can hide behind one substring -- show the set, then ask.
    if not sys.stdin.isatty():
        raise SystemExit(
            f"refusing to delete {len(ids)} job(s) non-interactively; "
            "pass explicit job ids to dkill"
        )
    if input(f"delete {len(ids)} job(s)? [y/N] ").strip().lower() not in ("y", "yes"):
        raise SystemExit("aborted")
    return ids


def _delete_jobs(project: str, ids: list[str]) -> None:
    """Send the deletes in parallel, print one line per job, exit 1 if any was refused."""
    token = _access_token()
    with ThreadPoolExecutor(max_workers=16) as pool:
        errors = list(pool.map(lambda job_id: _delete_job(project, token, job_id), ids))
    for job_id, error in zip(ids, errors):
        print(f"{job_id}  {error or 'deletion requested'}")
    if any(errors):
        raise SystemExit(1)


def _parse_kill_args(args: list[str]) -> tuple[Optional[str], list[str]]:
    """`dkill` argv -> (bulk selector, explicit job ids); exactly one side is set.

    Selector is `""` for `all`, a substring for `name=SUBSTR`, or None when explicit
    job ids were given. Mixing the two is rejected rather than silently ignored --
    `dkill all JOB_ID` must not quietly delete a different set than you meant.
    """
    ALL = ("all", "-a", "--all")
    names = [a[len("name=") :] for a in args if a.startswith("name=")]
    bulk = "" if any(a in ALL for a in args) else None
    ids = [a for a in args if a not in ALL and not a.startswith("name=")]
    if len(names) > 1 or (names and bulk is not None):
        raise SystemExit("dkill: pick one of name=SUBSTR or all")
    selector = names[0] if names else bulk
    if selector is not None and ids:
        raise SystemExit(f"dkill: can't combine {'name=' if names else 'all'} with {ids}")
    if selector is None and not ids:
        raise SystemExit("usage: dkill JOB_ID... | name=SUBSTR | all")
    return selector, ids


def dkill():
    """`dkill JOB_ID... | name=SUBSTR | all` -- delete AoU Batch jobs, ~ scancel.

    - JOB_ID..    -> delete exactly those (no lookup, no prompt: you named them)
    - name=SUBSTR -> every RUNNING job whose name contains SUBSTR; prompts first
    - all         -> every RUNNING job of yours; prompts first

    Returns once Batch has accepted the deletes, not once the VMs are gone: a job can
    stay RUNNING in `dqueue` until its VM is torn down. And because the job resource is
    deleted, it then vanishes from `dqueue all` entirely; there is no CANCELED row
    afterwards, only the GCS logs (`dpeek`).
    """
    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not project:
        raise SystemExit(
            "GOOGLE_CLOUD_PROJECT unset — run on the AoU Workbench (or `source .env`)."
        )
    user = os.environ.get("USER", "jupyter")
    selector, ids = _parse_kill_args(sys.argv[1:])

    if selector is not None:
        tasks = _list_jobs(project, user, "RUNNING")
        tasks = [t for t in tasks if selector in str(t.get("job-name", ""))]
        if not tasks:
            print(f"no running jobs matching {selector!r}" if selector else "no running jobs")
            return
        ids = _confirm_delete(tasks)
    _delete_jobs(project, ids)


# --------------------------------------------------------------------------- #
# dclear: drop old finished jobs from Batch's history (sibling console script)
# --------------------------------------------------------------------------- #
def dclear() -> None:
    """`dclear older=DUR` -- delete the records of finished jobs, e.g. `dclear older=7d`.

    Takes jobs that succeeded or failed and were submitted more than DUR ago, never a
    running one; prints them and prompts first. Batch keeps no copy, so `dqueue JOB_ID` and
    `dinfo` no longer work for them; the GCS logs (`dpeek`) and outputs stay.
    """
    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not project:
        raise SystemExit(
            "GOOGLE_CLOUD_PROJECT unset — run on the AoU Workbench (or `source .env`)."
        )
    if len(sys.argv) != 2 or not sys.argv[1].startswith("older="):
        raise SystemExit("usage: dclear older=DUR   (30m, 12h, 7d, 1w)")
    older = sys.argv[1][len("older=") :]
    newest = datetime.now() - _parse_duration(older)
    tasks = [
        t for t in _list_jobs(project, os.environ.get("USER", "jupyter"), "*")
        if t["status"] in ("SUCCESS", "FAILURE", "CANCELED")
        and datetime.fromisoformat(t["create-time"]) < newest
    ]
    if not tasks:
        print(f"no finished jobs older than {older}")
        return
    _delete_jobs(project, _confirm_delete(tasks))


if __name__ == "__main__":
    main()
