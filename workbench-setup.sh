#!/usr/bin/env bash
# Re-run on every new AoU Workbench Jupyter app (the boot disk starts blank). Safe to re-run.
set -euo pipefail

# dsub 0.5.0 side by side as dsub050/dstat050/ddel050 (Workbench's 0.5.2 breaks GPU jobs)
pip install -q pipx
pipx install dsub==0.5.0 --suffix=050   # no-op (exit 0) if already installed

# Patch it (idempotent): 0.5.0 pins cloud-sdk:294.0.0-slim for its helper runnables, which
# Google deleted 2026-09-01 (exit 1 ~40s after RUNNING, no logs; DataBiosphere/dsub#336).
# Rolling :slim broke too: 592.0.0 (2026-11-03) dropped system python3 (exit 127, no logs).
# 591.0.0-slim is the last known-good helper image (python3 on PATH, logs worked 2026-11-02).
# ponytail: numbered tags are deleted after ~1 year, so this pin dies ~2027-10; then bump
# to the newest tag that still has python3, or port dsub's helpers to gcloud's bundled python.
p=$(ls -d "$(pipx environment --value PIPX_LOCAL_VENVS)"/dsub050/lib/python3*/site-packages/dsub/providers)
sed -i "s#cloud-sdk:[^']*'#cloud-sdk:591.0.0-slim'#" "$p/google_utils.py"
sed -i "s/| python -c '/| python3 -c '/" "$p/google_utils.py" "$p/google_batch.py"

# ponytail: editable-installs every attached workspace repo that is a Python package
for d in ~/repos/*/; do
  if [ -f "$d/pyproject.toml" ]; then pip install -q -e "$d"; fi
done

grep -qx 'alias submit=dsubmit' ~/.bashrc || echo 'alias submit=dsubmit' >> ~/.bashrc
