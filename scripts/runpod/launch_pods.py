#!/usr/bin/env python3
"""Launch 5 RunPod pods for ECG training battery.

Usage:
    export RUNPOD_API_KEY=<your_key>
    python scripts/runpod/launch_pods.py
"""

import base64
import json
import os
import sys
import tempfile
from pathlib import Path

try:
    import runpod
except ImportError:
    sys.exit("Missing dependency: pip install runpod")

# ── Config ─────────────────────────────────────────────────────────────────────
API_KEY = os.environ.get("RUNPOD_API_KEY")
if not API_KEY:
    sys.exit("ERROR: Set RUNPOD_API_KEY environment variable first.")

runpod.api_key = API_KEY

_tmp = Path(tempfile.gettempdir())
GCS_KEY_FILE = Path(os.environ.get("GCS_KEY_FILE", _tmp / "ecg-runpod-sa-key.json"))
if not GCS_KEY_FILE.exists():
    sys.exit(f"ERROR: {GCS_KEY_FILE} not found.")

STARTUP_URL = "https://storage.googleapis.com/ecg-cvd-artifacts/code/startup.sh"
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
GPU_TYPE = "NVIDIA GeForce RTX 4090"
CONTAINER_DISK_GB = 50

# ── Pod definitions ─────────────────────────────────────────────────────────────
PODS = [
    {"id": "pod1", "models": "dualbranch_500hz mrm_100hz leadortho_100hz"},
    {"id": "pod2", "models": "mrm_500hz mlbf_cutmix mrm_cutmix"},
    {"id": "pod3", "models": "leadortho_500hz dualbranch_gate mrm_featdim512 xresnet50_v6_cutmix"},
    {"id": "pod4", "models": "dualbranch_gate_500hz mlbf_cutmix_500hz leadortho_cutmix"},
    {"id": "pod5", "models": "cnn1d_500hz mlbf_leakysine mlbf_mish"},
]

# ── Load & encode GCS key ───────────────────────────────────────────────────────
gcs_key_b64 = base64.b64encode(GCS_KEY_FILE.read_bytes()).decode()
print(f"GCS key loaded ({len(gcs_key_b64)} chars base64)")

# ── Launch all pods ─────────────────────────────────────────────────────────────
print(f"\nLaunching {len(PODS)} pods on RunPod ({GPU_TYPE}) @ $0.89/hr each...\n")
launched = []
for pod in PODS:
    env = {
        "GCP_SA_KEY_JSON": gcs_key_b64,
        "POD_ID":          pod["id"],
        "MODELS":          pod["models"],
        "GCS_BUCKET":      "ecg-cvd-artifacts",
    }
    try:
        result = runpod.create_pod(
            name=f"ecg-{pod['id']}",
            image_name=IMAGE,
            gpu_type_id=GPU_TYPE,
            cloud_type="SECURE",
            gpu_count=1,
            container_disk_in_gb=CONTAINER_DISK_GB,
            volume_in_gb=0,
            min_vcpu_count=2,
            min_memory_in_gb=15,
            start_ssh=True,
            docker_args=f"bash -c 'curl -sSL {STARTUP_URL} | bash'",
            env=env,
        )
        pod_id = result.get("id", "?")
        print(f"  OK {pod['id']} -> RunPod ID: {pod_id}  |  {pod['models']}")
        launched.append({"pod": pod["id"], "runpod_id": pod_id, "models": pod["models"]})
    except Exception as e:
        print(f"  FAIL {pod['id']}: {e}")

print(f"\n{len(launched)}/{len(PODS)} pods launched.")
est_cost = len(launched) * 0.89 * 4.5
print(f"Estimated cost (4.5h each): ~${est_cost:.2f}")

if launched:
    print("\nMonitor logs after training:")
    print("  gcloud storage ls gs://ecg-cvd-artifacts/logs/")
    print("\nDownload outputs when done:")
    print("  gcloud storage rsync -r gs://ecg-cvd-artifacts/outputs/ outputs/")
    print("  gcloud storage rsync -r gs://ecg-cvd-artifacts/checkpoints/ checkpoints/")
    manifest = Path("scripts/runpod/launched_pods.json")
    manifest.write_text(json.dumps(launched, indent=2))
    print(f"\nPod manifest saved to {manifest}")
