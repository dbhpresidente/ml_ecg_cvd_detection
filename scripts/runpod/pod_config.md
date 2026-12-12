# RunPod Pod Configuration — ECG Training Battery

## Model Split (16 models, 5 pods)
Balance: 500Hz ≈ 2× cost as 100Hz

| Pod | Models | Est. units |
|-----|--------|-----------|
| pod1 | `dualbranch_500hz mrm_100hz leadortho_100hz` | 4 |
| pod2 | `mrm_500hz mlbf_cutmix mrm_cutmix` | 4 |
| pod3 | `leadortho_500hz dualbranch_gate mrm_featdim512 xresnet50_v6_cutmix` | 5 |
| pod4 | `dualbranch_gate_500hz mlbf_cutmix_500hz leadortho_cutmix` | 5 |
| pod5 | `cnn1d_500hz mlbf_leakysine mlbf_mish` | 4 |

## RunPod Setup Steps

### 1. Upload service account key as Secret
- RunPod Console → Settings → Secrets → Add Secret
- Name: `GCP_SA_KEY_JSON`
- Value: paste the **entire contents** of `ecg-runpod-sa-key.json`
  - Run locally: `cat /tmp/ecg-runpod-sa-key.json | base64 -w 0`
  - Paste the base64 output as the secret value

### 2. Launch each pod
- GPU: **RTX 4090** (24 GB) or **A100 40GB**
- Template: **RunPod PyTorch 2.1** (CUDA 12.1)
- Disk: 50 GB container storage (data ~20GB + outputs ~5GB)
- Region: Any

### 3. Environment variables per pod (set at deploy time)
```
POD_ID=pod1
MODELS=dualbranch_500hz mrm_100hz leadortho_100hz
GCS_BUCKET=gs://ecg-cvd-artifacts
```
(Replace pod1/models per row in table above)

### 4. Startup command
Paste in "Docker Command" or run via SSH after launch:
```bash
curl -sSL https://storage.googleapis.com/ecg-cvd-artifacts/code/startup.sh | bash
```
Or upload `pod_startup.sh` and run it.

## Monitoring
Logs upload to GCS on completion:
```bash
gcloud storage ls gs://ecg-cvd-artifacts/logs/
gcloud storage cp gs://ecg-cvd-artifacts/logs/runpod_pod1_*.log -
```

## Security Checklist
- [ ] Key uploaded ONLY as RunPod Secret (never in script or env directly visible)
- [ ] After training: `gcloud iam service-accounts keys delete b91433d3cb90a963b902a81cf118f7d425216793 --iam-account=ecg-runpod-sa@ecg-classifier-2026.iam.gserviceaccount.com`
- [ ] Pod startup script shreds key file on exit
