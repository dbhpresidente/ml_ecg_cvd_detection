#!/bin/bash
# RunPod pod startup script — ECG CVD Detection Training
#
# REQUIRED ENV VARIABLES:
#   GCP_SA_KEY_JSON  : base64-encoded GCS service account key
#   MODELS           : space-separated model names
#   POD_ID           : label for this pod (pod1..pod5)
#
# OPTIONAL:
#   GCS_BUCKET       : default ecg-cvd-artifacts

GCS_BUCKET="${GCS_BUCKET:-ecg-cvd-artifacts}"
WORK_DIR="/workspace/ml_ecg"
LOG_FILE="/workspace/train_${POD_ID:-pod}.log"

log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG_FILE"; }

# ── SSH key setup (dockerArgs bypasses RunPod's default entrypoint) ────────────
if [ -n "${PUBLIC_KEY:-}" ] && [ "${PUBLIC_KEY}" != "null" ]; then
    mkdir -p ~/.ssh
    echo "${PUBLIC_KEY}" >> ~/.ssh/authorized_keys
    chmod 700 ~/.ssh
    chmod 600 ~/.ssh/authorized_keys
fi
# Ensure SSH daemon is running
service ssh start 2>/dev/null || /usr/sbin/sshd 2>/dev/null || true

log "======================================================"
log "ECG Training Pod : ${POD_ID:-pod}"
log "Models           : ${MODELS:-<none>}"
log "======================================================"

# ── 1. Install gcloud via apt ──────────────────────────────────────────────────
log "[1/6] Installing gcloud SDK via apt..."
apt-get update -qq 2>>"$LOG_FILE" && \
apt-get install -y -qq apt-transport-https ca-certificates gnupg curl 2>>"$LOG_FILE"

curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg \
  | gpg --dearmor -o /usr/share/keyrings/cloud.google.gpg 2>>"$LOG_FILE"

echo "deb [signed-by=/usr/share/keyrings/cloud.google.gpg] \
https://packages.cloud.google.com/apt cloud-sdk main" \
  | tee /etc/apt/sources.list.d/google-cloud-sdk.list >>"$LOG_FILE"

apt-get update -qq 2>>"$LOG_FILE" && \
apt-get install -y -qq google-cloud-cli 2>>"$LOG_FILE"

if ! command -v gcloud &>/dev/null; then
    log "ERROR: gcloud install failed — aborting"
    exit 1
fi
log "  gcloud $(gcloud --version 2>&1 | head -1)"

# ── 2. Authenticate ────────────────────────────────────────────────────────────
log "[2/6] Authenticating with GCS..."
KEY_FILE="/tmp/gcp-sa-key.json"
echo "${GCP_SA_KEY_JSON}" | base64 -d > "$KEY_FILE" 2>>"$LOG_FILE"
chmod 600 "$KEY_FILE"

gcloud auth activate-service-account --key-file="$KEY_FILE" >>"$LOG_FILE" 2>&1
if [ $? -ne 0 ]; then
    log "ERROR: GCS auth failed"
    shred -u "$KEY_FILE" 2>/dev/null || rm -f "$KEY_FILE"
    exit 1
fi
export GOOGLE_APPLICATION_CREDENTIALS="$KEY_FILE"
log "  Auth OK"

# ── 3. Download & extract code ─────────────────────────────────────────────────
log "[3/6] Downloading code from GCS..."
mkdir -p "$WORK_DIR"
gcloud storage cp "gs://${GCS_BUCKET}/code/ecg_code.tar.gz" /tmp/ecg_code.tar.gz >>"$LOG_FILE" 2>&1
if [ $? -ne 0 ]; then
    log "ERROR: code download failed"
    exit 1
fi
tar -xzf /tmp/ecg_code.tar.gz -C "$WORK_DIR" >>"$LOG_FILE" 2>&1
rm /tmp/ecg_code.tar.gz
log "  Code extracted to $WORK_DIR"

# ── 4. Install Python dependencies ─────────────────────────────────────────────
log "[4/6] Installing Python dependencies..."
cd "$WORK_DIR"
pip install -q -r requirements.txt >>"$LOG_FILE" 2>&1
log "  Dependencies OK"

# ── 5. Download PTB-XL ─────────────────────────────────────────────────────────
log "[5/6] Downloading PTB-XL from GCS (~1.7 GB)..."
mkdir -p "$WORK_DIR/data/raw"
gcloud storage rsync -r \
  "gs://${GCS_BUCKET}/data/ptb-xl/" \
  "$WORK_DIR/data/raw/ptb-xl/" >>"$LOG_FILE" 2>&1
if [ $? -ne 0 ]; then
    log "ERROR: PTB-XL download failed"
    exit 1
fi
log "  Data downloaded"

# ── 6. Train each model ────────────────────────────────────────────────────────
log "[6/6] Starting training: ${MODELS}"
mkdir -p "$WORK_DIR/outputs" "$WORK_DIR/checkpoints" "$WORK_DIR/logs"

# Background: upload log to GCS every 10 min so we can monitor remotely
(
  while true; do
    sleep 600
    gcloud storage cp "$LOG_FILE" \
      "gs://${GCS_BUCKET}/logs/runpod_${POD_ID:-pod}_live.log" >/dev/null 2>&1 || true
  done
) &
LOG_UPLOAD_PID=$!

OVERALL_EXIT=0
for MODEL in $MODELS; do
    log "------------------------------------------------------"
    log "  Training: $MODEL"
    log "------------------------------------------------------"

    python scripts/train_per_lead.py \
        --arch "$MODEL" \
        --skip-existing \
        --gcs-bucket "$GCS_BUCKET" \
        2>&1 | tee -a "$LOG_FILE"

    EXIT_CODE=${PIPESTATUS[0]}
    if [ "$EXIT_CODE" -ne 0 ]; then
        log "  WARNING: $MODEL exited $EXIT_CODE — continuing"
        OVERALL_EXIT=$EXIT_CODE
    else
        log "  OK: $MODEL done"
    fi
done

# ── Upload final log ───────────────────────────────────────────────────────────
log "======================================================"
log "All models done | overall_exit=$OVERALL_EXIT"
log "======================================================"

gcloud storage cp "$LOG_FILE" \
    "gs://${GCS_BUCKET}/logs/runpod_${POD_ID:-pod}_$(date +%Y%m%d_%H%M%S).log" \
    >>"$LOG_FILE" 2>&1 || true

kill $LOG_UPLOAD_PID 2>/dev/null || true
shred -u "$KEY_FILE" 2>/dev/null || rm -f "$KEY_FILE"
exit $OVERALL_EXIT
