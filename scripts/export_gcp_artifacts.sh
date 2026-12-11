#!/usr/bin/env bash
# =============================================================================
# export_gcp_artifacts.sh — Package experiment artifacts for local download
#
# Run this script on the GCP VM after all experiments complete.
# Creates two tar.gz archives:
#
#   artifacts_analysis_<date>.tar.gz   (~5-15 MB)
#     Everything needed for analysis without re-running inference:
#     experiment_card.json, test_probs.npy, test_labels.npy,
#     classification reports, training history, logs, ensemble JSON, CSV.
#
#   artifacts_weights_<date>.tar.gz    (~500 MB - 2 GB)
#     best.pt checkpoints for all trained models.
#     Only needed for local inference on new ECG records.
#
# Usage:
#   # Basic — creates both archives in project root
#   bash scripts/export_gcp_artifacts.sh
#
#   # Upload to GCS bucket immediately after packaging
#   bash scripts/export_gcp_artifacts.sh --bucket gs://my-ecg-bucket/artifacts
#
#   # Analysis only (skip weights, faster)
#   bash scripts/export_gcp_artifacts.sh --no-weights
#
#   # Specific run subset
#   bash scripts/export_gcp_artifacts.sh --runs "mrm_100hz mrm_cutmix leadortho_100hz"
#
# Download to local (run on your local machine after gsutil cp or scp):
#   gsutil cp gs://my-bucket/artifacts/artifacts_analysis_*.tar.gz .
#   tar -xzf artifacts_analysis_*.tar.gz
# =============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
BUCKET=""
SKIP_WEIGHTS=false
CUSTOM_RUNS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --bucket)    BUCKET="$2";       shift 2 ;;
        --no-weights) SKIP_WEIGHTS=true; shift   ;;
        --runs)      CUSTOM_RUNS="$2";  shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1   ;;
    esac
done

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATE_TAG="$(date +%Y%m%d_%H%M)"
OUTPUTS_DIR="$PROJECT_ROOT/outputs"
CHECKPOINTS_DIR="$PROJECT_ROOT/checkpoints"
EXPORT_DIR="$PROJECT_ROOT/export_${DATE_TAG}"
ANALYSIS_ARCHIVE="$PROJECT_ROOT/artifacts_analysis_${DATE_TAG}.tar.gz"
WEIGHTS_ARCHIVE="$PROJECT_ROOT/artifacts_weights_${DATE_TAG}.tar.gz"

# All known run names (maps arch key → run_name in outputs/)
declare -A RUN_NAMES=(
    # Legacy 100Hz
    ["cnn1d_100hz"]="cnn1d_100hz"
    ["xresnet_100hz"]="xresnet_100hz"
    ["s4d_100hz"]="s4d_100hz"
    # Per-lead 100Hz
    ["mlbf"]="mlbf_v1"
    ["mbcnnatt"]="mbcnnatt_v1"
    ["leadwise"]="leadwise_v1"
    ["dualbranch"]="dualbranch_v1"
    # Per-lead 500Hz
    ["mlbf_500hz"]="mlbf_500hz"
    ["mbcnnatt_500hz"]="mbcnnatt_500hz"
    ["leadwise_500hz"]="leadwise_500hz"
    ["dualbranch_500hz"]="dualbranch_500hz"
    # New GCP experiments
    ["mrm_100hz"]="mrm_100hz"
    ["mrm_500hz"]="mrm_500hz"
    ["leadortho_100hz"]="leadortho_100hz"
    ["leadortho_500hz"]="leadortho_500hz"
    ["mlbf_cutmix"]="mlbf_cutmix"
    ["mrm_cutmix"]="mrm_cutmix"
    ["dualbranch_gate"]="dualbranch_gate"
    ["dualbranch_gate_500hz"]="dualbranch_gate_500hz"
    ["mrm_featdim512"]="mrm_featdim512"
    # Slight-variation retrained models
    ["ecgfounder_cutmix"]="ecgfounder_cutmix"
    ["xresnet50_v6_cutmix"]="xresnet50_v6_cutmix"
    ["mlbf_cutmix_500hz"]="mlbf_cutmix_500hz"
    ["ecgfounder_rank32"]="ecgfounder_lora_rank32"
    ["cnn1d_500hz"]="cnn1d_500hz"
    ["leadortho_cutmix"]="leadortho_cutmix"
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; }

sizeof() { du -sh "$1" 2>/dev/null | cut -f1; }

# ---------------------------------------------------------------------------
# Collect available runs
# ---------------------------------------------------------------------------
info "Scanning for completed experiments in $OUTPUTS_DIR ..."
mkdir -p "$EXPORT_DIR"

FOUND_RUNS=()
MISSING_RUNS=()

if [[ -n "$CUSTOM_RUNS" ]]; then
    # Use provided subset
    for arch in $CUSTOM_RUNS; do
        run="${RUN_NAMES[$arch]:-$arch}"
        if [[ -d "$OUTPUTS_DIR/$run" ]]; then
            FOUND_RUNS+=("$run")
        else
            MISSING_RUNS+=("$run")
        fi
    done
else
    # Auto-discover all completed runs (have test_probs.npy)
    for arch in "${!RUN_NAMES[@]}"; do
        run="${RUN_NAMES[$arch]}"
        if [[ -f "$OUTPUTS_DIR/$run/test_probs.npy" ]]; then
            FOUND_RUNS+=("$run")
        elif [[ -d "$OUTPUTS_DIR/$run" ]]; then
            MISSING_RUNS+=("$run")  # started but not completed
        fi
    done
fi

info "Completed runs found: ${#FOUND_RUNS[@]}"
for r in "${FOUND_RUNS[@]}"; do echo "    ✓ $r"; done

if [[ ${#MISSING_RUNS[@]} -gt 0 ]]; then
    warn "Runs present but not completed (no test_probs.npy):"
    for r in "${MISSING_RUNS[@]}"; do echo "    ✗ $r"; done
fi

# ---------------------------------------------------------------------------
# Build manifest
# ---------------------------------------------------------------------------
MANIFEST="$EXPORT_DIR/manifest.json"
info "Building manifest..."

python3 - <<PYEOF
import json, os, hashlib
from pathlib import Path
from datetime import datetime

outputs_dir    = Path("$OUTPUTS_DIR")
checkpoints_dir = Path("$CHECKPOINTS_DIR")
found_runs     = [r.strip() for r in """${FOUND_RUNS[*]}""".split() if r.strip()]

def sha256_short(path):
    try:
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(65536), b''):
                h.update(chunk)
        return h.hexdigest()[:12]
    except Exception:
        return "unavailable"

def fsize(path):
    try:
        return os.path.getsize(path)
    except:
        return 0

manifest = {
    "created_at":  datetime.now().isoformat(),
    "git_commit":  os.popen("git rev-parse --short HEAD 2>/dev/null").read().strip(),
    "n_runs":      len(found_runs),
    "runs": {}
}

for run in found_runs:
    run_dir  = outputs_dir / run
    ckpt_dir = checkpoints_dir / run
    card_path = run_dir / "experiment_card.json"

    entry = {"run_dir": str(run_dir), "files": {}}

    # Analysis files
    for fname in [
        "experiment_card.json",
        "test_probs.npy", "test_labels.npy",
        "classification_report_test.json",
        "classification_report_val.json",
        "history.json", "metrics_test.json",
        "train.log",
    ]:
        p = run_dir / fname
        if p.exists():
            entry["files"][fname] = {"size_bytes": fsize(p), "sha256": sha256_short(p)}

    # Checkpoint
    best_ckpt = ckpt_dir / "best.pt"
    if best_ckpt.exists():
        entry["files"]["best.pt"] = {
            "path": str(best_ckpt),
            "size_bytes": fsize(best_ckpt),
            "sha256": sha256_short(best_ckpt)
        }

    # Quick metrics from card if available
    if card_path.exists():
        try:
            with open(card_path) as f:
                card = json.load(f)
            entry["test_macro_auc"]   = card["metrics"]["test"]["macro_auc"]
            entry["val_macro_auc"]    = card["metrics"]["validation"]["macro_auc"]
            entry["n_params"]         = card["model"]["n_params"]
            entry["architecture"]     = card["model"]["architecture_class"]
            entry["sampling_rate"]    = card["data"]["sampling_rate"]
        except Exception:
            pass

    manifest["runs"][run] = entry

# Global files
for gpath in [
    "$OUTPUTS_DIR/experiments_summary.csv",
    "$OUTPUTS_DIR/ensemble_evaluation.json",
]:
    p = Path(gpath)
    if p.exists():
        manifest["global_files"] = manifest.get("global_files", {})
        manifest["global_files"][p.name] = {"size_bytes": fsize(p)}

with open("$MANIFEST", "w") as f:
    json.dump(manifest, f, indent=2)

# Print summary table
print(f"\n{'Run':<30} {'Arch':<18} {'Hz':>4} {'Params':>10} {'TestAUC':>8}")
print("-" * 75)
runs_sorted = sorted(manifest["runs"].items(),
                     key=lambda x: x[1].get("test_macro_auc", 0), reverse=True)
for run, info in runs_sorted:
    arch   = info.get("architecture", "?")
    hz     = info.get("sampling_rate", "?")
    params = info.get("n_params", 0)
    auc    = info.get("test_macro_auc", float("nan"))
    print(f"{run:<30} {arch:<18} {hz:>4} {params:>10,} {auc:>8.4f}")
PYEOF

info "Manifest saved: $MANIFEST"

# ---------------------------------------------------------------------------
# Package 1: Analysis artifacts (no weights)
# ---------------------------------------------------------------------------
info "Creating analysis archive..."

ANALYSIS_FILES=()

# Global files
[[ -f "$OUTPUTS_DIR/experiments_summary.csv"  ]] && ANALYSIS_FILES+=("outputs/experiments_summary.csv")
[[ -f "$OUTPUTS_DIR/ensemble_evaluation.json" ]] && ANALYSIS_FILES+=("outputs/ensemble_evaluation.json")
ANALYSIS_FILES+=("export_${DATE_TAG}/manifest.json")

# Per-run analysis files
for run in "${FOUND_RUNS[@]}"; do
    run_dir="$OUTPUTS_DIR/$run"
    for fname in \
        experiment_card.json \
        test_probs.npy \
        test_labels.npy \
        classification_report_test.json \
        classification_report_val.json \
        history.json \
        metrics_test.json \
        train.log
    do
        fpath="$run_dir/$fname"
        [[ -f "$fpath" ]] && ANALYSIS_FILES+=("outputs/$run/$fname")
    done
done

cd "$PROJECT_ROOT"
tar -czf "$ANALYSIS_ARCHIVE" "${ANALYSIS_FILES[@]}"
info "Analysis archive: $(sizeof "$ANALYSIS_ARCHIVE")  →  $ANALYSIS_ARCHIVE"

# ---------------------------------------------------------------------------
# Package 2: Weights (best.pt only)
# ---------------------------------------------------------------------------
if [[ "$SKIP_WEIGHTS" == false ]]; then
    info "Creating weights archive (best.pt only)..."

    WEIGHT_FILES=()
    for run in "${FOUND_RUNS[@]}"; do
        ckpt="$CHECKPOINTS_DIR/$run/best.pt"
        [[ -f "$ckpt" ]] && WEIGHT_FILES+=("checkpoints/$run/best.pt")
    done

    if [[ ${#WEIGHT_FILES[@]} -gt 0 ]]; then
        tar -czf "$WEIGHTS_ARCHIVE" "${WEIGHT_FILES[@]}"
        info "Weights archive: $(sizeof "$WEIGHTS_ARCHIVE")  →  $WEIGHTS_ARCHIVE"
    else
        warn "No best.pt files found — weights archive skipped."
    fi
else
    info "Skipping weights archive (--no-weights)."
fi

# ---------------------------------------------------------------------------
# Size summary
# ---------------------------------------------------------------------------
echo ""
echo "============================================================"
echo "  EXPORT SUMMARY"
echo "============================================================"
echo "  Runs packaged : ${#FOUND_RUNS[@]}"
[[ -f "$ANALYSIS_ARCHIVE" ]] && echo "  Analysis pkg  : $(sizeof "$ANALYSIS_ARCHIVE")"
[[ -f "$WEIGHTS_ARCHIVE"  ]] && echo "  Weights pkg   : $(sizeof "$WEIGHTS_ARCHIVE")"
echo "============================================================"

# ---------------------------------------------------------------------------
# Optional: Upload to GCS
# ---------------------------------------------------------------------------
if [[ -n "$BUCKET" ]]; then
    info "Uploading to GCS: $BUCKET ..."
    [[ -f "$ANALYSIS_ARCHIVE" ]] && gsutil -m cp "$ANALYSIS_ARCHIVE" "$BUCKET/"
    [[ -f "$WEIGHTS_ARCHIVE"  ]] && gsutil -m cp "$WEIGHTS_ARCHIVE"  "$BUCKET/"
    echo ""
    info "Download commands (run locally):"
    [[ -f "$ANALYSIS_ARCHIVE" ]] && echo "  gsutil cp $BUCKET/$(basename "$ANALYSIS_ARCHIVE") ."
    [[ -f "$WEIGHTS_ARCHIVE"  ]] && echo "  gsutil cp $BUCKET/$(basename "$WEIGHTS_ARCHIVE") ."
else
    echo ""
    warn "No --bucket specified. Copy manually with scp or gsutil:"
    echo ""
    echo "  # From your local machine:"
    [[ -f "$ANALYSIS_ARCHIVE" ]] && \
        echo "  gcloud compute scp <VM_NAME>:$ANALYSIS_ARCHIVE . --zone <ZONE>"
    [[ -f "$WEIGHTS_ARCHIVE"  ]] && \
        echo "  gcloud compute scp <VM_NAME>:$WEIGHTS_ARCHIVE  . --zone <ZONE>"
    echo ""
    echo "  # Or via GCS bucket:"
    [[ -f "$ANALYSIS_ARCHIVE" ]] && \
        echo "  gsutil cp $ANALYSIS_ARCHIVE gs://<BUCKET>/artifacts/"
fi

# ---------------------------------------------------------------------------
# Local extraction reminder
# ---------------------------------------------------------------------------
echo ""
info "After download, extract with:"
echo "  tar -xzf $(basename "$ANALYSIS_ARCHIVE")"
[[ -f "$WEIGHTS_ARCHIVE" ]] && \
    echo "  tar -xzf $(basename "$WEIGHTS_ARCHIVE")"
echo ""
info "Then run local analysis:"
echo "  python scripts/analyze_experiments.py"
echo ""
