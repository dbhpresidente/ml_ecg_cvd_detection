"""analyze_experiments.py — Multi-arista analysis of per-lead experiment results.

Loads outputs/experiments_summary.csv (generated automatically by train_per_lead.py)
and produces:
  1. Ranked leaderboard (macro AUC)
  2. Per-class AUC heatmap (HYP, CD, STTC, MI, NORM)
  3. 100Hz vs 500Hz comparison per architecture family
  4. CutMix effect analysis
  5. Architecture class comparison (MRMNet / LeadOrtho / MLBF / DualBranch / ...)
  6. Confusion matrix summary (TP/FP/TN/FN) per class
  7. Hyperparameter influence table

Outputs printed to console + saved as:
  outputs/analysis_report.txt   — full text report
  outputs/analysis_tables.xlsx  — Excel with one sheet per analysis (if openpyxl installed)

Usage:
    python scripts/analyze_experiments.py [--csv outputs/experiments_summary.csv]
    python scripts/analyze_experiments.py --top 10   # show only top-10
"""

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import json
import textwrap
from datetime import datetime

import numpy as np

try:
    import pandas as pd
except ImportError:
    raise SystemExit("pandas required: pip install pandas")


SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

DEFAULT_CSV = Path("outputs/experiments_summary.csv")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fmt(val, decimals=4):
    try:
        return f"{float(val):.{decimals}f}"
    except (TypeError, ValueError):
        return str(val)


def _bar(val, width=20, min_v=0.85, max_v=1.0):
    """ASCII bar proportional to val in [min_v, max_v]."""
    try:
        ratio = max(0.0, min(1.0, (float(val) - min_v) / (max_v - min_v)))
    except (TypeError, ValueError):
        ratio = 0.0
    filled = int(ratio * width)
    return "█" * filled + "░" * (width - filled)


def _section(title: str, lines: list[str]) -> str:
    sep = "=" * 72
    block = [sep, f"  {title}", sep] + lines + [""]
    return "\n".join(block)


def _subsection(title: str, lines: list[str]) -> str:
    sep = "-" * 60
    return "\n".join([sep, f"  {title}", sep] + lines + [""])


# ---------------------------------------------------------------------------
# Analysis functions
# ---------------------------------------------------------------------------

def leaderboard(df: pd.DataFrame, top_n: int | None = None) -> str:
    cols = ["run_name", "architecture_class", "sampling_rate",
            "n_params", "test_macro_auc", "val_macro_auc",
            "test_HYP_auc", "best_epoch", "stop_epoch"]
    sub = df[cols].sort_values("test_macro_auc", ascending=False)
    if top_n:
        sub = sub.head(top_n)

    lines = []
    hdr = f"  {'#':>3}  {'Run':<28} {'Class':<16} {'Hz':>4}  {'Params':>8}  " \
          f"{'TestAUC':>8}  {'ValAUC':>8}  {'HYP':>7}  {'Bar (test AUC)'}"
    lines.append(hdr)
    lines.append("  " + "-" * 100)
    for rank, (_, row) in enumerate(sub.iterrows(), 1):
        bar = _bar(row["test_macro_auc"])
        lines.append(
            f"  {rank:>3}  {str(row['run_name']):<28} {str(row['architecture_class']):<16} "
            f"{int(row['sampling_rate']):>4}  {int(row['n_params']):>8,}  "
            f"{_fmt(row['test_macro_auc']):>8}  {_fmt(row['val_macro_auc']):>8}  "
            f"{_fmt(row['test_HYP_auc']):>7}  {bar}"
        )
    return _section("LEADERBOARD — Ranked by Test Macro AUC", lines)


def per_class_heatmap(df: pd.DataFrame) -> str:
    auc_cols = {c: f"test_{c}_auc" for c in SUPERCLASSES}
    sub = df[["run_name"] + list(auc_cols.values())].sort_values(
        "test_NORM_auc", ascending=False
    )
    lines = []
    hdr = f"  {'Run':<28}" + "".join(f"  {c:>7}" for c in SUPERCLASSES) + "  {'MACRO':>8}"
    lines.append(hdr)
    lines.append("  " + "-" * 80)
    for _, row in sub.iterrows():
        vals = [row[auc_cols[c]] for c in SUPERCLASSES]
        macro = np.nanmean([float(v) for v in vals])
        line = f"  {str(row['run_name']):<28}"
        for v in vals:
            line += f"  {_fmt(v):>7}"
        line += f"  {macro:.4f}"
        lines.append(line)
    return _section("PER-CLASS AUC HEATMAP", lines)


def hz_comparison(df: pd.DataFrame) -> str:
    """Compare 100Hz vs 500Hz for the same architecture family."""
    lines = []
    # Identify architecture families
    df["family"] = df["run_name"].str.replace(r"_(100hz|500hz|cutmix|gate|featdim512)", "", regex=True)

    grouped = df.groupby(["family", "sampling_rate"])["test_macro_auc"].max().reset_index()
    pivoted = grouped.pivot(index="family", columns="sampling_rate", values="test_macro_auc")

    lines.append(f"  {'Family':<28} {'100Hz':>8}  {'500Hz':>8}  {'Δ (500-100)':>12}")
    lines.append("  " + "-" * 65)
    for family, row in pivoted.iterrows():
        v100 = row.get(100, float("nan"))
        v500 = row.get(500, float("nan"))
        try:
            delta = float(v500) - float(v100)
            delta_str = f"{delta:+.4f}"
            marker = " ▲" if delta > 0.001 else (" ▼" if delta < -0.001 else "  =")
        except (TypeError, ValueError):
            delta_str = "    n/a"
            marker = ""
        lines.append(
            f"  {str(family):<28} {_fmt(v100):>8}  {_fmt(v500):>8}  {delta_str:>12}{marker}"
        )
    return _section("100Hz vs 500Hz COMPARISON (by architecture family)", lines)


def cutmix_effect(df: pd.DataFrame) -> str:
    """Quantify CutMix impact per architecture."""
    lines = []
    cutmix_rows = df[df["cutmix_alpha"].fillna(0) > 0].copy()
    if cutmix_rows.empty:
        return _section("CUTMIX EFFECT", ["  No CutMix experiments found."])

    lines.append(
        f"  {'Base model':<28} {'Base AUC':>9}  {'CutMix AUC':>11}  {'Δ AUC':>7}  "
        f"{'Base HYP':>9}  {'CutMix HYP':>11}  {'Δ HYP':>7}"
    )
    lines.append("  " + "-" * 95)

    for _, cm_row in cutmix_rows.iterrows():
        # Find matching base model (same arch family, same hz, no cutmix)
        cm_name = str(cm_row["run_name"])
        base_name = cm_name.replace("_cutmix", "").replace("cutmix_", "")
        base_rows = df[
            (df["run_name"].str.startswith(base_name)) &
            (df["run_name"] != cm_name) &
            (df["cutmix_alpha"].fillna(0) == 0) &
            (df["sampling_rate"] == cm_row["sampling_rate"])
        ]
        if base_rows.empty:
            # Try matching by architecture + hz
            base_rows = df[
                (df["architecture_class"] == cm_row["architecture_class"]) &
                (df["sampling_rate"] == cm_row["sampling_rate"]) &
                (df["cutmix_alpha"].fillna(0) == 0)
            ]
        if base_rows.empty:
            lines.append(f"  {cm_name:<28}  (no base model found for comparison)")
            continue

        base_row = base_rows.sort_values("test_macro_auc", ascending=False).iloc[0]
        d_auc  = float(cm_row["test_macro_auc"]) - float(base_row["test_macro_auc"])
        d_hyp  = float(cm_row["test_HYP_auc"])   - float(base_row["test_HYP_auc"])
        marker = " ▲" if d_auc > 0.001 else (" ▼" if d_auc < -0.001 else "  =")
        lines.append(
            f"  {str(base_row['run_name']):<28} {_fmt(base_row['test_macro_auc']):>9}  "
            f"{_fmt(cm_row['test_macro_auc']):>11}  {d_auc:>+7.4f}{marker}  "
            f"{_fmt(base_row['test_HYP_auc']):>9}  {_fmt(cm_row['test_HYP_auc']):>11}  "
            f"{d_hyp:>+7.4f}"
        )
    return _section("CUTMIX AUGMENTATION EFFECT", lines)


def architecture_class_summary(df: pd.DataFrame) -> str:
    """Best result per architecture class."""
    lines = []
    grouped = df.groupby("architecture_class").apply(
        lambda g: g.loc[g["test_macro_auc"].idxmax()]
    ).reset_index(drop=True)
    grouped = grouped.sort_values("test_macro_auc", ascending=False)

    lines.append(
        f"  {'Architecture':<20} {'Best Run':<28} {'Hz':>4}  {'Params':>8}  "
        f"{'TestAUC':>8}  {'HYP':>7}"
    )
    lines.append("  " + "-" * 85)
    for _, row in grouped.iterrows():
        lines.append(
            f"  {str(row['architecture_class']):<20} {str(row['run_name']):<28} "
            f"{int(row['sampling_rate']):>4}  {int(row['n_params']):>8,}  "
            f"{_fmt(row['test_macro_auc']):>8}  {_fmt(row['test_HYP_auc']):>7}"
        )
    return _section("BEST RESULT PER ARCHITECTURE CLASS", lines)


def confusion_matrix_summary(df: pd.DataFrame) -> str:
    """TP/FP/TN/FN and derived metrics for each class, best model per class."""
    lines = []
    for cls in SUPERCLASSES:
        # Best model for this class by AUC
        col = f"test_{cls}_auc"
        if col not in df.columns:
            continue
        best_idx = df[col].idxmax()
        row = df.loc[best_idx]
        tp  = row.get(f"test_{cls}_tp", "?")
        fp  = row.get(f"test_{cls}_fp", "?")
        tn  = row.get(f"test_{cls}_tn", "?")
        fn  = row.get(f"test_{cls}_fn", "?")
        lines.append(
            f"  {cls:<6}  Best: {str(row['run_name']):<26}  AUC={_fmt(row[col])}  "
            f"TP={tp}  FP={fp}  TN={tn}  FN={fn}  "
            f"Prec={_fmt(row.get(f'test_{cls}_prec','nan'))}  "
            f"Rec={_fmt(row.get(f'test_{cls}_rec','nan'))}"
        )
    return _section("CONFUSION MATRIX SUMMARY (best model per class)", lines)


def hyperparam_influence(df: pd.DataFrame) -> str:
    """Tabular view of key hyperparameter choices vs AUC."""
    lines = []

    def _group_stat(group_col, val_col="test_macro_auc"):
        g = df.groupby(group_col)[val_col].agg(["mean", "max", "count"]).reset_index()
        g.columns = [group_col, "mean_auc", "max_auc", "n"]
        return g.sort_values("max_auc", ascending=False)

    for col, label in [
        ("sampling_rate",        "Sampling rate (Hz)"),
        ("batch_size",           "Batch size"),
        ("augment_scale_per_lead","Scale per lead"),
        ("augment_noise_std",    "Noise std"),
    ]:
        if col not in df.columns:
            continue
        g = _group_stat(col)
        lines.append(f"  — {label} —")
        lines.append(f"  {'Value':<18} {'N':>4}  {'Mean AUC':>9}  {'Max AUC':>9}")
        for _, r in g.iterrows():
            lines.append(
                f"  {str(r[col]):<18} {int(r['n']):>4}  {_fmt(r['mean_auc']):>9}  {_fmt(r['max_auc']):>9}"
            )
        lines.append("")

    return _section("HYPERPARAMETER INFLUENCE (grouped by value)", lines)


def training_efficiency(df: pd.DataFrame) -> str:
    """Params vs AUC tradeoff."""
    lines = []
    sub = df[["run_name", "architecture_class", "n_params", "test_macro_auc",
              "best_epoch", "stop_epoch", "sampling_rate"]].copy()
    sub["auc_per_Mparam"] = sub["test_macro_auc"] / (sub["n_params"] / 1e6)
    sub = sub.sort_values("auc_per_Mparam", ascending=False)

    lines.append(
        f"  {'Run':<28} {'Class':<16} {'Params':>8}  {'TestAUC':>8}  "
        f"{'AUC/Mparam':>11}  {'BestEp':>7}  {'StopEp':>7}"
    )
    lines.append("  " + "-" * 95)
    for _, row in sub.iterrows():
        lines.append(
            f"  {str(row['run_name']):<28} {str(row['architecture_class']):<16} "
            f"{int(row['n_params']):>8,}  {_fmt(row['test_macro_auc']):>8}  "
            f"{row['auc_per_Mparam']:>11.4f}  {str(row['best_epoch']):>7}  "
            f"{str(row['stop_epoch']):>7}"
        )
    return _section("EFFICIENCY: AUC per Million Parameters", lines)


# ---------------------------------------------------------------------------
# Excel export
# ---------------------------------------------------------------------------

def export_excel(df: pd.DataFrame, output_path: Path) -> None:
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        print("  [WARN] openpyxl not installed — skipping Excel export. pip install openpyxl")
        return

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        # Sheet 1: Full table sorted by test AUC
        df_sorted = df.sort_values("test_macro_auc", ascending=False)
        df_sorted.to_excel(writer, sheet_name="All Experiments", index=False)

        # Sheet 2: Per-class AUC pivot
        auc_cols = {c: f"test_{c}_auc" for c in SUPERCLASSES}
        pivot = df[["run_name", "architecture_class", "sampling_rate", "n_params",
                    "test_macro_auc"] + list(auc_cols.values())].sort_values(
            "test_macro_auc", ascending=False
        )
        pivot.to_excel(writer, sheet_name="Per-Class AUC", index=False)

        # Sheet 3: 100Hz vs 500Hz
        df["family"] = df["run_name"].str.replace(
            r"_(100hz|500hz|cutmix|gate|featdim512)", "", regex=True
        )
        hz_pivot = df.pivot_table(
            index="family", columns="sampling_rate",
            values="test_macro_auc", aggfunc="max"
        ).reset_index()
        hz_pivot.to_excel(writer, sheet_name="100Hz vs 500Hz", index=False)

        # Sheet 4: CutMix effect (models with cutmix_alpha > 0)
        cm_df = df[df["cutmix_alpha"].fillna(0) > 0]
        cm_df.to_excel(writer, sheet_name="CutMix Models", index=False)

        # Sheet 5: Hyperparameter sweep
        hp_cols = ["run_name", "architecture_class", "sampling_rate", "n_params",
                   "batch_size", "learning_rate", "weight_decay", "dropout",
                   "augment_noise_std", "augment_noise_relative", "augment_scale_per_lead",
                   "cutmix_alpha", "seed", "best_epoch", "stop_epoch",
                   "test_macro_auc"] + [f"test_{c}_auc" for c in SUPERCLASSES]
        hp_df = df[[c for c in hp_cols if c in df.columns]].sort_values(
            "test_macro_auc", ascending=False
        )
        hp_df.to_excel(writer, sheet_name="Hyperparameters", index=False)

    print(f"  Excel saved: {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Analyze per-lead experiment results.")
    parser.add_argument("--csv",  default=str(DEFAULT_CSV), help="Path to experiments_summary.csv")
    parser.add_argument("--top",  type=int, default=None,   help="Show only top-N in leaderboard")
    parser.add_argument("--excel", action="store_true",     help="Export Excel tables")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise SystemExit(f"CSV not found: {csv_path}\n"
                         "Run train_per_lead.py first, or point --csv to the right path.")

    df = pd.read_csv(csv_path)
    print(f"\nLoaded {len(df)} experiments from {csv_path}")
    print(f"Columns: {len(df.columns)}\n")

    report_lines = []
    report_lines.append(f"EXPERIMENT ANALYSIS REPORT — {datetime.now():%Y-%m-%d %H:%M}")
    report_lines.append(f"Source: {csv_path.resolve()}")
    report_lines.append(f"Experiments: {len(df)}\n")

    sections = [
        leaderboard(df, args.top),
        architecture_class_summary(df),
        per_class_heatmap(df),
        hz_comparison(df),
        cutmix_effect(df),
        training_efficiency(df),
        confusion_matrix_summary(df),
        hyperparam_influence(df),
    ]

    full_report = "\n".join(report_lines) + "\n" + "\n".join(sections)
    print(full_report)

    # Save text report
    report_path = csv_path.parent / "analysis_report.txt"
    report_path.write_text(full_report, encoding="utf-8")
    print(f"\nReport saved: {report_path}")

    # Optional Excel
    if args.excel:
        excel_path = csv_path.parent / "analysis_tables.xlsx"
        export_excel(df, excel_path)


if __name__ == "__main__":
    main()
