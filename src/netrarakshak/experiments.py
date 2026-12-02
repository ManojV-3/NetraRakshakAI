"""Controlled Phase 7 experiment runner and validation comparison manager.

Strict dataset separation:
  - Uses ONLY data/processed/train.csv and data/processed/val.csv.
  - Never reads data/processed/test.csv or optimizes on held-out test metrics.
  - Never overwrites models/best_model.pt.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from src.netrarakshak.config import ARTIFACTS_DIR, DEFAULT_SEED, MODELS_DIR, PROCESSED_DATA_DIR
from src.netrarakshak.preprocessing import build_resized_image_cache
from src.netrarakshak.train import evaluate_validation_checkpoint, train_pipeline

EXPERIMENTS_DIR: Path = ARTIFACTS_DIR / "experiments"


@dataclass
class ExperimentSpec:
    """Configuration for a single controlled optimization experiment."""

    exp_id: str
    description: str
    image_size: int = 224
    loss_type: str = "weighted_ce"
    weight_power: float = 0.75
    effective_beta: float = 0.999
    focal_gamma: float = 2.0
    label_smoothing: float = 0.05
    use_weighted_sampler: bool = False
    sampler_power: float = 0.5
    use_advanced_aug: bool = False
    head_epochs: int = 5
    finetune_epochs: int = 15
    unfreeze_blocks: int = 2
    head_lr: float = 1e-3
    backbone_lr: float = 1e-4
    patience: int = 5
    batch_size: int = 8
    grad_accum_steps: int = 2
    seed: int = DEFAULT_SEED


def _extract_comparison_row(
    exp_id: str,
    description: str,
    config_dict: dict[str, Any],
    val_metrics: dict[str, Any],
    duration_sec: float | None,
    peak_vram_mb: float | None,
    peak_ram_mb: float | None,
    checkpoint_path: str,
) -> dict[str, Any]:
    """Flatten validation metrics into a single comparison table row."""
    per_cls = val_metrics["per_class"]
    return {
        "exp_id": exp_id,
        "description": description,
        "image_size": config_dict.get("image_size", 224),
        "loss_type": config_dict.get("loss", config_dict.get("loss_type", "weighted_ce")),
        "weighted_sampler": bool(config_dict.get("use_weighted_sampler", False)),
        "advanced_aug": bool(config_dict.get("use_advanced_aug", False)),
        "checkpoint_epoch": int(val_metrics.get("checkpoint_epoch", -1)),
        "val_macro_f1": round(float(val_metrics["macro_f1"]), 4),
        "val_accuracy": round(float(val_metrics["accuracy"]), 4),
        "val_balanced_acc": round(float(val_metrics["balanced_accuracy"]), 4),
        "val_qwk": round(float(val_metrics["quadratic_weighted_kappa"]), 4),
        "recall_0_no_dr": round(float(per_cls["0"]["recall"]), 4),
        "recall_1_mild": round(float(per_cls["1"]["recall"]), 4),
        "recall_2_moderate": round(float(per_cls["2"]["recall"]), 4),
        "recall_3_severe": round(float(per_cls["3"]["recall"]), 4),
        "recall_4_pdr": round(float(per_cls["4"]["recall"]), 4),
        "duration_sec": round(float(duration_sec), 2) if duration_sec is not None else None,
        "peak_vram_alloc_mb": round(float(peak_vram_mb), 1) if peak_vram_mb is not None else None,
        "peak_process_ram_mb": round(float(peak_ram_mb), 1) if peak_ram_mb is not None else None,
        "checkpoint_path": checkpoint_path,
    }


def _selection_key(row: dict[str, Any]) -> tuple[float, float, float, float, float]:
    """Rank candidates by Macro F1, Severe NPDR recall, PDR recall, QWK, Accuracy."""
    return (
        float(row["val_macro_f1"]),
        float(row["recall_3_severe"]),
        float(row["recall_4_pdr"]),
        float(row["val_qwk"]),
        float(row["val_accuracy"]),
    )


def _run_single_experiment(
    spec: ExperimentSpec,
    train_csv: Path,
    val_csv: Path,
    experiments_dir: Path,
    cache_dir: Path | None,
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Execute one controlled experiment and save all required artifacts."""
    exp_dir = experiments_dir / spec.exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = exp_dir / "checkpoint.pt"

    with open(exp_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(spec), f, indent=2)

    print(f"\n============================================================")
    print(f"Running Experiment: {spec.exp_id} — {spec.description}")
    print(f"============================================================")

    summary = train_pipeline(
        train_csv=train_csv,
        val_csv=val_csv,
        checkpoint_path=ckpt_path,
        artifacts_dir=exp_dir,
        head_epochs=spec.head_epochs,
        finetune_epochs=spec.finetune_epochs,
        unfreeze_blocks=spec.unfreeze_blocks,
        head_lr=spec.head_lr,
        backbone_lr=spec.backbone_lr,
        patience=spec.patience,
        batch_size=spec.batch_size,
        num_workers=(0 if cache_dir is not None else None),
        grad_accum_steps=spec.grad_accum_steps,
        seed=spec.seed,
        pretrained=True,
        overwrite_checkpoint=overwrite,
        image_size=(spec.image_size, spec.image_size),
        loss_type=spec.loss_type,
        weight_power=spec.weight_power,
        effective_beta=spec.effective_beta,
        focal_gamma=spec.focal_gamma,
        label_smoothing=spec.label_smoothing,
        use_weighted_sampler=spec.use_weighted_sampler,
        sampler_power=spec.sampler_power,
        use_advanced_aug=spec.use_advanced_aug,
        cache_dir=cache_dir,
        save_recovery=False,
        max_train_batches=max_train_batches,
        max_val_batches=max_val_batches,
    )

    val_metrics = summary.get("val_eval")
    if val_metrics is None:
        val_metrics = evaluate_validation_checkpoint(
            checkpoint_path=ckpt_path,
            val_csv=val_csv,
            artifacts_dir=exp_dir,
            cache_dir=cache_dir,
            batch_size=max(8, spec.batch_size),
        )

    with open(exp_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return _extract_comparison_row(
        exp_id=spec.exp_id,
        description=spec.description,
        config_dict=asdict(spec),
        val_metrics=val_metrics,
        duration_sec=summary.get("total_duration_sec"),
        peak_vram_mb=summary.get("max_peak_vram_alloc_mb"),
        peak_ram_mb=summary.get("peak_process_ram_mb"),
        checkpoint_path=str(ckpt_path),
    )


def run_optimization_suite(
    train_csv: Path = PROCESSED_DATA_DIR / "train.csv",
    val_csv: Path = PROCESSED_DATA_DIR / "val.csv",
    baseline_checkpoint: Path = MODELS_DIR / "best_model.pt",
    experiments_dir: Path = EXPERIMENTS_DIR,
    head_epochs: int = 5,
    finetune_epochs: int = 15,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Run controlled imbalance, resolution (224 vs 300), and augmentation experiments."""
    experiments_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    if smoke_test:
        head_epochs = 1
        finetune_epochs = 1
        max_tr_batches: int | None = 8
        max_va_batches: int | None = 4
    else:
        max_tr_batches = None
        max_va_batches = None

    print("Preparing train+val-only image caches (224x224 and 300x300)...")
    cache_224 = build_resized_image_cache(
        [train_csv, val_csv], (224, 224), ARTIFACTS_DIR / "cache_224"
    )
    cache_300 = build_resized_image_cache(
        [train_csv, val_csv], (300, 300), ARTIFACTS_DIR / "cache_300"
    )

    if baseline_checkpoint.exists():
        base_dir = experiments_dir / "exp0_baseline"
        base_val = evaluate_validation_checkpoint(
            checkpoint_path=baseline_checkpoint,
            val_csv=val_csv,
            artifacts_dir=base_dir,
            cache_dir=cache_224,
        )
        base_summary_path = ARTIFACTS_DIR / "training_summary.json"
        base_sum = (
            json.loads(base_summary_path.read_text(encoding="utf-8"))
            if base_summary_path.exists()
            else {}
        )
        rows.append(
            _extract_comparison_row(
                exp_id="exp0_baseline",
                description="Baseline Phase 3B (224x224, Class-Weighted CE p=0.75)",
                config_dict={"image_size": 224, "loss": "weighted_ce", "use_weighted_sampler": False, "use_advanced_aug": False},
                val_metrics=base_val,
                duration_sec=base_sum.get("total_duration_sec"),
                peak_vram_mb=base_sum.get("max_peak_vram_alloc_mb"),
                peak_ram_mb=base_sum.get("peak_process_ram_mb"),
                checkpoint_path=str(baseline_checkpoint),
            )
        )

    imbalance_specs = [
        ExperimentSpec(
            exp_id="exp1_weighted_sampler",
            description="224x224 + Tempered WeightedRandomSampler (p=0.5) + Unweighted CE",
            image_size=224,
            loss_type="ce",
            use_weighted_sampler=True,
            sampler_power=0.5,
            head_epochs=head_epochs,
            finetune_epochs=finetune_epochs,
        ),
        ExperimentSpec(
            exp_id="exp2_focal_loss",
            description="224x224 + Focal Loss (gamma=2.0, alpha=class_weights p=0.75)",
            image_size=224,
            loss_type="focal",
            focal_gamma=2.0,
            weight_power=0.75,
            head_epochs=head_epochs,
            finetune_epochs=finetune_epochs,
        ),
        ExperimentSpec(
            exp_id="exp3_effective_weights",
            description="224x224 + Effective-Number Class Weighting (beta=0.999)",
            image_size=224,
            loss_type="effective_ce",
            effective_beta=0.999,
            head_epochs=head_epochs,
            finetune_epochs=finetune_epochs,
        ),
    ]

    imbalance_rows: list[dict[str, Any]] = []
    for spec in imbalance_specs:
        row = _run_single_experiment(
            spec,
            train_csv=train_csv,
            val_csv=val_csv,
            experiments_dir=experiments_dir,
            cache_dir=cache_224,
            max_train_batches=max_tr_batches,
            max_val_batches=max_va_batches,
        )
        rows.append(row)
        imbalance_rows.append(row)

    best_imbalance_row = max(imbalance_rows, key=_selection_key)
    winning_spec = next(s for s in imbalance_specs if s.exp_id == best_imbalance_row["exp_id"])

    res_specs = [
        ExperimentSpec(
            exp_id="exp4_res300_weighted_ce_adv_aug",
            description="300x300 + Class-Weighted CE (p=0.75) + Conservative Adv Aug",
            image_size=300,
            loss_type="weighted_ce",
            weight_power=0.75,
            use_advanced_aug=True,
            head_epochs=head_epochs,
            finetune_epochs=finetune_epochs,
            batch_size=8,
            grad_accum_steps=2,
        ),
        ExperimentSpec(
            exp_id="exp5_res300_best_imbalance_adv_aug",
            description=f"300x300 + {winning_spec.loss_type}/sampler={winning_spec.use_weighted_sampler} + Adv Aug",
            image_size=300,
            loss_type=winning_spec.loss_type,
            weight_power=winning_spec.weight_power,
            effective_beta=winning_spec.effective_beta,
            focal_gamma=winning_spec.focal_gamma,
            use_weighted_sampler=winning_spec.use_weighted_sampler,
            sampler_power=winning_spec.sampler_power,
            use_advanced_aug=True,
            head_epochs=head_epochs,
            finetune_epochs=finetune_epochs,
            batch_size=8,
            grad_accum_steps=2,
        ),
    ]

    for spec in res_specs:
        row = _run_single_experiment(
            spec,
            train_csv=train_csv,
            val_csv=val_csv,
            experiments_dir=experiments_dir,
            cache_dir=cache_300,
            max_train_batches=max_tr_batches,
            max_val_batches=max_va_batches,
        )
        rows.append(row)

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(experiments_dir / "comparison_table.csv", index=False)

    ranked_rows = sorted(rows, key=_selection_key, reverse=True)
    best_overall = ranked_rows[0]

    md_lines = [
        "# NetraRakshak AI — Phase 7 Validation Experiment Comparison",
        "",
        "All metrics below were measured strictly on `data/processed/val.csv` (held-out `test.csv` untouched).",
        "",
        "| Experiment | Size | Loss / Sampling | Val Macro-F1 | Val Acc | Val QWK | Severe Recall | PDR Recall | Duration (s) | Peak VRAM (MiB) |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        loss_desc = f"{r['loss_type']}" + (" + sampler" if r["weighted_sampler"] else "") + (" + adv_aug" if r["advanced_aug"] else "")
        md_lines.append(
            f"| `{r['exp_id']}` | {r['image_size']} | {loss_desc} | "
            f"{r['val_macro_f1']:.4f} | {r['val_accuracy']:.4f} | {r['val_qwk']:.4f} | "
            f"{r['recall_3_severe']:.4f} | {r['recall_4_pdr']:.4f} | "
            f"{r['duration_sec']} | {r['peak_vram_alloc_mb']} |"
        )
    md_lines.extend(
        [
            "",
            f"**Top Validation Candidate:** `{best_overall['exp_id']}` "
            f"(Val Macro-F1={best_overall['val_macro_f1']:.4f}, "
            f"Severe Recall={best_overall['recall_3_severe']:.4f}, "
            f"PDR Recall={best_overall['recall_4_pdr']:.4f}, "
            f"QWK={best_overall['val_qwk']:.4f})",
        ]
    )
    (experiments_dir / "comparison_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    selection = {
        "best_validation_candidate": best_overall,
        "ranked_by_validation": ranked_rows,
        "selection_criteria": [
            "1. Validation Macro F1",
            "2. Validation Severe NPDR Recall (Class 3)",
            "3. Validation Proliferative DR Recall (Class 4)",
            "4. Validation Quadratic Weighted Kappa",
            "5. Validation Accuracy",
        ],
    }
    with open(experiments_dir / "candidate_selection.json", "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=2)

    print("\n=== Phase 7 Experiment Comparison (Validation Set) ===")
    print(comp_df[["exp_id", "image_size", "val_macro_f1", "val_accuracy", "val_qwk", "recall_3_severe", "recall_4_pdr"]].to_string(index=False))
    return selection


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run controlled Phase 7 DR optimization experiments.")
    parser.add_argument("--experiments-dir", type=Path, default=EXPERIMENTS_DIR)
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=15)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_optimization_suite(
        experiments_dir=args.experiments_dir,
        head_epochs=args.head_epochs,
        finetune_epochs=args.finetune_epochs,
        smoke_test=args.smoke_test,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
