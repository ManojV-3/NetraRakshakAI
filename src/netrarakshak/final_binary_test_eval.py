"""Single independent held-out test evaluation comparing baseline vs Phase 7 & Phase 9 models.

Strictly run ONCE after all model selection and validation threshold locking completed on val.csv.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_recall_fscore_support,
)

from src.netrarakshak.binary_eval import compute_binary_metrics, derive_binary_labels
from src.netrarakshak.config import ARTIFACTS_DIR, MODELS_DIR, NUM_CLASSES, PROCESSED_DATA_DIR, VALID_LABELS
from src.netrarakshak.model import build_model_by_name
from src.netrarakshak.preprocessing import PreprocessingConfig, _bgr_to_resized_pil, build_transforms


def _eval_ckpt_on_decoded_images(
    ckpt_path: Path,
    bgr_list: list[np.ndarray],
    y5: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    prep_cfg = PreprocessingConfig.from_dict(ckpt["preprocessing_config"])
    arch = str(ckpt.get("backbone", "efficientnet_b0")).lower()
    task = str(ckpt.get("task", "multiclass"))
    num_classes = int(ckpt.get("num_classes", 5))
    model = build_model_by_name(arch=arch, num_classes=num_classes, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    tf = build_transforms(prep_cfg, is_training=False)

    tensors: list[torch.Tensor] = []
    for bgr in bgr_list:
        pil = _bgr_to_resized_pil(bgr, prep_cfg.image_size, fundus_preprocess=prep_cfg.fundus_preprocess)
        tensors.append(tf(pil))

    all_probs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(tensors), 32):
            bx = torch.stack(tensors[start : start + 32]).to(device)
            logits = model(bx).float()
            if task == "binary" or num_classes == 1:
                p = torch.sigmoid(logits.view(-1)).cpu().numpy()
                all_probs.append(p)
            else:
                p = torch.softmax(logits, dim=1).cpu().numpy()
                all_probs.append(p)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    probs = np.concatenate(all_probs, axis=0)
    ybin = derive_binary_labels(y5)

    out: dict[str, Any] = {
        "checkpoint": str(ckpt_path.name if ckpt_path.parent == MODELS_DIR else f"{ckpt_path.parent.name}/{ckpt_path.name}"),
        "arch": arch,
        "task": task,
        "image_size": list(prep_cfg.image_size),
        "fundus_preprocess": prep_cfg.fundus_preprocess,
        "epoch": int(ckpt.get("epoch", -1)),
    }

    if task == "binary" or num_classes == 1:
        out["binary_at_0_50"] = compute_binary_metrics(ybin, probs, threshold=0.50)
        out["binary_at_0_48"] = compute_binary_metrics(ybin, probs, threshold=0.48)
        out["raw_dr_scores"] = probs
    else:
        pdr = np.clip(probs[:, 1:5].sum(axis=1), 0.0, 1.0)
        pred5 = np.argmax(probs, axis=1)
        argmax_bin = (pred5 > 0).astype(np.int64)
        out["binary_argmax"] = compute_binary_metrics(ybin, pdr, y_pred_bin=argmax_bin, threshold=0.50)
        out["binary_prob_sum_0_50"] = compute_binary_metrics(ybin, pdr, threshold=0.50)
        out["multiclass"] = _compute_multiclass_summary(y5, pred5)
        out["raw_probs_5"] = probs
    return out


def _compute_multiclass_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=list(VALID_LABELS), zero_division=0)
    per_class = {
        str(c): {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i, c in enumerate(VALID_LABELS)
    }
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "qwk": round(float(cohen_kappa_score(y_true, y_pred, weights="quadratic")), 4),
        "per_class": per_class,
    }


def main() -> int:
    test_csv = PROCESSED_DATA_DIR / "test.csv"
    df = pd.read_csv(test_csv)
    y5 = df["label"].to_numpy(dtype=np.int64)
    ybin = derive_binary_labels(y5)

    print(f"Decoding {len(df)} held-out test images once for single final evaluation...", flush=True)
    bgr_list = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in df["image_path"]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    candidates = [
        ("baseline_effb0_224", MODELS_DIR / "best_model.pt"),
        ("exp4_effb0_300", ARTIFACTS_DIR / "experiments" / "exp4_res300_weighted_ce_adv_aug" / "checkpoint.pt"),
        ("phase9_bin_effb0_sqcrop_300", ARTIFACTS_DIR / "experiments" / "phase9_bin_effb0_sqcrop_300" / "checkpoint.pt"),
        ("phase9_bin_effb0_graham_300", ARTIFACTS_DIR / "experiments" / "phase9_bin_effb0_graham_300" / "checkpoint.pt"),
        ("phase9_bin_effb2_sqcrop_300", ARTIFACTS_DIR / "experiments" / "phase9_bin_effb2_sqcrop_300" / "checkpoint.pt"),
        ("phase9_bin_effb2_graham_300", ARTIFACTS_DIR / "experiments" / "phase9_bin_effb2_graham_300" / "checkpoint.pt"),
        ("phase9_bin_effb3_sqcrop_300", ARTIFACTS_DIR / "experiments" / "phase9_bin_effb3_sqcrop_300" / "checkpoint.pt"),
        ("phase9_multi_effb2_sqcrop_300", ARTIFACTS_DIR / "experiments" / "phase9_multi_effb2_sqcrop_300" / "checkpoint.pt"),
    ]

    results: dict[str, Any] = {}
    for key, path in candidates:
        if not path.exists():
            continue
        print(f"  Evaluating {key} on held-out test...", flush=True)
        res = _eval_ckpt_on_decoded_images(path, bgr_list, y5, device)
        results[key] = res

    # Two-Stage System C evaluation on held-out test:
    # Stage 1: phase9_bin_effb2_sqcrop_300 (locked threshold 0.48; three-zone [0.25, 0.48])
    # Stage 2: phase9_multi_effb2_sqcrop_300 (5-class severity when DR detected -> argmax across 1..4)
    two_stage_info: dict[str, Any] = {}
    if "phase9_bin_effb2_sqcrop_300" in results and "phase9_multi_effb2_sqcrop_300" in results:
        p_bin = results["phase9_bin_effb2_sqcrop_300"]["raw_dr_scores"]
        p_m5 = results["phase9_multi_effb2_sqcrop_300"]["raw_probs_5"]

        # Crisp two-stage grading at threshold 0.48 (Stage 1 decides 0 vs 1..4; Stage 2 grades 1..4)
        pred_2stage = np.zeros_like(y5)
        dr_mask = p_bin >= 0.48
        pred_2stage[dr_mask] = 1 + np.argmax(p_m5[dr_mask, 1:5], axis=1)
        two_stage_info["binary_at_0_48"] = results["phase9_bin_effb2_sqcrop_300"]["binary_at_0_48"]
        two_stage_info["two_stage_multiclass"] = _compute_multiclass_summary(y5, pred_2stage)

        # Three-zone triage summary ([0.25, 0.48] -> Uncertain)
        no_dr_zone = p_bin < 0.25
        uncertain_zone = (p_bin >= 0.25) & (p_bin < 0.48)
        dr_zone = p_bin >= 0.48
        two_stage_info["three_zone_triage"] = {
            "no_dr_detected_count": int(no_dr_zone.sum()),
            "no_dr_detected_false_negatives": int((no_dr_zone & (ybin == 1)).sum()),
            "uncertain_count": int(uncertain_zone.sum()),
            "uncertain_true_dr": int((uncertain_zone & (ybin == 1)).sum()),
            "uncertain_true_no_dr": int((uncertain_zone & (ybin == 0)).sum()),
            "dr_detected_count": int(dr_zone.sum()),
            "dr_detected_true_positives": int((dr_zone & (ybin == 1)).sum()),
            "dr_detected_false_positives": int((dr_zone & (ybin == 0)).sum()),
        }

    # Strip raw numpy arrays before serializing JSON
    clean_results: dict[str, Any] = {}
    for k, v in results.items():
        clean_results[k] = {ik: iv for ik, iv in v.items() if ik not in ("raw_dr_scores", "raw_probs_5")}

    out_dir = ARTIFACTS_DIR / "evaluation_binary"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "test_samples": int(len(df)),
        "support_no_dr": int((ybin == 0).sum()),
        "support_dr": int((ybin == 1).sum()),
        "models": clean_results,
        "two_stage_selected": two_stage_info,
    }
    (out_dir / "final_test_comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Print crisp Markdown-style summary
    print("\n=== FINAL HELD-OUT TEST BINARY COMPARISON (n=505; 257 No DR, 248 DR) ===", flush=True)
    for k, v in clean_results.items():
        if v["task"] == "binary":
            m = v["binary_at_0_50"]
            print(
                f"{k:32s} | thr=0.50 | Sens={m['sensitivity']:.4f} Spec={m['specificity']:.4f} "
                f"BalAcc={m['balanced_accuracy']:.4f} AUC={m['roc_auc']:.4f} PR={m['pr_auc']:.4f} "
                f"FNR={m['fnr']:.4f} FPR={m['fpr']:.4f} (FN={m['fn']:2d}, FP={m['fp']:2d})"
            )
            if k == "phase9_bin_effb2_sqcrop_300":
                m48 = v["binary_at_0_48"]
                print(
                    f"{k + ' [locked@0.48]':32s} | thr=0.48 | Sens={m48['sensitivity']:.4f} Spec={m48['specificity']:.4f} "
                    f"BalAcc={m48['balanced_accuracy']:.4f} AUC={m48['roc_auc']:.4f} PR={m48['pr_auc']:.4f} "
                    f"FNR={m48['fnr']:.4f} FPR={m48['fpr']:.4f} (FN={m48['fn']:2d}, FP={m48['fp']:2d})"
                )
        else:
            ma = v["binary_argmax"]
            mp = v["binary_prob_sum_0_50"]
            mc = v["multiclass"]
            print(
                f"{k + ' [argmax]':32s} | 5clsAcc={mc['accuracy']:.4f} MacroF1={mc['macro_f1']:.4f} QWK={mc['qwk']:.4f} | "
                f"Sens={ma['sensitivity']:.4f} Spec={ma['specificity']:.4f} FN={ma['fn']:2d} FP={ma['fp']:2d}"
            )
            print(
                f"{k + ' [P(DR)>=.5]':32s} | AUC={mp['roc_auc']:.4f} PR={mp['pr_auc']:.4f} | "
                f"Sens={mp['sensitivity']:.4f} Spec={mp['specificity']:.4f} BalAcc={mp['balanced_accuracy']:.4f} "
                f"FNR={mp['fnr']:.4f} FPR={mp['fpr']:.4f} (FN={mp['fn']:2d}, FP={mp['fp']:2d})"
            )

    if two_stage_info:
        mc2 = two_stage_info["two_stage_multiclass"]
        tri = two_stage_info["three_zone_triage"]
        print("\n=== TWO-STAGE & THREE-ZONE TRIAGE ON HELD-OUT TEST ===")
        print(f"Two-Stage 5-Class Metrics: Acc={mc2['accuracy']:.4f} BalAcc={mc2['balanced_accuracy']:.4f} MacroF1={mc2['macro_f1']:.4f} QWK={mc2['qwk']:.4f}")
        print(f"Three-Zone Triage [0.25, 0.48]: {tri}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
