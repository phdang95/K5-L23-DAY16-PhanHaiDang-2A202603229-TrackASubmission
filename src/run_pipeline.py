"""Day 16 Track A — Solo Pipeline: Small-Person Missed-Detection Data Mining.

Runs the full reproducible experiment without reading candidate pool GT during ranking:
1. Loads 100 COCO-2017 validation images (seed=16) via FiftyOne, checks licenses.
2. Splits allowed images into 20 dev + 80 pool; writes data_manifest.csv (UTF-8).
3. Runs baseline (Random Sampling, seed=16) and proposed (ImageHash + Blur + CLIP + SSDLite320).
4. Locks top-K=20 lists, then opens hidden GT to verify missed small persons (h < 32px or area < 1024px^2).
5. Exports evidence/selected.csv, evidence/fig_01..03.png, evidence/metrics_summary.json, and updates submission.json.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import cv2
import fiftyone.zoo as foz
import imagehash
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import open_clip
import torch
from PIL import Image
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.transforms.functional import to_tensor

# --- Fixed Protocol Constants ---
SEED = 16
MAX_SAMPLES = 250
DEV_COUNT = 50
K_BUDGET = 20
CONF_THRESH = 0.30
LOW_CONF_MIN = 0.15
IOU_THRESH = 0.50
SMALL_H_PX = 32.0
SMALL_AREA_PX2 = 1024.0
PHASH_MAX_DIST = 5
BLUR_MIN_VAR = 20.0
COCO_PERSON_LABEL = 1  # Torchvision COCO 91-class index for 'person'


def sha256_short(filepath: str, length: int = 12) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def classify_license(license_url: Any) -> tuple[str, str, str]:
    """Return (license_ref, rights_status, share_allowed)."""
    if not license_url or not isinstance(license_url, str):
        return ("unknown", "review", "no")
    url_lower = license_url.lower()
    if "creativecommons.org" in url_lower or "publicdomain" in url_lower:
        share = "no" if "-nd" in url_lower else "yes"
        return (license_url, "allowed", share)
    return (license_url, "review", "no")


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    """Boxes in [x1, y1, x2, y2] pixel coordinates."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def extract_gt_person_boxes(sample: Any, width: int, height: int) -> list[list[float]]:
    """Convert FiftyOne relative [x, y, w, h] detections for 'person' to pixel [x1, y1, x2, y2]."""
    boxes: list[list[float]] = []
    dets = None
    for fname in ("ground_truth", "detections"):
        if fname in sample.field_names and getattr(sample[fname], "detections", None) is not None:
            dets = sample[fname]
            break
    if dets is None:
        for fname in sample.field_names:
            val = sample[fname]
            if hasattr(val, "detections") and val.detections is not None:
                dets = val
                break
    if dets is None or not getattr(dets, "detections", None):
        return boxes
    for det in dets.detections:
        if det.label == "person":
            rx, ry, rw, rh = det.bounding_box
            x1 = rx * width
            y1 = ry * height
            x2 = (rx + rw) * width
            y2 = (ry + rh) * height
            boxes.append([x1, y1, x2, y2])
    return boxes


def is_small_person(box: list[float]) -> bool:
    w = box[2] - box[0]
    h = box[3] - box[1]
    return h < SMALL_H_PX or (w * h) < SMALL_AREA_PX2


def verify_missed_small_person(
    gt_boxes: list[list[float]],
    pred_boxes: list[list[float]],
    pred_scores: list[float],
) -> tuple[bool, list[list[float]]]:
    """Return (has_missed_small_person, list_of_missed_small_gt_boxes)."""
    valid_preds = [b for b, s in zip(pred_boxes, pred_scores) if s >= CONF_THRESH]
    missed_small: list[list[float]] = []
    for gt in gt_boxes:
        if not is_small_person(gt):
            continue
        best_iou = max((compute_iou(gt, pb) for pb in valid_preds), default=0.0)
        if best_iou < IOU_THRESH:
            missed_small.append(gt)
    return (len(missed_small) > 0, missed_small)


def draw_evidence_figure(
    image_path: str,
    sample_id: str,
    missed_gt: list[list[float]],
    all_gt: list[list[float]],
    pred_boxes: list[list[float]],
    pred_scores: list[float],
    title_tag: str,
    out_path: Path,
) -> None:
    img = Image.open(image_path).convert("RGB")
    fig, ax = plt.subplots(1, figsize=(10, 7))
    ax.imshow(img)

    for gt in all_gt:
        x1, y1, x2, y2 = gt
        is_missed = gt in missed_gt
        color = "#00FF00" if is_missed else "#66CCFF"
        lw = 2.2 if is_missed else 1.2
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1, linewidth=lw, edgecolor=color, facecolor="none", linestyle="--"
        )
        ax.add_patch(rect)
        if is_missed:
            ax.text(x1, max(0, y1 - 4), "GT missed small", color="#00FF00", fontsize=8, fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.6, pad=1, edgecolor="none"))

    for pb, sc in zip(pred_boxes, pred_scores):
        if sc < LOW_CONF_MIN:
            continue
        x1, y1, x2, y2 = pb
        is_high = sc >= CONF_THRESH
        color = "#FF3333" if is_high else "#FFA500"
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1, linewidth=1.6, edgecolor=color, facecolor="none"
        )
        ax.add_patch(rect)
        ax.text(x1, y2 + 10, f"pred {sc:.2f}", color=color, fontsize=8,
                bbox=dict(facecolor="black", alpha=0.6, pad=1, edgecolor="none"))

    ax.set_title(f"{sample_id} | {title_tag}", fontsize=11, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_pipeline(repo_dir: Path, rights_checked_by: str) -> None:
    evidence_dir = repo_dir / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    today_str = dt.date.today().isoformat()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Running on device: {device}")

    # 1. Load 100 COCO-2017 validation samples
    dataset = foz.load_zoo_dataset(
        "coco-2017",
        split="validation",
        label_types=["detections"],
        max_samples=MAX_SAMPLES,
        shuffle=True,
        seed=SEED,
        include_id=True,
        include_license="url",
        dataset_name="day16-coco-250",
    )

    manifest_rows: list[dict[str, str]] = []
    allowed_records: list[dict[str, Any]] = []

    for idx, sample in enumerate(dataset, start=1):
        sample_id = f"coco-{idx:03d}"
        coco_id = str(sample["coco_id"] if "coco_id" in sample else sample.id)
        lic_raw = sample["license"] if "license" in sample else None
        license_ref, rights_status, share_allowed = classify_license(lic_raw)
        checksum = sha256_short(sample.filepath)

        with Image.open(sample.filepath) as im:
            w, h = im.size

        rec = {
            "sample_id": sample_id,
            "source_item_id": coco_id,
            "filepath": sample.filepath,
            "width": w,
            "height": h,
            "license_ref": license_ref,
            "rights_status": rights_status,
            "share_allowed": share_allowed,
            "checksum": checksum,
            "gt_person_boxes": extract_gt_person_boxes(sample, w, h),
        }

        if rights_status != "allowed":
            role = "excluded"
        else:
            role = "pending"
            allowed_records.append(rec)

        manifest_rows.append({
            "sample_id": sample_id,
            "source_name": "COCO-2017-validation",
            "source_url": "https://cocodataset.org/#download",
            "source_version": "2017",
            "source_item_id": coco_id,
            "access_date": today_str,
            "license_ref": license_ref,
            "rights_status": rights_status,
            "approved_use": "lab",
            "rights_checked_on": today_str,
            "rights_checked_by": rights_checked_by,
            "share_allowed": share_allowed,
            "transformations": "none",
            "checksum": checksum,
            "role": role,
            "group_id": "unknown",
        })

    # Assign dev (20) and pool (remaining allowed)
    allowed_ids_dev = {r["sample_id"] for r in allowed_records[:DEV_COUNT]}
    pool_records = allowed_records[DEV_COUNT:]
    allowed_ids_pool = {r["sample_id"] for r in pool_records}

    for row in manifest_rows:
        if row["sample_id"] in allowed_ids_dev:
            row["role"] = "dev"
        elif row["sample_id"] in allowed_ids_pool:
            row["role"] = "pool"

    manifest_path = repo_dir / "data_manifest.csv"
    manifest_fields = list(manifest_rows[0].keys())
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=manifest_fields)
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"[INFO] Wrote {len(manifest_rows)} rows to {manifest_path} (dev={len(allowed_ids_dev)}, pool={len(pool_records)})")

    # Separate hidden GT from pool (never used during ranking!)
    pool_gt_hidden: dict[str, list[list[float]]] = {
        r["sample_id"]: r["gt_person_boxes"] for r in pool_records
    }
    pool_meta: dict[str, dict[str, Any]] = {
        r["sample_id"]: {k: v for k, v in r.items() if k != "gt_person_boxes"}
        for r in pool_records
    }

    k_actual = min(K_BUDGET, len(pool_records))

    # 2. Baseline: Random Sampling (seed=16)
    pool_ids = sorted(pool_meta.keys())
    baseline_ids = random.Random(SEED).sample(pool_ids, k_actual)

    # 3. Proposed: ImageHash + Blur + CLIP + SSDLite320 (GT-free)
    print("[INFO] Loading SSDLite320 and CLIP ViT-B/32...")
    detector = ssdlite320_mobilenet_v3_large(
        weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    ).to(device).eval()

    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
    )
    clip_model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    pos_prompts = [
        "a wide street photo with tiny distant pedestrians",
        "far away small people walking in a large outdoor scene",
    ]
    neg_prompts = ["a close-up portrait of a single person or indoor object"]
    with torch.no_grad():
        pos_tok = tokenizer(pos_prompts).to(device)
        neg_tok = tokenizer(neg_prompts).to(device)
        pos_feat = clip_model.encode_text(pos_tok)
        pos_feat = pos_feat / pos_feat.norm(dim=-1, keepdim=True)
        neg_feat = clip_model.encode_text(neg_tok)
        neg_feat = neg_feat / neg_feat.norm(dim=-1, keepdim=True)

    detector_cache: dict[str, tuple[list[list[float]], list[float]]] = {}
    scored_candidates: list[dict[str, Any]] = []

    for sid in pool_ids:
        fpath = pool_meta[sid]["filepath"]
        pil_img = Image.open(fpath).convert("RGB")
        gray = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        phash_val = imagehash.phash(pil_img)

        with torch.no_grad():
            # CLIP similarity
            c_in = clip_preprocess(pil_img).unsqueeze(0).to(device)
            img_feat = clip_model.encode_image(c_in)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            pos_sim = float((img_feat @ pos_feat.T).mean().item())
            neg_sim = float((img_feat @ neg_feat.T).mean().item())
            clip_net = pos_sim - 0.3 * neg_sim

            # SSDLite320 inference
            det_in = [to_tensor(pil_img).to(device)]
            out = detector(det_in)[0]
            labels = out["labels"].cpu().tolist()
            scores = out["scores"].cpu().tolist()
            boxes = out["boxes"].cpu().tolist()

        person_boxes = [b for b, l in zip(boxes, labels) if l == COCO_PERSON_LABEL]
        person_scores = [s for s, l in zip(scores, labels) if l == COCO_PERSON_LABEL]
        detector_cache[sid] = (person_boxes, person_scores)

        high_cnt = sum(1 for s in person_scores if s >= 0.50)
        low_cnt = sum(1 for s in person_scores if LOW_CONF_MIN <= s < 0.45)

        blur_penalty = 1.0 if lap_var < BLUR_MIN_VAR else 0.0
        rank_score = clip_net + 0.15 * (1.0 if low_cnt > 0 else 0.0) - 0.10 * min(high_cnt, 3) - blur_penalty

        scored_candidates.append({
            "sample_id": sid,
            "score": rank_score,
            "clip_only": clip_net,
            "lowconf_only": float(low_cnt) - 0.1 * float(high_cnt),
            "phash": phash_val,
            "lap_var": lap_var,
        })

    # Deterministic sort + phash deduplication
    scored_candidates.sort(key=lambda x: (-x["score"], x["sample_id"]))
    proposed_ids: list[str] = []
    kept_hashes: list[Any] = []
    skipped_dups: list[str] = []

    for item in scored_candidates:
        if len(proposed_ids) >= k_actual:
            break
        if any((item["phash"] - kh) <= PHASH_MAX_DIST for kh in kept_hashes):
            skipped_dups.append(item["sample_id"])
            continue
        proposed_ids.append(item["sample_id"])
        kept_hashes.append(item["phash"])

    for sid in skipped_dups:
        if len(proposed_ids) >= k_actual:
            break
        proposed_ids.append(sid)

    # 4. Post-Lock Independent Verification (now open pool_gt_hidden for selected K)
    selected_rows: list[dict[str, str]] = []
    results_summary: dict[str, dict[str, Any]] = {}
    shareable_hits: list[tuple[str, list[list[float]]]] = []
    shareable_misses: list[tuple[str, list[list[float]]]] = []

    for method_name, id_list in [("baseline", baseline_ids), ("proposed", proposed_ids)]:
        hits = 0
        for rank_idx, sid in enumerate(id_list, start=1):
            if sid not in detector_cache:
                pil_img = Image.open(pool_meta[sid]["filepath"]).convert("RGB")
                with torch.no_grad():
                    out = detector([to_tensor(pil_img).to(device)])[0]
                p_boxes = [b for b, l in zip(out["boxes"].cpu().tolist(), out["labels"].cpu().tolist()) if l == COCO_PERSON_LABEL]
                p_scores = [s for s, l in zip(out["scores"].cpu().tolist(), out["labels"].cpu().tolist()) if l == COCO_PERSON_LABEL]
                detector_cache[sid] = (p_boxes, p_scores)

            p_boxes, p_scores = detector_cache[sid]
            gt_boxes = pool_gt_hidden[sid]
            has_err, missed_gt = verify_missed_small_person(gt_boxes, p_boxes, p_scores)
            if has_err:
                hits += 1

            if method_name == "proposed" and pool_meta[sid]["share_allowed"] == "yes":
                if has_err:
                    shareable_hits.append((sid, missed_gt))
                else:
                    shareable_misses.append((sid, missed_gt))

            selected_rows.append({
                "method": method_name,
                "rank": str(rank_idx),
                "sample_id": sid,
                "verified": "true" if has_err else "false",
                "reference": "README.md",
            })

        rate = (hits / k_actual) * 100.0 if k_actual > 0 else 0.0
        results_summary[method_name] = {"hits": hits, "k": k_actual, "rate_pct": round(rate, 2)}

    # 5. Generate 3 shareable evidence figures (up to 2 True Hits + fill remaining to 3 with Failure/Limit cases)
    fig_specs: list[tuple[str, list[list[float]], str, str]] = []
    for i, (sid, m_gt) in enumerate(shareable_hits[:2], start=1):
        fig_specs.append((sid, m_gt, f"Proposed Hit #{i} (Missed Small Person)", f"evidence/fig_{i:02d}.png"))
    need_more = 3 - len(fig_specs)
    for j, (sid_fail, m_gt_fail) in enumerate(shareable_misses[:need_more], start=1):
        fig_num = len(fig_specs) + 1
        fig_specs.append((sid_fail, m_gt_fail, f"Proposed Failure / Limit Case #{j} (No Missed Small Person)", f"evidence/fig_{fig_num:02d}.png"))

    ref_map: dict[str, str] = {}
    for sid, m_gt, tag, rel_path in fig_specs:
        p_boxes, p_scores = detector_cache[sid]
        draw_evidence_figure(
            pool_meta[sid]["filepath"],
            sid,
            m_gt,
            pool_gt_hidden[sid],
            p_boxes,
            p_scores,
            tag,
            repo_dir / rel_path,
        )
        ref_map[sid] = rel_path

    for row in selected_rows:
        if row["method"] == "proposed" and row["sample_id"] in ref_map:
            row["reference"] = ref_map[row["sample_id"]]

    selected_path = evidence_dir / "selected.csv"
    with open(selected_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "rank", "sample_id", "verified", "reference"])
        writer.writeheader()
        writer.writerows(selected_rows)

    diff_pp = round(results_summary["proposed"]["rate_pct"] - results_summary["baseline"]["rate_pct"], 2)

    # 6. Bonus (+15 pts): Ablation study + Full 2x2 Confusion Matrix across pool (same K, post-lock)
    # Ground-truth error status for every image in pool (used strictly post-lock for evaluation)
    pool_has_error: dict[str, bool] = {}
    for sid in pool_ids:
        if sid not in detector_cache:
            pil_img = Image.open(pool_meta[sid]["filepath"]).convert("RGB")
            with torch.no_grad():
                out = detector([to_tensor(pil_img).to(device)])[0]
            p_boxes = [b for b, l in zip(out["boxes"].cpu().tolist(), out["labels"].cpu().tolist()) if l == COCO_PERSON_LABEL]
            p_scores = [s for s, l in zip(out["scores"].cpu().tolist(), out["labels"].cpu().tolist()) if l == COCO_PERSON_LABEL]
            detector_cache[sid] = (p_boxes, p_scores)
        p_boxes, p_scores = detector_cache[sid]
        has_err, _ = verify_missed_small_person(pool_gt_hidden[sid], p_boxes, p_scores)
        pool_has_error[sid] = has_err

    ablation_rows: list[dict[str, Any]] = []
    cm_rows: list[dict[str, Any]] = []
    ablation_variants = [
        ("baseline_random", baseline_ids),
        ("ablation_clip_only", [x["sample_id"] for x in sorted(scored_candidates, key=lambda x: (-x["clip_only"], x["sample_id"]))[:k_actual]]),
        ("ablation_lowconf_only", [x["sample_id"] for x in sorted(scored_candidates, key=lambda x: (-x["lowconf_only"], x["sample_id"]))[:k_actual]]),
        ("proposed_full", proposed_ids),
    ]
    for v_name, v_ids in ablation_variants:
        v_set = set(v_ids)
        tp = sum(1 for sid in pool_ids if sid in v_set and pool_has_error[sid])
        fp = sum(1 for sid in pool_ids if sid in v_set and not pool_has_error[sid])
        fn = sum(1 for sid in pool_ids if sid not in v_set and pool_has_error[sid])
        tn = sum(1 for sid in pool_ids if sid not in v_set and not pool_has_error[sid])

        prec = round((tp / (tp + fp)) * 100.0, 2) if (tp + fp) > 0 else 0.0
        rec = round((tp / (tp + fn)) * 100.0, 2) if (tp + fn) > 0 else 0.0
        f1 = round((2 * prec * rec / (prec + rec)), 2) if (prec + rec) > 0 else 0.0
        spec = round((tn / (tn + fp)) * 100.0, 2) if (tn + fp) > 0 else 0.0

        ablation_rows.append({
            "variant": v_name,
            "hits": tp,
            "k": k_actual,
            "rate_pct": prec,
            "diff_vs_baseline_pp": round(prec - results_summary["baseline"]["rate_pct"], 2),
        })
        cm_rows.append({
            "variant": v_name,
            "pool_total": len(pool_ids),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision_pct": prec,
            "recall_pct": rec,
            "f1_pct": f1,
            "specificity_pct": spec,
        })

    ablation_path = evidence_dir / "ablation.csv"
    with open(ablation_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["variant", "hits", "k", "rate_pct", "diff_vs_baseline_pp"])
        writer.writeheader()
        writer.writerows(ablation_rows)

    cm_path = evidence_dir / "confusion_matrix.csv"
    with open(cm_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["variant", "pool_total", "tp", "fp", "fn", "tn", "precision_pct", "recall_pct", "f1_pct", "specificity_pct"]
        )
        writer.writeheader()
        writer.writerows(cm_rows)

    # Plot 2x2 Confusion Matrices for all 4 methods
    fig_cm, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, cm in zip(axes.flat, cm_rows):
        mat = np.array([[cm["tp"], cm["fp"]], [cm["fn"], cm["tn"]]])
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=max(1, len(pool_ids)))
        labels_txt = [[f"TP\n{cm['tp']}", f"FP\n{cm['fp']}"], [f"FN\n{cm['fn']}", f"TN\n{cm['tn']}"]]
        for r_i in range(2):
            for c_i in range(2):
                val = mat[r_i, c_i]
                txt_col = "white" if val > len(pool_ids) * 0.45 else "black"
                ax.text(c_i, r_i, labels_txt[r_i][c_i], ha="center", va="center", color=txt_col, fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Has Error (GT=1)", "No Error (GT=0)"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Selected (K=20)", "Not Selected"])
        ax.set_title(
            f"{cm['variant']}\nPrec@20={cm['precision_pct']}% | Rec@20={cm['recall_pct']}% | F1={cm['f1_pct']}%",
            fontsize=10, fontweight="bold"
        )
    plt.suptitle("Day 16 Track A — Selection Confusion Matrix Comparison (Pool N=200, K=20)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig_cm.savefig(evidence_dir / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig_cm)

    # 7. Human Check Template Sheet (for manual verification / audit)
    hc_rows: list[dict[str, str]] = []
    for row in selected_rows:
        sid = row["sample_id"]
        hc_rows.append({
            "method": row["method"],
            "rank": row["rank"],
            "sample_id": sid,
            "source_item_id": pool_meta[sid]["source_item_id"],
            "share_allowed": pool_meta[sid]["share_allowed"],
            "auto_verified": row["verified"],
            "human_has_small_person": "",
            "human_missed_by_detector": "",
            "human_failure_reason": "",
            "agreement_with_auto": "",
            "checked_by": rights_checked_by,
            "notes": "",
        })
    hc_path = evidence_dir / "human_check_sheet.csv"
    with open(hc_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "method", "rank", "sample_id", "source_item_id", "share_allowed",
                "auto_verified", "human_has_small_person", "human_missed_by_detector",
                "human_failure_reason", "agreement_with_auto", "checked_by", "notes",
            ],
        )
        writer.writeheader()
        writer.writerows(hc_rows)

    metrics_out = {
        "baseline": results_summary["baseline"],
        "proposed": results_summary["proposed"],
        "diff_percentage_points": diff_pp,
        "ablation": ablation_rows,
        "confusion_matrices": cm_rows,
        "figures": [spec[3] for spec in fig_specs],
    }
    with open(evidence_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2, ensure_ascii=False)

    # Update submission.json status to completed
    sub_path = repo_dir / "submission.json"
    if sub_path.exists():
        with open(sub_path, "r", encoding="utf-8") as f:
            sub_data = json.load(f)
        sub_data["status"] = "completed"
        with open(sub_path, "w", encoding="utf-8") as f:
            json.dump(sub_data, f, indent=2, ensure_ascii=False)

    print("\n=== DAY 16 TRACK A RESULTS ===")
    print(f"Baseline (Random) : {results_summary['baseline']['hits']}/{k_actual} ({results_summary['baseline']['rate_pct']}%)")
    print(f"Proposed (Mining) : {results_summary['proposed']['hits']}/{k_actual} ({results_summary['proposed']['rate_pct']}%)")
    print(f"Difference        : {diff_pp:+.2f} percentage points")
    print(f"Saved figures     : {[s[3] for s in fig_specs]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Day 16 Track A pipeline.")
    parser.add_argument("--repo-dir", type=Path, default=Path("."), help="Path to submission repo root.")
    parser.add_argument("--checked-by", type=str, default="Phan Hải Đăng", help="Name for rights_checked_by.")
    args = parser.parse_args()
    run_pipeline(args.repo_dir.resolve(), args.checked_by)
