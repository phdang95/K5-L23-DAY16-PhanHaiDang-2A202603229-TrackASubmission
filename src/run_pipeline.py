"""Day 16 Track A — Solo Pipeline: Small-Person Missed-Detection Data Mining (YOLO26n, N=1000, K=100).

100% automated (no manual human check), zero leakage protocol:
1. Loads 1000 COCO-2017 validation images (seed=16) via FiftyOne, checks licenses.
2. Splits allowed images into 200 dev + 800 pool; writes data_manifest.csv (UTF-8).
3. Evaluates 5 GT-free mining strategies on `dev` (200 images, allowed) and auto-picks the best model:
   - m1_clip_zeroshot: CLIP ViT-B/32 wide-scene tiny-pedestrian similarity
   - m2_yolo_lowconf: YOLO26n low-confidence uncertainty (0.15 <= conf < 0.45)
   - m3_tiling_disagreement: 2x2 crop tiling YOLO26n vs full-image YOLO26n disagreement
   - m4_dev_knn_clip: CLIP similarity to actual missed-small-person examples in `dev`
   - m5_ensemble: Combined normalized score (CLIP + Tiling + LowConf + Dev-kNN + Blur + ImageHash dedup)
4. Locks the winning strategy as `proposed` and compares against `baseline` (Random, seed=16) on `pool` (K=100).
5. Post-lock: opens `pool_gt_hidden` to export selected.csv, ablation.csv, confusion_matrix.csv,
   confusion_matrices.png, dev_benchmark.csv, fig_01..03.png, metrics_summary.json, and updates submission.json.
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
from ultralytics import YOLO

# --- Fixed Protocol Constants ---
SEED = 16
MAX_SAMPLES = 1000
DEV_COUNT = 200
DEV_K_BENCH = 25
K_BUDGET = 100
CONF_THRESH = 0.30
LOW_CONF_MIN = 0.15
IOU_THRESH = 0.50
SMALL_H_PX = 32.0
SMALL_AREA_PX2 = 1024.0
PHASH_MAX_DIST = 5
BLUR_MIN_VAR = 20.0
YOLO_PERSON_CLASS = 0  # Ultralytics COCO class index for 'person'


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
            boxes.append([rx * width, ry * height, (rx + rw) * width, (ry + rh) * height])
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


def detect_persons(detector: YOLO, pil_img: Image.Image, device: str) -> tuple[list[list[float]], list[float]]:
    """Run YOLO26n inference for class 'person' (class 0) and return (boxes_xyxy, scores)."""
    res = detector.predict(pil_img, conf=LOW_CONF_MIN, classes=[YOLO_PERSON_CLASS], device=device, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return ([], [])
    return (res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist())


def detect_tiling_disagreement(
    detector: YOLO,
    pil_img: Image.Image,
    full_boxes: list[list[float]],
    full_scores: list[float],
    device: str,
) -> float:
    """Run YOLO26n on 2x2 overlapping tiles; count small persons found in tiles but missed in full image."""
    w, h = pil_img.size
    mid_x, mid_y = w // 2, h // 2
    pad_x, pad_y = int(w * 0.08), int(h * 0.08)
    crops = [
        (0, 0, min(w, mid_x + pad_x), min(h, mid_y + pad_y)),
        (max(0, mid_x - pad_x), 0, w, min(h, mid_y + pad_y)),
        (0, max(0, mid_y - pad_y), min(w, mid_x + pad_x), h),
        (max(0, mid_x - pad_x), max(0, mid_y - pad_y), w, h),
    ]
    full_valid = [b for b, s in zip(full_boxes, full_scores) if s >= CONF_THRESH]
    disagree_score = 0.0

    for x0, y0, x1, y1 in crops:
        tile = pil_img.crop((x0, y0, x1, y1))
        t_boxes, t_scores = detect_persons(detector, tile, device)
        for tb, ts in zip(t_boxes, t_scores):
            if ts < CONF_THRESH:
                continue
            gx1, gy1, gx2, gy2 = tb[0] + x0, tb[1] + y0, tb[2] + x0, tb[3] + y0
            gbox = [gx1, gy1, gx2, gy2]
            if not is_small_person(gbox):
                continue
            best_iou = max((compute_iou(gbox, fb) for fb in full_valid), default=0.0)
            if best_iou < IOU_THRESH:
                disagree_score += ts
    return disagree_score


def compute_features_for_split(
    records: list[dict[str, Any]],
    detector: YOLO,
    clip_model: Any,
    clip_preprocess: Any,
    pos_feat: torch.Tensor,
    neg_feat: torch.Tensor,
    device: str,
    dev_error_centroid: torch.Tensor | None = None,
) -> list[dict[str, Any]]:
    """Extract GT-free signals for every image in a split."""
    feats: list[dict[str, Any]] = []
    for rec in records:
        sid = rec["sample_id"]
        pil_img = Image.open(rec["filepath"]).convert("RGB")
        gray = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        phash_val = imagehash.phash(pil_img)

        with torch.no_grad():
            c_in = clip_preprocess(pil_img).unsqueeze(0).to(device)
            img_feat = clip_model.encode_image(c_in)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            pos_sim = float((img_feat @ pos_feat.T).mean().item())
            neg_sim = float((img_feat @ neg_feat.T).mean().item())
            clip_net = pos_sim - 0.3 * neg_sim
            knn_sim = float((img_feat @ dev_error_centroid.T).item()) if dev_error_centroid is not None else clip_net

        p_boxes, p_scores = detect_persons(detector, pil_img, device)
        low_cnt = sum(1 for s in p_scores if LOW_CONF_MIN <= s < 0.45)
        low_conf_score = sum(s for s in p_scores if LOW_CONF_MIN <= s < 0.45)
        tiling_score = detect_tiling_disagreement(detector, pil_img, p_boxes, p_scores, device)
        blur_penalty = 1.0 if lap_var < BLUR_MIN_VAR else 0.0

        feats.append({
            "sample_id": sid,
            "img_feat": img_feat.cpu(),
            "p_boxes": p_boxes,
            "p_scores": p_scores,
            "phash": phash_val,
            "lap_var": lap_var,
            "m1_clip_zeroshot": clip_net - blur_penalty,
            "m2_yolo_lowconf": (0.5 * (1.0 if low_cnt > 0 else 0.0) + low_conf_score) - blur_penalty,
            "m3_tiling_disagreement": tiling_score - blur_penalty,
            "m4_dev_knn_clip": knn_sim - blur_penalty,
        })

    # Normalize each raw feature across the split to [0, 1] for fair ensemble
    keys = ["m1_clip_zeroshot", "m2_yolo_lowconf", "m3_tiling_disagreement", "m4_dev_knn_clip"]
    for f in feats:
        f["m5_ensemble"] = 0.0
    for k in keys:
        vals = [f[k] for f in feats]
        vmin, vmax = min(vals), max(vals)
        denom = (vmax - vmin) if (vmax - vmin) > 1e-8 else 1.0
        for f in feats:
            f["m5_ensemble"] += (f[k] - vmin) / denom
    return feats


def select_top_k_dedup(feats: list[dict[str, Any]], score_key: str, k_budget: int, use_dedup: bool = True) -> list[str]:
    ordered = sorted(feats, key=lambda x: (-x[score_key], x["sample_id"]))
    if not use_dedup:
        return [x["sample_id"] for x in ordered[:k_budget]]

    selected: list[str] = []
    kept_hashes: list[Any] = []
    skipped: list[str] = []
    for item in ordered:
        if len(selected) >= k_budget:
            break
        if any((item["phash"] - kh) <= PHASH_MAX_DIST for kh in kept_hashes):
            skipped.append(item["sample_id"])
            continue
        selected.append(item["sample_id"])
        kept_hashes.append(item["phash"])
    for sid in skipped:
        if len(selected) >= k_budget:
            break
        selected.append(sid)
    return selected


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
        color = "#FF3333" if sc >= CONF_THRESH else "#FFA500"
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.6, edgecolor=color, facecolor="none")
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

    # 1. Load 1000 COCO-2017 validation samples
    dataset = foz.load_zoo_dataset(
        "coco-2017",
        split="validation",
        label_types=["detections"],
        max_samples=MAX_SAMPLES,
        shuffle=True,
        seed=SEED,
        include_id=True,
        include_license="url",
        dataset_name="day16-coco-1000",
    )

    manifest_rows: list[dict[str, str]] = []
    allowed_records: list[dict[str, Any]] = []

    for idx, sample in enumerate(dataset, start=1):
        sample_id = f"coco-{idx:04d}"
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

    dev_records = allowed_records[:DEV_COUNT]
    pool_records = allowed_records[DEV_COUNT:]
    allowed_ids_dev = {r["sample_id"] for r in dev_records}
    allowed_ids_pool = {r["sample_id"] for r in pool_records}

    for row in manifest_rows:
        if row["sample_id"] in allowed_ids_dev:
            row["role"] = "dev"
        elif row["sample_id"] in allowed_ids_pool:
            row["role"] = "pool"

    manifest_path = repo_dir / "data_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"[INFO] Wrote {len(manifest_rows)} rows to {manifest_path} (dev={len(dev_records)}, pool={len(pool_records)})")

    # Separate hidden GT from pool (never accessed until post-lock evaluation!)
    pool_gt_hidden: dict[str, list[list[float]]] = {r["sample_id"]: r["gt_person_boxes"] for r in pool_records}
    pool_meta: dict[str, dict[str, Any]] = {
        r["sample_id"]: {k: v for k, v in r.items() if k != "gt_person_boxes"} for r in pool_records
    }

    # 2. Load YOLO26n and CLIP ViT-B/32
    print("[INFO] Loading YOLO26n (yolo26n.pt) and CLIP ViT-B/32...")
    detector = YOLO("yolo26n.pt")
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
        pos_feat = clip_model.encode_text(tokenizer(pos_prompts).to(device))
        pos_feat = pos_feat / pos_feat.norm(dim=-1, keepdim=True)
        neg_feat = clip_model.encode_text(tokenizer(neg_prompts).to(device))
        neg_feat = neg_feat / neg_feat.norm(dim=-1, keepdim=True)

    # 3. Benchmark all 5 strategies on `dev` (allowed!) and auto-pick the best model
    print("[INFO] Extracting features & benchmarking 5 strategies on `dev`...")
    dev_feats = compute_features_for_split(dev_records, detector, clip_model, clip_preprocess, pos_feat, neg_feat, device)
    dev_gt_map = {r["sample_id"]: r["gt_person_boxes"] for r in dev_records}
    dev_has_error: dict[str, bool] = {}
    dev_err_embeds: list[torch.Tensor] = []

    for f in dev_feats:
        sid = f["sample_id"]
        has_err, _ = verify_missed_small_person(dev_gt_map[sid], f["p_boxes"], f["p_scores"])
        dev_has_error[sid] = has_err
        if has_err:
            dev_err_embeds.append(f["img_feat"])

    dev_error_centroid: torch.Tensor | None = None
    if dev_err_embeds:
        c = torch.cat(dev_err_embeds, dim=0).mean(dim=0, keepdim=True).to(device)
        dev_error_centroid = c / c.norm(dim=-1, keepdim=True)
        # Update m4_dev_knn_clip and m5_ensemble on dev for complete benchmark logging
        for f in dev_feats:
            f["m4_dev_knn_clip"] = float((f["img_feat"].to(device) @ dev_error_centroid.T).item()) - (1.0 if f["lap_var"] < BLUR_MIN_VAR else 0.0)

    k_dev = min(DEV_K_BENCH, len(dev_records))
    strategy_keys = [
        "m1_clip_zeroshot",
        "m2_yolo_lowconf",
        "m3_tiling_disagreement",
        "m4_dev_knn_clip",
        "m5_ensemble",
    ]
    dev_bench_rows: list[dict[str, Any]] = []
    for skey in strategy_keys:
        picked = select_top_k_dedup(dev_feats, skey, k_dev, use_dedup=True)
        hits = sum(1 for sid in picked if dev_has_error[sid])
        dev_bench_rows.append({
            "strategy": skey,
            "dev_hits": hits,
            "dev_k": k_dev,
            "dev_precision_pct": round((hits / k_dev) * 100.0, 2) if k_dev > 0 else 0.0,
        })

    dev_bench_rows.sort(key=lambda x: (-x["dev_hits"], x["strategy"]))
    best_strategy = dev_bench_rows[0]["strategy"]
    print(f"[INFO] Auto-selected best strategy on `dev`: {best_strategy} ({dev_bench_rows[0]['dev_precision_pct']}%)")

    with open(evidence_dir / "dev_benchmark.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["strategy", "dev_hits", "dev_k", "dev_precision_pct"])
        writer.writeheader()
        writer.writerows(dev_bench_rows)

    # 4. Run Baseline (Random, seed=16) and all 5 strategies on `pool` (GT-free!)
    print("[INFO] Running GT-free mining on `pool`...")
    pool_feats = compute_features_for_split(
        pool_records, detector, clip_model, clip_preprocess, pos_feat, neg_feat, device, dev_error_centroid
    )
    pool_feat_map = {f["sample_id"]: f for f in pool_feats}
    pool_ids = sorted(pool_meta.keys())
    k_actual = min(K_BUDGET, len(pool_records))

    baseline_ids = random.Random(SEED).sample(pool_ids, k_actual)
    strategy_selections: dict[str, list[str]] = {"baseline_random": baseline_ids}
    for skey in strategy_keys:
        strategy_selections[skey] = select_top_k_dedup(pool_feats, skey, k_actual, use_dedup=True)

    proposed_ids = strategy_selections[best_strategy]

    # 5. Post-Lock Independent Verification (now open pool_gt_hidden!)
    pool_has_error: dict[str, bool] = {}
    pool_missed_gt: dict[str, list[list[float]]] = {}
    for sid in pool_ids:
        f = pool_feat_map[sid]
        has_err, missed_gt = verify_missed_small_person(pool_gt_hidden[sid], f["p_boxes"], f["p_scores"])
        pool_has_error[sid] = has_err
        pool_missed_gt[sid] = missed_gt

    selected_rows: list[dict[str, str]] = []
    results_summary: dict[str, dict[str, Any]] = {}
    shareable_hits: list[tuple[str, list[list[float]]]] = []
    shareable_misses: list[tuple[str, list[list[float]]]] = []

    for method_name, id_list in [("baseline", baseline_ids), ("proposed", proposed_ids)]:
        hits = 0
        for rank_idx, sid in enumerate(id_list, start=1):
            has_err = pool_has_error[sid]
            if has_err:
                hits += 1
            if method_name == "proposed" and pool_meta[sid]["share_allowed"] == "yes":
                if has_err:
                    shareable_hits.append((sid, pool_missed_gt[sid]))
                else:
                    shareable_misses.append((sid, pool_missed_gt[sid]))
            selected_rows.append({
                "method": method_name,
                "rank": str(rank_idx),
                "sample_id": sid,
                "verified": "true" if has_err else "false",
                "reference": "README.md",
            })
        rate = (hits / k_actual) * 100.0 if k_actual > 0 else 0.0
        results_summary[method_name] = {"hits": hits, "k": k_actual, "rate_pct": round(rate, 2)}

    # 6. Generate 3 shareable evidence figures
    fig_specs: list[tuple[str, list[list[float]], str, str]] = []
    for i, (sid, m_gt) in enumerate(shareable_hits[:2], start=1):
        fig_specs.append((sid, m_gt, f"Proposed ({best_strategy}) Hit #{i}", f"evidence/fig_{i:02d}.png"))
    need_more = 3 - len(fig_specs)
    for j, (sid_fail, m_gt_fail) in enumerate(shareable_misses[:need_more], start=1):
        fig_num = len(fig_specs) + 1
        fig_specs.append((sid_fail, m_gt_fail, f"Proposed ({best_strategy}) Limit Case #{j}", f"evidence/fig_{fig_num:02d}.png"))

    ref_map: dict[str, str] = {}
    for sid, m_gt, tag, rel_path in fig_specs:
        f = pool_feat_map[sid]
        draw_evidence_figure(
            pool_meta[sid]["filepath"], sid, m_gt, pool_gt_hidden[sid], f["p_boxes"], f["p_scores"], tag, repo_dir / rel_path
        )
        ref_map[sid] = rel_path

    for row in selected_rows:
        if row["method"] == "proposed" and row["sample_id"] in ref_map:
            row["reference"] = ref_map[row["sample_id"]]

    with open(evidence_dir / "selected.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "rank", "sample_id", "verified", "reference"])
        writer.writeheader()
        writer.writerows(selected_rows)

    # 7. Full 2x2 Confusion Matrix + Ablation comparison across all 6 methods
    ablation_rows: list[dict[str, Any]] = []
    cm_rows: list[dict[str, Any]] = []
    for v_name in ["baseline_random"] + strategy_keys:
        v_set = set(strategy_selections[v_name])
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
            "is_auto_selected_proposed": "yes" if v_name == best_strategy else "no",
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

    with open(evidence_dir / "ablation.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["variant", "hits", "k", "rate_pct", "diff_vs_baseline_pp", "is_auto_selected_proposed"]
        )
        writer.writeheader()
        writer.writerows(ablation_rows)

    with open(evidence_dir / "confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["variant", "pool_total", "tp", "fp", "fn", "tn", "precision_pct", "recall_pct", "f1_pct", "specificity_pct"]
        )
        writer.writeheader()
        writer.writerows(cm_rows)

    # Plot 2x3 Confusion Matrices for all 6 methods
    fig_cm, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, cm in zip(axes.flat, cm_rows):
        mat = np.array([[cm["tp"], cm["fp"]], [cm["fn"], cm["tn"]]])
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=max(1, len(pool_ids)))
        labels_txt = [[f"TP\n{cm['tp']}", f"FP\n{cm['fp']}"], [f"FN\n{cm['fn']}", f"TN\n{cm['tn']}"]]
        for r_i in range(2):
            for c_i in range(2):
                val = mat[r_i, c_i]
                txt_col = "white" if val > len(pool_ids) * 0.45 else "black"
                ax.text(c_i, r_i, labels_txt[r_i][c_i], ha="center", va="center", color=txt_col, fontsize=10, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Has Error (1)", "No Error (0)"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels([f"Sel (K={k_actual})", "Not Sel"])
        tag_star = " [SELECTED]" if cm["variant"] == best_strategy else ""
        ax.set_title(
            f"{cm['variant']}{tag_star}\nPrec={cm['precision_pct']}% | Rec={cm['recall_pct']}% | F1={cm['f1_pct']}%",
            fontsize=9.5, fontweight="bold"
        )
    plt.suptitle(f"Day 16 Track A (YOLO26n) — Selection Confusion Matrix (Pool N={len(pool_ids)}, K={k_actual})", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig_cm.savefig(evidence_dir / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig_cm)

    diff_pp = round(results_summary["proposed"]["rate_pct"] - results_summary["baseline"]["rate_pct"], 2)
    metrics_out = {
        "auto_selected_strategy": best_strategy,
        "dev_benchmark": dev_bench_rows,
        "baseline": results_summary["baseline"],
        "proposed": results_summary["proposed"],
        "diff_percentage_points": diff_pp,
        "ablation": ablation_rows,
        "confusion_matrices": cm_rows,
        "figures": [spec[3] for spec in fig_specs],
    }
    with open(evidence_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2, ensure_ascii=False)

    sub_path = repo_dir / "submission.json"
    if sub_path.exists():
        with open(sub_path, "r", encoding="utf-8") as f:
            sub_data = json.load(f)
        sub_data["status"] = "completed"
        sub_data["protocol"]["proposed"]["name"] = f"Auto-selected on dev ({best_strategy}) from 5 candidates + ImageHash dedup"
        with open(sub_path, "w", encoding="utf-8") as f:
            json.dump(sub_data, f, indent=2, ensure_ascii=False)

    print("\n=== DAY 16 TRACK A RESULTS ===")
    print(f"Auto-picked on dev: {best_strategy}")
    print(f"Baseline (Random) : {results_summary['baseline']['hits']}/{k_actual} ({results_summary['baseline']['rate_pct']}%)")
    print(f"Proposed ({best_strategy}): {results_summary['proposed']['hits']}/{k_actual} ({results_summary['proposed']['rate_pct']}%)")
    print(f"Difference        : {diff_pp:+.2f} percentage points")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Day 16 Track A pipeline.")
    parser.add_argument("--repo-dir", type=Path, default=Path("."), help="Path to submission repo root.")
    parser.add_argument("--checked-by", type=str, default="Phan Hải Đăng", help="Name for rights_checked_by.")
    args = parser.parse_args()
    run_pipeline(args.repo_dir.resolve(), args.checked_by)
