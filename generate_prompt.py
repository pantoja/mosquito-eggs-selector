"""
generate_prompt.py

1. Samples labeled training images and sends them to Claude with their
   ground-truth boxes drawn, asking it to generate a GroundingDINO prompt.
2. Evaluates the generated prompt on the test set and reports precision/recall
   vs ground truth labels.

Usage:
    export ANTHROPIC_API_KEY="sk-..."
    python generate_prompt.py
    python generate_prompt.py --n-samples 12 --n-eval 50
    python generate_prompt.py --test-only --prompt "dark oval egg on paper"
"""

import argparse
import base64
import os
import random
from pathlib import Path

import anthropic
import cv2
import numpy as np
from autodistill.detection import CaptionOntology
from autodistill_grounding_dino import GroundingDINO

TRAIN_IMG_DIR = Path("labeled dataset/train/images")
TRAIN_LBL_DIR = Path("labeled dataset/train/labels")
TEST_IMG_DIR = Path("labeled dataset/test/images")
TEST_LBL_DIR = Path("labeled dataset/test/labels")

BOX_THRESHOLD = 0.35
TEXT_THRESHOLD = 0.25
MAX_BOX_FRACTION = 0.15  # discard boxes wider/taller than 15% of image


# ── image helpers ─────────────────────────────────────────────────────────────

def draw_gt_boxes(img_path: Path, lbl_path: Path) -> np.ndarray:
    """Return cv2 image with ground-truth bounding boxes drawn in green."""
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    for line in lbl_path.read_text(encoding="utf-8").strip().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return img


def to_base64_jpg(img: np.ndarray) -> str:
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.standard_b64encode(buf.tobytes()).decode("utf-8")


def read_gt_boxes(lbl_path: Path) -> list:
    """Return list of [cx, cy, w, h] (normalized) from a YOLO label file."""
    if not lbl_path.exists():
        return []
    boxes = []
    for line in lbl_path.read_text(encoding="utf-8").strip().splitlines():
        parts = line.split()
        if len(parts) == 5:
            boxes.append([float(p) for p in parts[1:]])
    return boxes


# ── prompt generation ─────────────────────────────────────────────────────────

def generate_prompt(n_samples: int) -> str:
    """Sample training images, send to Claude, return a GroundingDINO prompt."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("Set the ANTHROPIC_API_KEY environment variable.")

    # Pick images that have at least 1 annotation
    candidates = [
        p for p in TRAIN_IMG_DIR.glob("*.jpg")
        if (TRAIN_LBL_DIR / p.with_suffix(".txt").name).exists()
        and (TRAIN_LBL_DIR / p.with_suffix(".txt").name).read_text().strip()
    ]
    sampled = random.sample(candidates, min(n_samples, len(candidates)))

    client = anthropic.Anthropic(api_key=api_key)

    content = [
        {
            "type": "text",
            "text": (
                "I am building an object detector for Aedes aegypti mosquito eggs "
                "in microscopy images. Below are training images with green boxes "
                "marking the eggs I want to detect. Study the visual appearance of "
                "the marked eggs carefully."
            ),
        }
    ]

    for img_path in sampled:
        lbl_path = TRAIN_LBL_DIR / img_path.with_suffix(".txt").name
        n_eggs = len(read_gt_boxes(lbl_path))
        annotated = draw_gt_boxes(img_path, lbl_path)
        content.append({
            "type": "text",
            "text": f"[{img_path.name} — {n_eggs} egg(s) marked]",
        })
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": to_base64_jpg(annotated),
            },
        })

    content.append({
        "type": "text",
        "text": (
            "Based on what you see in the green boxes, write a short detection prompt "
            "(8–15 words) for GroundingDINO. The prompt must describe only the visual "
            "appearance of the eggs — their shape, color, size relative to the "
            "background, and texture. GroundingDINO performs best with simple noun "
            "phrases that describe what the object looks like. Do NOT use biological "
            "names. Do NOT add explanations. Reply with just the prompt text."
        ),
    })

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=80,
        messages=[{"role": "user", "content": content}],
    )
    return response.content[0].text.strip().strip('"').strip("'")


# ── evaluation ────────────────────────────────────────────────────────────────

def iou(b1: list, b2: list) -> float:
    """IoU between two [x1,y1,x2,y2] boxes in pixels."""
    xi1, yi1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    xi2, yi2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def yolo_to_xyxy(cx, cy, bw, bh, img_w, img_h) -> list:
    x1 = (cx - bw / 2) * img_w
    y1 = (cy - bh / 2) * img_h
    x2 = (cx + bw / 2) * img_w
    y2 = (cy + bh / 2) * img_h
    return [x1, y1, x2, y2]


def evaluate(prompt: str, n_eval: int, iou_thresh: float = 0.5) -> dict:
    """Run GroundingDINO on test images, compare with ground truth."""
    print(f"\nEvaluating prompt: \"{prompt}\"")
    print(f"IoU threshold: {iou_thresh}  |  box filter: ≤{MAX_BOX_FRACTION:.0%} of image\n")

    model = GroundingDINO(
        ontology=CaptionOntology({prompt: "egg"}),
        box_threshold=BOX_THRESHOLD,
        text_threshold=TEXT_THRESHOLD,
    )

    test_images = sorted(TEST_IMG_DIR.glob("*.jpg"))
    if n_eval < len(test_images):
        test_images = random.sample(test_images, n_eval)
        print(f"  (evaluating on {n_eval} randomly sampled test images)")

    tp = fp = fn = 0

    for img_path in sorted(test_images):
        lbl_path = TEST_LBL_DIR / img_path.with_suffix(".txt").name
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]

        # Ground truth in pixel xyxy
        gt = [yolo_to_xyxy(*b, w, h) for b in read_gt_boxes(lbl_path)]

        # Predictions — filter large false-positive boxes
        detections = model.predict(str(img_path))
        preds = []
        for x1, y1, x2, y2 in detections.xyxy:
            bw_frac = (x2 - x1) / w
            bh_frac = (y2 - y1) / h
            if bw_frac <= MAX_BOX_FRACTION and bh_frac <= MAX_BOX_FRACTION:
                preds.append([x1, y1, x2, y2])

        # Match predictions to ground truth greedily by IoU
        matched_gt = set()
        matched_pred = set()
        for pi, pred in enumerate(preds):
            best_iou, best_gi = 0.0, -1
            for gi, gt_box in enumerate(gt):
                if gi in matched_gt:
                    continue
                v = iou(pred, gt_box)
                if v > best_iou:
                    best_iou, best_gi = v, gi
            if best_iou >= iou_thresh:
                matched_gt.add(best_gi)
                matched_pred.add(pi)

        img_tp = len(matched_pred)
        img_fp = len(preds) - img_tp
        img_fn = len(gt) - img_tp
        tp += img_tp
        fp += img_fp
        fn += img_fn

        status = f"TP={img_tp} FP={img_fp} FN={img_fn}"
        print(f"  {img_path.name}: gt={len(gt)} pred={len(preds)}  {status}")

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print(f"\n── Results ──────────────────────────────")
    print(f"  TP={tp}  FP={fp}  FN={fn}")
    print(f"  Precision : {precision:.3f}")
    print(f"  Recall    : {recall:.3f}")
    print(f"  F1        : {f1:.3f}")
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate autodistill prompt via Claude and evaluate on test set")
    parser.add_argument("--n-samples", type=int, default=10, help="Training images to show Claude (default: 10)")
    parser.add_argument("--n-eval", type=int, default=50, help="Test images to evaluate on (default: 50)")
    parser.add_argument("--iou-thresh", type=float, default=0.5, help="IoU threshold for TP matching (default: 0.5)")
    parser.add_argument("--test-only", action="store_true", help="Skip prompt generation, use --prompt directly")
    parser.add_argument("--prompt", default=None, help="Prompt to use with --test-only")
    args = parser.parse_args()

    if args.test_only:
        if not args.prompt:
            parser.error("--test-only requires --prompt")
        prompt = args.prompt
    else:
        print(f"Generating prompt from {args.n_samples} training images...")
        prompt = generate_prompt(args.n_samples)
        print(f"\nGenerated prompt: \"{prompt}\"")
        # Save to file for reuse
        Path("generated_prompt.txt").write_text(prompt, encoding="utf-8")
        print("Saved to generated_prompt.txt")

    evaluate(prompt, n_eval=args.n_eval, iou_thresh=args.iou_thresh)


if __name__ == "__main__":
    main()
