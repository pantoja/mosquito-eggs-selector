import argparse
import shutil
from pathlib import Path

import cv2
from autodistill.detection import CaptionOntology
from autodistill_grounding_dino import GroundingDINO

BOX_THRESHOLD = 0.35
TEXT_THRESHOLD = 0.25
MAX_BOX_FRACTION = 0.15  # discard detections wider or taller than 15% of tile
PROMPT_FILE = Path(__file__).parent / "generated_prompt.txt"


def parse_positive_prompt(prompt_file: str) -> str:
    """Return the prompt file contents as-is."""
    return Path(prompt_file).read_text(encoding="utf-8").strip()


def write_yolo_labels(image_path: str, boxes: list) -> None:
    """Write YOLO-format .txt alongside image_path. boxes: [[cx, cy, w, h], ...]"""
    label_path = Path(image_path).with_suffix(".txt")
    lines = [f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cx, cy, w, h in boxes]
    label_path.write_text("\n".join(lines), encoding="utf-8")


def draw_and_save(image_path: str, boxes: list) -> None:
    """Draw bounding boxes on image and save to 'drawn eggs/' subfolder."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"cv2.imread could not read: {image_path}")
    h, w = img.shape[:2]
    for cx, cy, bw, bh in boxes:
        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    drawn_dir = Path(image_path).parent / "drawn eggs"
    drawn_dir.mkdir(exist_ok=True)
    out_path = drawn_dir / f"{Path(image_path).stem}_labeled.jpg"
    cv2.imwrite(str(out_path), img)


def label_folder(folder: str, prompt: str = None) -> None:
    folder = Path(folder)
    if prompt is None:
        prompt = parse_positive_prompt(str(PROMPT_FILE))
    print(f"Using prompt: {prompt[:80]}...")

    model = GroundingDINO(
        ontology=CaptionOntology({prompt: "egg"}),
        box_threshold=BOX_THRESHOLD,
        text_threshold=TEXT_THRESHOLD,
    )

    # Create a staging dir with only the original images (no _labeled.jpg)
    # so model.label() does not re-process visualization outputs on re-runs
    staging = folder / "_staging"
    staging.mkdir(exist_ok=True)
    source_images = sorted(
        img for img in folder.glob("*.jpg")
        if not img.stem.endswith("_labeled")
    )
    for img_path in source_images:
        dst = staging / img_path.name
        if not dst.exists():
            dst.symlink_to(img_path.resolve())

    tmp_out = folder / "_autodistill_output"
    model.label(str(staging), extension=".jpg", output_folder=str(tmp_out))

    shutil.rmtree(staging, ignore_errors=True)

    # autodistill writes to train/labels/ or labels/ depending on version
    label_dir = tmp_out / "train" / "labels"
    if not label_dir.exists():
        label_dir = tmp_out / "labels"

    for img_path in source_images:
        label_src = label_dir / f"{img_path.stem}.txt"
        boxes = []
        if label_src.exists():
            raw_boxes = []
            for line in label_src.read_text(encoding="utf-8").strip().splitlines():
                parts = line.split()
                if len(parts) == 5:
                    raw_boxes.append([float(p) for p in parts[1:]])
            boxes = [b for b in raw_boxes if b[2] <= MAX_BOX_FRACTION and b[3] <= MAX_BOX_FRACTION]
            write_yolo_labels(str(img_path), boxes)
        else:
            write_yolo_labels(str(img_path), [])

        draw_and_save(str(img_path), boxes)
        print(f"  {img_path.name}: {len(boxes)} detection(s)")

    shutil.rmtree(tmp_out, ignore_errors=True)
    print("Done.")


def main():
    parser = argparse.ArgumentParser(description="Auto-label images with GroundingDINO")
    parser.add_argument(
        "--folder", default="counted dataset", help="Folder containing images to label"
    )
    parser.add_argument(
        "--prompt", default=None, help="Detection prompt (default: read from 'autodistill prompt.txt')"
    )
    args = parser.parse_args()
    label_folder(args.folder, prompt=args.prompt)


if __name__ == "__main__":
    main()
