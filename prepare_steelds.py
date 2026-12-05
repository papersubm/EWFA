"""Convert SteelDS a3 polygons and verified source frames into EWFA manifests."""

import argparse
import logging
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ewfa.io import open_rgb, read_json, write_json
from ewfa.motion import video_window

CLASSES = ["steel", "copper"]
FRAME_NAME = re.compile(r"a3_(train|val|test)(\d+)_(\d+)")


def read_instances(path, width, height):
    instances = []
    if not path.is_file():
        raise FileNotFoundError(path)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        category, *values = line.split()
        category = int(category)
        if category == 0:
            continue
        polygon = np.asarray(values, dtype=np.float64).reshape(-1, 2) * [width, height]
        if category not in (1, 2) or len(polygon) < 3 or not np.isfinite(polygon).all():
            raise ValueError(f"Invalid instance in {path}")
        polygon = np.clip(polygon, 0, [width, height])
        lower, upper = polygon.min(axis=0), polygon.max(axis=0)
        if np.any(upper <= lower):
            raise ValueError(f"Degenerate polygon in {path}")
        instances.append((category - 1, polygon, np.concatenate((lower, upper)).tolist()))
    return instances


def image_digest(image):
    return np.asarray(image.resize((128, 72), Image.Resampling.BILINEAR), dtype=np.float32)


def verify_timestamp(video, image, guesses):
    expected = image_digest(image)
    scores = {}
    for guess in sorted(set(guesses)):
        frames, times = video_window(video, guess, 0.12)
        for frame, time in zip(frames, times):
            if frame.shape[1::-1] != image.size or time in scores:
                continue
            difference = np.abs(image_digest(Image.fromarray(frame)) - expected)
            scores[time] = float(difference.mean())
    if not scores:
        return None
    best = min(scores, key=scores.get)
    return float(best) if scores[best] <= 2 else None


def split_images(root, split):
    result = defaultdict(list)
    for image in sorted((root / split / "images").glob("*.png")):
        match = FRAME_NAME.fullmatch(image.stem)
        if match is None or match[1] != split:
            raise ValueError(f"Unexpected SteelDS filename: {image.name}")
        result[int(match[2])].append((image, int(match[3])))
    if not result:
        raise ValueError(f"No SteelDS images found in {root / split / 'images'}.")
    return result


def select_training(groups, budget, seed):
    rng = np.random.default_rng(seed)
    runs = rng.permutation(sorted(groups))
    order = {run: iter(rng.permutation(len(groups[run]))) for run in runs}
    selected = []
    while len(selected) < budget:
        for run in runs:
            index = next(order[run], None)
            if index is not None:
                selected.append((int(run), *groups[run][index]))
            if len(selected) == budget:
                return selected
        if len(selected) == sum(map(len, groups.values())):
            raise ValueError("The requested budget exceeds the training split.")
    return selected


def record_for(image_path):
    image = open_rgb(image_path)
    label_path = image_path.parent.parent / "labels" / image_path.with_suffix(".txt").name
    instances = read_instances(label_path, *image.size)
    record = {"id": image_path.stem, "image": image_path.as_posix(),
              "boxes": [row[2] for row in instances], "labels": [row[0] for row in instances]}
    return image, instances, record


def reference_mask(output, instance, instance_id, record):
    label, polygon, box = instance
    crop = np.r_[np.floor(box[:2]), np.ceil(box[2:])].astype(int)
    x0, y0, x1, y1 = crop
    mask = Image.new("L", (x1 - x0, y1 - y0))
    ImageDraw.Draw(mask).polygon([tuple(point) for point in polygon - crop[:2]], fill=255)
    ref_id = f"{record['id']}_{instance_id}"
    path = output / "masks" / f"{ref_id}.png"
    mask.save(path)
    return {"id": ref_id, "image": record["image"], "crop": crop.tolist(), "mask": path.as_posix(), "box": box,
            "center": ((np.asarray(box[:2]) + box[2:]) / 2).tolist(), "label": label, "camera": "a3"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="Extracted a3 directory")
    parser.add_argument("--regions", required=True, type=Path, help="Camera geometry JSON with an a3 entry")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--budget", type=int, choices=(25, 50, 100), default=50)
    parser.add_argument("--reference-list", type=Path, help="JSON object mapping reviewed frame IDs to instance indices")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    root, output = args.dataset.resolve(), args.output.resolve()
    regions = read_json(args.regions)
    if "a3" not in regions:
        parser.error("The geometry JSON requires an 'a3' camera entry.")
    approved = read_json(args.reference_list) if args.reference_list else {}
    if len(approved) > 20:
        parser.error("The SteelDS protocol permits at most 20 verified masks per run.")
    (output / "masks").mkdir(parents=True, exist_ok=True)
    train_groups = split_images(root, "train")
    selected = select_training(train_groups, args.budget, args.seed)
    real, backgrounds, references, candidates = [], [], [], []
    for run, path, frame_number in selected:
        image, instances, record = record_for(path)
        record["camera"] = "a3"
        real.append(record)
        candidates.append({"id": record["id"], "image": record["image"], "instances": [
            {"index": index, "label": label, "box": box, "polygon": polygon.tolist()}
            for index, (label, polygon, box) in enumerate(instances)
        ]})
        video = root / "train" / "videos" / f"a3_train_{run}.mp4"
        first = train_groups[run][0][1]
        guesses = [(frame_number - first) / rate for rate in (20, 100)]
        timestamp = verify_timestamp(video, image, guesses)
        backgrounds.append({**record, "timestamp": timestamp, "video": video.as_posix(),
                            "exposure_s": 0.01, "source_verified": timestamp is not None})
        if record["id"] in approved:
            number = approved[record["id"]]
            if not isinstance(number, int) or not 0 <= number < len(instances):
                raise ValueError(f"Invalid reference instance for {record['id']}.")
            references.append(reference_mask(output, instances[number], number, record))
        logging.info("%s  source %s", record["id"], timestamp if timestamp is not None else "unverified")
    if len(references) != len(approved):
        raise ValueError("Every approved reference must belong to the selected training images.")
    write_json(output / "reference_candidates.json", candidates)
    write_json(output / "train.json", {"classes": CLASSES, "cameras": regions,
                                      "real": real, "backgrounds": backgrounds, "references": references})

    frames = []
    for images in split_images(root, "test").values():
        for path, _ in images:
            frames.append(record_for(path)[2])
    write_json(output / "test_frames.json", {"classes": CLASSES, "frames": frames})


if __name__ == "__main__":
    main()

