"""Dataset manifests, paths and image I/O."""

import json
from pathlib import Path

import numpy as np
from PIL import Image


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def load_manifest(path):
    path = Path(path).resolve()
    records = read_json(path)
    return records, (path.parent / records.get("root", ".")).resolve()


def open_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def annotations(record):
    boxes = np.asarray(record.get("boxes", []), dtype=np.float32).reshape(-1, 4)
    labels = np.asarray(record.get("labels", []), dtype=np.int64)
    if labels.shape != (len(boxes),) or not np.isfinite(boxes).all() or np.any(boxes[:, 2:] <= boxes[:, :2]):
        raise ValueError(f"Invalid annotations for {record.get('image', record.get('id', 'frame'))}.")
    return boxes, labels

