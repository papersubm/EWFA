"""Update-indexed sampling for real images and paired synthetic views."""

from pathlib import Path

import numpy as np
import torch
from PIL import ImageEnhance
from torch.utils.data import Dataset

from .geometry import Letterbox
from .io import annotations, load_manifest, open_rgb, read_json
from .render import flip_cells


def image_tensor(image):
    array = np.array(image, dtype=np.uint8)
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(255)


def prepare_image(path, size, flip=False, jitter=None):
    image = open_rgb(path)
    geometry = Letterbox(*image.size, size)
    if jitter is not None:
        for enhancer, factor in zip((ImageEnhance.Brightness, ImageEnhance.Contrast,
                                     ImageEnhance.Color), jitter):
            image = enhancer(image).enhance(factor)
    return image_tensor(geometry.image(image, flip)), geometry


def prepare_example(root, record, size, flip, jitter):
    image, geometry = prepare_image(root / record["image"], size, flip, jitter)
    boxes, labels = annotations(record)
    target = {"boxes": torch.from_numpy(geometry.boxes(boxes, flip)), "labels": torch.from_numpy(labels)}
    return image, target


def load_contributions(path, flip, mode, seed, pair_id, grid_size):
    suffix = "_flip" if flip else ""
    with np.load(path, allow_pickle=False) as archive:
        target, source, mass = (archive[key + suffix] for key in ("target", "source", "mass"))
    if mode == "shuffled" and len(source) > 1:
        order = np.argsort(flip_cells(source, grid_size)) if flip else np.arange(len(source))
        permuted = np.arange(len(source))
        rng = np.random.default_rng([seed, pair_id])
        for index in range(len(source) - 1, 0, -1):
            other = rng.integers(index)
            permuted[index], permuted[other] = permuted[other], permuted[index]
        source[order] = source[order[permuted]]
    return torch.from_numpy(target.astype(np.int64)), torch.from_numpy(source.astype(np.int64)), torch.from_numpy(mass)


class TrainingUpdates(Dataset):
    def __init__(self, manifest_path, pairs_path, config, first_step=0):
        manifest, self.root = load_manifest(manifest_path)
        self.real = manifest["real"]
        self.classes = manifest["classes"]
        self.config = config
        self.first_step = first_step
        if not self.real:
            raise ValueError("The training manifest must contain real images.")
        self.pairs = []
        if config["mode"] != "real":
            if pairs_path is None:
                raise ValueError("Paired training requires --pairs.")
            pairs_path = Path(pairs_path)
            data = read_json(pairs_path)
            if data["input_size"] != config["input_size"] or data["classes"] != self.classes:
                raise ValueError("Training and synthesis must share input size and class order.")
            self.pair_root = pairs_path.parent
            self.pairs = [row for row in data["pairs"]
                          if not config["eligible_only"] or row["spatially_varying"]]
            if not self.pairs:
                raise ValueError("The pair manifest contains no eligible pairs.")
            if config["mode"] in {"static", "camera_median"} and not data["matched"]:
                raise ValueError("Use a matched synthesis manifest for static and camera-median controls.")

    def __len__(self):
        return self.config["steps"] - self.first_step

    def __getitem__(self, index):
        seed, size = self.config["seed"], self.config["input_size"]
        rng = np.random.default_rng([seed, self.first_step + index])
        mode = self.config["mode"]
        n_real = 4 if self.pairs else 8
        items = []
        for i in rng.choice(len(self.real), n_real, replace=len(self.real) < n_real):
            flip = rng.random() < 0.5
            jitter = rng.uniform(0.8, 1.2, 3)
            items.append(prepare_example(self.root, self.real[i], size, flip, jitter))

        contributions = []
        for i in rng.choice(len(self.pairs), 2, replace=len(self.pairs) < 2) if self.pairs else ():
            pair = self.pairs[i]
            flip = rng.random() < 0.5
            jitter = rng.uniform(0.8, 1.2, 3)
            second = mode if mode in {"static", "camera_median"} else "blurred"
            for view in ("sharp", second):
                record = {"image": pair[view], "boxes": pair[f"{view}_boxes"], "labels": pair["labels"]}
                items.append(prepare_example(self.pair_root, record, size, flip, jitter))
            if mode not in {"static", "camera_median", "detection_only"}:
                contributions.append(load_contributions(self.pair_root / pair["contributions"], flip,
                                                        mode, seed, pair["id"], size // 8))
        images, targets = zip(*items)
        return torch.stack(images), targets, contributions


def identity(batch):
    return batch

