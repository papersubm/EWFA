"""Generate offline sharp/blurred pairs and their exposure contribution maps."""

import argparse
import logging
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from ewfa.geometry import in_polygon, longitudinal_section
from ewfa.io import annotations, load_manifest, open_rgb, read_json, write_json
from ewfa.motion import Segments
from ewfa.render import Placement, PlacementRejected, render_pair, spatially_varying


def sample_requests(manifest, count, rng):
    backgrounds = manifest["backgrounds"]
    if not backgrounds:
        raise ValueError("At least one training background is required.")
    candidates = {}
    for camera, region in manifest["cameras"].items():
        polygon, line = np.asarray(region["polygon"]), np.asarray(region["centerline"])
        points = rng.uniform(polygon.min(axis=0), polygon.max(axis=0), size=(8192, 2))
        points = points[in_polygon(points, polygon)]
        sections = np.array([longitudinal_section(point, line) for point in points])
        for section in range(3):
            candidates[camera, section] = points[sections == section]
    requests = []
    for section in range(3):
        available = [row for row in backgrounds if len(candidates[row["camera"], section])]
        if len(available) == 0:
            raise ValueError(f"No training background has placements in centerline section {section + 1}.")
        for index in range(count):
            record = available[rng.integers(len(available))]
            points = candidates[record["camera"], section]
            requests.append({"background_id": record["id"], "center": points[rng.integers(len(points))].tolist()})
    rng.shuffle(requests)
    return requests


def reference_groups(manifest):
    groups = defaultdict(list)
    for row in manifest["references"]:
        line = manifest["cameras"][row["camera"]]["centerline"]
        section = longitudinal_section(row["center"], line)
        groups[row["camera"], section].append(row)
    return groups


@lru_cache(maxsize=8)
def read_reference(image_path, mask_path, crop):
    image = open_rgb(image_path)
    with Image.open(mask_path) as mask:
        alpha = mask.convert("L")
    if crop:
        if alpha.size == image.size:
            alpha = alpha.crop(crop)
        image = image.crop(crop)
    return np.asarray(image), np.asarray(alpha, dtype=np.float32) / 255


def save_pair(output, index, sharp, blurred, variants, contributions, boxes, labels, cls, metadata):
    prefix = f"pairs/{index:06d}"
    sharp[0].save(output / f"{prefix}_sharp.png")
    record = {"sharp": f"{prefix}_sharp.png",
              "sharp_boxes": np.vstack((boxes, sharp[1])).tolist(),
              "labels": [*labels.tolist(), cls], **metadata}
    for name, (image, box) in {"blurred": blurred, **variants}.items():
        if image is sharp[0]:
            record[name] = record["sharp"]
        else:
            record[name] = f"{prefix}_{name}.png"
            image.save(output / record[name])
        record[f"{name}_boxes"] = np.vstack((boxes, box)).tolist()
    keys = ("target", "source", "mass")
    encoded = {}
    for suffix, matrices in zip(("", "_flip"), contributions):
        encoded.update({f"{key}{suffix}": value for key, value in zip(keys, matrices)})
    record["contributions"] = f"{prefix}.npz"
    np.savez_compressed(output / record["contributions"], **encoded)
    record["spatially_varying"] = spatially_varying(contributions[0][2])
    return record


def synthesize(manifest, root, requests, track_dir, output, size, cap, matched, seed):
    rng = np.random.default_rng(seed)
    groups = reference_groups(manifest)
    backgrounds = {str(row["id"]): row for row in manifest["backgrounds"]}
    paths = read_json(track_dir / "tracks.json")

    @lru_cache(maxsize=32)
    def tracks(key):
        name = paths.get(key)
        return Segments.load(track_dir / name) if name else None

    camera_medians = {}
    if matched:
        track_velocities = defaultdict(list)
        seen = set()
        for key, row in backgrounds.items():
            cache_key = (row["camera"], paths.get(key))
            if cache_key in seen:
                continue
            seen.add(cache_key)
            segment = tracks(key)
            if segment is not None:
                track_velocities[row["camera"]].extend(segment.track_velocities())
        camera_medians = {camera: np.median(rows, axis=0) for camera, rows in track_velocities.items() if rows}

    accepted = []
    counts = Counter()
    report = {section: Counter() for section in range(1, 4)}
    for index, request in enumerate(requests):
        key = str(request["background_id"])
        row = backgrounds[key]
        camera = row["camera"]
        region = manifest["cameras"][camera]
        center = np.asarray(request["center"], dtype=np.float64)
        section = longitudinal_section(center, region["centerline"])
        stats = report[section + 1]
        stats["requested"] += 1
        failures = []
        references = groups[camera, section]
        if "reference_id" in request:
            references = [ref for ref in references if str(ref["id"]) == str(request["reference_id"])]
        if not references:
            failures.append("unavailable_reference")
        if not row.get("source_verified", False):
            failures.append("unverified_source_video")
        if not row.get("active", True):
            failures.append("inactive_transport")
        if not in_polygon(center, region["polygon"]):
            failures.append("center_outside_region")

        if failures:
            for name in (("static", "camera_median", "local") if matched else ("local",)):
                stats[f"{name}_rejected"] += 1
            stats.update(failures)
            continue

        ref = references[rng.integers(len(references))]
        scale, degrees = rng.uniform(0.9, 1.1), rng.uniform(-10, 10)
        placement = Placement.from_parameters(ref["center"], center, scale, degrees)
        offset = np.asarray(ref.get("offset", ref.get("crop", [0, 0])[:2]))
        image, alpha = read_reference(root / ref["image"], root / ref["mask"], tuple(ref.get("crop", [])))
        background = open_rgb(root / row["image"])
        boxes, labels = annotations(row)
        duration = float(row.get("exposure_s") or manifest.get("exposure_s") or 1 / 120)
        segment = tracks(key)
        velocity = segment.local_velocity(center) if segment is not None else None
        modes = {"local": velocity}
        if matched:
            modes.update(static=np.zeros(2), camera_median=camera_medians.get(camera))
        views = {}
        for name, motion in modes.items():
            if motion is None:
                stats[f"{name}_rejected"] += 1
                stats["unstable_camera" if segment is not None and not segment.stable
                      else "insufficient_tracks"] += 1
                continue
            try:
                views[name] = render_pair(background, image, alpha, offset, placement, motion, duration,
                                          region["polygon"], boxes, size, with_alignment=name == "local")
            except PlacementRejected as error:
                stats[f"{name}_rejected"] += 1
                stats[str(error)] += 1
        if len(views) != len(modes):
            continue
        cls = int(ref["label"])
        if counts[cls] >= cap:
            stats["class_cap"] += 1
            continue
        sharp, blurred, contributions = views["local"]
        variants = {name: render[1] for name, render in views.items() if name != "local"}
        if "static" in variants:
            variants["static"] = sharp
        metadata = {"id": index, "camera": camera, "section": section + 1, "reference_id": ref["id"],
                    "background_id": row["id"], "center": center.tolist(), "scale": scale,
                    "degrees": degrees, "velocity": velocity.tolist(), "exposure_s": duration,
                    "inserted_label": cls}
        record = save_pair(output, index, sharp, blurred, variants, contributions, boxes, labels, cls, metadata)
        accepted.append(record)
        counts[cls] += 1
        stats["accepted"] += 1
        stats["spatially_varying"] += int(record["spatially_varying"])

    summary = {"sections": report, "pairs_by_class": counts}
    write_json(output / "synthesis_report.json", summary)
    if not accepted:
        raise RuntimeError(f"No placements passed synthesis. See {output / 'synthesis_report.json'}.")
    result = {"input_size": size, "classes": manifest["classes"], "matched": matched, "pairs": accepted}
    write_json(output / "pairs.json", result)
    logging.info("Accepted %d/%d pairs", len(accepted), len(requests))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--tracks", required=True, type=Path, help="Directory created by prepare_tracks.py")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--requests", type=Path, help="JSON list of explicit placement requests")
    parser.add_argument("--requests-per-section", type=int, default=95)
    parser.add_argument("--input-size", type=int, default=960)
    parser.add_argument("--class-cap", type=int, default=200)
    parser.add_argument("--local-only", action="store_true", help="Use locally rendered pairs without matched controls")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if (args.output / "pairs.json").exists():
        parser.error("Select a new output directory for this synthesis run.")
    manifest, root = load_manifest(args.manifest)
    if args.requests:
        requests = read_json(args.requests)
    else:
        requests = sample_requests(manifest, args.requests_per_section, np.random.default_rng(args.seed))
    (args.output / "pairs").mkdir(parents=True, exist_ok=True)
    write_json(args.output / "requests.json", requests)
    synthesize(manifest, root, requests, args.tracks, args.output, args.input_size,
               args.class_cap, not args.local_only, args.seed)


if __name__ == "__main__":
    main()

