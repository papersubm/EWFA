"""Extract frozen TAPIR tracks from routine training footage."""

import argparse
import logging
from pathlib import Path

from PIL import Image

from ewfa.io import load_manifest, write_json
from ewfa.motion import WORKING_WIDTH, TapirExtractor, video_window


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="Training manifest with backgrounds")
    parser.add_argument("--tapnet", required=True, type=Path, help="Checkout of google-deepmind/tapnet")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Standard PyTorch TAPIR weights")
    parser.add_argument("--output", required=True, type=Path, help="Directory for the track cache")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    manifest, root = load_manifest(args.manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    model = TapirExtractor(args.tapnet, args.checkpoint, args.device)
    index, cache = {}, {}
    for record in manifest["backgrounds"]:
        key = str(record["id"])
        if key in index:
            raise ValueError(f"Duplicate background ID: {key}")
        index[key] = None
        if not record.get("source_verified", False) or not record.get("active", True):
            continue
        window = (record["video"], float(record["timestamp"]), record["camera"])
        if window in cache:
            index[key] = cache[window]
            continue
        with Image.open(root / record["image"]) as image:
            width, height = image.size
        working = (WORKING_WIDTH, max(1, round(height * WORKING_WIDTH / width)))
        frames, times = video_window(root / window[0], window[1], working_size=working)
        if len(frames) < 2:
            logging.info("%s  insufficient video frames", key)
            continue
        result = model.extract(frames, times, window[1], manifest["cameras"][window[2]], (width, height))
        path = f"window_{len(cache):05d}.npz"
        result.save(args.output / path)
        cache[window] = index[key] = path
        logging.info("%s  %d segments  stable=%s", key, len(result.track), result.stable)
    write_json(args.output / "tracks.json", index)


if __name__ == "__main__":
    main()

