"""Generate reference masks from box prompts with frozen SAM 2 Hiera-L."""

import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image

from ewfa.io import load_manifest, open_rgb, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    predictor = SAM2ImagePredictor.from_pretrained("facebook/sam2-hiera-large", device=args.device)
    manifest, root = load_manifest(args.manifest)
    output = args.output.resolve()
    if (output / "train.json").exists():
        parser.error("Select a new output directory for the box-prompted reference set.")
    (output / "masks").mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for index, ref in enumerate(manifest["references"]):
            if "box" in ref:
                box = ref["box"]
            elif "crop" in ref:
                box = ref["crop"]
            else:
                raise ValueError(f"Reference {ref['id']} requires a native box prompt.")
            image = np.asarray(open_rgb(root / ref["image"]))
            box = np.asarray(box, dtype=np.float32)
            if "offset" in ref and "crop" not in ref:
                box = box - np.tile(ref["offset"], 2)
            predictor.set_image(image)
            masks, quality, _ = predictor.predict(box=box, multimask_output=True)
            mask = masks[int(np.argmax(quality))]
            path = output / "masks" / f"{index:05d}.png"
            Image.fromarray(mask.astype(np.uint8) * 255).save(path)
            ref["mask"] = os.path.relpath(path, root) if path.drive == root.drive else path.as_posix()
            if "crop" in ref:
                ref.pop("crop")
                ref.pop("offset", None)
    manifest["root"] = root.as_posix()
    write_json(output / "train.json", manifest)


if __name__ == "__main__":
    main()

