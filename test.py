"""Evaluate the final student on frames, CoalPass passages or one RGB image."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from ewfa.data import prepare_image
from ewfa.geometry import in_polygon
from ewfa.io import annotations, load_manifest, write_json
from ewfa.metrics import DetectionAP, event_metrics
from ewfa.models import build_detector


class Predictor:
    def __init__(self, checkpoint, device, fp16):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.classes = state["classes"]
        self.size = state["config"]["input_size"]
        self.device = torch.device(device)
        self.use_fp16 = fp16 and self.device.type == "cuda"
        self.detector = build_detector(state["config"]["arch"], self.classes, self.size,
                                       model_config=state.get("model_config"))
        self.detector.load_state_dict(state["student"])
        self.detector = self.detector.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, records, root, batch_size, cameras):
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            prepared = [prepare_image(root / row["image"], self.size) for row in batch]
            images, geometries = zip(*prepared)
            images = torch.stack(images).to(self.device)
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.use_fp16):
                output = self.detector(images)
            for record, geometry, (boxes, scores) in zip(batch, geometries, output):
                boxes = geometry.boxes(boxes.float().cpu().numpy(), inverse=True)
                scores = scores.float().cpu().numpy()
                valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
                camera = record.get("camera")
                if camera in cameras:
                    valid &= in_polygon((boxes[:, 2:] + boxes[:, :2]) / 2, cameras[camera]["polygon"])
                yield record, boxes[valid], scores[valid]


def evaluate_frames(predictor, path, batch_size):
    manifest, root = load_manifest(path)
    if manifest["classes"] != predictor.classes:
        raise ValueError("Checkpoint and evaluation class orders must agree.")
    evaluator = DetectionAP(predictor.classes)
    for index, (record, boxes, scores) in enumerate(predictor.predict(
            manifest["frames"], root, batch_size, manifest.get("cameras", {})), start=1):
        gt_boxes, gt_labels = annotations(record)
        evaluator.add(boxes, scores, gt_boxes, gt_labels)
        if index % 5000 == 0:
            logging.info("Evaluated %d/%d frames", index, len(manifest["frames"]))
    return evaluator.summarize()


def infer_intervals(predictor, intervals, root, batch_size, cameras, keep_boxes):
    for index, interval in enumerate(intervals, start=1):
        samples = [{**row, "camera": interval["camera"]} for row in interval["samples"]]
        if interval["camera"] not in cameras:
            raise ValueError(f"No monitored polygon for {interval['camera']}.")
        times = np.asarray([row["timestamp"] for row in samples], dtype=np.float64)
        if (interval["end"] <= interval["start"] or np.any(times < interval["start"])
                or np.any(times >= interval["end"]) or np.any(np.abs(np.diff(times) - 0.2) > 1e-4)):
            raise ValueError("Samples must be spaced at 5 Hz within a positive-duration reviewed interval.")
        result = {key: interval[key] for key in ("recording", "start", "end")}
        result["times"] = times
        predictions = predictor.predict(samples, root, batch_size, cameras)
        if keep_boxes:
            result["detections"] = [(boxes, scores[:, 0]) for _, boxes, scores in predictions]
        else:
            result["scores"] = np.array([scores[:, 0].max(initial=-1)
                                         for _, _, scores in predictions], dtype=np.float64)
        if index % 10 == 0:
            logging.info("Evaluated %d/%d intervals", index, len(intervals))
        yield result


def evaluate_events(predictor, path, batch_size):
    manifest, root = load_manifest(path)
    if len(predictor.classes) != 1:
        raise ValueError("The CoalPass alert protocol expects one foreign-object class.")
    cameras = manifest["cameras"]
    calibration = list(infer_intervals(predictor, manifest["calibration"], root, batch_size, cameras, False))
    normal = list(infer_intervals(predictor, manifest["normal_test"], root, batch_size, cameras, False))
    events = list(infer_intervals(predictor, manifest["event_test"], root, batch_size, cameras, True))
    return event_metrics(calibration, normal, events, manifest["passages"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--frames", type=Path, help="Evaluation frame manifest for COCO AP")
    parser.add_argument("--events", type=Path, help="CoalPass calibration and test interval manifest")
    parser.add_argument("--image", type=Path, help="Single-frame inference")
    parser.add_argument("--output", type=Path, help="Write the predictions or metrics as JSON")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--score", type=float, default=0.25, help="Display threshold for --image")
    args = parser.parse_args()
    if not (args.frames or args.events or args.image):
        parser.error("Provide --frames, --events or --image.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    predictor = Predictor(args.checkpoint, args.device, args.fp16)
    result = {}
    if args.frames:
        result["detection"] = evaluate_frames(predictor, args.frames, args.batch_size)
    if args.events:
        result["alerts"] = evaluate_events(predictor, args.events, args.batch_size)
    if args.image:
        _, boxes, scores = next(predictor.predict([{"image": args.image.name}], args.image.parent, 1, {}))
        rows, columns = np.nonzero(scores > args.score)
        order = np.argsort(-scores[rows, columns], kind="stable")
        result["predictions"] = [{"box": boxes[i].tolist(), "label": predictor.classes[j],
                                  "score": float(scores[i, j])} for i, j in zip(rows[order], columns[order])]
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

