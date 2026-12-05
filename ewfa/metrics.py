"""COCO box AP and CoalPass passage-level alert metrics."""

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from .geometry import box_iou

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
RECALL_POINTS = np.linspace(0, 1, 101)
RANKED_DTYPE = np.dtype([("score", "<f4"), ("matches", "<u2")])


def frame_matches(predicted, annotated):
    result = np.zeros(len(predicted), dtype=np.uint16)
    if not len(annotated) or not len(predicted):
        return result
    overlaps = box_iou(predicted, annotated)
    for index, threshold in enumerate(IOU_THRESHOLDS):
        available = np.ones(len(annotated), dtype=bool)
        for row, iou in enumerate(overlaps):
            eligible = np.flatnonzero(available & (iou >= threshold))
            if len(eligible):
                # COCO's scan retains the later available ground truth in an IoU tie.
                choice = eligible[::-1][np.argmax(iou[eligible[::-1]])]
                available[choice] = False
                result[row] |= 1 << index
                if not available.any():
                    break
    return result


class DetectionAP:
    """Accumulate ranked COCO matches using one packed bit per IoU threshold."""

    def __init__(self, classes):
        self.classes = classes
        self.ground_truth = np.zeros(len(classes), dtype=int)
        self.ranked = [[] for _ in classes]

    def add(self, boxes, scores, gt_boxes, gt_labels):
        for index in range(len(self.classes)):
            truth = gt_boxes[gt_labels == index]
            self.ground_truth[index] += len(truth)
            ranked = np.argsort(-scores[:, index], kind="stable")
            ranked = ranked[scores[ranked, index] >= 0][:100]
            if not len(ranked):
                continue
            batch = np.empty(len(ranked), dtype=RANKED_DTYPE)
            batch["score"] = scores[ranked, index]
            batch["matches"] = frame_matches(boxes[ranked], truth)
            self.ranked[index].append(batch)

    def summarize(self):
        per_class = {}
        for name, count, frames in zip(self.classes, self.ground_truth, self.ranked):
            if not count:
                per_class[name] = None
                continue
            ranked = np.concatenate(frames) if frames else np.empty(0, dtype=RANKED_DTYPE)
            order = np.argsort(-ranked["score"], kind="stable")
            matched = ranked["matches"][order]
            del ranked, order
            ranks = np.arange(1, len(matched) + 1)
            ap = []
            for index in range(len(IOU_THRESHOLDS)):
                tp = np.cumsum((matched & (1 << index)) != 0)
                precision = np.maximum.accumulate((tp / ranks)[::-1])[::-1]
                positions = np.searchsorted(tp / count, RECALL_POINTS)
                valid = positions < len(precision)
                ap.append(float(precision[positions[valid]].sum() / len(RECALL_POINTS) * 100))
            per_class[name] = ap
        valid = [row for row in per_class.values() if row is not None]
        return {"AP": float(np.mean(valid)) if valid else None,
                "AP50": float(np.mean(valid, axis=0)[0]) if valid else None,
                "AP75": float(np.mean(valid, axis=0)[5]) if valid else None,
                "AP_by_class": {name: float(np.mean(row)) if row is not None else None
                                for name, row in per_class.items()}}


@dataclass
class Alert:
    start: float
    end: float
    support: tuple


def alert_intervals(times, positives, end, keep_support=True):
    """Aggregate 5 Hz decisions within one contiguous reviewed interval."""
    history = deque(maxlen=3)
    alerts = []
    active = None
    last_positive = None
    for index, (time, positive) in enumerate(zip(times, positives)):
        if active is not None and time - last_positive >= 1 - 1e-9:
            active.end = min(end, last_positive + 1)
            alerts.append(active)
            active = None
        history.append(index if positive else None)
        if positive:
            last_positive = time
        supporting = tuple(row for row in history if row is not None)
        if active is None and len(supporting) >= 2:
            active = Alert(float(time), float(end), supporting if keep_support else ())
    if active is not None:
        active.end = min(end, last_positive + 1)
        alerts.append(active)
    return alerts


def normal_totals(intervals, threshold, count_only=False, stop_after=None):
    openings, active_time = 0, 0.0
    for interval in intervals:
        alerts = alert_intervals(interval["times"], interval["scores"] > threshold,
                                 interval["end"], keep_support=False)
        openings += len(alerts)
        if stop_after is not None and openings > stop_after:
            return openings, active_time
        if not count_only:
            active_time += sum(alert.end - alert.start for alert in alerts)
    return openings, active_time


def hours(intervals):
    return sum(row["end"] - row["start"] for row in intervals) / 3600


def calibrate(calibration):
    duration = hours(calibration)
    if duration <= 0:
        raise ValueError("Threshold calibration requires reviewed normal footage.")
    # Alert counts need to be evaluated in descending order because alerts can merge.
    selected = 1.01
    for hundredths in range(101, -1, -1):
        threshold = hundredths / 100
        openings, _ = normal_totals(calibration, threshold, count_only=True, stop_after=duration)
        if openings / duration > 1.0:
            break
        selected = threshold
    return selected


def timestamp_key(timestamp):
    return round(float(timestamp) * 1_000_000)


def match_passages(event_intervals, passages, threshold):
    from scipy.optimize import linear_sum_assignment

    by_recording = defaultdict(list)
    for passage in passages:
        by_recording[passage["recording"]].append(passage)
    proposed = defaultdict(list)
    for interval in event_intervals:
        positive = np.asarray([np.any(row[1] > threshold) for row in interval["detections"]])
        alerts = alert_intervals(interval["times"], positive, interval["end"])
        for alert in alerts:
            support = {}
            for index in alert.support:
                boxes, scores = interval["detections"][index]
                support[timestamp_key(interval["times"][index])] = boxes[scores > threshold]
            proposed[interval["recording"]].append((alert, support))
    matched = set()
    for recording, events in by_recording.items():
        alerts = proposed[recording]
        if not alerts:
            continue
        overlaps = np.zeros((len(alerts), len(events)))
        for j, event in enumerate(events):
            truth = {timestamp_key(time): boxes for time, boxes in event["annotations"]}
            for i, (alert, support) in enumerate(alerts):
                if not event["start"] <= alert.start <= event["end"]:
                    continue
                best = max((box_iou(support[time], truth[time]).max(initial=0)
                            for time in support.keys() & truth.keys()), default=0)
                if best >= 0.5:
                    overlaps[i, j] = best
        # Make a valid match count more than every possible difference in summed IoU.
        weights = overlaps + (overlaps > 0) * (min(overlaps.shape) + 1)
        rows, columns = linear_sum_assignment(weights, maximize=True)
        matched.update((recording, events[j]["id"]) for i, j in zip(rows, columns) if overlaps[i, j] > 0)
    return matched


def event_metrics(calibration, normal, intervals, passages):
    threshold = calibrate(calibration)
    openings, active_time = normal_totals(normal, threshold)
    duration = hours(normal)
    matched = match_passages(intervals, passages, threshold)
    result = {"threshold": threshold, "false_alerts": openings,
              "normal_hours": duration, "FA_per_hour": openings / duration if duration > 0 else None,
              "FA_time_percent": 100 * active_time / (3600 * duration) if duration > 0 else None}
    for name, subset in {
        "natural": [row for row in passages if row["kind"] == "natural"],
        "controlled": [row for row in passages if row["kind"] == "controlled"],
        "natural_directional": [row for row in passages if row["kind"] == "natural" and row.get("blur") == "directional"],
        "natural_low": [row for row in passages if row["kind"] == "natural" and row.get("blur") == "low"],
    }.items():
        count = sum((row["recording"], row["id"]) in matched for row in subset)
        result[name] = {"passages": len(subset), "matched": count,
                        "recall_percent": 100 * count / len(subset) if subset else None}
    return result

