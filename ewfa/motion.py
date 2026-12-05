"""Track-based motion estimates and the frozen TAPIR extractor."""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import in_polygon

WINDOW_S = 1.2
WORKING_WIDTH = 960
GRID_STEP = 24
MAX_ERROR = 2.0
LOCAL_RADIUS = 64.0


@dataclass
class Segments:
    track: np.ndarray
    midpoint: np.ndarray
    velocity: np.ndarray
    scale: np.ndarray
    stable: bool

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            return cls(archive["track"], archive["midpoint"], archive["velocity"],
                       archive["scale"], bool(archive["stable"]))

    def save(self, path):
        np.savez_compressed(path, track=self.track, midpoint=self.midpoint, velocity=self.velocity,
                            scale=self.scale, stable=self.stable)

    def track_velocities(self, selected=None):
        if not self.stable:
            return np.empty((0, 2))
        if selected is None:
            selected = slice(None)
        tracks = self.track[selected]
        velocities = self.velocity[selected] / self.scale
        return np.array([np.median(velocities[tracks == key], axis=0)
                         for key in np.unique(tracks)]).reshape(-1, 2)

    def local_velocity(self, center):
        mask = np.linalg.norm(self.midpoint - np.asarray(center) * self.scale, axis=1) <= LOCAL_RADIUS
        velocities = self.track_velocities(mask)
        if len(velocities) < 2:
            return None
        return np.median(velocities, axis=0)


def build_segments(tracks, visible, fb_error, timestamps, transport, material, static, scale):
    tracks = np.asarray(tracks)
    finite = np.isfinite(tracks).all(axis=2)
    visible = np.asarray(visible, dtype=bool) & finite
    displacement = []
    for track, valid in zip(tracks[static], visible[static]):
        span = track[valid]
        if len(span) >= 2:
            displacement.append(np.linalg.norm(span[-1] - span[0]))
    stable = not displacement or np.median(displacement) <= MAX_ERROR

    dt = np.diff(timestamps)
    if not len(dt) or np.any(dt <= 0):
        raise ValueError("Tracking frames must have strictly increasing timestamps.")
    material = np.asarray(material, dtype=bool)
    inside = in_polygon(tracks, transport)
    valid = (material[:, None] & visible[:, :-1] & visible[:, 1:] & inside[:, :-1] & inside[:, 1:]
             & (fb_error <= MAX_ERROR) & (dt <= 2 * np.median(dt) + 1e-9))
    track, frame = np.nonzero(valid)
    start, end = tracks[track, frame], tracks[track, frame + 1]
    return Segments(track, (start + end) / 2, (end - start) / dt[frame, None], scale, stable)


def video_window(path, midpoint, duration=WINDOW_S, working_size=None):
    import av

    half = duration / 2
    start = max(0, midpoint - half)
    stop = midpoint + half
    frames, timestamps = [], []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        origin = stream.start_time or 0
        container.seek(origin + int(start / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            time = float((frame.pts - origin) * stream.time_base)
            if time > stop + 1e-9:
                break
            if time >= start - 1e-9:
                if working_size:
                    frame = frame.reformat(width=working_size[0], height=working_size[1], format="rgb24")
                frames.append(frame.to_ndarray(format="rgb24"))
                timestamps.append(time)
    return frames, np.asarray(timestamps, dtype=np.float64)


class TapirExtractor:
    def __init__(self, repo, checkpoint, device):
        import torch

        sys.path.insert(0, str(Path(repo).resolve()))
        from tapnet.torch.tapir_model import TAPIR

        self.torch = torch
        self.device = device
        self.model = TAPIR(extra_convs=False)
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.model = self.model.to(device).eval().requires_grad_(False)

    def predict(self, video, grids, query):
        torch = self.torch
        points = torch.as_tensor(query, dtype=torch.float32, device=self.device)[None]
        features = self.model.get_query_features(video, False, points, grids)
        output = self.model.estimate_trajectories(video.shape[-3:-1], False, grids, features,
                                                  points, query_chunk_size=64)
        step = self.model.num_pips_iter
        positions = torch.stack(output["tracks"][step::step]).mean(0)[0]
        occlusion = torch.stack(output["occlusion"][step::step]).mean(0)[0]
        uncertainty = torch.stack(output["expected_dist"][step::step]).mean(0)[0]
        visible = (1 - occlusion.sigmoid()) * (1 - uncertainty.sigmoid()) > 0.5
        return positions.cpu().numpy(), visible.cpu().numpy()

    def extract(self, frames, times, midpoint, region, native_size):
        torch = self.torch
        height, width = frames[0].shape[:2]
        working_size = (width, height)
        scale = np.array(working_size) / native_size
        transport = np.asarray(region["polygon"]) * scale
        static_polygon = np.asarray(region.get("static_polygon", []))
        x, y = np.meshgrid(np.arange(GRID_STEP / 2, working_size[0], GRID_STEP),
                           np.arange(GRID_STEP / 2, working_size[1], GRID_STEP))
        points = np.column_stack((x.ravel(), y.ravel()))
        material = in_polygon(points, transport)
        static = np.zeros_like(material)
        if len(static_polygon):
            static = in_polygon(points, static_polygon * scale) & ~material
        keep = material | static
        points, material, static = points[keep], material[keep], static[keep]
        if not len(points):
            return Segments(np.empty(0, dtype=int), np.empty((0, 2)), np.empty((0, 2)), scale, True)

        # A tracking window uses native timestamps and a single set of midpoint queries.
        working = np.stack(frames)
        seed_time = np.argmin(np.abs(times - midpoint))
        queries = np.column_stack((np.full(len(points), seed_time), points[:, ::-1]))
        with torch.inference_mode():
            video = torch.as_tensor(working, device=self.device)[None].float() / 127.5 - 1
            grids = self.model.get_feature_grids(video, False)
            predictions = [self.predict(video, grids, queries[start:start + 128])
                           for start in range(0, len(queries), 128)]
            track, visible = (np.concatenate(rows) for rows in zip(*predictions))
            del grids

            # Reseed each candidate segment at its endpoint in the reversed window.
            inside = in_polygon(track, transport)
            dt = np.diff(times)
            candidates = (material[:, None] & visible[:, :-1] & visible[:, 1:] & inside[:, :-1]
                          & inside[:, 1:] & (dt <= 2 * np.median(dt) + 1e-9))
            row, col = np.nonzero(candidates)
            errors = np.full(candidates.shape, np.inf, dtype=np.float32)
            if len(row):
                reverse = video.flip(1)
                del video
                grids = self.model.get_feature_grids(reverse, False)
                for start in range(0, len(row), 128):
                    i, j = row[start:start + 128], col[start:start + 128]
                    reverse_time = len(times) - 2 - j
                    query = np.column_stack((reverse_time, track[i, j + 1, ::-1]))
                    backward, back_visible = self.predict(reverse, grids, query)
                    idx = np.arange(len(i))
                    error = np.linalg.norm(backward[idx, reverse_time + 1] - track[i, j], axis=1)
                    errors[i, j] = np.where(back_visible[idx, reverse_time + 1], error, np.inf)
        return build_segments(track, visible, errors, times, transport, material, static, scale)

