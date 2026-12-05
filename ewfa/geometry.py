"""Continuous image coordinates and shared detector-input geometry."""

from dataclasses import dataclass

import numpy as np
from PIL import Image

STRIDE = 8


@dataclass(frozen=True)
class Letterbox:
    width: int
    height: int
    size: int

    def __post_init__(self):
        if min(self.width, self.height, self.size) <= 0 or self.size % 32:
            raise ValueError("Image dimensions must be positive and input size a multiple of 32.")

    @property
    def resized(self):
        scale = self.size / max(self.width, self.height)
        return max(1, round(self.width * scale)), max(1, round(self.height * scale))

    @property
    def scale(self):
        width, height = self.resized
        return np.array([width / self.width, height / self.height])

    @property
    def offset(self):
        width, height = self.resized
        return np.array([(self.size - width) // 2, (self.size - height) // 2])

    def points(self, points):
        return np.asarray(points) * self.scale + self.offset

    def boxes(self, boxes, flip=False, inverse=False):
        corners = np.asarray(boxes, dtype=np.float32).reshape(-1, 2, 2).copy()
        if inverse:
            corners = ((corners - self.offset) / self.scale).astype(np.float32)
            return np.clip(corners, 0, [self.width, self.height]).astype(np.float32).reshape(-1, 4)
        corners = self.points(corners).astype(np.float32)
        if flip:
            corners[:, :, 0] = self.size - corners[:, ::-1, 0]
        return corners.reshape(-1, 4)

    def image(self, image, flip=False):
        sx, sy = self.scale
        resized = image.transform(self.resized, Image.Transform.AFFINE,
                                  (1 / sx, 0, 0, 0, 1 / sy, 0), Image.Resampling.BILINEAR)
        result = Image.new("RGB", (self.size, self.size), (114, 114, 114))
        result.paste(resized, tuple(self.offset))
        if flip:
            result = result.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return result


def grid_centers(bounds):
    x0, y0, x1, y1 = bounds
    x, y = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    return np.stack((x, y), axis=-1)


def bilinear(array, xy):
    """Sample at continuous corner-origin coordinates with zero extension."""
    xy = xy - 0.5
    x, y = np.floor(xy).astype(np.int64).transpose(-1, *range(xy.ndim - 1))
    dx = (xy[..., 0] - x).astype(np.float32)
    dy = (xy[..., 1] - y).astype(np.float32)
    height, width = array.shape[:2]
    result = np.zeros(x.shape + array.shape[2:], dtype=np.float32)
    for i, wx in ((0, 1 - dx), (1, dx)):
        for j, wy in ((0, 1 - dy), (1, dy)):
            ix, iy = x + i, y + j
            valid = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
            weight = (wx * wy)[valid]
            if array.ndim == 3:
                weight = weight[:, None]
            result[valid] += weight * array[iy[valid], ix[valid]]
    return result


def in_polygon(points, vertices):
    """Return a Boolean mask including points on the polygon boundary."""
    points = np.asarray(points)
    vertices = np.asarray(vertices, dtype=np.float64)
    x, y = points[..., 0], points[..., 1]
    inside = np.zeros(x.shape, dtype=bool)
    boundary = np.zeros_like(inside)
    for (ax, ay), (bx, by) in zip(vertices, np.roll(vertices, -1, axis=0)):
        dx, dy = bx - ax, by - ay
        cross = (x - ax) * dy - (y - ay) * dx
        boundary |= ((np.abs(cross) <= 1e-8) & (x >= min(ax, bx)) & (x <= max(ax, bx))
                     & (y >= min(ay, by)) & (y <= max(ay, by)))
        if dy:
            inside ^= ((ay > y) != (by > y)) & (x < ax + (y - ay) * dx / dy)
    return inside | boundary


def longitudinal_section(point, centerline):
    starts = np.asarray(centerline, dtype=np.float64)[:-1]
    segments = np.diff(centerline, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    if not len(lengths) or np.any(lengths == 0):
        raise ValueError("A camera centerline requires distinct consecutive vertices.")
    fraction = np.clip(((point - starts) * segments).sum(1) / lengths**2, 0, 1)
    nearest = np.argmin(np.linalg.norm(starts + fraction[:, None] * segments - point, axis=1))
    arc = lengths[:nearest].sum() + fraction[nearest] * lengths[nearest]
    return min(2, int(3 * arc / lengths.sum()))


def box_iou(boxes_a, boxes_b):
    a = np.asarray(boxes_a).reshape(-1, 4)
    b = np.asarray(boxes_b).reshape(-1, 4)
    lower = np.maximum(a[:, None, :2], b[None, :, :2])
    upper = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.maximum(0, upper - lower).prod(axis=-1)
    union = (a[:, 2:] - a[:, :2]).prod(1)[:, None] + (b[:, 2:] - b[:, :2]).prod(1) - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection, dtype=float), where=union > 0)

