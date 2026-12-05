"""Linear-RGB exposure integration and stride-8 foreground contributions."""

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .geometry import STRIDE, Letterbox, bilinear, grid_centers, in_polygon


class PlacementRejected(ValueError):
    """A requested insertion did not satisfy the rendering protocol."""


def exposure_times(duration, velocity):
    if duration <= 0 or not np.isfinite(duration) or not np.isfinite(velocity).all():
        raise PlacementRejected("invalid_exposure")
    travel = duration * np.linalg.norm(velocity)
    for count in (16, 32, 64, 128):
        if travel / count <= 1:
            return duration * ((np.arange(count) + 0.5) / count - 0.5)
    raise PlacementRejected("exposure_sampling_limit")


def linear_rgb(rgb):
    rgb = np.asarray(rgb, dtype=np.float32) / 255
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def encode_rgb(rgb):
    rgb = np.clip(rgb, 0, 1)
    encoded = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    return np.rint(encoded * 255).astype(np.uint8)


@dataclass(frozen=True)
class Placement:
    source_center: np.ndarray
    target_center: np.ndarray
    matrix: np.ndarray

    @classmethod
    def from_parameters(cls, source_center, target_center, scale, degrees):
        theta = np.deg2rad(degrees)
        c, s = np.cos(theta), np.sin(theta)
        return cls(np.asarray(source_center), np.asarray(target_center),
                   scale * np.array([[c, -s], [s, c]]))

    def project(self, points):
        return (points - self.source_center) @ self.matrix.T + self.target_center


def warp_average(source, offset, placement, shifts):
    """Integrate into a native-image patch that also includes off-image alpha."""
    y, x = np.nonzero(source if source.ndim == 2 else source[..., 0])
    lower = np.array([x.min(), y.min()]) - 0.5 + offset
    upper = np.array([x.max(), y.max()]) + 1.5 + offset
    corners = placement.project(np.array([[a, b] for a in (lower[0], upper[0])
                                          for b in (lower[1], upper[1])]))
    x0, y0 = np.floor(corners.min(0) + shifts.min(0)).astype(int)
    x1, y1 = np.ceil(corners.max(0) + shifts.max(0)).astype(int)
    origin = np.array([x0, y0])
    grid = grid_centers((x0, y0, x1, y1))
    inverse = np.linalg.inv(placement.matrix)
    base = ((grid - placement.target_center) @ inverse.T
            + (placement.source_center - offset))
    result = np.zeros(grid.shape[:2] + source.shape[2:], dtype=np.float32)
    for shift in shifts @ inverse.T:
        result += bilinear(source, base - shift)
    return result / len(shifts), origin


def render_view(background, source, offset, placement, shifts, geometry, polygon, boxes):
    integral, origin = warp_average(source, offset, placement, shifts)
    alpha = integral[..., 0]
    total_mass = alpha.sum(dtype=np.float64)
    x0, y0 = np.maximum(origin, 0)
    x1, y1 = np.minimum(origin + np.array(alpha.shape[::-1]), [geometry.width, geometry.height])
    if x0 >= x1 or y0 >= y1 or total_mass <= 0:
        raise PlacementRejected("foreground_outside_image")
    patch = integral[y0 - origin[1]:y1 - origin[1], x0 - origin[0]:x1 - origin[0]]
    alpha = patch[..., 0]
    region = in_polygon(grid_centers((x0, y0, x1, y1)), polygon)
    if alpha[region].sum(dtype=np.float64) < 0.95 * total_mass:
        raise PlacementRejected("foreground_retention")
    y, x = np.nonzero(alpha >= 0.1)
    if not len(x):
        raise PlacementRejected("empty_box")
    box = np.array([x0 + x.min(), y0 + y.min(), x0 + x.max() + 1, y0 + y.max() + 1])
    if np.any((box[2:] - box[:2]) * geometry.scale < 4):
        raise PlacementRejected("small_box")
    overlap = np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])
    if np.any(np.all(overlap > 0, axis=1)):
        raise PlacementRejected("background_box_overlap")
    background_patch = background.crop((x0, y0, x1, y1))
    rgb = (1 - alpha[..., None]) * linear_rgb(background_patch) + patch[..., 1:]
    composite = background.copy()
    composite.paste(Image.fromarray(encode_rgb(rgb)), (x0, y0))
    return composite, box


def pool_native_mask(mask, origin, geometry):
    """Resample a native patch and pool over full cells, including zero padding."""
    offset, scale = geometry.offset, geometry.scale
    valid_end = offset + geometry.resized
    native_end = origin + np.array(mask.shape[::-1])
    grid_size = geometry.size // STRIDE
    lower = np.maximum(offset, np.floor((origin - 1) * scale + offset).astype(int))
    upper = np.minimum(valid_end, np.ceil((native_end + 1) * scale + offset).astype(int))
    if np.any(upper <= lower):
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    x0, y0 = lower
    x1, y1 = upper
    centers = grid_centers((x0, y0, x1, y1))
    native = np.clip((centers - offset) / scale, 0.5, [geometry.width - 0.5, geometry.height - 0.5])
    resampled = bilinear(mask, native - origin)
    cells = (centers[..., 1].astype(int) // STRIDE) * grid_size + centers[..., 0].astype(int) // STRIDE
    weights = np.bincount(cells.ravel(), weights=resampled.ravel())
    occupied = np.flatnonzero(weights > 0)
    return occupied.astype(np.int32), (weights[occupied] / STRIDE**2).astype(np.float32)


def source_cells(sharp_points, geometry, flip):
    grid_size = geometry.size // STRIDE
    lower, upper = geometry.offset.copy(), geometry.offset + geometry.resized
    points = sharp_points.copy()
    if flip:
        points[..., 0] = geometry.size - points[..., 0]
        lower[0], upper[0] = geometry.size - upper[0], geometry.size - lower[0]
    valid = ((points >= lower) & (points < upper)).all(axis=-1)
    x, y = np.floor(points / STRIDE).astype(int).transpose(2, 0, 1)
    return np.where(valid, y * grid_size + x, -1)


def flip_cells(cells, grid_size):
    rows, columns = np.divmod(cells, grid_size)
    return rows * grid_size + grid_size - 1 - columns


def contribution_map(alpha, offset, placement, shifts, geometry, assignment, flip=False):
    """Return compact cell indices and the nonempty submatrix of a_ij."""
    target, source, mass = [], [], []
    grid_size = geometry.size // STRIDE
    columns = np.unique(assignment[(assignment >= 0) & (alpha > 0)]).astype(np.int32)
    for column, cell in enumerate(columns):
        y, x = np.nonzero((assignment == cell) & (alpha > 0))
        x0, y0, x1, y1 = x.min(), y.min(), x.max() + 1, y.max() + 1
        patch = np.where(assignment[y0:y1, x0:x1] == cell, alpha[y0:y1, x0:x1], 0)
        native, origin = warp_average(patch, offset + [x0, y0], placement, shifts)
        occupied, weights = pool_native_mask(native, origin, geometry)
        target.extend(flip_cells(occupied, grid_size) if flip else occupied)
        source.extend([column] * len(occupied))
        mass.extend(weights)
    rows, i = np.unique(np.asarray(target, dtype=np.int32), return_inverse=True)
    matrix = np.zeros((len(rows), len(columns)), dtype=np.float32)
    matrix[i, np.asarray(source, dtype=np.int32)] = mass
    return rows, columns, matrix


def flipped_map(alpha, offset, placement, shifts, geometry, assignment, sharp_points, original):
    grid_size = geometry.size // STRIDE
    reflected = source_cells(sharp_points, geometry, flip=True)
    expected = np.where(assignment >= 0, flip_cells(assignment, grid_size), -1)
    if np.any((reflected != expected) & (alpha > 0)):
        return contribution_map(alpha, offset, placement, shifts, geometry, reflected, flip=True)
    rows, columns, mass = original
    rows = flip_cells(rows, grid_size)
    columns = flip_cells(columns, grid_size)
    i, j = np.argsort(rows), np.argsort(columns)
    return rows[i], columns[j], mass[np.ix_(i, j)]


def render_pair(background, foreground, alpha, offset, placement, velocity, duration, polygon,
                boxes, input_size, with_alignment=True):
    geometry = Letterbox(*background.size, input_size)
    if alpha.shape != foreground.shape[:2] or not np.any(alpha > 0):
        raise PlacementRejected("invalid_reference_mask")
    times = exposure_times(duration, velocity)
    shifts = times[:, None] * velocity
    source = np.concatenate((alpha[..., None], alpha[..., None] * linear_rgb(foreground)), axis=2)
    sharp = render_view(background, source, offset, placement, np.zeros((1, 2)),
                        geometry, polygon, boxes)
    if not np.any(velocity):
        blurred = sharp
    else:
        blurred = render_view(background, source, offset, placement, shifts, geometry, polygon, boxes)
    if not with_alignment:
        return sharp, blurred, None
    height, width = alpha.shape
    sharp_points = geometry.points(placement.project(grid_centers((0, 0, width, height)) + offset))
    assignment = source_cells(sharp_points, geometry, flip=False)
    original = contribution_map(alpha, offset, placement, shifts, geometry, assignment)
    reflected = flipped_map(alpha, offset, placement, shifts, geometry, assignment, sharp_points, original)
    return sharp, blurred, (original, reflected)


def spatially_varying(mass):
    if min(mass.shape) < 2:
        return False
    mixtures = mass / mass.sum(axis=1, keepdims=True)
    return not np.allclose(mixtures, mixtures[:1], rtol=0, atol=1e-6)

