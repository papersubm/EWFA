"""Exposure-weighted feature alignment and matched target controls."""

import torch
from torch.nn import functional as F

MODES = ("ewfa", "region", "same_coordinate", "dominant", "shuffled", "uniform",
         "detection_only", "static", "camera_median", "real")


def pair_loss(student, teacher, contribution, mode):
    rows, columns, mass = (array.to(device=student.device, non_blocking=True) for array in contribution)
    if rows.numel() == 0:
        return student.sum(dtype=torch.float32) * 0

    blurred = student.flatten(1).T
    sharp = teacher.detach().flatten(1).T
    blurred = F.normalize(blurred[rows].float(), dim=1, eps=1e-8)
    weights = mass.sum(dim=1)
    if mode == "same_coordinate":
        target = F.normalize(sharp[rows].float(), dim=1, eps=1e-8)
    else:
        source = F.normalize(sharp[columns].float(), dim=1, eps=1e-8)
        if mode == "dominant":
            target = source[mass.argmax(dim=1)]
        else:
            target = (mass / weights[:, None]) @ source
            if mode == "region":
                target = (weights[:, None] * target).sum(dim=0) / weights.sum()
    if mode == "uniform":
        weights = weights.mean()
    return (weights * (1 - (blurred * target).sum(dim=1))).mean()


def alignment_loss(student, teacher, contributions, mode):
    return torch.stack([pair_loss(blurry, sharp, matrix, mode)
                        for blurry, sharp, matrix in zip(student, teacher, contributions)]).mean()

