"""Train an industrial object detector with optional exposure-weighted alignment."""

import argparse
import logging
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ewfa.data import TrainingUpdates, identity
from ewfa.io import read_json
from ewfa.losses import MODES, alignment_loss
from ewfa.models import build_detector, make_teacher, update_teacher


def save_checkpoint(path, config, classes, step, student, teacher, optimizer, scheduler):
    state = {"config": config, "classes": classes, "step": step,
             "model_config": getattr(student, "model_config", None),
             "student": student.state_dict(), "teacher": teacher.state_dict() if teacher else None,
             "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
             "random_state": torch.get_rng_state(),
             "cuda_state": torch.cuda.get_rng_state() if next(student.parameters()).is_cuda else None}
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(args):
    config = read_json(args.config)
    for name in ("mode", "seed", "steps", "eligible_only"):
        if getattr(args, name) is not None:
            config[name] = getattr(args, name)
    if config["steps"] < 1:
        raise ValueError("The number of updates must be positive.")
    device = torch.device(args.device)
    resume = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    first_step = resume["step"] if resume else 0
    dataset = TrainingUpdates(args.manifest, args.pairs, config, first_step)
    if resume and (resume["config"] != config or resume["classes"] != dataset.classes):
        raise ValueError("Resume requires the original run configuration and class order.")
    if first_step >= config["steps"]:
        raise ValueError("The checkpoint has already reached the final update.")

    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    student = build_detector(config["arch"], dataset.classes, config["input_size"],
                             None if resume else config["initialization"],
                             resume.get("model_config") if resume else None).to(device).train()
    aligned = config["mode"] not in {"real", "static", "camera_median", "detection_only"}
    teacher = make_teacher(student) if aligned else None
    optimizer = torch.optim.AdamW(student.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["steps"])
    if resume:
        student.load_state_dict(resume["student"])
        if teacher is not None:
            teacher.load_state_dict(resume["teacher"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        torch.set_rng_state(resume["random_state"])
        if device.type == "cuda" and resume["cuda_state"] is not None:
            torch.cuda.set_rng_state(resume["cuda_state"], device)
        del resume

    loader_rng = torch.Generator().manual_seed(config["seed"])
    loader = DataLoader(dataset, batch_size=None, num_workers=args.workers, collate_fn=identity,
                        pin_memory=device.type == "cuda", generator=loader_rng)
    last_step = config["steps"]
    use_amp = config["mixed_precision"] and device.type == "cuda" and torch.cuda.is_bf16_supported()
    args.output.mkdir(parents=True, exist_ok=True)

    for step, (images, targets, contributions) in enumerate(loader, start=first_step + 1):
        images = images.to(device, non_blocking=True)
        targets = [{key: value.to(device, non_blocking=True) for key, value in target.items()}
                   for target in targets]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            det, features = student(images, targets, features=aligned)
            if aligned:
                with torch.no_grad():
                    target_features = teacher(images[4::2], features=True)
        align = alignment_loss(features[5::2], target_features, contributions, config["mode"]) if aligned else det.new_zeros(())
        loss = det.float() + config["align_weight"] * align
        if step == 1 or step % args.log_every == 0 or step == last_step:
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite training loss at update {step}.")
            logging.info("update %d/%d  det %.4f  align %.4f  lr %.3g",
                         step, last_step, det.item(), align.item(), optimizer.param_groups[0]["lr"])
        loss.backward()
        optimizer.step()
        if teacher is not None:
            update_teacher(teacher, student, config["ema_momentum"])
        scheduler.step()
        if step == last_step or (args.save_every > 0 and step % args.save_every == 0):
            name = "final.pt" if step == last_step else f"step_{step:06d}.pt"
            save_checkpoint(args.output / name, config, dataset.classes, step,
                            student, teacher, optimizer, scheduler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--pairs", type=Path, help="pairs.json generated by synthesize.py")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--eligible-only", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=2500)
    args = parser.parse_args()
    if args.log_every < 1 or args.workers < 0:
        parser.error("Use a positive logging interval and a nonnegative worker count.")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    train(args)


if __name__ == "__main__":
    main()

