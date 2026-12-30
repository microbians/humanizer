#!/usr/bin/env python3
"""Train the piano expression model.

Usage: train-piano.py <data.npz> <model.pt> [--epochs N] [--rate R] [--start-from <model.pt>]
                      [--width W] [--layers L] [--generate] [--outputs N] [--everything]
--generate learns to produce concrete interpretations instead of the average one.
--outputs reserves room for targets this data lacks and later data has, such as the pedal.
Keeps the weights of the best validation epoch; stops after PATIENCE epochs without gain.
--everything learns from the pieces kept for the exam too: nothing is left to judge by, so it runs all its epochs
and keeps the last. Use the epochs that were best without it.
"""
import argparse
import copy
import time

import numpy as np
import torch

from piano_model import WINDOW, ExpressionModel, PerformanceModel, load, save

BATCH = 48
PATIENCE = 8


def windows(data, side, rng=None):
    """Window start rows: random offsets when training, fixed otherwise. One take never leaks into the next."""
    starts = []
    for take, (a, b) in zip(data["takes"], zip(data["start"][:-1], data["start"][1:])):
        if side in (take[2], "everything") and b - a >= WINDOW:
            shift = rng.integers(0, WINDOW) if rng is not None else 0
            starts += [s for s in range(a + shift, b - WINDOW + 1, WINDOW)]
    return np.array(starts)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data"), parser.add_argument("model")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--rate", type=float, default=6e-4)
    parser.add_argument("--start-from")
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--outputs", type=int)
    parser.add_argument("--everything", action="store_true")
    options = parser.parse_args()
    epochs, data = options.epochs, dict(np.load(options.data))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    x, y = data["x"], data["y"]
    if options.start_from:
        model = load(options.start_from, outputs=None if options.generate else y.shape[1])  # keeps its input scaling
        if options.generate and not isinstance(model, PerformanceModel):
            raise SystemExit("--generate can only start from a model that generates")
    else:
        kind = PerformanceModel if options.generate else ExpressionModel
        model = kind(x.shape[1], options.outputs or y.shape[1], width=options.width, layers=options.layers, heads=options.width // 32)
        seen = x[rng.choice(len(x), min(len(x), 500_000), replace=False)].astype(np.float32)
        model.mean.copy_(torch.from_numpy(seen.mean(0)))
        model.scale.copy_(torch.from_numpy(np.maximum(seen.std(0), 0.05)))
        if options.generate:
            some = y[rng.choice(len(y), min(len(y), 500_000), replace=False)].astype(np.float32)
            model.spread[:y.shape[1]] = torch.from_numpy(np.nanstd(some, 0))
    model.to(device)
    steps = epochs * (len(windows(data, "everything" if options.everything else "train")) // BATCH)
    optimizer = torch.optim.AdamW(model.parameters(), options.rate, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, options.rate, total_steps=steps + 100, pct_start=0.1)

    if options.generate and y.shape[1] < model.config["outputs"]:
        y = np.pad(y, ((0, 0), (0, model.config["outputs"] - y.shape[1])), constant_values=np.nan)
    blend = max(0.002, min(0.05, 20 / steps))  # short runs need a quicker average, or it never leaves the start
    steady = copy.deepcopy(model).eval()  # running average of the weights, which is what gets saved

    def average_loss(guess, wanted):
        """Per value; notes without a real played counterpart are NaN and cost nothing."""
        known = ~torch.isnan(wanted)
        return torch.nn.functional.smooth_l1_loss(guess, torch.where(known, wanted, guess.detach()), reduction="none")

    def errors(net, inputs, wanted, fixed=None):
        if not options.generate:
            return average_loss(net(inputs), wanted)
        if fixed is None:
            return net.loss(inputs, wanted)
        dice = torch.Generator().manual_seed(fixed)
        noise = torch.randn(len(inputs), WINDOW, wanted.shape[2], generator=dice).to(device)
        return net.loss(inputs, wanted, noise, torch.linspace(0.02, 0.98, len(inputs)).to(device))

    def batch(starts):
        rows = starts[:, None] + np.arange(WINDOW)
        return tuple(torch.from_numpy(part[rows].astype(np.float32)).to(device) for part in (x, y))

    side = "everything" if options.everything else "train"
    held, best, stale = windows(data, "validation"), np.inf, 0
    for epoch in range(epochs):
        began, total, count = time.time(), 0.0, 0
        model.train()
        order = rng.permutation(windows(data, side, rng))
        for i in range(0, len(order) - BATCH + 1, BATCH):
            inputs, wanted = batch(order[i:i + BATCH])
            loss = errors(model, inputs, wanted).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                for kept, now in zip(steady.parameters(), model.parameters()):
                    kept.lerp_(now, blend)
            if schedule.last_epoch < steps + 99:
                schedule.step()
            total, count = total + loss.detach(), count + 1
        with torch.inference_mode():
            parts = [errors(steady, *batch(held[i:i + 128]), fixed=i).mean((0, 1)).cpu() for i in range(0, len(held), 128)]
        each = torch.stack(parts).mean(0)
        score = float(each.mean())
        note = ""
        if score < best or options.everything:
            best, stale, note = score, 0, " saved"
            save(steady, options.model)
        else:
            stale += 1
        print(f"epoch {epoch + 1}: train {float(total) / count:.4f} validation {score:.4f} "
              f"{[round(float(v), 3) for v in each]} {time.time() - began:.0f} s{note}", flush=True)
        if stale >= PATIENCE:
            break
    print(f"best validation {best:.4f}")


if __name__ == "__main__":
    main()
