#!/usr/bin/env python3
"""Separate chosen instrument families with DeFormer inside a small memory budget.

Usage: separate-stems.py <checkpoint.pt> <stem,stem> <out-dir> <audio-file> ...
Writes <out-dir>/<stem of the file>.<instrument>.wav. DeFormer weights are CC BY-NC:
laboratory use only. Stock inference needs over 15 GB for one 4 s window; here
attention and MLP blocks run in slices and only the wanted instruments are decoded, one by one.
"""
import os
import sys
from pathlib import Path

import soundfile
import torch
import torch.nn.functional as F
from deformer import load_model
from deformer.model import layers

SLICE_ROWS = 2  # MPS builds the whole attention matrix: ~0.2 GB per row
OVERLAP = 0.5
DEBUG_MEMORY = "DEBUG_MEMORY" in os.environ


def run_in_slices(block_class):
    """Make a residual block process its rows a few at a time; rows never see each other."""
    whole = block_class.forward

    def forward(self, x):
        axis = 0 if x.shape[0] > 1 else 1 if x.dim() > 3 else 0
        result = torch.cat([whole(self, rows) for rows in x.split(SLICE_ROWS, dim=axis)], dim=axis)
        if x.device.type == "mps":
            torch.mps.synchronize()  # freed memory only returns once the queued work is done
        return result

    block_class.forward = forward


def release_cache(stage):
    """MPS keeps freed blocks; give them back so stages do not add up."""
    if torch.backends.mps.is_available():
        if DEBUG_MEMORY:
            print(f"{stage}: live {torch.mps.current_allocated_memory() / 1e9:.1f} GB, "
                  f"held {torch.mps.driver_allocated_memory() / 1e9:.1f} GB", flush=True)
        torch.mps.empty_cache()


def separate_window(model, mix, wanted):
    """mix [1, C, L] -> [len(wanted), C, L]"""
    spectrum = model._stft(F.pad(mix, (0, model.cfg.stft_padding())))
    body = torch.autocast(mix.device.type, dtype=torch.bfloat16)  # what the authors run on CUDA
    with body:
        latent, levels = model._encode(spectrum)
        release_cache("encoder")
        slots = model.bottleneck(latent)[0]
        release_cache("bottleneck")
    stems = []
    for index in wanted:
        x = slots[index][None].permute(0, 3, 1, 2)
        with body:
            for fusion, upsample, (skip, sizes, sizes_in) in zip(model.fusions, model.upsamplers, reversed(levels)):
                x = fusion(x, skip)
                last = upsample is model.upsamplers[-1]
                x = (upsample.slots[index] if last else upsample)(x, sizes, sizes_in)
        release_cache("decoder")
        stems.append(model._istft(x, 1)[0, 0, :, :mix.shape[-1]].cpu())
    return torch.stack(stems)


@torch.inference_mode()
def separate(model, wav, wanted, device):
    length, window = wav.shape[-1], model.cfg.segment_samples
    wav = F.pad(wav, (0, max(0, window - length)))
    last = wav.shape[-1] - window
    starts = sorted({*range(0, last, int(window * (1 - OVERLAP))), last})
    weight = torch.hann_window(window).clamp_min(1e-2)
    total, norm = torch.zeros(len(wanted), *wav.shape), torch.zeros(wav.shape[-1])
    for start in starts:
        part = slice(start, start + window)
        total[..., part] += separate_window(model, wav[None, :, part].to(device), wanted) * weight
        norm[part] += weight
    return (total / norm)[..., :length]


def main():
    if len(sys.argv) < 5:
        raise SystemExit(__doc__)
    checkpoint, names, out = sys.argv[1], sys.argv[2].split(","), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    run_in_slices(layers.ResidualAttention)
    run_in_slices(layers.ResidualMLP)
    model = load_model(checkpoint, device=device)
    wanted = [model.cfg.sources.index(name) for name in names]
    for file in map(Path, sys.argv[4:]):
        audio, rate = soundfile.read(file, dtype="float32", always_2d=True)
        if rate != model.cfg.sample_rate:
            raise SystemExit(f"{file}: {rate} Hz, the model needs {model.cfg.sample_rate}")
        wav = torch.from_numpy(audio.T)
        wav = wav.repeat(2, 1) if len(wav) == 1 else wav
        for name, stem in zip(names, separate(model, wav, wanted, device)):
            soundfile.write(out / f"{file.stem}.{name}.wav", stem.T.numpy(), rate, subtype="FLOAT")
        print(f"{file.stem}: {len(audio) / rate:.0f} s", flush=True)


if __name__ == "__main__":
    main()
