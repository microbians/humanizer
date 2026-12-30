"""The expression model: written notes in, how to play each one out."""
import numpy as np
import torch
from torch import nn

WINDOW = 256


class ExpressionModel(nn.Module):
    def __init__(self, inputs, outputs=4, width=192, layers=4, heads=6, dropout=0.2):
        super().__init__()
        self.config = dict(inputs=inputs, outputs=outputs, width=width, layers=layers, heads=heads, dropout=dropout)
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("scale", torch.ones(inputs))
        self.enter = nn.Linear(inputs, width)
        self.near = nn.Conv1d(width, width, 5, padding=2)
        self.place = nn.Parameter(torch.randn(WINDOW, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, heads, width * 4, dropout, "gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.leave = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, outputs))

    def forward(self, x):
        h = self.enter((x - self.mean) / self.scale)
        h = h + torch.nn.functional.gelu(self.near(h.transpose(1, 2))).transpose(1, 2)
        return self.leave(self.body(h + self.place[:x.shape[1]]))


@torch.inference_mode()
def predict(model, x, batch=64):
    """Whole piece from overlapping windows, trusting window centres most."""
    device, n = model.place.device, len(x)
    padded = np.pad(x, ((0, max(0, WINDOW - n)), (0, 0)), mode="edge")
    last = len(padded) - WINDOW
    starts = sorted({*range(0, last, WINDOW // 2), last})
    weight = np.hanning(WINDOW + 2)[1:-1, None] + 1e-3
    total, norm = np.zeros((len(padded), model.config["outputs"])), np.zeros((len(padded), 1))
    for i in range(0, len(starts), batch):
        chosen = starts[i:i + batch]
        out = model(torch.from_numpy(np.stack([padded[s:s + WINDOW] for s in chosen])).to(device)).cpu().numpy()
        for s, window in zip(chosen, out):
            total[s:s + WINDOW] += window * weight
            norm[s:s + WINDOW] += weight
    return (total / norm)[:n].astype(np.float32)


def save(model, path):
    torch.save({"config": model.config, "weights": model.state_dict()}, path)


def load(path, device="cpu", outputs=None):
    """`outputs` above the stored count adds untrained outputs after the known ones."""
    stored = torch.load(path, map_location="cpu", weights_only=True)
    known = stored["config"]["outputs"]
    if outputs and outputs > known:
        stored["config"]["outputs"] = outputs
        for name in ("leave.1.weight", "leave.1.bias"):
            old = stored["weights"][name]
            stored["weights"][name] = torch.cat([old, torch.zeros(outputs - known, *old.shape[1:])])
    generates = stored["config"].pop("generates", False)
    model = (PerformanceModel if generates else ExpressionModel)(**stored["config"])
    model.load_state_dict(stored["weights"])
    return model.to(device).eval()


class PerformanceModel(ExpressionModel):
    """Plays one concrete interpretation instead of the average one (flow matching).

    It learns the path from noise to a real performance; each noise draw ends in a different one.
    """

    def __init__(self, inputs, outputs=6, **shape):
        super().__init__(inputs, outputs, **shape)
        width = self.config["width"]
        self.config["generates"] = True
        self.register_buffer("spread", torch.ones(outputs))  # typical deviation of each target, set when training
        self.sketch = nn.Linear(2 * outputs, width)
        self.moment = nn.Sequential(nn.Linear(64, width), nn.GELU(), nn.Linear(width, width))

    def forward(self, x, sketch, known, moment):
        h = self.enter((x - self.mean) / self.scale) + self.sketch(torch.cat([sketch, known], -1))
        angles = moment[:, None] * 2 ** torch.arange(32, device=x.device) * 0.1
        h = h + self.moment(torch.cat([angles.sin(), angles.cos()], -1))[:, None]
        h = h + torch.nn.functional.gelu(self.near(h.transpose(1, 2))).transpose(1, 2)
        return self.leave(self.body(h + self.place[:x.shape[1]]))

    def loss(self, x, wanted, noise=None, moment=None):
        """Per-value error; targets that are NaN were never measured and cost nothing."""
        known = ~torch.isnan(wanted)
        goal = torch.where(known, wanted, 0) / self.spread
        noise = torch.randn_like(goal) if noise is None else noise
        moment = torch.rand(len(x), device=x.device) if moment is None else moment
        at = moment[:, None, None]
        sketch = torch.where(known, (1 - at) * noise + at * goal, 0)
        return (self(x, sketch, known.float(), moment) - (goal - noise)) ** 2 * known


@torch.inference_mode()
def improvise(model, x, seed=0, steps=24, batch=64):
    """One interpretation of a whole piece; overlapping windows agree at every step."""
    device, n = model.place.device, len(x)
    padded = np.pad(x, ((0, max(0, WINDOW - n)), (0, 0)), mode="edge").astype(np.float32)
    last = len(padded) - WINDOW
    starts = sorted({*range(0, last, WINDOW // 2), last})
    rows = torch.tensor(starts, device=device)[:, None] + torch.arange(WINDOW, device=device)
    inputs = torch.from_numpy(padded).to(device)[rows]
    weight = (torch.hann_window(WINDOW + 2, periodic=False, device=device)[1:-1, None] + 1e-3).expand(len(starts), -1, -1)
    norm = torch.zeros(len(padded), 1, device=device).index_add_(0, rows.flatten(), weight.flatten(0, 1))
    state = torch.from_numpy(np.random.default_rng(seed).standard_normal((len(padded), model.config["outputs"]), np.float32)).to(device)
    for step in range(steps):
        moment = torch.full((len(starts),), step / steps, device=device)
        parts = state[rows]
        push = torch.cat([model(inputs[i:i + batch], parts[i:i + batch], torch.ones_like(parts[i:i + batch]), moment[i:i + batch])
                          for i in range(0, len(starts), batch)])
        total = torch.zeros_like(state).index_add_(0, rows.flatten(), (push * weight).flatten(0, 1))
        state = state + total / norm / steps
    return (state * model.spread)[:n].cpu().numpy()
