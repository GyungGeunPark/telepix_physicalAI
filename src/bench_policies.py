"""TelePIX four-task, landmark-conditioned ACT and Diffusion Policy variants.

The simulator never enters this module. The observation is the initial robot
state, a task ID and two calibrated XY landmarks extracted from the first RGB.
All overlapping command chunks are predicted together and averaged before the
robot starts. This is open-loop imitation, without online visual correction.

ACT https://arxiv.org/abs/2304.13705
Diffusion Policy https://arxiv.org/abs/2303.04137
DDIM https://arxiv.org/abs/2010.02502
LoRA https://arxiv.org/abs/2106.09685
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


TASKS = ("peg", "fit", "inspect", "rotate")
SCHEMA = "telepix_landmark_chunks_v1"
SEED = 7301
WIDTH, HEADS, LATENT = 64, 4, 8
CHUNK, STRIDE, BATCH = 16, 8, 256
RANK, ALPHA = 8, 16
DIFFUSION_STEPS, DDIM_STEPS = 64, 8
KL_WEIGHT = 1.0


def _read_dataset(root):
    root = Path(root).resolve()
    manifest = (root / "manifest.json").read_bytes()
    entries = json.loads(manifest)["episodes"]
    inputs_hash = hashlib.sha256()
    seen, files = set(), set()
    grouped = {"train": [], "val": []}
    shape = None
    for row in entries:
        task, seed, split = row["task"], int(row["seed"]), row["split"]
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root) or path in files or (task, seed) in seen:
            raise ValueError(f"Unsafe or repeated episode: {task} {seed} {path}")
        if split not in grouped or task not in TASKS:
            raise ValueError(f"Unknown task/split: {task}/{split}")
        files.add(path)
        seen.add((task, seed))
        # Do not decompress the video. The collector stores the measured RGB
        # features used at evaluation in a separate array in the same episode.
        with np.load(path, allow_pickle=False) as data:
            features = data["features"].astype(np.float32)
            states = data["states"].astype(np.float32)
            commands = data["actions"].astype(np.float32)
        if (features.shape != (4,) or states.ndim != 2 or states.shape[1] < 1
                or commands.shape != (len(states), 5) or len(commands) < CHUNK):
            raise ValueError(f"Invalid episode shapes: {path}")
        if shape is None:
            shape = states.shape
        if states.shape != shape or not all(np.isfinite(x).all() for x in (features, states, commands)):
            raise ValueError(f"Inconsistent or nonfinite episode: {path}")
        inputs_hash.update(json.dumps([task, seed, split, shape]).encode())
        for value in (features, states[0], commands):
            inputs_hash.update(value.tobytes())
        grouped[split].append((TASKS.index(task), seed, features, states[0].copy(), commands))
    for split, rows in grouped.items():
        if len({r[0] for r in rows}) != len(TASKS):
            raise ValueError(f"Need all four tasks in split {split}")
    arrays = {
        k: tuple(torch.from_numpy(np.stack(col)) for col in zip(*rows))
        for k, rows in grouped.items()
    }
    provenance = {
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "input_arrays_sha256": inputs_hash.hexdigest(),
        "seeds": {
            split: {task: [s for j, s, *_ in rows if j == i] for i, task in enumerate(TASKS)}
            for split, rows in grouped.items()
        },
    }
    return arrays, provenance


def _relative(actions, features):
    """Encode the reference as a learned binary action and retain XY residuals.

    No task-specific phase boundary is assumed. At deployment the network
    supplies the reference, both residuals, height, jaw command and wrist yaw.
    """
    xy = actions[..., :2]
    obj = features[:, None, :2]
    target = features[:, None, 2:]
    use_target = (xy - target).square().sum(-1, keepdim=True) < (xy - obj).square().sum(-1, keepdim=True)
    residual = xy - torch.where(use_target, target, obj)
    return torch.cat((2.0 * use_target - 1.0, residual, actions[..., 2:]), dim=-1)


def _absolute(relative, features):
    anchor = torch.where(relative[..., :1] > 0, features[:, None, 2:], features[:, None, :2])
    xy = anchor + relative[..., 1:3]
    return torch.cat((xy, relative[..., 3:]), dim=-1)


def _decode_levels(plan, norm):
    # Quantize only channels observed to be discrete in training. This preserves
    # the learned switching times and avoids noisy within-level wrist commands.
    for col, name in enumerate(("z_levels", "jaw_levels", "yaw_levels"), start=2):
        levels = norm[name]
        if levels.numel():
            closest = (plan[..., col, None] - levels).abs().argmin(dim=-1)
            plan[..., col] = levels[closest]
    return plan


def _normalization(train):
    _, _, features, states, commands = train
    y = _relative(commands, features).flatten(0, 1)
    # A minimum residual scale prevents subpixel errors from dominating training.
    norm = {
        "f_mean": features.mean(0), "f_scale": features.std(0, unbiased=False).clamp_min(.005),
        "s_mean": states.mean(0), "s_scale": states.std(0, unbiased=False).clamp_min(.01),
        "y_mean": y.mean(0), "y_scale": torch.maximum(
            y.std(0, unbiased=False), torch.tensor([1., .02, .02, .04, .5, .5])),
    }
    for col, name in enumerate(("z_levels", "jaw_levels", "yaw_levels"), start=2):
        levels = commands[..., col].unique()
        norm[name] = levels if len(levels) <= 8 else levels[:0]
    return norm


def _ticks(horizon, device):
    starts = list(range(0, horizon - CHUNK + 1, STRIDE))
    if starts[-1] != horizon - CHUNK:
        starts.append(horizon - CHUNK)
    return torch.tensor(starts, device=device)[:, None] + torch.arange(CHUNK, device=device)


def _observations(tasks, features, initial, ticks, norm):
    count = len(ticks)
    return (
        tasks.repeat_interleave(count),
        ((features - norm["f_mean"]) / norm["f_scale"]).repeat_interleave(count, 0),
        ((initial - norm["s_mean"]) / norm["s_scale"]).repeat_interleave(count, 0),
        ticks.repeat(len(tasks), 1),
    )


class _LoRA(nn.Module):
    """Train a low-rank update, keeping the original linear layer unchanged."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, RANK, bias=False, device=base.weight.device)
        self.up = nn.Linear(RANK, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * (ALPHA / RANK)

    def delta_norm(self):
        with torch.no_grad():
            return float(torch.linalg.vector_norm((self.up.weight @ self.down.weight) * (ALPHA / RANK)))


class _Model(nn.Module):
    def __init__(self, horizon, state_dim):
        super().__init__()
        self.task = nn.Embedding(len(TASKS), WIDTH)
        self.tick = nn.Embedding(horizon, WIDTH)
        self.visual = nn.Linear(4, WIDTH)
        self.robot = nn.Linear(state_dim, WIDTH)
        self.hidden = nn.Linear(WIDTH, WIDTH)
        self.readout = nn.Linear(WIDTH, 6)

    def adapt(self):
        self.requires_grad_(False)
        for name in ("visual", "robot", "hidden", "readout"):
            setattr(self, name, _LoRA(getattr(self, name)))

    def context(self, obs):
        task, image, robot, tick = obs
        tokens = torch.stack((self.task(task), self.visual(image), self.robot(robot)), dim=1)
        return tokens, self.tick(tick) + .5 * tokens[:, :1]

    def decode(self, hidden):
        return self.readout(F.silu(self.hidden(hidden)))


def _encoder(layers):
    layer = nn.TransformerEncoderLayer(WIDTH, HEADS, WIDTH * 2, dropout=0.,
                                       activation="gelu", batch_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class _ACT(_Model):
    def __init__(self, horizon, state_dim):
        super().__init__(horizon, state_dim)
        self.action = nn.Linear(6, WIDTH)
        self.cls = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.encoder = _encoder(1)
        self.posterior = nn.Linear(WIDTH, LATENT * 2)
        self.style = nn.Linear(LATENT, WIDTH)
        layer = nn.TransformerDecoderLayer(WIDTH, HEADS, WIDTH * 2, dropout=0.,
                                           activation="gelu", batch_first=True)
        self.decoder = nn.TransformerDecoder(layer, 2)

    def forward(self, obs, clean=None):
        context, query = self.context(obs)
        if clean is None:
            z = context.new_zeros((len(context), LATENT))
            kl = context.new_zeros(())
        else:
            token = self.cls.expand(len(context), 1, -1)
            evidence = torch.cat((token, context, self.action(clean) + query), dim=1)
            mean, logvar = self.posterior(self.encoder(evidence)[:, 0]).chunk(2, dim=-1)
            logvar = logvar.clamp(-8., 5.)
            z = mean + torch.randn_like(mean) * (.5 * logvar).exp()
            kl = .5 * (mean.square() + logvar.exp() - 1. - logvar).sum(-1).mean()
        memory = torch.cat((context, self.style(z)[:, None]), dim=1)
        return self.decode(self.decoder(query, memory)), kl

    def loss(self, obs, clean):
        prediction, kl = self(obs, clean)
        l1 = F.smooth_l1_loss(prediction, clean, beta=.025)
        return l1 + .25 * F.mse_loss(prediction, clean) + KL_WEIGHT * kl

    def sample(self, obs, generator):
        return self(obs)[0]


class _Diffusion(_Model):
    """Conditional transformer denoiser, clean-action prediction and eta=0 DDIM."""

    def __init__(self, horizon, state_dim):
        super().__init__(horizon, state_dim)
        grid = torch.linspace(0., 1., DIFFUSION_STEPS + 1)
        curve = torch.cos((grid + .008) / 1.008 * math.pi / 2).square()
        self.register_buffer("alpha_bar", (curve[1:] / curve[0]).clamp_min(1e-5))
        self.level = nn.Embedding(DIFFUSION_STEPS, WIDTH)
        self.noisy_action = nn.Linear(6, WIDTH)
        self.net = _encoder(2)

    def forward(self, obs, noisy, level):
        context, pos = self.context(obs)
        tokens = torch.cat((context, self.level(level)[:, None], self.noisy_action(noisy) + pos), dim=1)
        return self.decode(self.net(tokens)[:, -CHUNK:])

    def loss(self, obs, clean):
        level = torch.randint(DIFFUSION_STEPS, (len(clean),), device=clean.device)
        alpha = self.alpha_bar[level, None, None]
        noisy = alpha.sqrt() * clean + (1 - alpha).sqrt() * torch.randn_like(clean)
        return F.mse_loss(self(obs, noisy, level), clean)

    def sample(self, obs, generator):
        device = obs[0].device
        noisy = torch.randn((len(obs[0]), CHUNK, 6), generator=generator, device=device)
        levels = np.linspace(DIFFUSION_STEPS - 1, 0, DDIM_STEPS).round().astype(int)
        for i, t in enumerate(levels):
            level = torch.full((len(noisy),), int(t), device=device, dtype=torch.long)
            clean = self(obs, noisy, level)
            if i + 1 < len(levels):
                alpha = self.alpha_bar[int(t)]
                prev = self.alpha_bar[int(levels[i + 1])]
                noise = (noisy - alpha.sqrt() * clean) / (1 - alpha).sqrt()
                noisy = prev.sqrt() * clean + (1 - prev).sqrt() * noise
        return clean


MODELS = {"act": _ACT, "diffusion": _Diffusion}


@torch.inference_mode()
def _plan(net, norm, ticks, tasks, features, states, seed):
    generator = torch.Generator(device=tasks.device).manual_seed(int(seed))
    obs = _observations(tasks, features, states, ticks, norm)
    chunks = torch.cat([net.sample(group, generator) for group in zip(*(x.split(BATCH) for x in obs))])
    chunks = chunks * norm["y_scale"] + norm["y_mean"]
    # Combine repeated predictions for a tick before discretizing reference and grip.
    horizon = net.tick.num_embeddings
    full = chunks.new_zeros((len(tasks), horizon, 6))
    full.index_add_(1, ticks.flatten(), chunks.reshape(len(tasks), -1, 6))
    counts = torch.bincount(ticks.flatten(), minlength=horizon)
    return _decode_levels(_absolute(full / counts[None, :, None], features), norm)


def _score(net, norm, ticks, heldout):
    tasks, _, features, states, commands = heldout
    net.eval()
    plan = _plan(net, norm, ticks, tasks, features, states, SEED)
    delta = (plan - commands).abs()
    mm = torch.linalg.vector_norm(delta[..., :3], dim=-1) * 1000
    return {
        "normalized_mae": float((delta / delta.new_tensor([.03, .03, .05, 1., 1.])).mean()),
        "mean_tcp_command_error_mm": float(mm.mean()),
        "p95_tcp_command_error_mm": float(torch.quantile(mm.flatten(), .95)),
        "gripper_command_accuracy": float((delta[..., 3] < .5).float().mean()),
        "mean_wrist_error_rad": float(delta[..., 4].mean()),
        "mean_tcp_mm_by_task": {k: float(mm[tasks == i].mean()) for i, k in enumerate(TASKS)},
    }


def _to_device(values, device):
    return {name: value.to(device) for name, value in values.items()}


def _base_digest(net):
    """Use pre-adapter parameter names for a comparable digest in either stage."""
    digest = hashlib.sha256()
    for name, tensor in sorted(net.state_dict().items()):
        if ".up." in name or ".down." in name:
            continue
        digest.update(name.replace(".base.", ".").encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _fit(net, windows, norm, ticks, holdout, epochs, phase, log):
    params = [p for p in net.parameters() if p.requires_grad]
    learning_rate = .0018 if phase == "base" else .0008
    opt = torch.optim.AdamW(params, lr=learning_rate, weight_decay=1e-4)
    count = len(windows[0])
    updates = epochs * math.ceil(count / BATCH)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates, eta_min=2e-5)
    best, history = None, []
    for epoch in range(1, epochs + 1):
        net.train()
        total = windows[0].new_zeros((), dtype=torch.float32)
        for indices in torch.randperm(count, device=total.device).split(BATCH):
            *obs, target = [field[indices] for field in windows]
            loss = net.loss(obs, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
            scheduler.step()
            total += loss.detach() * len(indices)
        if epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs:
            val = _score(net, norm, ticks, holdout)
            current = {"epoch": epoch, "loss": float(total / count), "validation": val}
            if not math.isfinite(current["loss"]) or not math.isfinite(val["normalized_mae"]):
                raise FloatingPointError("Non-finite training or validation result")
            history.append(current)
            if best is None or val["normalized_mae"] < best["validation"]["normalized_mae"]:
                best = current
                weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            log(f"{phase} {epoch}/{epochs} loss={current['loss']:.6f} "
                f"val_tcp={val['mean_tcp_command_error_mm']:.3f}mm "
                f"val_jaw={val['gripper_command_accuracy']:.4f}")
    net.load_state_dict(weights)
    return {
        "epochs": epochs, "updates": updates, "lr": learning_rate, "best_epoch": best["epoch"],
        "best_validation": best["validation"], "trainable": sum(p.numel() for p in params),
        "history": history,
    }


def train(kind, data_dir, out_dir, epochs, device, log=print):
    """Fit a base on training episodes, then freeze it and fit rank-8 LoRA."""
    if kind not in MODELS or not isinstance(epochs, int) or epochs < 2:
        raise ValueError("Expected act or diffusion and >= 2 epochs (base + LoRA)")
    start = time.monotonic()
    inputs, provenance = _read_dataset(data_dir)
    torch.manual_seed(SEED)
    norm = _to_device(_normalization(inputs["train"]), device)
    tasks, _, features, states, commands = (x.to(device) for x in inputs["train"])
    heldout = tuple(x.to(device) for x in inputs["val"])
    horizon, state_dim = commands.shape[1], states.shape[1]
    ticks = _ticks(horizon, device)
    target = (_relative(commands, features) - norm["y_mean"]) / norm["y_scale"]
    windows = (*_observations(tasks, features, states, ticks, norm),
               target[:, ticks].reshape(-1, CHUNK, 6))
    net = MODELS[kind](horizon, state_dim).to(device)
    adapter_epochs = max(1, round(epochs * .2))
    log(f"{kind} train={len(tasks)} val={len(heldout[0])} windows={len(windows[0])} device={device}")
    base = _fit(net, windows, norm, ticks, heldout, epochs - adapter_epochs, "base", log)
    base["backbone_sha256"] = _base_digest(net)
    net.adapt()
    lora = _fit(net, windows, norm, ticks, heldout, adapter_epochs, "lora", log)
    lora["backbone_sha256"] = _base_digest(net)
    if base["backbone_sha256"] != lora["backbone_sha256"]:
        raise RuntimeError("Backbone changed while fitting LoRA")
    lora.update(rank=RANK, alpha=ALPHA, delta_norms={
        name: layer.delta_norm() for name, layer in net.named_modules() if isinstance(layer, _LoRA)
    })
    if not any(v > 0 for v in lora["delta_norms"].values()):
        raise RuntimeError("No LoRA updates recorded")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "schema": SCHEMA, "kind": kind, "device": str(device), "seed": SEED,
        "epochs": epochs, "optimizer_steps": base["updates"] + lora["updates"],
        "train_episodes": len(tasks), "val_episodes": len(heldout[0]), "horizon": horizon,
        "state_dim": state_dim, "windows": len(windows[0]), "chunk": CHUNK, "stride": STRIDE,
        "width": WIDTH, "heads": HEADS, "batch": BATCH, "base": base, "lora": lora,
        "validation": lora["best_validation"], "provenance": provenance,
        "command_levels": {k: v.tolist() for k, v in norm.items() if k.endswith("_levels")},
        "observation": "first RGB landmarks, task, initial robot state, time index",
        "execution": "open loop, overlap averaged, 5D absolute commands",
        "method": ({"name": "ACT CVAE", "kl_weight": KL_WEIGHT, "latent": LATENT}
                   if kind == "act" else {"name": "Diffusion Policy", "prediction": "x0",
                                          "noise_steps": DIFFUSION_STEPS, "ddim_steps": DDIM_STEPS}),
    }
    checkpoint = out_dir / "model.pt"
    payload = {
        "schema": SCHEMA, "kind": kind, "tasks": TASKS, "horizon": horizon, "state_dim": state_dim,
        "norm": _to_device(norm, "cpu"), "weights": _to_device(net.state_dict(), "cpu"),
        "rank": RANK, "alpha": ALPHA, "input_arrays_sha256": provenance["input_arrays_sha256"],
        "backbone_sha256": base["backbone_sha256"],
    }
    with tempfile.TemporaryDirectory(dir=out_dir) as temp:
        pending = Path(temp) / "model.pt"
        torch.save(payload, pending)
        os.replace(pending, checkpoint)
    metrics["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    metrics["elapsed_s"] = time.monotonic() - start
    return metrics


class _Policy:
    def __init__(self, checkpoint, kind, device):
        data = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if (data["schema"] != SCHEMA or data["kind"] != kind or data["tasks"] != TASKS
                or (data["rank"], data["alpha"]) != (RANK, ALPHA)):
            raise ValueError("Incompatible TelePIX policy checkpoint")
        net = MODELS[kind](data["horizon"], data["state_dim"])
        net.adapt()
        net.load_state_dict(data["weights"], strict=True)
        if _base_digest(net) != data["backbone_sha256"]:
            raise ValueError("Backbone digest does not match the saved checkpoint")
        self.net = net.to(device).eval().requires_grad_(False)
        self.norm = _to_device(data["norm"], device)
        self.ticks = _ticks(data["horizon"], device)
        self.device = device

    def predict(self, task, features, initial_state, seed):
        task_id = torch.tensor([TASKS.index(task)], device=self.device)
        features = np.asarray(features, dtype=np.float32)
        initial_state = np.asarray(initial_state, dtype=np.float32)
        if (features.shape != (4,) or initial_state.shape != self.norm["s_mean"].shape
                or not np.isfinite(features).all() or not np.isfinite(initial_state).all()):
            raise ValueError("Invalid measured RGB landmarks or initial robot state")
        plan = _plan(self.net, self.norm, self.ticks, task_id,
                     torch.as_tensor(features[None], device=self.device),
                     torch.as_tensor(initial_state[None], device=self.device), seed)
        result = plan[0].cpu().numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError("Non-finite policy action")
        return result


def load(kind, out_dir, device):
    return _Policy(Path(out_dir) / "model.pt", kind, device)
