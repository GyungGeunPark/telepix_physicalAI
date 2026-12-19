"""TelePIX π0.5 with rank-16 LoRA on the native Gemma action expert.

A frozen PaliGemma encodes the overhead frame, task sentence and initial robot
state. The expert learns a packed flow-matching target and a spatial behavior
cloning head. The latter decodes 144 commands from the adapted hidden state
and the calibrated first-frame landmarks. It is an open-loop readout, not
the stock ten-step flow sampler. Simulator poses are never policy inputs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BASE = Path(__file__).resolve().parents[2] / "3humanoid/UBTech_walker_S2/models"
FOUNDATION = BASE / "pi05_base/model.safetensors"
TOKENIZER = BASE / "paligemma_tokenizer/tokenizer.model"
SHA = "0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f"
REVISION = "22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
TOKEN_SHA = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"
PROMPTS = {
    "peg": "Pick up the red peg and insert it straight into the blue square socket. Release the peg.",
    "fit": "Turn the keyed part a quarter turn and fit the key into the matching slot. Release the part.",
    "inspect": "Hold the part in front of the inspection camera. Show the front face and keep still.",
    "rotate": "Rotate the part in front of the inspection camera to show left, front and right faces.",
}
TASKS = tuple(PROMPTS)
CAMERA = "observation.images.bench"
H, D, A, PACK = 144, 18, 5, 3
CHUNK = H // PACK
RANK, ALPHA = 16, 32
ABI = "telepix_pi05_lora_expert_v2"
LEVELS = ("z_levels", "jaw_levels", "yaw_levels")
REL = A + 1  # landmark logit, XY residual in metres, height, grip and yaw


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def emit(**fields):
    print(json.dumps(fields, ensure_ascii=False, allow_nan=False), flush=True)


def atomic_json(path, record):
    tmp = Path(path).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)


def amp(device):
    return torch.autocast(device.type, dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def foundation(device):
    from safetensors.torch import load_file
    from transformers.initialization import no_init_weights
    from src.lerobot.configs.types import FeatureType, PolicyFeature
    from src.lerobot.policies.pi05.configuration_pi05 import PI05Config
    from src.lerobot.policies.pi05.modeling_pi05 import PI05Policy

    emit(stage="pi05_verify", source="lerobot/pi05_base", revision=REVISION)
    if sha(FOUNDATION) != SHA or sha(TOKENIZER) != TOKEN_SHA:
        raise RuntimeError("π0.5 foundation or tokenizer does not match the pinned SHA-256")
    config = PI05Config(
        input_features={
            CAMERA: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(D,)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(A,))},
        device="cpu", dtype="bfloat16" if device.type == "cuda" else "float32",
        chunk_size=CHUNK, n_action_steps=CHUNK, train_expert_only=True,
        freeze_vision_encoder=True, gradient_checkpointing=False, push_to_hub=False,
    )
    with no_init_weights():
        policy = PI05Policy(config)
    raw = load_file(FOUNDATION, device="cpu")
    fixed = policy._fix_pytorch_state_dict_keys(raw, config)
    weights = {(k if k.startswith("model.") else "model." + k): v for k, v in fixed.items()}
    if len(weights) != len(fixed):
        raise RuntimeError("Tensor remapping collision")
    policy.load_state_dict(weights, strict=True)
    count = len(weights)
    del raw, fixed, weights
    policy.requires_grad_(False).eval().to(device)
    backbone = policy.model.paligemma_with_expert
    backbone.paligemma.model.language_model.config._attn_implementation = "sdpa"
    backbone.gemma_expert.model.config._attn_implementation = "sdpa"
    emit(stage="pi05_loaded", tensors=count, strict=True, device=str(device))
    return policy, count


class LoRA(nn.Module):
    def __init__(self, base):
        super().__init__()
        if base.weight.requires_grad:
            raise ValueError("A LoRA base weight must be frozen")
        self.base = base
        self.enabled = True
        self.lora_A = nn.Parameter(torch.empty(RANK, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, RANK, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return y + (delta * (ALPHA / RANK)).to(y.dtype)


def install(policy):
    adapters = {}
    layers = policy.model.paligemma_with_expert.gemma_expert.model.layers
    if len(layers) != 18:
        raise RuntimeError("Unexpected π0.5 expert architecture")
    for i, layer in enumerate(layers):
        for name in ("q_proj", "v_proj"):
            adapter = LoRA(getattr(layer.self_attn, name))
            setattr(layer.self_attn, name, adapter)
            adapters[f"model.paligemma_with_expert.gemma_expert.model.layers.{i}.self_attn.{name}"] = adapter
    return adapters


def tokens(state, tasks, center, scale):
    import sentencepiece
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(TOKENIZER))
    normalized = np.clip((state - center) / scale, -1, 1)
    bins = np.clip(np.floor(128 * (normalized + 1)).astype(int), 0, 255)
    ids = np.zeros((len(tasks), 128), dtype=np.int64)
    mask = np.zeros_like(ids, dtype=bool)
    for i, (task, row) in enumerate(zip(tasks, bins, strict=True)):
        text = f"Task: {PROMPTS[task]}, State: {' '.join(map(str, row))};\nAction: "
        encoded = tokenizer.encode(text, add_bos=True)
        if len(encoded) > ids.shape[1]:
            raise ValueError("Task and state would be truncated")
        ids[i, :len(encoded)] = encoded
        mask[i, :len(encoded)] = True
    return torch.from_numpy(ids), torch.from_numpy(mask)


@torch.no_grad()
def encode(policy, rgb, ids, mask, device, batch=16):
    """Only the frozen pre-action tokens are reused across optimizer steps."""
    storage = None
    model = policy.model
    backbone = model.paligemma_with_expert
    for start in range(0, len(rgb), batch):
        stop = min(start + batch, len(rgb))
        sl = slice(start, stop)
        images = torch.as_tensor(rgb[sl], device=device).permute(0, 3, 1, 2).float() / 255.
        images, valid = policy._preprocess_images({CAMERA: images})
        with amp(device):
            x, valid, _ = model.embed_prefix(images, valid, ids[sl].to(device), mask[sl].to(device))
            _, cache = backbone.forward(
                attention_mask=model._prepare_attention_masks_4d(valid[:, None, :]),
                position_ids=valid.cumsum(dim=1) - 1, inputs_embeds=[x, None], use_cache=True)
        if len(cache.layers) != 18:
            raise RuntimeError("Incomplete PaliGemma cache")
        if storage is None:
            sample = cache.layers[0].keys
            storage = sample.new_empty(18, 2, len(rgb), *sample.shape[1:])
            all_valid = valid.new_empty(len(rgb), valid.shape[1])
        for k, layer in enumerate(cache.layers):
            storage[k, 0, sl] = layer.keys
            storage[k, 1, sl] = layer.values
        all_valid[sl] = valid
        emit(stage="pi05_encode", done=stop, total=len(rgb))
    return storage, all_valid


def expert(policy, packed, indices, noisy, t):
    """Rebuild a short-lived cache for the native π0.5 expert each time."""
    from transformers.cache_utils import DynamicCache
    storage, valid = packed
    valid = valid.index_select(0, indices)
    batch = storage.index_select(2, indices)
    cache = DynamicCache(ddp_cache_data=[(layer[0], layer[1]) for layer in batch])
    model = policy.model
    with amp(noisy.device):
        suffix, _, _, cond = model.embed_suffix(noisy, t)
        mask = F.pad(valid, (0, CHUNK), value=True)[:, None].expand(-1, CHUNK, -1)
        positions = valid.sum(1, keepdim=True) + torch.arange(CHUNK, device=t.device)[None]
        (_, hidden), _ = model.paligemma_with_expert.forward(
            attention_mask=model._prepare_attention_masks_4d(mask), position_ids=positions,
            past_key_values=cache, inputs_embeds=[None, suffix], use_cache=False,
            adarms_cond=[None, cond])
        velocity = model.action_out_proj(hidden.float())
    return hidden.float(), velocity.float()


def check_obs(rgb, states, features, tasks):
    n = len(tasks)
    if not n or any(t not in TASKS for t in tasks):
        raise ValueError("Invalid TelePIX task list")
    if rgb.shape != (n, 192, 192, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 [N,192,192,3] RGB")
    if states.shape != (n, D) or features.shape != (n, 4):
        raise ValueError("Expected 18 robot state values and 4 RGB landmarks per scene")
    if not np.isfinite(states).all() or not np.isfinite(features).all():
        raise ValueError("Nonfinite observation")


def load_episode(path, data):
    src = (data / path).resolve()
    if not src.is_relative_to(data):
        raise ValueError("Episode is outside the data directory")
    with np.load(src, allow_pickle=False) as z:
        rgb = z["rgb"][0].copy()
        states = z["states"]
        actions = z["actions"]
        features = z["features"]
    if actions.shape != (H, A) or states.shape != (H, D):
        raise ValueError(f"Invalid demonstration horizon at {src}")
    if not np.isfinite(actions).all() or not np.isfinite(states).all():
        raise ValueError(f"Nonfinite trajectory at {src}")
    return rgb, states[0], features, actions


def read_data(data):
    rows = json.loads((data / "manifest.json").read_text())["episodes"]
    tasks = [r["task"] for r in rows]
    seeds = [(r["task"], int(r["seed"])) for r in rows]
    paths = [r["path"] for r in rows]
    if len(set(paths)) != len(rows) or len(set(seeds)) != len(rows):
        raise ValueError("Duplicate demonstration in training or validation")
    if any(r["split"] not in ("train", "val") for r in rows):
        raise ValueError("Expected an explicit train/val split")
    with ThreadPoolExecutor(max_workers=8) as pool:
        fields = list(pool.map(partial(load_episode, data=data.resolve()), paths))
    rgb, states, features, actions = [np.stack(x) for x in zip(*fields, strict=True)]
    check_obs(rgb, states, features, tasks)
    train = np.array([r["split"] == "train" for r in rows])
    split = {k: {t: sum(r["task"] == t and r["split"] == k for r in rows)
                 for t in TASKS} for k in ("train", "val")}
    if min(split["train"].values()) < 5 or min(split["val"].values()) < 1:
        raise ValueError("Each task requires at least five training demonstrations and a held-out example")
    return rgb, states.astype("f"), features.astype("f"), actions.astype("f"), tasks, train, split



def relative(actions, features):
    """Training targets use the closer measured landmark, with ties going to the object."""
    xy = actions[..., :2]
    obj, goal = features[:, None, :2], features[:, None, 2:]
    use_goal = (xy - goal).square().sum(-1, keepdim=True) < (xy - obj).square().sum(-1, keepdim=True)
    offset = xy - torch.where(use_goal, goal, obj)
    return torch.cat((use_goal.to(xy.dtype), offset, actions[..., 2:]), dim=-1)


def fit_scaling(states, features, actions, train):
    """Statistics and optional low-cardinality actuator levels from the training split only."""
    state, xy, command = [torch.as_tensor(a[train], dtype=torch.float32) for a in (states, features, actions)]
    stats = {}
    for name, scale, x, floor in (
            ("sm", "ss", state, .01), ("fm", "fs", xy, .005),
            ("am", "ast", command.reshape(-1, A), .002),
            ("rm", "rs", relative(command, xy)[..., 1:].reshape(-1, A), [.01, .01, .04, .5, .5])):
        stats[name] = x.mean(0)
        stats[scale] = torch.maximum(x.std(0, unbiased=False), x.new_tensor(floor))
    for col, key in enumerate(LEVELS, start=2):
        levels = command[..., col].unique(sorted=True)
        stats[key] = levels if levels.numel() <= 8 else levels.new_empty(0)
    return stats


class ActionHead(nn.Module):
    """Shared per-token regressor. Each adapted Gemma vector emits three successive controls."""
    def __init__(self, expert_width):
        super().__init__()
        width = 192
        self.context = nn.Sequential(nn.LayerNorm(expert_width), nn.Linear(expert_width, width),
                                     nn.LayerNorm(width))
        # Learned positions distinguish identical zero-noise queries. No phase
        # boundaries, trajectory prototypes or task identifiers enter this head.
        self.position = nn.Parameter(torch.randn(CHUNK, 64))
        self.readout = nn.Sequential(nn.Linear(width + 64 + 4, width), nn.SiLU(),
                                     nn.Linear(width, PACK * REL))

    def forward(self, hidden, features, stats):
        xy = (features - stats["fm"]) / stats["fs"]
        h = torch.cat((self.context(hidden), self.position.expand(len(hidden), -1, -1),
                       xy[:, None].expand(-1, CHUNK, -1)), dim=-1)
        return self.readout(h).reshape(len(hidden), H, REL)


def decode(normalized, features, stats):
    """Return the absolute commands and the pre-quantization physical readout."""
    values = normalized[..., 1:] * stats["rs"] + stats["rm"]
    raw = torch.cat((normalized[..., :1], values), dim=-1)
    anchor = torch.where(raw[..., :1] > 0, features[:, None, 2:], features[:, None, :2])
    actions = torch.cat((anchor + raw[..., 1:3], raw[..., 3:]), dim=-1)
    for col, key in enumerate(LEVELS, start=2):
        levels = stats[key]
        if levels.numel():
            nearest = (actions[..., col, None] - levels).abs().argmin(dim=-1)
            actions[..., col] = levels[nearest]
    return actions, raw


def parameters(policy, head):
    return {**{k: p for k, p in policy.named_parameters() if p.requires_grad},
            **{f"action_head.{k}": v for k, v in head.named_parameters()}}


def restore(path, params, device):
    from safetensors.torch import load_file
    raw = load_file(path, device=str(device))
    meta = {k[5:]: v for k, v in raw.items() if k.startswith("stat.")}
    sizes = {"sm": D, "ss": D, "fm": 4, "fs": 4, "am": A, "ast": A, "rm": A, "rs": A}
    if (set(meta) != set(sizes).union(LEVELS)
            or any(meta[k].shape != (n,) for k, n in sizes.items())
            or any(meta[k].ndim != 1 or meta[k].numel() > 8 for k in LEVELS)
            or any(not v.isfinite().all() for v in meta.values())
            or any((meta[k] <= 0).any() for k in ("ss", "fs", "ast", "rs"))):
        raise ValueError("Invalid feature or action normalization")
    if set(raw) != set(params) | {"stat." + k for k in meta}:
        raise ValueError("Incomplete or unexpected LoRA or action head tensors")
    with torch.no_grad():
        for name, p in params.items():
            if raw[name].shape != p.shape or not torch.isfinite(raw[name]).all():
                raise ValueError("Invalid checkpoint tensor " + name)
            p.copy_(raw[name])
    return meta


@torch.no_grad()
def infer(policy, head, packed, ix, features, stats, bs=24):
    """Query the adapted expert with no action information, then predict all controls."""
    predictions = []
    for idx in ix.split(bs):
        zeros = features.new_zeros((len(idx), CHUNK, policy.config.max_action_dim))
        hidden, _ = expert(policy, packed, idx, zeros, features.new_ones(len(idx)))
        predictions.append(head(hidden, features[idx], stats))
    return decode(torch.cat(predictions), features[ix], stats)


def validation(out, raw, target, features):
    delta = (out - target).abs()
    goal = relative(target, features)[..., 0].bool()
    pre = torch.cat((out[..., :2], raw[..., 3:4]), -1)
    return {"mean_tcp_error_mm": float(1000 * delta[..., :3].norm(dim=-1).mean()),
            "pre_quantization_mean_tcp_error_mm": float(1000 * (pre - target[..., :3]).norm(dim=-1).mean()),
            "mean_abs_yaw_rad": float(delta[..., 4].mean()),
            "gripper_accuracy": float(((out[..., 3] > .5) == (target[..., 3] > .5)).float().mean()),
            "reference_accuracy": float(((raw[..., 0] > 0) == goal).float().mean())}


def optimize(args, policy, adapters, head, packed, x, target, train, stats):
    """Packed flow training and a deterministic pure-noise-time BC branch."""
    groups = parameters(policy, head)
    factors = [v for k, v in groups.items() if not k.startswith("action_head.")]
    if len(factors) != 2 * len(adapters) or not all("lora_" in k or k.startswith("action_head.") for k in groups):
        raise RuntimeError("Unexpected trainable parameters")
    optim = torch.optim.AdamW([dict(params=factors, lr=1.5e-4), dict(params=head.parameters(), lr=.001)],
                              weight_decay=.01, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.steps, eta_min=1e-5)
    norm = (target - stats["am"]) / stats["ast"]
    rel = relative(target, x)
    reg_target = (rel[..., 1:] - stats["rm"]) / stats["rs"]
    ix = train.nonzero().flatten()
    val = (~train).nonzero().flatten()
    batch = min(len(ix), args.batch)
    if args.steps * batch < len(ix):
        raise ValueError("Too few optimizer steps to cover every demonstration")
    coverage = torch.zeros(len(target), dtype=torch.int64, device=target.device)
    order = ix[:0]
    flow_target = F.pad(norm.reshape(len(target), CHUNK, PACK * A),
                        (0, policy.config.max_action_dim - PACK * A))
    n = len(ix)
    before = validation(*infer(policy, head, packed, val, x, stats), target[val], x[val])
    emit(stage="pi05_baseline", **before)
    start = time.monotonic()
    with (args.out / "training.jsonl").open("x") as log:
        for step in range(1, args.steps + 1):
            if len(order) < batch:
                order = torch.cat((order, ix[torch.randperm(n, device=x.device)]))
            index, order = order[:batch], order[batch:]
            coverage.index_add_(0, index, torch.ones_like(index))
            optim.zero_grad(set_to_none=True)
            y = flow_target[index]
            noise = torch.randn_like(y)
            t = policy.model.sample_time(batch, x.device)
            noisy = torch.lerp(y, noise, t[:, None, None])
            # Branch 1 estimates native velocity. Branch 2 has no clean action
            # signal even at training time, just as in deployment.
            hidden, velocity = expert(policy, packed, index.repeat(2),
                                      torch.cat((noisy, torch.zeros_like(y))),
                                      torch.cat((t, torch.ones_like(t))))
            flow = F.mse_loss(velocity[:batch, :, :PACK * A], (noise - y)[:, :, :PACK * A])
            pred = head(hidden[batch:], x[index], stats)
            ref = F.binary_cross_entropy_with_logits(pred[..., 0], rel[index, :, 0])
            bc = F.mse_loss(pred[..., 1:], reg_target[index])
            if step == 1:
                # Confirm the deployable branch itself reaches a LoRA factor,
                # independent of the auxiliary native flow objective.
                last_b = next(reversed(adapters.values())).lora_B
                direct_grad = float(torch.autograd.grad(ref + bc, last_b, retain_graph=True)[0].norm())
                if not math.isfinite(direct_grad) or direct_grad <= 0:
                    raise RuntimeError("Disconnected action head and LoRA")
            loss = ref + bc + .2 * flow
            loss.backward()
            if step == 1:
                first_grad = {k: float(v.lora_B.grad.norm()) for k, v in adapters.items()}
                if any(not math.isfinite(v) or v <= 0 for v in first_grad.values()):
                    raise RuntimeError("Disconnected action expert LoRA")
            grad = nn.utils.clip_grad_norm_(groups.values(), max_norm=1., error_if_nonfinite=True)
            optim.step()
            sched.step()
            line = dict(stage="pi05_train", step=step, total=args.steps, loss=float(loss.detach()),
                        flow=float(flow.detach()), reference_bce=float(ref.detach()), bc=float(bc.detach()),
                        grad_norm=float(grad), elapsed_s=time.monotonic() - start)
            if step == 1 or step % max(1, args.steps // 10) == 0 or step == args.steps:
                line["validation"] = validation(*infer(policy, head, packed, val, x, stats),
                                                target[val], x[val])
                emit(**line)
            elif step % 20 == 0:
                emit(**line)
            log.write(json.dumps(line, allow_nan=False) + "\n")
            log.flush()
    if not (coverage[train] > 0).all() or (coverage[~train] > 0).any():
        raise RuntimeError("Invalid training coverage")
    updates = {k: float(v.lora_B.detach().norm()) for k, v in adapters.items()}
    if min(updates.values()) <= 0 or not all(math.isfinite(v) for v in updates.values()):
        raise RuntimeError("An adapter did not update")
    return dict(optimizer="AdamW", batch_size=batch, train_steps=args.steps, training_draws=int(coverage.sum()),
                unique_episodes=int((coverage > 0).sum()), adapter_lr=1.5e-4, action_head_lr=.001, weight_decay=.01,
                lr_schedule="cosine to 1e-5", gradient_clip=1., validation_before=before,
                validation=line["validation"], training_sec=line["elapsed_s"], final_loss=line["loss"],
                first_direct_B_gradient_norm=direct_grad, first_B_gradient_norms=first_grad, final_B_norms=updates)


def train(args, device):
    from safetensors.torch import save_file
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "model.safetensors"
    if any((args.out / n).exists() for n in ["training.jsonl", "model.safetensors", "RESULT.json"]):
        raise FileExistsError("Choose a new output directory to preserve existing results")
    start = time.monotonic()
    digest = sha(args.data / "manifest.json")
    rgb, s, f, a, tasks, train_mask, counts = read_data(args.data)
    emit(stage="pi05_data", split=counts)
    policy, count = foundation(device)
    adapters = install(policy)
    head = ActionHead(policy.model.action_in_proj.out_features).to(device)
    params = parameters(policy, head)
    stats = fit_scaling(s, f, a, train_mask)
    ids, mask = tokens(s, tasks, stats["sm"].numpy(), stats["ss"].numpy())
    packed = encode(policy, rgb, ids, mask, device)
    del rgb
    stats = {k: v.to(device) for k, v in stats.items()}
    train_ix, target, x = [torch.as_tensor(v, device=device) for v in (train_mask, a, f)]
    record = optimize(args, policy, adapters, head, packed, x, target, train_ix, stats)
    if sha(args.data / "manifest.json") != digest:
        raise ValueError("Data manifest changed during optimization")
    tmp = path.with_suffix(".tmp")
    tensors = {k: v.detach().cpu().contiguous() for k, v in params.items()}
    tensors.update({"stat." + k: v.detach().cpu().contiguous() for k, v in stats.items()})
    save_file(tensors, tmp, metadata={"abi": ABI, "foundation_sha256": SHA, "manifest_sha256": digest})
    os.replace(tmp, path)
    val = (~train_ix).nonzero().flatten()
    output, raw = infer(policy, head, packed, val, x, stats)
    for adapter in adapters.values():
        adapter.enabled = False
    without, raw0 = infer(policy, head, packed, val, x, stats)
    for adapter in adapters.values():
        adapter.enabled = True
    delta = float((raw[..., 0] - raw0[..., 0]).abs().max())
    action_delta = float((output - without).abs().max())
    if not math.isfinite(delta + action_delta) or delta <= 1.e-5 or action_delta <= 0:
        raise RuntimeError("No measurable LoRA effect on π0.5 actions")
    with torch.no_grad():
        for p in params.values():
            p.zero_()
    reloaded = restore(path, params, device)
    check, check_raw = infer(policy, head, packed, val, x, reloaded)
    torch.testing.assert_close(check, output, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(check_raw, raw, rtol=1e-5, atol=1e-6)
    record.update(status="completed", abi=ABI, model="lerobot/pi05_base", revision=REVISION, prompts=PROMPTS,
                  adapter="LoRA", rank=RANK, alpha=ALPHA, adapter_scope="18 Gemma expert attention q_proj/v_proj",
                  trainable_parameters=sum(p.numel() for p in params.values()),
                  target_names=list(adapters), split=counts, foundation_sha256=SHA, tokenizer_sha256=TOKEN_SHA,
                  strict_foundation_tensors=count, manifest_sha256=digest, source_sha256=sha(__file__),
                  checkpoint_sha256=sha(path), checkpoint_reload_passed=True,
                  checkpoint_reload_max_abs=float((output - check).abs().max()),
                  lora_ablation_max_logit_delta=delta, lora_ablation_max_action_delta=action_delta,
                  validation_without_lora=validation(without, raw0, target[val], x[val]),
                  seed=args.seed, clock_hz=20, horizon=H, state_dim=D, action_dim=A, steps=args.steps,
                  camera="bench, first RGB frame", extra_inputs="first RGB calibrated object and target XY",
                  head="48 adapted Gemma vectors at t=1 and zero noise, shared MLP, 3 relative actions per vector",
                  relative_channels=["reference_logit", "dx_m", "dy_m", "z_m", "grip", "yaw_rad"],
                  train_only_levels={k: stats[k].cpu().tolist() for k in LEVELS},
                  objective="landmark BCE + normalized 5D regression MSE + 0.2 packed native velocity MSE",
                  stock_flow_sampler=False, closed_loop=False,
                  peak_gpu_bytes=torch.cuda.max_memory_allocated(), elapsed_sec=time.monotonic() - start)
    atomic_json(args.out / "RESULT.json", record)
    emit(stage="pi05_complete", validation=record["validation"], elapsed_sec=record["elapsed_sec"],
         reload=record["checkpoint_reload_passed"], sha256=record["checkpoint_sha256"])


def predict(args, device):
    receipt = json.loads((args.out / "RESULT.json").read_text())
    path = args.out / "model.safetensors"
    if (receipt.get("status") != "completed" or receipt.get("abi") != ABI or receipt.get("prompts") != PROMPTS
            or receipt["foundation_sha256"] != SHA or receipt["checkpoint_sha256"] != sha(path)
            or not receipt.get("checkpoint_reload_passed")):
        raise ValueError("Invalid π0.5 training receipt")
    input_digest = sha(args.input)
    with np.load(args.input, allow_pickle=False) as z:
        rgb, s, f = z["rgb"], z["states"].astype("f"), z["features"].astype("f")
        tasks = z["tasks"].astype(str).tolist()
        seeds = z["seeds"].copy()
    check_obs(rgb, s, f, tasks)
    if seeds.shape != (len(tasks),) or len(np.unique(seeds)) != len(tasks):
        raise ValueError("Missing or duplicate test seeds")
    policy, _ = foundation(device)
    install(policy)
    head = ActionHead(policy.model.action_in_proj.out_features).to(device)
    stats = restore(path, parameters(policy, head), device)
    ids, mask = tokens(s, tasks, stats["sm"].cpu().numpy(), stats["ss"].cpu().numpy())
    packed = encode(policy, rgb, ids, mask, device)
    x = torch.as_tensor(f, device=device)
    output, raw = infer(policy, head, packed, torch.arange(len(s), device=device), x, stats)
    if (output.shape != (len(s), H, A) or not torch.isfinite(output).all()
            or not torch.isfinite(raw).all() or sha(args.input) != input_digest):
        raise RuntimeError("Invalid π0.5 action output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as file:
        np.savez(file, actions=output.cpu().numpy(), seeds=seeds, tasks=np.asarray(tasks),
                 raw_relative=raw.cpu().numpy(), reference_logits=raw[..., 0].cpu().numpy(),
                 input_sha256=input_digest, checkpoint_sha256=receipt["checkpoint_sha256"])
    emit(stage="pi05_predict", episodes=len(tasks), checkpoint=receipt["checkpoint_sha256"],
         output=sha(args.output), input_sha256=input_digest)


@torch.no_grad()
def check_cpu():
    """Validate only the runtime contract on a zero fixture without optimization or dataset writes."""
    device = torch.device("cpu")
    policy, count = foundation(device)
    adapters = install(policy)
    rgb = np.zeros((1, 192, 192, 3), dtype=np.uint8)
    ids, mask = tokens(np.zeros((1, D)), ["peg"], np.zeros(D), np.ones(D))
    packed = encode(policy, rgb, ids, mask, device, 1)
    hidden, velocity = expert(policy, packed, torch.tensor([0]), torch.zeros(1, CHUNK, 32), torch.ones(1))
    if not torch.isfinite(hidden).all() or not torch.isfinite(velocity).all():
        raise RuntimeError("Nonfinite foundation activation")
    head = ActionHead(policy.model.action_in_proj.out_features)
    stats = fit_scaling(np.zeros((1, D)), np.zeros((1, 4)), np.zeros((1, H, A)), np.ones(1, dtype=bool))
    xy = torch.zeros(1, 4)
    actions, raw = decode(head(hidden, xy, stats), xy, stats)
    if (actions.shape != (1, H, A) or raw.shape != (1, H, REL)
            or not torch.isfinite(actions).all() or not torch.isfinite(raw).all()):
        raise RuntimeError("Invalid action head output")
    emit(stage="pi05_cpu_check", actions=list(actions.shape), raw_relative=list(raw.shape), strict_tensors=count, adapters=len(adapters),
         hidden=list(hidden.shape), velocity=list(velocity.shape))
