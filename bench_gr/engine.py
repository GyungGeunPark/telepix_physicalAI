"""Fit and reload a direct LoRA-conditioned trajectory decoder on GR00T N1.7."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F

from bench_gr.data import INSTRUCTIONS, TASKS, check, read_panel, read_train, sha256
from bench_gr.native import ALPHA, RANK, PACK, HORIZON, N_QUERIES, action_prefix, adapt, encode_tail, foundation, prefix

SCHEMA = "telepix_groot_n17_action_dit_lora_direct_v2"
WEIGHTS_NAME = "model.safetensors"
LEVEL_NAMES = ("z_levels", "grip_levels", "yaw_levels")


def log(phase, **values):
    print(json.dumps(dict(model="groot", phase=phase, **values), allow_nan=False), flush=True)


def save_result(path, result):
    tmp = path.with_suffix(".json.partial")
    tmp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    os.replace(tmp, path)


def tensor(array, device):
    return torch.as_tensor(array, dtype=torch.float32, device=device)


def relative_actions(actions, xy):
    """Encode continuous training commands relative to the nearest RGB landmark."""
    obj, goal = xy[:, None, :2], xy[:, None, 2:]
    p = actions[..., :2]
    near_goal = (p - goal).square().sum(-1, keepdim=True) < (p - obj).square().sum(-1, keepdim=True)
    residual = p - torch.where(near_goal, goal, obj)
    return torch.cat((near_goal.float(), residual, actions[..., 2:]), dim=-1)


def control_stats(y, xy):
    """Global training-only normalization. No task or time-specific templates."""
    rel = relative_actions(y, xy)[..., 1:]
    floor = rel.new_tensor([.004, .004, .04, .5, .5])
    stats = dict(xy_mean=xy.mean(0), xy_scale=xy.std(0).clamp(min=.005),
                 control_mean=rel.mean((0, 1)), control_scale=rel.std((0, 1)).maximum(floor))
    for k, name in enumerate(LEVEL_NAMES, start=2):
        levels = y[..., k].unique()
        stats[name] = levels if len(levels) <= 8 else levels[:0]
    return stats


def plan(output, xy, stats, *, quantize=True):
    """Decode the per-tick reference logit, XY correction, height, jaw and yaw."""
    anchor = torch.where(output[..., :1] > 0, xy[:, None, 2:], xy[:, None, :2])
    controls = output[..., 1:] * stats["control_scale"] + stats["control_mean"]
    pred = torch.cat((anchor + controls[..., :2], controls[..., 2:]), dim=-1)
    if quantize:
        for k, name in enumerate(LEVEL_NAMES, start=2):
            levels = stats[name]
            if levels.numel():
                pred[..., k] = levels[(pred[..., k, None] - levels).abs().argmin(-1)]
    return pred


class ActionReadout(nn.Module):
    """A shared per-token regression head. Each DiT token emits four 6D predictions."""
    def __init__(self):
        super().__init__()
        self.projection = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 128),
                                        nn.GELU(), nn.LayerNorm(128))
        self.position = nn.Parameter(torch.randn(1, N_QUERIES, 128))
        self.xy = nn.Linear(4, 32)
        self.decoder = nn.Sequential(nn.Linear(128 * 3 + 32, 256), nn.GELU(),
                                     nn.Linear(256, 128), nn.GELU(), nn.Linear(128, PACK * 6))

    def forward(self, embedding, xy, stats):
        batch = len(embedding)
        local = self.projection(scaled(embedding, stats))
        global_context = local.mean(1, keepdim=True).expand_as(local)
        position = self.position.expand_as(local)
        visual = self.xy((xy - stats["xy_mean"]) / stats["xy_scale"])
        features = torch.cat((local, global_context, position,
                              visual[:, None, :].expand(-1, N_QUERIES, -1)), dim=-1)
        return self.decoder(features).reshape(batch, HORIZON, 6)


@torch.no_grad()
def cache_prefix(model, ident, data, stats, batch_size, device):
    s = (tensor(data["states"], device) - stats["state_mean"]) / stats["state_scale"]
    encoded = []
    n = len(data["tasks"])
    for start in range(0, n, batch_size):
        sl = slice(start, min(n, start + batch_size))
        encoded.append(prefix(model, ident, data["rgb"][sl], s[sl], data["tasks"][sl]))
        log("encode", done=sl.stop, total=n)
    result = tuple(torch.cat(x) for x in zip(*encoded))
    for v in result:
        if torch.is_floating_point(v):
            check(torch.isfinite(v).all().item(), "Nonfinite GR00T activation")
    return result


def take(cache, idx):
    return tuple(x.index_select(0, idx) for x in cache)


@torch.no_grad()
def flow_cache(model, ident, cache, train_ids, states, targets, batch_size):
    """One fixed noise and time sample per training trajectory, none for validation."""
    head = model.action_head
    rows = []
    for idx in train_ids.split(batch_size):
        packed = targets[idx].reshape(len(idx), N_QUERIES, PACK * 5)
        noise = torch.randn_like(packed)
        t = head.sample_time(len(idx), device=packed.device, dtype=packed.dtype)
        noisy = torch.lerp(noise, packed, t[:, None, None])
        bucket = (t * head.num_timestep_buckets).long()
        context, mask, image = take(cache[1:4], idx)
        frozen = action_prefix(model, ident, context, mask, image, states[idx], noisy, bucket)
        rows.append((frozen[0], frozen[4], packed - noise))
    return tuple(torch.cat(parts) for parts in zip(*rows))


def scaled(embedding, stats):
    return (embedding - stats["embedding_mean"]) / stats["embedding_scale"]


def adapter_items(adapters):
    return {f"{name}.{k}": getattr(m, k) for name, m in adapters.items() for k in ("A", "B")}


def as_state(adapters, head, stats):
    values = {**adapter_items(adapters), **head.state_dict(), **stats}
    return {k: v.detach().cpu().contiguous().clone() for k, v in values.items()}


def restore(state, adapters, head):
    params = adapter_items(adapters)
    with torch.no_grad():
        for k, v in params.items():
            v.copy_(state[k])
    head.load_state_dict({k: state[k] for k in head.state_dict()})
    return {k: v for k, v in state.items() if k not in params and k not in head.state_dict()}


def infer(model, cache, head, stats, xy, indices, batch_size):
    return torch.cat([head(encode_tail(model, take(cache, idx)), xy[idx], stats)
                      for idx in indices.split(batch_size)])


def errors(pred, y):
    e = (pred - y).abs()
    return dict(mean_tcp_error_mm=float(e[..., :3].norm(dim=-1).mean()*1000),
                mean_xyz_mm=float(e[..., :3].mean() * 1000), mean_grip=float(e[..., 3].mean()),
                mean_yaw_deg=float(e[..., 4].mean() * 180 / math.pi))


def train(args, model, ident, audit, adapters, head, started):
    device = args.device
    data = read_train(args.data)
    train_ids, val_ids = (torch.as_tensor(np.where(data["split"] == tag)[0], device=device)
                          for tag in ("train", "val"))
    states = tensor(data["states"], device)
    xy = tensor(data["features"], device)
    actions = tensor(data["actions"], device)
    y = actions[train_ids]
    counts = {tag: {t: int(np.sum((data["split"] == tag) & (data["task_index"] == i)))
                    for i, t in enumerate(TASKS)} for tag in ("train", "val")}
    log("input", counts=counts, horizon=y.shape[1])
    stats = {
        "state_mean": states[train_ids].mean(0),
        "state_scale": states[train_ids].std(0).clamp(min=1e-3),
        "action_mean": y.mean((0, 1)),
        "action_scale": y.std((0, 1)).clamp(min=1e-3),
        **control_stats(y, xy[train_ids]),
    }
    targets = (actions - stats["action_mean"]) / stats["action_scale"]
    relative = relative_actions(actions, xy)
    controls = (relative[..., 1:] - stats["control_mean"]) / stats["control_scale"]
    cache = cache_prefix(model, ident, data, stats, args.batch_size, device)
    vel_cache = flow_cache(model, ident, cache, train_ids,
                           (states - stats["state_mean"]) / stats["state_scale"],
                           targets, args.batch_size)
    with torch.no_grad():
        feats = torch.cat([encode_tail(model, take(cache, idx)) for idx in train_ids.split(args.batch_size)])
        stats["embedding_mean"] = feats.mean((0, 1))
        spread = feats.std((0, 1))
        stats["embedding_scale"] = spread.clamp(min=float(spread.mean()) * .2 + 1e-7)
    params = adapter_items(adapters)
    check(all(torch.count_nonzero(m.B) == 0 for m in adapters.values()), "Expected zero LoRA B")
    check({p for p in model.parameters() if p.requires_grad} == set(params.values()), "Unfrozen foundation")
    initial = {name: p.detach().clone() for name, p in params.items()}
    optimizer = torch.optim.AdamW([{"params": list(params.values()), "lr": 1.0e-4},
                                   {"params": head.parameters(), "lr": 1.5e-3}], weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=2e-6)
    trainable = list(params.values()) + list(head.parameters())
    final = None
    history = []
    indices = torch.empty(0, dtype=torch.int64, device=device)
    steps_per_log = max(1, args.steps // 12)
    for step in range(1, args.steps + 1):
        while len(indices) < args.batch_size:
            order = torch.randperm(len(train_ids), device=device)
            indices = torch.cat((indices, order))
        pos, indices = indices[:args.batch_size], indices[args.batch_size:]
        idx = train_ids[pos]
        optimizer.zero_grad(set_to_none=True)
        output = head(encode_tail(model, take(cache, idx)), xy[idx], stats)
        action_loss = F.mse_loss(output[..., 1:], controls[idx])
        ref_loss = F.binary_cross_entropy_with_logits(output[..., 0], relative[idx, :, 0])
        if step == 1:
            # Isolate direct regression before adding reference and velocity losses.
            direct = torch.autograd.grad(action_loss, tuple(a.B for a in adapters.values()), retain_graph=True)
            direct_grads = {name: float(g.norm()) for name, g in zip(adapters, direct)}
            check(min(direct_grads.values()) > 0, "An adapter is disconnected from direct regression")
        vel_input, vel_time, velocity = take(vel_cache, pos)
        vel_states = (vel_input, *take(cache[1:4], idx), vel_time)
        flow_loss = F.mse_loss(encode_tail(model, vel_states, ident), velocity)
        loss = action_loss + .25 * ref_loss + .2 * flow_loss
        loss.backward()
        if step == 1:
            grads = {name: float(module.B.grad.norm()) for name, module in adapters.items()}
            check(min(grads.values()) > 0, "An attention projection has no gradient")
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % steps_per_log == 0 or step == args.steps:
            with torch.no_grad():
                validation = infer(model, cache, head, stats, xy, val_ids, args.batch_size)
                val = plan(validation, xy[val_ids], stats, quantize=False)
                mse = float(((val - actions[val_ids]) / stats["action_scale"]).square().mean())
                acc = float(((validation[..., 0] > 0) == relative[val_ids, :, 0]).float().mean())
                entry = dict(step=step, steps=args.steps, batch_loss=float(loss.detach()),
                             batch_action_mse=float(action_loss.detach()), batch_velocity_mse=float(flow_loss.detach()),
                             batch_reference_bce=float(ref_loss.detach()), val_action_mse=mse,
                             val_reference_accuracy=acc, elapsed_seconds=round(time.monotonic()-started, 2))
                history.append(entry)
                log("optimize", **entry)
                if step == args.steps:  # Predeclared final iterate, same as the pi05 adapter.
                    final = (mse, step, as_state(adapters, head, stats), validation.cpu())
    check(data["manifest_sha256"] == sha256(args.data / "manifest.json"), "Training manifest changed")
    dest = args.out / WEIGHTS_NAME
    tmp = dest.with_suffix(".partial")
    save_file(final[2], tmp, metadata={"schema": SCHEMA})
    os.replace(tmp, dest)
    state = load_file(dest, device=device)
    check(set(state) == set(final[2]) and all(torch.equal(v.cpu(), final[2][k]) for k, v in state.items()),
          "Round trip failed")
    with torch.no_grad():
        for param in trainable:
            param.zero_()
    stats = restore(state, adapters, head)
    check(all(torch.equal(v, final[2][k]) for k, v in as_state(adapters, head, stats).items()),
          "Model did not restore all trainable tensors")
    delta = {k: float((v.detach() - initial[k]).norm()) for k, v in params.items()}
    check(min(v for k, v in delta.items() if k.endswith(".B")) > 0, "Unchanged LoRA factor")
    with torch.no_grad():
        output = infer(model, cache, head, stats, xy, val_ids, args.batch_size)
        torch.testing.assert_close(output.cpu(), final[3], atol=1e-6, rtol=1e-5)
        pred = plan(output, xy[val_ids], stats)
        continuous = plan(output, xy[val_ids], stats, quantize=False)
        for layer in adapters.values():
            layer.enabled = False
        frozen_output = infer(model, cache, head, stats, xy, val_ids, args.batch_size)
        frozen = plan(frozen_output, xy[val_ids], stats)
        effect = float((pred - frozen).abs().max())
        delta_logits = float((output[..., 0] - frozen_output[..., 0]).abs().max())
        check(math.isfinite(effect) and effect > 0, "Trained adapters had no effect on physical commands")
        for layer in adapters.values():
            layer.enabled = True
    result = dict(schema=SCHEMA, status="completed", model="groot", foundation=audit, instructions=INSTRUCTIONS,
                  horizon=y.shape[1], method="GR00T DiT LoRA at t=0, direct regression of 4 commands per query",
                  input="initial bench RGB, instruction, initial 18D robot state, RGB-derived XY pairs",
                  inference="open loop, task ID only selects instruction, native flow sampler replaced",
                  readout="36 adapted DiT tokens, shared MLP with local/global context and learned positions",
                  controls="RGB reference logit, continuous XY correction, Z, closure and yaw per tick",
                  trajectory_library=False, task_classifier=False, labels_in_readout=False,
                  discrete_train_levels={k: stats[k].tolist() for k in LEVEL_NAMES},
                  manifest_sha256=data["manifest_sha256"], counts=counts, train_size=len(train_ids),
                  val_size=len(val_ids), steps=args.steps, batch_size=args.batch_size, seed=args.seed,
                  optimizer="AdamW cosine", lr_lora=1e-4, lr_readout=1.5e-3, weight_decay=.001,
                  objective="normalized 5D control MSE + 0.25 RGB reference BCE + 0.20 native velocity MSE",
                  flow="36 tokens, 4 consecutive 5D controls each, one fixed noise/time sample per training episode",
                  adapter="LoRA", stock_flow_sampler=False, closed_loop=False, device=device,
                  trainable_lora=sum(p.numel() for p in params.values()),
                  trainable_head=sum(p.numel() for p in head.parameters()),
                  rank=RANK, alpha=ALPHA, targets=list(adapters), first_B_grad_norm=grads,
                  direct_control_B_grad_norm=direct_grads,
                  selected_step=final[1], val_action_mse=final[0], history=history,
                  validation_continuous=errors(continuous, actions[val_ids]),
                  factor_delta_norm=delta, validation=errors(pred, actions[val_ids]),
                  validation_lora_disabled=errors(frozen, actions[val_ids]),
                  max_abs_action_change_lora=effect, lora_ablation_max_logit_delta=delta_logits,
                  checkpoint_reload_max_abs=float((output.cpu() - final[3]).abs().max()),
                  checkpoint_reload_passed=True, checkpoint=dest.name,
                  checkpoint_sha256=sha256(dest), duration_s=round(time.monotonic() - started, 3))
    save_result(args.out / "RESULT.json", result)
    log("complete", step=final[1], validation=result["validation"], effect=effect,
        sha256=result["checkpoint_sha256"])


@torch.no_grad()
def predict(args, model, ident, audit, adapters, head):
    result = json.loads((args.out / "RESULT.json").read_bytes())
    dest = args.out / WEIGHTS_NAME
    check(result["schema"] == SCHEMA and result["status"] == "completed"
          and result["checkpoint_sha256"] == sha256(dest) and result["foundation"] == audit
          and result["checkpoint_reload_passed"] and result["instructions"] == INSTRUCTIONS,
          "Checkpoint, base or instruction mismatch")
    state = load_file(dest, device=args.device)
    stats = restore(state, adapters, head)
    data = read_panel(args.input)
    cache = cache_prefix(model, ident, data, stats, args.batch_size, args.device)
    xy = tensor(data["features"], args.device)
    rows = torch.arange(len(xy), device=args.device)
    output = infer(model, cache, head, stats, xy, rows, args.batch_size)
    pred = plan(output, xy, stats)
    raw = torch.cat((output[..., :1], output[..., 1:] * stats["control_scale"] + stats["control_mean"]), -1)
    check(pred.shape == (len(rows), result["horizon"], 5) and torch.isfinite(pred).all() and torch.isfinite(raw).all(),
          "Invalid command output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(f, actions=pred.float().cpu().numpy(), raw_relative=raw.cpu().numpy(),
                 reference_logits=raw[..., 0].cpu().numpy(),
                 seeds=data["seeds"], tasks=np.asarray(data["tasks"]),
                 checkpoint_sha256=result["checkpoint_sha256"], input_sha256=sha256(args.input))
    os.replace(tmp, args.output)
    log("predicted", count=len(rows), shape=list(pred.shape), sha256=sha256(args.output))


def run(args):
    started = time.monotonic()
    seed = getattr(args, "seed", 61215)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if args.device == "cuda":
        check(torch.cuda.is_available(), "CUDA unavailable")
    log("load", device=args.device)
    model, ident, audit = foundation(args.device)
    adapters = adapt(model)
    head = ActionReadout().to(args.device)
    if args.mode == "train":
        args.out.mkdir(parents=True, exist_ok=True)
        train(args, model, ident, audit, adapters, head, started)
    else:
        predict(args, model, ident, audit, adapters, head)
