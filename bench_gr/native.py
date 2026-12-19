"""Adapt the final four blocks of the actual NVIDIA GR00T N1.7 DiT.

The first 28 blocks, the single-view visual-language backbone and state
embedding are frozen. This experiment replaces the native iterative sampler
with one deterministic velocity-network pass and a TelePIX trajectory readout.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path

from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

from bench_gr.data import INSTRUCTIONS, check, sha256


MODEL_ROOT = Path(os.environ.get("TELEPIX_GR00T_MODELS", Path(__file__).resolve().parents[2]
                                 / "3humanoid/UBTech_walker_S2/models/groot_n17"))
BASE = MODEL_ROOT / "GR00T-N1.7-3B"
COSMOS = MODEL_ROOT / "nvidia/Cosmos-Reason2-2B"
MODEL_ID = "nvidia/GR00T-N1.7-3B"
REVISION = "373d34e2723d928870157d07dc216a19a624b5bb"
COSMOS_REVISION = "9ce19a195e423419c349abfc86fd07178b230561"
# Official LFS object digests for the revisions above.
WEIGHTS = {
    BASE / "model-00001-of-00002.safetensors": "8a1a1d8a33c99103c7c80c136073c5bb8bfe9ca8f7a970c93c033ea89742906d",
    BASE / "model-00002-of-00002.safetensors": "c3f61940deb2007ba1ad7743013b57f0f8462356151db9655175d7aca2d40661",
    COSMOS / "model.safetensors": "fa5a6e6ef4fce40216b185cc48a3b24d31637ac3e2ba69c107ed1f389c1e6ede",
}
RANK, ALPHA, FIRST = 16, 32, 28
HORIZON, PACK = 144, 4
N_QUERIES = HORIZON // PACK


def foundation(device):
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import EMBODIMENT_TAG_TO_PROJECTOR_INDEX
    with ThreadPoolExecutor(max_workers=3) as pool:
        hashes = dict(zip(WEIGHTS, pool.map(sha256, WEIGHTS)))
    check(hashes == WEIGHTS, "NVIDIA source digest mismatch")
    model, info = Gr00tN1d7.from_pretrained(
        BASE, model_name=str(COSMOS), dtype=torch.bfloat16, tune_llm=False,
        tune_visual=False, tune_diffusion_model=False, tune_projector=False,
        tune_vlln=False, use_flash_attention=False, output_loading_info=True,
        local_files_only=True, transformers_loading_kwargs={"local_files_only": True},
    )
    check(not any(info.values()), f"GR00T loading mismatch {info}")
    check(len(model.action_head.model.transformer_blocks) == 32
          and model.action_head.model.attend_text_every_n_blocks == 2
          and model.config.action_horizon == 40 and model.config.max_state_dim == 132,
          "The native DiT configuration changed")
    model.requires_grad_(False).eval().to(device)
    ident = EMBODIMENT_TAG_TO_PROJECTOR_INDEX["new_embodiment"]
    audit = dict(model=MODEL_ID, revision=REVISION, backbone_revision=COSMOS_REVISION,
                 source_sha256={k.name: v for k, v in hashes.items()}, state_projector=ident,
                 parameters=sum(p.numel() for p in model.parameters()), loading_info=info)
    return model, ident, audit


def _images_and_text(processor, rgbs, tasks, device):
    images = [Image.fromarray(x).resize((256, 256), Image.Resampling.BICUBIC) for x in rgbs]
    texts = [processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": INSTRUCTIONS[t]}]}],
        tokenize=False, add_generation_prompt=False) for t in tasks]
    # Fixed length keeps the sample independent of the other tasks in a batch.
    v = processor(text=texts, images=images, return_tensors="pt",
                  padding="max_length", max_length=128)
    check(v.input_ids.shape[1] == 128, "Unexpected VLM token count")
    return {k: v[k].to(device=device, dtype=torch.bfloat16 if v[k].is_floating_point() else v[k].dtype)
            for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")}


def _block(block, i, x, context, mask, img, temb):
    if i % 2:
        return block(x, temb=temb)
    attend = ((~img) if i % 4 == 0 else img) & mask
    return block(x, encoder_hidden_states=context, encoder_attention_mask=attend, temb=temb)


@torch.no_grad()
def prefix(model, ident, rgb, states, tasks):
    """NVIDIA forward at t=0 with a fixed zero action-query tensor."""
    device = model.device
    vl = _images_and_text(model.collator.processor, rgb, tasks, device)
    out = model.backbone(vl)
    head = model.action_head
    processed = head.process_backbone_output(out)
    context = processed.backbone_features
    return action_prefix(model, ident, context, processed.backbone_attention_mask,
                         processed.image_mask, states)


@torch.no_grad()
def action_prefix(model, ident, context, mask, image, states, noisy=None, timestep=None):
    """The frozen first 28 blocks can be reused for fixed training noise draws."""
    head = model.action_head
    device = context.device
    n = len(states)
    tags = torch.full((n,), ident, device=device, dtype=torch.long)
    state = states.to(device=device, dtype=context.dtype)
    padded = F.pad(state, (0, head.config.max_state_dim - state.shape[-1])).unsqueeze(1)
    state_vec = head.state_encoder(padded, tags)
    if timestep is None:
        timestep = torch.zeros(n, dtype=torch.long, device=device)
    if noisy is None:
        # One zero query for each pack of four consecutive TelePIX actions.
        actions = context.new_zeros((n, N_QUERIES, head.action_dim))
    else:
        # Each 20D vector packs four successive 5D actions. Only the first 36
        # tokens have training targets. The unused channel dimensions are zero.
        actions = F.pad(noisy, (0, head.action_dim - noisy.shape[-1])).to(context.dtype)
    action_vec = head.action_encoder(actions, timestep, tags)
    action_vec = action_vec + head.position_embedding(torch.arange(actions.shape[1], device=device))
    x = torch.cat((state_vec, action_vec), dim=1).contiguous()
    temb = head.model.timestep_encoder(timestep)
    for i, block in enumerate(head.model.transformer_blocks):
        if i == FIRST:
            break
        x = _block(block, i, x, context, mask, image, temb)
    return x, context, mask, image, temb


class LoRA(nn.Module):
    """Keep BF16 frozen weights and compute both trainable factors in FP32."""
    def __init__(self, linear):
        super().__init__()
        self.base = linear
        self.A = nn.Parameter(torch.empty(RANK, linear.in_features, device=linear.weight.device))
        self.B = nn.Parameter(torch.zeros(linear.out_features, RANK, device=linear.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.enabled = True

    def forward(self, x):
        out = self.base(x)
        if self.enabled:
            with torch.autocast(x.device.type, enabled=False):
                delta = F.linear(F.linear(x.float(), self.A), self.B)
                out = (out.float() + delta * (ALPHA / RANK)).to(out.dtype)
        return out


def adapt(model):
    adapters = {}
    for i in range(FIRST, 32):
        for item in ("to_q", "to_k", "to_v", "to_out.0"):
            name = f"action_head.model.transformer_blocks.{i}.attn1.{item}"
            parent, field = name.rsplit(".", 1)
            layer = LoRA(model.get_submodule(name))
            setattr(model.get_submodule(parent), field, layer)
            adapters[name] = layer
    return adapters


def encode_tail(model, inputs, velocity_tag=None):
    x, context, mask, img, temb = inputs
    dit = model.action_head.model
    for i in range(FIRST, 32):
        x = _block(dit.transformer_blocks[i], i, x, context, mask, img, temb)
    shift, scale = dit.proj_out_1(F.silu(temb)).chunk(2, dim=1)
    x = dit.norm_out(x) * (1 + scale[:, None]) + shift[:, None]
    y = dit.proj_out_2(x)[:, 1:]
    if velocity_tag is not None:
        tags = torch.full((len(y),), velocity_tag, device=y.device, dtype=torch.long)
        return model.action_head.action_decoder(y, tags)[..., :20].float()
    return y.float()
