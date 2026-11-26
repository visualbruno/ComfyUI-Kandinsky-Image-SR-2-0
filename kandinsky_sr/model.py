"""Kandinsky ImageSR 2.0 transformer built from ComfyUI ops.

A port of the Diffusers `KandinskyImageSRBakedTransformer3DModel` (Kandinsky 5 visual DiT with
zero-text conditioning baked into per-timestep tables) that keeps its numerics: norms and
modulation run in FP32, RoPE rounds through bfloat16, linears run in the compute dtype.

The time-modulation layers only ever see the baked timestep embeddings, so they are always
stored as tables of their outputs (`<module>.table`). `bake_modulation` builds those tables
from a checkpoint that still has the original linear layers.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from comfy.ldm.modules.attention import optimized_attention

DEFAULT_CONFIG = {
    "in_visual_dim": 16,
    "out_visual_dim": 16,
    "time_dim": 512,
    "patch_size": [1, 2, 2],
    "model_dim": 2560,
    "ff_dim": 10240,
    "num_visual_blocks": 50,
    "axes_dims": [32, 48, 48],
    "baked_timesteps": [
        0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207,
        0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38,
    ],
}
# RoPE frequency tables cover this many patches per axis: tiles up to 2048 px.
ROPE_MAX_POS = 128


def rows(table, indices, device):
    """`table[indices]` on `device`, wherever ComfyUI left the table."""
    return table.index_select(0, indices.to(table.device)).to(device)


def apply_rotary(x, rope):
    x_ = x.reshape(*x.shape[:-1], -1, 1, 2).to(torch.float32)
    return (rope * x_).sum(dim=-1).reshape(*x.shape).to(torch.bfloat16).type_as(x)


class Attention(nn.Module):
    def __init__(self, dim, head_dim, dtype=None, device=None, operations=None):
        super().__init__()
        self.heads = dim // head_dim
        self.to_query = operations.Linear(dim, dim, bias=True, dtype=dtype, device=device)
        self.to_key = operations.Linear(dim, dim, bias=True, dtype=dtype, device=device)
        self.to_value = operations.Linear(dim, dim, bias=True, dtype=dtype, device=device)
        self.query_norm = operations.RMSNorm(head_dim, dtype=dtype, device=device)
        self.key_norm = operations.RMSNorm(head_dim, dtype=dtype, device=device)
        self.out_layer = operations.Linear(dim, dim, bias=True, dtype=dtype, device=device)

    def forward(self, x, rope):
        shape = (*x.shape[:-1], self.heads, -1)
        q = self.to_query(x).reshape(shape)
        k = self.to_key(x).reshape(shape)
        v = self.to_value(x).reshape(shape)
        q = apply_rotary(self.query_norm(q.float()).type_as(q), rope)
        k = apply_rotary(self.key_norm(k.float()).type_as(k), rope)
        out = optimized_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), self.heads, skip_reshape=True)
        return self.out_layer(out)


class FeedForward(nn.Module):
    def __init__(self, dim, ff_dim, dtype=None, device=None, operations=None):
        super().__init__()
        self.in_layer = operations.Linear(dim, ff_dim, bias=False, dtype=dtype, device=device)
        self.out_layer = operations.Linear(ff_dim, dim, bias=False, dtype=dtype, device=device)

    def forward(self, x):
        return self.out_layer(F.gelu(self.in_layer(x)))


class ModulationTable(nn.Module):
    def __init__(self, num_timesteps, out_dim):
        super().__init__()
        self.register_buffer("table", torch.zeros(num_timesteps, out_dim, dtype=torch.float32))


def modulated_norm(x, shift, scale):
    return (F.layer_norm(x.float(), x.shape[-1:]) * (scale.float() + 1.0) + shift.float()).type_as(x)


class Block(nn.Module):
    def __init__(self, model_dim, ff_dim, head_dim, num_timesteps, dtype=None, device=None, operations=None):
        super().__init__()
        self.visual_modulation = ModulationTable(num_timesteps, 9 * model_dim)
        self.self_attention = Attention(model_dim, head_dim, dtype=dtype, device=device, operations=operations)
        self.feed_forward = FeedForward(model_dim, ff_dim, dtype=dtype, device=device, operations=operations)
        self.register_buffer("xattn_bias_table", torch.zeros(num_timesteps, model_dim, dtype=torch.float32))

    def forward(self, x, rope, t_index):
        modulation = rows(self.visual_modulation.table, t_index, x.device).unsqueeze(1)
        attn_params, _, ff_params = torch.chunk(modulation, 3, dim=-1)

        shift, scale, gate = torch.chunk(attn_params, 3, dim=-1)
        out = self.self_attention(modulated_norm(x, shift, scale), rope)
        x = (x.float() + gate * out.float()).type_as(x)

        # Zero-text cross-attention is a constant per timestep.
        x = (x.float() + rows(self.xattn_bias_table, t_index, x.device).unsqueeze(1)).type_as(x)

        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        out = self.feed_forward(modulated_norm(x, shift, scale))
        return (x.float() + gate * out.float()).type_as(x)


class VisualEmbeddings(nn.Module):
    def __init__(self, in_dim, model_dim, patch_size, dtype=None, device=None, operations=None):
        super().__init__()
        self.patch_size = patch_size
        self.in_layer = operations.Linear(math.prod(patch_size) * in_dim, model_dim, dtype=dtype, device=device)

    def forward(self, x):
        b, d, h, w, c = x.shape
        pt, ph, pw = self.patch_size
        x = x.view(b, d // pt, pt, h // ph, ph, w // pw, pw, c).permute(0, 1, 3, 5, 2, 4, 6, 7).flatten(4, 7)
        return self.in_layer(x)


class OutLayer(nn.Module):
    def __init__(self, model_dim, out_dim, patch_size, num_timesteps, dtype=None, device=None, operations=None):
        super().__init__()
        self.patch_size = patch_size
        self.modulation = ModulationTable(num_timesteps, 2 * model_dim)
        self.out_layer = operations.Linear(model_dim, math.prod(patch_size) * out_dim, dtype=dtype, device=device)

    def forward(self, x, t_index):
        shift, scale = torch.chunk(rows(self.modulation.table, t_index, x.device), 2, dim=-1)
        x = modulated_norm(x, shift[:, None, None, None], scale[:, None, None, None])
        x = self.out_layer(x)
        b, d, h, w, _ = x.shape
        pt, ph, pw = self.patch_size
        x = x.view(b, d, h, w, -1, pt, ph, pw).permute(0, 1, 5, 2, 6, 3, 7, 4)
        return x.flatten(1, 2).flatten(2, 3).flatten(3, 4)


class KandinskySRTransformer(nn.Module):
    def __init__(self, config, dtype=None, device=None, operations=None):
        super().__init__()
        self.baked_timesteps = [float(t) for t in config["baked_timesteps"]]
        self.patch_size = tuple(config["patch_size"])
        self.axes_dims = tuple(config["axes_dims"])
        self.compute_dtype = dtype
        model_dim = config["model_dim"]
        num_timesteps = len(self.baked_timesteps)
        kwargs = {"dtype": dtype, "device": device, "operations": operations}

        self.visual_embeddings = VisualEmbeddings(config["in_visual_dim"], model_dim, self.patch_size, **kwargs)
        self.visual_transformer_blocks = nn.ModuleList(
            [
                Block(model_dim, config["ff_dim"], sum(self.axes_dims), num_timesteps, **kwargs)
                for _ in range(config["num_visual_blocks"])
            ]
        )
        self.out_layer = OutLayer(model_dim, config["out_visual_dim"], self.patch_size, num_timesteps, **kwargs)
        self.register_buffer("time_embed_table", torch.zeros(num_timesteps, config["time_dim"], dtype=torch.float32))

    def get_dtype(self):
        return self.compute_dtype

    def timestep_index(self, t):
        for index, value in enumerate(self.baked_timesteps):
            if abs(value - t) <= 1e-6:
                return index
        raise ValueError(f"timestep {t} is not baked; available values: {self.baked_timesteps}")

    def rope(self, shape, device):
        _, d, h, w = shape
        parts = []
        for size, axes_dim in zip((d, h, w), self.axes_dims):
            if size > ROPE_MAX_POS:
                raise ValueError(f"tile too large: {size} patches per axis, at most {ROPE_MAX_POS}")
            half = axes_dim // 2
            # On the CPU like the reference, whose frequency buffers are built at init.
            freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
            parts.append(torch.outer(torch.arange(size, dtype=torch.float32), freqs).to(device))
        args = torch.cat(
            [
                parts[0].view(1, d, 1, 1, -1).expand(1, d, h, w, -1),
                parts[1].view(1, 1, h, 1, -1).expand(1, d, h, w, -1),
                parts[2].view(1, 1, 1, w, -1).expand(1, d, h, w, -1),
            ],
            dim=-1,
        )
        rope = torch.stack([args.cos(), -args.sin(), args.sin(), args.cos()], dim=-1)
        return rope.view(*rope.shape[:-1], 2, 2).unsqueeze(-4).flatten(1, 3)

    def forward(self, latent, t):
        """Velocity for `latent` ([B, C, H, W], scaled VAE latents) at baked timestep `t`."""
        b = latent.shape[0]
        t_index = torch.full((b,), self.timestep_index(t), dtype=torch.long)
        x = latent.permute(0, 2, 3, 1).unsqueeze(1).to(self.compute_dtype)
        x = self.visual_embeddings(x)
        shape = x.shape[:-1]
        rope = self.rope(shape, x.device)
        x = x.flatten(1, 3)
        for block in self.visual_transformer_blocks:
            x = block(x, rope, t_index)
        x = self.out_layer(x.reshape(*shape, -1), t_index)
        return x.squeeze(1).permute(0, 3, 1, 2).float()


@torch.no_grad()
def bake_modulation(state_dict, device):
    """Replace `<module>.out_layer.{weight,bias}` modulation linears with output tables.

    Each table row is `Linear(SiLU(time_embed))` evaluated the way the reference pipeline does:
    one row at a time under bfloat16 autocast, so the result matches it exactly on CUDA.
    """
    time_embed_table = state_dict["time_embed_table"].float().to(device)
    prefixes = [k[: -len(".out_layer.weight")] for k in state_dict if k.endswith("modulation.out_layer.weight")]
    for prefix in prefixes:
        weight = state_dict.pop(f"{prefix}.out_layer.weight").float().to(device)
        bias = state_dict.pop(f"{prefix}.out_layer.bias").float().to(device)
        table = []
        for row in time_embed_table:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                table.append(F.linear(F.silu(row[None]), weight, bias).float())
        state_dict[f"{prefix}.table"] = torch.cat(table).cpu()
    return state_dict
