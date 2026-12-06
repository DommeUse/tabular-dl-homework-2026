"""Kumo Medium tensor core. One unpadded table.

Checkpoint names mirror NVIDIA's SDM; the computation uses only PyTorch.
"""

import torch
from torch import nn

import math


def groups(columns, device=None):
    column = torch.arange(columns, device = device).unsqueeze(-1)
    return torch.hstack((column, torch.roll(column, -1, dims = 0), torch.roll(column, -3, dims = 0)))


class Cells(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.num_freq = nn.Parameter(torch.randn(3, 32))
        self.cat_freq = nn.Parameter(torch.randn(3, 32))
        self.num_lin, self.cat_lin = nn.Linear(64, d), nn.Linear(64, d)
        self.nan_lin = nn.Linear(3, d, bias=False)

    def forward(self, x, n, cat, mean=None):
        ids = groups(x.shape[-1], device = x.device)
        nan_mask = torch.isnan(x)

        if mean is None:
            train = torch.where(nan_mask[:n], 0., x[:n])
            count = (~nan_mask[:n]).sum(dim = 0)
            mean = train.sum(dim = 0) / count.clamp_min(1)

        x = torch.where(nan_mask, mean, x)
        x = x[..., ids]
        cat = cat[ids].unsqueeze(0).unsqueeze(-1)
        nan_mask = nan_mask[..., ids]

        phi = torch.where(
            cat, 
            x.unsqueeze(-1) * self.cat_freq.unsqueeze(0).unsqueeze(0),
            x.unsqueeze(-1) * self.num_freq.unsqueeze(0).unsqueeze(0),
        )

        h = torch.cat([torch.sin(phi), torch.cos(phi)], dim = -1)
        h = torch.where(
            cat,
            self.cat_lin(h),
            self.num_lin(h)
        )

        h_nan = self.nan_lin(nan_mask.to(dtype = h.dtype))

        return h.sum(dim = -2) + h_nan

class Rotary(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("inv_freq", 100000 ** (-torch.arange(0, width, 2) / width))

    def forward(self, x):
        ids = torch.arange(x.shape[-2], device = x.device)
        prods = ids.unsqueeze(-1) * self.inv_freq.unsqueeze(0)

        sin = torch.sin(prods)
        cos = torch.cos(prods)

        x1, x2 = x.chunk(2, dim = -1)

        left = x1 * cos - x2 * sin
        right = x1 * sin + x2 * cos

        return torch.cat([left, right], dim = -1)


class Block(nn.Module):
    def __init__(self, d, heads, scale, rotary=False):
        super().__init__()
        self.h = heads
        self.query_norm, self.key_value_norm = nn.RMSNorm(d), nn.RMSNorm(d)
        a = self.attn = nn.Module()
        a.qkv_lin, a.out_lin = nn.Linear(d, 3 * d), nn.Linear(d, d)
        for name in ("query_transform", "key_transform"):
            ops = [Rotary(d // heads)] if rotary else []
            setattr(
                a,
                name,
                nn.Sequential(
                    *ops, nn.RMSNorm(d // heads, eps=1e-6, elementwise_affine=False)
                ),
            )
        a.sdpa = nn.Module()
        if scale:
            s = a.sdpa.query_scaling = nn.Module()
            s.head_scale = nn.Parameter(torch.rand(heads))
            if rotary:
                s.gate = nn.Sequential(
                    nn.Linear(d // heads, 64), nn.GELU(), nn.Linear(64, d // heads)
                )
        self.mlp = nn.Sequential(
            nn.RMSNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )

    def forward(self, x, memory, kv_heads=None):
        no_batch_idx = False

        if len(x.shape) == 2:
            x = x.unsqueeze(0)
            no_batch_idx = True
        if len(memory.shape) == 2:
            memory = memory.unsqueeze(0)

        x_norm = self.query_norm(x)
        memory_norm = self.key_value_norm(memory)

        q = torch.chunk(self.attn.qkv_lin(x_norm), 3, dim = -1)[0]
        _, k, v = torch.chunk(self.attn.qkv_lin(memory_norm), 3, dim = -1)

        q = q.reshape(q.shape[0], q.shape[1], self.h, -1).transpose(1, 2)
        k = k.reshape(k.shape[0], k.shape[1], self.h, -1).transpose(1, 2)
        v = v.reshape(v.shape[0], v.shape[1], self.h, -1).transpose(1, 2)

        q = self.attn.query_transform(q)
        k = self.attn.key_transform(k)

        if hasattr(self.attn.sdpa, "query_scaling"):
            s = self.attn.sdpa.query_scaling
            tau = s.head_scale.unsqueeze(0).unsqueeze(2).unsqueeze(3) * math.log(k.shape[-2])
            if hasattr(self.attn.sdpa.query_scaling, "gate"):
                tau = tau * (1 + torch.tanh(s.gate(q)))

            q = q * tau

        if kv_heads is not None:
            k = k[:, :kv_heads].repeat_interleave(self.h // kv_heads, dim = 1)
            v = v[:, :kv_heads].repeat_interleave(self.h // kv_heads, dim = 1)

        H = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        H = H.transpose(1, 2).flatten(-2)

        x = x + self.attn.out_lin(H)
        x = x + self.mlp(x)

        if no_batch_idx:
            x = x.squeeze(0)

        return x



class Induced(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.inducing_points = nn.Parameter(torch.randn(d, d) * 0.02)
        self.inducing_block = Block(d, heads=4, scale=True)
        self.output_block = Block(d, heads=4, scale=False)

    def forward(self, columns, n):
        columns = columns.transpose(0, 1)
        h = self.inducing_block(
            self.inducing_points.unsqueeze(0).repeat(columns.shape[0], 1, 1), 
            columns[:, :n]
        )
        h = self.output_block(columns, h)

        return h.transpose(0, 1)


class KumoMedium(nn.Module):
    def __init__(self, classification=False):
        super().__init__()
        r = self.row_embedding = nn.Module()
        i = self.icl_block = nn.Module()
        width, depth = 256, 6
        for mod, d in ((r, width), (i, 512)):
            if classification:
                mod.y_emb = nn.Embedding(10, d)
            else:
                mod.y_lin = nn.Linear(1, d, bias=False)
            mod.norm = nn.RMSNorm(d)

        # this is encoder
        r.cell_embedding = Cells(width)
        r.readout_token = nn.Parameter(torch.randn(4, width) * 0.02)
        r.col_blocks = nn.ModuleList(Induced(width) for _ in range(depth))
        r.row_blocks = nn.ModuleList(
            Block(width, heads=4, scale=True, rotary=True) for _ in range(depth)
        )

        # this is the ICL transformer
        self.row_project = nn.Linear(1024, 512)
        i.layers = nn.ModuleList(Block(512, 8, True) for _ in range(24))
        i.head = nn.Sequential(
            nn.Linear(512, 1024),
            nn.GELU(),
            nn.Linear(1024, 10 if classification else 999),
        )

    def encoder(self, x, y, categorical):
        n = len(y)
        embeds = self.row_embedding.cell_embedding(x, n, categorical)
        if hasattr(self.row_embedding, "y_emb"):
            y_emb = self.row_embedding.y_emb(y)
        else:
            y_emb = self.row_embedding.y_lin(y.unsqueeze(-1))

        embeds[:n] += y_emb.unsqueeze(1)

        depth = len(self.row_embedding.col_blocks)
        readout_token = self.row_embedding.readout_token.unsqueeze(0).repeat(x.shape[0], 1, 1)

        for i in range(depth):
            embeds = self.row_embedding.col_blocks[i](embeds, n)
            h = torch.cat([readout_token, embeds], dim = -2)

            if i != depth - 1:
                h = self.row_embedding.row_blocks[i](h, h)

                readout_token = h[:, :4]
                embeds = h[:, 4:]
            else:
                result = self.row_embedding.row_blocks[i](readout_token, h)
                result = self.row_embedding.norm(result).reshape(x.shape[0], -1)

                result = self.row_project(result)

        return result

    def icl(self, rows, y):
        n = len(y)
        if hasattr(self.icl_block, "y_emb"):
            y_emb = self.icl_block.y_emb(y)
        else:
            y_emb = self.icl_block.y_lin(y.unsqueeze(-1))

        rows[:n] += y_emb

        context = rows[:n].unsqueeze(0)
        query = rows[n:].unsqueeze(0)

        depth = len(self.icl_block.layers)

        for i in range(depth):
            query = self.icl_block.layers[i](query, context, kv_heads = 2)
            context = self.icl_block.layers[i](context, context, kv_heads = 8)

        query = self.icl_block.norm(query)
        query = self.icl_block.head(query)

        return query.squeeze(0)


    def forward(self, x, y, categorical):
        return self.icl(self.encoder(x, y, categorical), y)

    @classmethod
    def load(cls, path, classification=False, device="cpu"):
        with torch.device("meta"):
            model = cls(classification)
        state = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True, assign=True)
        return model.eval()
