"""Mask Completion Transformer (MCT).

A hybrid CNN-Transformer that completes occluded binary plant silhouettes.

The network is a multi-stage convolutional encoder whose per-stage feature maps
are projected to tokens, processed coarsest-to-finest by memory-efficient
attention blocks (each stage cross-attends to the already-processed coarser
stage), and decoded back to a single-channel logit map with hierarchical
upsampling and skip fusion.

I/O convention:
    * Input  : single-channel binary masks ``(B, 1, H, W)``.
    * Output : raw logits ``(B, 1, H, W)`` -- apply ``torch.sigmoid`` externally.

A ``PatchGANDiscriminator`` is provided for completeness; the shipped training
recipe is reconstruction-only (see ``aoccplant.module.InpaintingGAN_V3``).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Try to import xformers for memory-efficient attention
try:
    import xformers.ops as xops
    XFORMERS_AVAILABLE = True
    print("xFormers is available. Using memory-efficient attention.")
except ImportError:
    xops = None
    XFORMERS_AVAILABLE = False
    print("Warning: xFormers is not available. Falling back to standard attention.")


class MemoryEfficientMCTBlock(nn.Module):
    """
    An MCT block that uses xformers' memory-efficient attention if available.
    """
    def __init__(self, dim, num_heads=8, dropout=0.1, use_dropout=True):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads

        # Projections for Q, K, V for self-attention
        self.qkv_proj = nn.Linear(dim, dim * 3)

        # Projections for Q, K, V for cross-attention
        self.cross_q_proj = nn.Linear(dim, dim)
        self.cross_kv_proj = nn.Linear(dim, dim * 2)

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout if use_dropout else 0.0),
            nn.Linear(dim * 4, dim),
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

    def _sdpa_attention(self, q, k, v):
        """Standard scaled-dot-product attention fallback (no xFormers).

        Numerically matches the xFormers path: same per-head reshaping, same
        default 1/sqrt(head_dim) scaling, no output projection.

        Args:
            q: query tokens (Lq, B, D).
            k, v: key/value tokens (Lk, B, D).
        Returns:
            Attended tokens (Lq, B, D).
        """
        Lq, B, _ = q.shape
        Lk = k.shape[0]
        qh = q.reshape(Lq, B, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        kh = k.reshape(Lk, B, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        vh = v.reshape(Lk, B, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        out = F.scaled_dot_product_attention(qh, kh, vh)  # (B, H, Lq, D')
        return out.permute(2, 0, 1, 3).reshape(Lq, B, self.num_heads * self.head_dim)

    def forward(self, tokens, cross_tokens=None, key_padding_mask=None):
        # tokens: (L, B, D), cross_tokens: (L_cross, B, D) or None

        # 1. Cross-Attention (if applicable)
        if cross_tokens is not None:
            # Project query from tokens, key/value from combined tokens
            q = self.cross_q_proj(tokens)
            kv_combined = torch.cat([tokens, cross_tokens], dim=0)
            k, v = self.cross_kv_proj(kv_combined).chunk(2, dim=-1)

            if XFORMERS_AVAILABLE:
                q, k, v = map(lambda t: t.unflatten(2, (self.num_heads, self.head_dim)).transpose(0, 1), (q, k, v)) # B, L, H, D'
                out = xops.memory_efficient_attention(q, k, v).transpose(0, 1).flatten(2)
            else: # Fallback to standard attention
                out = self._sdpa_attention(q, k, v)

            x = tokens + out
            x = self.norm1(x)
        else:
            x = tokens

        # 2. Self-Attention
        qkv = self.qkv_proj(x)

        if XFORMERS_AVAILABLE:
            q, k, v = qkv.unflatten(2, (3, self.num_heads, self.head_dim)).unbind(2)
            q, k, v = map(lambda t: t.transpose(0, 1), (q, k, v)) # B, L, H, D'
            # xformers requires attention_mask, which is different from key_padding_mask
            # We skip passing the mask for simplicity, as it's often negligible for performance
            # and requires careful shape manipulation.
            out = xops.memory_efficient_attention(q, k, v).transpose(0, 1).flatten(2)
        else: # Fallback
            q, k, v = qkv.chunk(3, dim=-1)
            out = self._sdpa_attention(q, k, v)

        x = x + out
        x2 = self.norm2(x)

        # 3. Feed-Forward
        y = x2 + self.ffn(x2)
        y = self.norm3(y)
        return y


class MaskCompletionTransformerV3(nn.Module):
    """
    The V2 architecture, but with the memory-efficient MCT block.
    """
    def __init__(self, in_channels=1, base_channels=64, token_dim=256, num_heads=8,
                 num_stages=4, num_convs_per_stage=2, num_mct_blocks_per_stage=1,
                 use_pos_emb=True, dropout=0.1, use_dropout=True):
        super().__init__()

        self.num_stages = num_stages
        self.use_pos_emb = use_pos_emb

        # Using ConfigurableConvEncoder from model_v2
        self.encoder = ConfigurableConvEncoder(
            num_stages=num_stages,
            num_convs_per_stage=num_convs_per_stage,
            in_channels=in_channels,
            base_channels=base_channels
        )

        self.projs = nn.ModuleList([
            nn.Conv2d(base_channels * (2**i), token_dim, kernel_size=1)
            for i in range(num_stages)
        ])

        if self.use_pos_emb:
            self.pos_embs = nn.ModuleList([
                LearnedPositionalEmbedding2D(token_dim) for _ in range(num_stages)
            ])

        self.blocks = nn.ModuleList([
            nn.ModuleList([
                MemoryEfficientMCTBlock(token_dim, num_heads, dropout=dropout, use_dropout=use_dropout)
                for _ in range(num_mct_blocks_per_stage)
            ]) for _ in range(num_stages)
        ])

        self.up_convs = nn.ModuleList()
        self.fusion_convs = nn.ModuleList()
        for i in range(num_stages - 1):
            self.up_convs.append(nn.ConvTranspose2d(token_dim, token_dim, kernel_size=4, stride=2, padding=1))
            self.fusion_convs.append(nn.Sequential(
                nn.Conv2d(token_dim * 2, token_dim, kernel_size=3, padding=1),
                nn.GroupNorm(8, token_dim), nn.ReLU(inplace=True)
            ))

        self.final_conv = nn.Conv2d(token_dim, 1, kernel_size=1)

    def forward(self, mask):
        feats = self.encoder(mask)

        tokens = []
        for i in range(self.num_stages):
            t = self.projs[i](feats[i])
            if self.use_pos_emb:
                t = self.pos_embs[i](t)
            tokens.append(t.flatten(2).permute(2, 0, 1))

        key_padding_masks = []
        for f in feats:
            m = F.interpolate(mask, size=f.shape[2:], mode='nearest')
            m_flat = m.flatten(2).squeeze(1)
            key_padding_masks.append(m_flat == 0)

        processed_tokens = [None] * self.num_stages
        for i in range(self.num_stages - 1, -1, -1):
            cross_tokens = processed_tokens[i + 1] if i < self.num_stages - 1 else None
            current_tokens = tokens[i]
            for block in self.blocks[i]:
                current_tokens = block(current_tokens, cross_tokens=cross_tokens, key_padding_mask=key_padding_masks[i])
            processed_tokens[i] = current_tokens

        x = processed_tokens[-1].permute(1, 2, 0).reshape(mask.size(0), -1, *feats[-1].shape[2:])
        for i in range(self.num_stages - 1):
            x = self.up_convs[i](x)
            skip_connection_idx = self.num_stages - 2 - i
            skip_feats = processed_tokens[skip_connection_idx].permute(1, 2, 0).reshape(mask.size(0), -1, *feats[skip_connection_idx].shape[2:])
            x = torch.cat([x, skip_feats], dim=1)
            x = self.fusion_convs[i](x)

        out = self.final_conv(x)
        return out

# --- Helper modules copied from model_v2 for self-containment ---

class LearnedPositionalEmbedding2D(nn.Module):
    def __init__(self, dim, max_h=128, max_w=128):
        super().__init__()
        self.pos_emb_h = nn.Parameter(torch.randn(1, dim, max_h, 1))
        self.pos_emb_w = nn.Parameter(torch.randn(1, dim, 1, max_w))
    def forward(self, x):
        H, W = x.shape[-2:]
        pos_emb = self.pos_emb_h[:, :, :H, :] + self.pos_emb_w[:, :, :, :W]
        return x + pos_emb

class ConfigurableConvEncoder(nn.Module):
    def __init__(self, num_stages=4, num_convs_per_stage=2, in_channels=1, base_channels=64):
        super().__init__()
        self.stages = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        current_channels = in_channels
        for i in range(num_stages):
            out_channels = base_channels * (2**i)
            convs = []
            for j in range(num_convs_per_stage):
                convs.extend([
                    nn.Conv2d(current_channels if j == 0 else out_channels, out_channels, kernel_size=3, padding=1),
                    nn.GroupNorm(8, out_channels),
                    nn.ReLU(inplace=True)
                ])
                current_channels = out_channels
            self.stages.append(nn.Sequential(*convs))
            if i < num_stages - 1:
                next_out_channels = base_channels * (2**(i + 1))
                self.downsamplers.append(nn.Conv2d(out_channels, next_out_channels, kernel_size=4, stride=2, padding=1))
                current_channels = next_out_channels
    def forward(self, x):
        feats = []
        current_feat = x
        for i, stage in enumerate(self.stages):
            current_feat = stage(current_feat)
            feats.append(current_feat)
            if i < len(self.downsamplers):
                current_feat = self.downsamplers[i](current_feat)
        return feats

class PatchGANDiscriminator(nn.Module):
    def __init__(self, in_channels=2, base_channels=64, n_layers=3):
        super().__init__()
        layers = [nn.Conv2d(in_channels, base_channels, 4, 2, 1), nn.LeakyReLU(0.2, True)]
        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2**n, 8)
            layers += [
                nn.Conv2d(base_channels * nf_mult_prev, base_channels * nf_mult, 4, 2, 1),
                nn.InstanceNorm2d(base_channels * nf_mult, affine=True),
                nn.LeakyReLU(0.2, inplace=True)
            ]
        nf_mult_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        layers += [
            nn.Conv2d(base_channels * nf_mult_prev, base_channels * nf_mult, 4, 1, 1),
            nn.InstanceNorm2d(base_channels * nf_mult, affine=True),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        layers += [nn.Conv2d(base_channels * nf_mult, 1, 4, 1, 1)]
        self.model = nn.Sequential(*layers)
    def forward(self, x):
        return self.model(x)
