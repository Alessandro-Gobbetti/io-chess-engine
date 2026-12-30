"""
@file model.py
@brief Lightweight MoE Model for Chess Evaluation (Factorized Cache Architecture).

RULES FOR C++ PERFORMANCE:
1. NO 3x3 CONVOLUTIONS AFTER THE MIXER. (Preserves spatial caching).
2. Dense layers must be protected by a 1x1 bottleneck to minimize Flat size.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

ARCH_PRESETS = {
    "legacy": {
        "branch_mid": 16,
        "branch_dim": 16,
        "mixer_out": 64,
        "n_bypass": 12,
        "n_globals": 21,
        "n_experts": 4,
        "expert_bottleneck": 32,
        "expert_hidden": 128,
        "expert_hidden2": 0,
        "expert_pool": "flat",
    },
    "legacy_h2": {
        "branch_mid": 16,
        "branch_dim": 16,
        "mixer_out": 64,
        "n_bypass": 12,
        "n_globals": 21,
        "n_experts": 4,
        "expert_bottleneck": 32,
        "expert_hidden": 128,
        "expert_hidden2": 64,
        "expert_pool": "flat",
    },
    "legacy_h2_ghead": {
        "branch_mid": 16,
        "branch_dim": 16,
        "mixer_out": 64,
        "n_bypass": 12,
        "n_globals": 21,
        "n_experts": 4,
        "expert_bottleneck": 32,
        "expert_hidden": 128,
        "expert_hidden2": 64,
        "expert_pool": "flat",
        "global_inject": "hidden",
    },
    "c1": {
        "branch_mid": 32,
        "branch_dim": 16,
        "mixer_out": 64,
        "n_bypass": 12,
        "n_globals": 21,
        "n_experts": 4,
        "expert_bottleneck": 24,
        "expert_hidden": 128,
        "expert_hidden2": 64,
        "expert_pool": "flat",
    },
    "c2": {
        "branch_mid": 32,
        "branch_dim": 16,
        "mixer_out": 64,
        "n_bypass": 12,
        "n_globals": 21,
        "n_experts": 4,
        "expert_bottleneck": 32,
        "expert_hidden": 128,
        "expert_hidden2": 64,
        "expert_pool": "flat",
    },
}


class PieceBranch(nn.Module):
    """
    The deep, cacheable spatial logic for a single piece type.
    Because these are computed BEFORE the mixer, they only cost CPU cycles
    when the specific piece type moves.
    """
    def __init__(self, in_channels, mid_channels=16, out_channels=None):
        super().__init__()
        if out_channels is None:
            out_channels = mid_channels
        # Layer 0: 3x3 Conv
        self.conv0 = nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1)
        
        # Layer 1: depthwise 3x3 Conv (groups=channels)
        self.conv1 = nn.Conv2d(
            mid_channels,
            mid_channels,
            kernel_size=3,
            padding=1,
            groups=mid_channels,
        )
        
        # Layer 2: pointwise 1x1 Conv (projects back to branch_dim)
        self.conv2 = nn.Conv2d(mid_channels, out_channels, kernel_size=1)
        
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.act(self.conv0(x))
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        return x


class LightExpert(nn.Module):
    """
    The ultra-fast Dense Expert. 
    It compresses the massive Mixer output down to a small bottleneck before flattening.
    """
    def __init__(
        self,
        mixer_channels=64,
        bottleneck_channels=32,
        hidden_dim=128,
        hidden_dim2=0,
        expert_pool="flat",
        n_globals: int = 0,
    ):
        super().__init__()
        if expert_pool not in {"flat", "gap", "pool2avg", "pool2max"}:
            raise ValueError(
                "expert_pool must be one of: flat, gap, pool2avg, pool2max"
            )
        self.expert_pool = expert_pool
        self.hidden_dim2 = int(hidden_dim2)
        self.n_globals = int(n_globals)
        
        # 1x1 Bottleneck Compressor (e.g., 64 -> 32 or 24 channels)
        self.head_conv = nn.Conv2d(mixer_channels, bottleneck_channels, kernel_size=1)
        self.head_act = nn.ReLU(inplace=True)

        if expert_pool == "flat":
            hidden_in = bottleneck_channels * 64
        elif expert_pool == "gap":
            hidden_in = bottleneck_channels
        else:
            hidden_in = bottleneck_channels * 16

        # Fast Dense Layer after chosen pooling path.
        self.head_hidden = nn.Linear(hidden_in, hidden_dim)
        # Optional on-the-fly global injection into hiddenAcc before ReLU (bias omitted;
        # head_hidden already carries bias[hidden_dim]).
        self.head_global = (
            nn.Linear(self.n_globals, hidden_dim, bias=False)
            if self.n_globals > 0
            else None
        )
        self.head_act2 = nn.ReLU(inplace=True)

        if self.hidden_dim2 > 0:
            self.head_hidden2 = nn.Linear(hidden_dim, self.hidden_dim2)
            self.head_act3 = nn.ReLU(inplace=True)
            self.head_wdl = nn.Linear(self.hidden_dim2, 3)
        else:
            self.head_hidden2 = None
            self.head_act3 = None
            self.head_wdl = nn.Linear(hidden_dim, 3)

    def forward_logits(self, x, global_v=None, return_bottleneck: bool = False):
        # Compress & ReLU
        bn = self.head_act(self.head_conv(x))
        h = bn

        if self.expert_pool == "flat":
            h = torch.flatten(h, start_dim=1)
        elif self.expert_pool == "gap":
            h = h.mean(dim=(2, 3))
        elif self.expert_pool == "pool2avg":
            h = F.avg_pool2d(h, kernel_size=2, stride=2)
            h = torch.flatten(h, start_dim=1)
        else:
            h = F.max_pool2d(h, kernel_size=2, stride=2)
            h = torch.flatten(h, start_dim=1)

        # Dense Math (optionally injecting global_v on-the-fly before ReLU)
        h_pre = self.head_hidden(h)
        if self.head_global is not None:
            if global_v is None:
                raise ValueError("global_v is required when LightExpert.head_global is enabled")
            h_pre = h_pre + self.head_global(global_v)
        h = self.head_act2(h_pre)
        if self.head_hidden2 is not None:
            h = self.head_act3(self.head_hidden2(h))
        logits = self.head_wdl(h)
        if return_bottleneck:
            return logits, bn
        return logits

    def forward(self, x, global_v=None, return_bottleneck: bool = False):
        # Per-expert softmax WDL.
        if return_bottleneck:
            logits, bn = self.forward_logits(x, global_v=global_v, return_bottleneck=True)
            return F.softmax(logits, dim=1), bn
        return F.softmax(self.forward_logits(x, global_v=global_v), dim=1)


def apply_top2_routing(base_weights: torch.Tensor, dominant_cutoff: float = 0.8):
    """
    Exact PyTorch equivalent of C++ MoERouting::route_top2_base_experts +
    MoERouting::collapse_top2_if_dominant.

    Selects the top-2 base experts, renormalizes their weights to sum to 1, and
    linearly tapers top-1 weight on [0.5, dominant_cutoff] -> [0.5, 1.0] so
    top1 >= dominant_cutoff collapses smoothly to weight (1.0, 0.0).
    """
    top_vals, top_idx = torch.topk(base_weights, k=2, dim=1)
    denom = top_vals.sum(dim=1, keepdim=True)
    valid = denom > 1e-20
    safe_denom = torch.where(valid, denom, torch.ones_like(denom))
    w0 = torch.where(
        valid,
        top_vals[:, 0:1] / safe_denom,
        torch.full_like(denom, 0.5),
    )

    if dominant_cutoff <= 0.5:
        w0 = torch.ones_like(w0)
    elif dominant_cutoff < 1.0:
        scale = 0.5 / (dominant_cutoff - 0.5)
        w0 = torch.where(
            w0 >= dominant_cutoff,
            torch.ones_like(w0),
            torch.clamp(0.5 + (w0 - 0.5) * scale, 0.5, 1.0),
        )

    w1 = 1.0 - w0
    top_prob = torch.cat([w0, w1], dim=1)
    sparse = torch.zeros_like(base_weights)
    sparse.scatter_(1, top_idx, top_prob)
    return sparse, top_idx


def compute_factorized_base_weights(planes_list, global_v: torch.Tensor) -> torch.Tensor:
    """
    Exact PyTorch/ONNX equivalent of C++ ExpertRouter::compute_weights(FactorizedInput)
    for the 4 base experts [TACTICAL, STRATEGIC, MAJOR_END, MINOR_END].
    """
    dtype = global_v.dtype

    phase = global_v[:, 14]

    major_mat = (
        (global_v[:, 6] + global_v[:, 7]) * (2.0 * 5.0)
        + (global_v[:, 8] + global_v[:, 9]) * (1.0 * 9.0)
    )
    minor_mat = (
        (global_v[:, 2] + global_v[:, 3]) * (2.0 * 3.0)
        + (global_v[:, 4] + global_v[:, 5]) * (2.0 * 3.0)
    )
    total_mat = major_mat + minor_mat
    major_ratio = torch.where(
        total_mat < 1e-6,
        torch.full_like(total_mat, 0.5),
        major_mat / torch.clamp(total_mat, min=1e-6),
    )

    # Plane 0 = PRESENCE, Plane 2 = ATTACKS across groups 0..5 (US) and 6..11 (THEM).
    us_attacks = torch.stack(
        [(planes_list[g][:, 2] > 0.5).to(dtype) for g in range(6)], dim=1
    ).amax(dim=1)
    them_attacks = torch.stack(
        [(planes_list[g][:, 2] > 0.5).to(dtype) for g in range(6, 12)], dim=1
    ).amax(dim=1)

    def has_overlap(attacks_union: torch.Tensor, target_group: int) -> torch.Tensor:
        target_presence = (planes_list[target_group][:, 0] > 0.5).to(dtype)
        return (attacks_union * target_presence).amax(dim=(1, 2))

    us_in_check = has_overlap(them_attacks, 5)
    them_in_check = has_overlap(us_attacks, 11)

    them_rook_thr = has_overlap(us_attacks, 9)
    them_queen_thr = has_overlap(us_attacks, 10)
    us_rook_thr = has_overlap(them_attacks, 3)
    us_queen_thr = has_overlap(them_attacks, 4)

    cct = (
        us_in_check * 10.0
        + them_in_check * 10.0
        + has_overlap(us_attacks, 6) * 1.0
        + has_overlap(us_attacks, 7) * 3.0
        + has_overlap(us_attacks, 8) * 3.0
        + them_rook_thr * 5.0
        + them_queen_thr * 9.0
        + has_overlap(them_attacks, 0) * 1.0
        + has_overlap(them_attacks, 1) * 3.0
        + has_overlap(them_attacks, 2) * 3.0
        + us_rook_thr * 5.0
        + us_queen_thr * 9.0
        + torch.maximum(us_rook_thr, us_queen_thr) * 3.0
        + torch.maximum(them_rook_thr, them_queen_thr) * 3.0
    )

    endgame_factor = torch.sigmoid((phase - 0.65) * 8.0)
    middlegame_factor = 1.0 - endgame_factor
    tactical_strength = torch.sigmoid((cct - 6.0) / (14.0 - 6.0) * 4.0 - 2.0)

    raw_base = torch.stack(
        [
            torch.clamp(middlegame_factor * tactical_strength * 5.0, min=0.5),
            torch.clamp(middlegame_factor * (1.0 - tactical_strength) * 5.0, min=0.5),
            torch.clamp(endgame_factor * major_ratio * 5.0, min=0.5),
            torch.clamp(endgame_factor * (1.0 - major_ratio) * 5.0, min=0.5),
        ],
        dim=1,
    )
    return F.softmax(raw_base, dim=1)


def compute_factorized_top2_weights(
    planes_list, global_v: torch.Tensor, dominant_cutoff: float = 0.8
):
    base_weights = compute_factorized_base_weights(planes_list, global_v)
    return apply_top2_routing(base_weights, dominant_cutoff=dominant_cutoff)


_BIT_SHIFTS_CPU = torch.arange(64, dtype=torch.int64)
_BIT_SHIFTS_CACHE = {}


def _get_bit_shifts(device: torch.device) -> torch.Tensor:
    t = _BIT_SHIFTS_CACHE.get(device)
    if t is None:
        t = _BIT_SHIFTS_CPU.to(device=device)
        _BIT_SHIFTS_CACHE[device] = t
    return t


def build_king_dist_lut(device=None) -> torch.Tensor:
    """
    Build exact bit-for-bit CHEBYSHEV_F lookup table matching
    preprocessing/src/FactorizedFeatureExtractor.cpp.

    Shape: [2, 65, 8, 8] float32
      index 0: Black perspective (no flip)
      index 1: White perspective (rank-flipped output positions)
      king_sq == 64: zero plane (missing king fallback)
    """
    lut = torch.zeros((2, 65, 8, 8), dtype=torch.float32)
    sq = torch.arange(64, dtype=torch.int64)
    r1 = sq // 8
    c1 = sq % 8
    out_r = torch.arange(8, dtype=torch.int64)
    out_c = torch.arange(8, dtype=torch.int64)
    grid_r, grid_c = torch.meshgrid(out_r, out_c, indexing="ij")

    # Black perspective: sq2 == out_sq
    dist0 = torch.maximum(
        (r1[:, None, None] - grid_r[None, :, :]).abs(),
        (c1[:, None, None] - grid_c[None, :, :]).abs(),
    )
    q0 = ((dist0.float() / 7.0) * 255.0 + 0.5).floor() * (1.0 / 255.0)
    lut[0, :64] = q0

    # White perspective: sq2 = (7 - out_r) * 8 + out_c
    dist1 = torch.maximum(
        (r1[:, None, None] - (7 - grid_r)[None, :, :]).abs(),
        (c1[:, None, None] - grid_c[None, :, :]).abs(),
    )
    q1 = ((dist1.float() / 7.0) * 255.0 + 0.5).floor() * (1.0 / 255.0)
    lut[1, :64] = q1

    if device is not None:
        lut = lut.to(device=device)
    return lut


def unpack_compact_batch_gpu(
    branch_bits: torch.Tensor,
    bypass_bits: torch.Tensor,
    king_sqs: torch.Tensor,
    globals_f32: torch.Tensor,
    king_dist_lut: torch.Tensor,
    dtype: torch.dtype = torch.float32,
):
    """
    Unpack bitpacked CompactFactorizedInput batch into (planes_list, bypass, global_v).

    Args:
      branch_bits:   [B, 12, 5] int64 (uint64 bitmasks reinterpreted as int64)
      bypass_bits:   [B, 10]    int64 (bypass planes 2..11)
      king_sqs:      [B, 3]     uint8/int64 ([usKingSq, themKingSq, chebIdx])
      globals_f32:   [B, 21]    float32
      king_dist_lut: [2, 65, 8, 8] float32 on same device
      dtype:         target floating dtype for unpacked planes
    """
    device = branch_bits.device
    shifts = _get_bit_shifts(device)
    B = branch_bits.size(0)

    # Unpack all 12x5 branch bitboards -> [B, 12, 5, 8, 8]
    br_unpacked = ((branch_bits.unsqueeze(-1) >> shifts) & 1).view(B, 12, 5, 8, 8).to(dtype)
    planes_list = [
        br_unpacked[:, i, :ch, :, :].contiguous()
        for i, ch in enumerate(ChessNetFactorizedMoE.PLANES_PER_TYPE)
    ]

    # Unpack bypass planes 2..11 -> [B, 10, 8, 8]
    bp_bin = ((bypass_bits.unsqueeze(-1) >> shifts) & 1).view(B, 10, 8, 8).to(dtype)

    ks = king_sqs.long()
    us_k = ks[:, 0].clamp(0, 64)
    them_k = ks[:, 1].clamp(0, 64)
    cheb = ks[:, 2] & 1
    us_dist = king_dist_lut[cheb, us_k].unsqueeze(1).to(dtype)
    them_dist = king_dist_lut[cheb, them_k].unsqueeze(1).to(dtype)
    bypass = torch.cat([us_dist, them_dist, bp_bin], dim=1)

    global_v = globals_f32.to(dtype)
    return planes_list, bypass, global_v


class ChessNetFactorizedMoE(nn.Module):
    # Channel counts per branch (Rich setup):
    # Pawns/Kings/Knights=4, Sliders=5 (x-ray).
    # Order: WP, WN, WB, WR, WQ, WK, BP, BN, BB, BR, BQ, BK
    PLANES_PER_TYPE = [4, 4, 5, 5, 5, 4, 4, 4, 5, 5, 5, 4]

    def __init__(self, 
                 n_globals=21, 
                 branch_dim=16,
                 branch_mid=None,
                 mixer_out=64, 
                 n_bypass=12, 
                 n_experts=4,
                 expert_bottleneck=32,
                 expert_hidden=128,
                 expert_hidden2=0,
                 expert_pool="flat",
                 global_inject="mixer"):
        super().__init__()
        if expert_pool not in {"flat", "gap", "pool2avg", "pool2max"}:
            raise ValueError(
                "expert_pool must be one of: flat, gap, pool2avg, pool2max"
            )
        if global_inject not in {"mixer", "hidden"}:
            raise ValueError(
                "global_inject must be one of: mixer, hidden"
            )
        if branch_mid is None:
            branch_mid = branch_dim
        self.branch_dim = int(branch_dim)
        self.branch_mid = int(branch_mid)
        self.mixer_out = int(mixer_out)
        self.n_bypass = int(n_bypass)
        self.n_globals = int(n_globals)
        self.expert_bottleneck = int(expert_bottleneck)
        self.expert_hidden = int(expert_hidden)
        self.expert_hidden2 = int(expert_hidden2)
        self.expert_pool = expert_pool
        self.global_inject = global_inject
        self.n_experts = n_experts
        
        # 1. The 12 Independent Piece Branches
        self.branches = nn.ModuleList([
            PieceBranch(
                in_channels=in_ch,
                mid_channels=self.branch_mid,
                out_channels=self.branch_dim,
            )
            for in_ch in self.PLANES_PER_TYPE
        ])
        
        # 2. The Pointwise Mixer (Delta-Accumulator target)
        mixer_in_channels = (12 * self.branch_dim) + self.n_bypass
        self.pointwise_mixer = nn.Conv2d(mixer_in_channels, self.mixer_out, kernel_size=1)
        
        # 3. Global Scalar Injection (mixer broadcast for v1/v2, per-expert hidden for v3)
        if self.global_inject == "mixer":
            self.stem_global = nn.Linear(self.n_globals, self.mixer_out)
            expert_n_globals = 0
        else:
            self.stem_global = None
            expert_n_globals = self.n_globals
        
        self.mixer_act = nn.ReLU(inplace=True)
        
        # 4. The Experts
        self.experts = nn.ModuleList([
            LightExpert(
                mixer_channels=self.mixer_out,
                bottleneck_channels=self.expert_bottleneck,
                hidden_dim=self.expert_hidden,
                hidden_dim2=self.expert_hidden2,
                expert_pool=expert_pool,
                n_globals=expert_n_globals,
            ) for _ in range(n_experts)
        ])

    @classmethod
    def from_preset(cls, name: str, **overrides):
        if name not in ARCH_PRESETS:
            raise ValueError(f"Unknown preset '{name}'. Choose from {sorted(ARCH_PRESETS)}")
        cfg = dict(ARCH_PRESETS[name])
        cfg.update(overrides)
        return cls(**cfg)

    def arch_config(self) -> dict:
        return {
            "n_globals": self.n_globals,
            "branch_dim": self.branch_dim,
            "branch_mid": self.branch_mid,
            "mixer_out": self.mixer_out,
            "n_bypass": self.n_bypass,
            "n_experts": self.n_experts,
            "expert_bottleneck": self.expert_bottleneck,
            "expert_hidden": self.expert_hidden,
            "expert_hidden2": self.expert_hidden2,
            "expert_pool": self.expert_pool,
            "global_inject": self.global_inject,
        }

    def forward_backbone(self, planes_list, bypass, global_v=None):
        branch_outs = [branch(planes_list[i]) for i, branch in enumerate(self.branches)]
        x = torch.cat(branch_outs + [bypass], dim=1)
        x = self.pointwise_mixer(x)
        if self.stem_global is not None:
            g = self.stem_global(global_v).view(-1, x.shape[1], 1, 1)
            x = x + g
        return self.mixer_act(x)

    def forward_experts_from_features(
        self,
        features,
        global_v=None,
        return_logits: bool = False,
        return_bottlenecks: bool = False,
    ):
        if return_bottlenecks:
            outs = []
            bns = []
            for ex in self.experts:
                if return_logits:
                    o, bn = ex.forward_logits(features, global_v=global_v, return_bottleneck=True)
                else:
                    o, bn = ex(features, global_v=global_v, return_bottleneck=True)
                outs.append(o)
                bns.append(bn)
            return torch.stack(outs, dim=1), torch.stack(bns, dim=1)
        if return_logits:
            return torch.stack([ex.forward_logits(features, global_v=global_v) for ex in self.experts], dim=1)
        return torch.stack([ex(features, global_v=global_v) for ex in self.experts], dim=1)

    def forward(self, *inputs, weights=None, return_acts: bool = False):
        if len(inputs) == 3 and isinstance(inputs[0], (list, tuple)):
            planes_list, bypass, global_v = inputs
        elif len(inputs) == 14:
            planes_list = list(inputs[:12])
            bypass = inputs[12]
            global_v = inputs[13]
        else:
            raise ValueError(
                "Expected either (planes_list, bypass, global_v) or 14 tensor inputs "
                "(12 piece planes, bypass, global_v)."
            )

        # 1-4. Backbone
        x = self.forward_backbone(planes_list, bypass, global_v)

        # 5. Evaluate all experts.
        if return_acts:
            expert_wdl, expert_bn = self.forward_experts_from_features(
                x, global_v=global_v, return_logits=False, return_bottlenecks=True
            )
        else:
            expert_wdl = self.forward_experts_from_features(
                x, global_v=global_v, return_logits=False
            )  # [B, E, 3]

        # 6) Mixture routing: use caller-provided weights if given, otherwise
        # compute exact C++ ExpertRouter + MoERouting top-2 sparse weights.
        w = weights
        if w is None:
            if self.n_experts == 4 and self.n_globals >= 15:
                w, _ = compute_factorized_top2_weights(planes_list, global_v)
                w = w.to(dtype=expert_wdl.dtype)
            else:
                w = torch.full(
                    (expert_wdl.size(0), self.n_experts),
                    1.0 / float(self.n_experts),
                    dtype=expert_wdl.dtype,
                    device=expert_wdl.device,
                )
        if w.dim() == 1:
            w = w.unsqueeze(0)
        if w.size(1) != self.n_experts:
            raise ValueError(
                f"weights must have shape [B, {self.n_experts}] or [{self.n_experts}]"
            )
        wdl_out = (expert_wdl * w.unsqueeze(-1)).sum(dim=1)

        if return_acts:
            return wdl_out, x, expert_bn
        return wdl_out
    



if __name__ == "__main__":
    # Quick test to verify dimensions and forward pass
    model = ChessNetFactorizedMoE(expert_bottleneck=16, mixer_out=512)
    model.eval()
    
    # Dummy input data
    planes_list = [torch.randn(1, in_ch, 8, 8) for in_ch in ChessNetFactorizedMoE.PLANES_PER_TYPE]
    bypass = torch.randn(1, 12, 8, 8)
    global_v = torch.randn(1, 21)


    # print number of parameters    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters: {sum(p.numel() for p in model.parameters())}")
    wdl = model(planes_list, bypass, global_v)
    print("WDL Output Shape:", wdl.shape)  # Expected: (1, 3)

    # printing number of parameters in each part
    print("\nParameter Counts:")
    total_params = sum(p.numel() for p in model.parameters())
    branches_params = sum(p.numel() for n, p in model.named_parameters() if "branches" in n)
    stem_global_params = sum(p.numel() for n, p in model.named_parameters() if "stem_global" in n or "head_global" in n)
    pointwise_mixer_params = sum(p.numel() for n, p in model.named_parameters() if "pointwise_mixer" in n)
    backbone_params = sum(p.numel() for n, p in model.named_parameters() if "branches" in n or "pointwise_mixer" in n or "stem_global" in n)
    expert_params = sum(p.numel() for n, p in model.named_parameters() if "experts" in n)
    print(f"  Total: {total_params}")
    print(f"  Branches: {branches_params} ({branches_params/total_params:.2%})")
    print(f"  Global Inj (stem/head): {stem_global_params} ({stem_global_params/total_params:.2%})")
    print(f"  Pointwise Mixer: {pointwise_mixer_params} ({pointwise_mixer_params/total_params:.2%})")
    print(f"  Backbone (Branches + Mixer + Stem): {backbone_params} ({backbone_params/total_params:.2%})")
    print(f"  Experts: {expert_params} ({expert_params/total_params:.2%})")
