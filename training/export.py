#!/usr/bin/env python3
"""
@file export.py
@brief Export parity artifacts for training/model.py

1) Native float32 weights for a C++ loader
2) ONNX models (monolithic + split backbone/experts)
3) Deterministic input samples and PyTorch reference outputs
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

from model import ARCH_PRESETS, ChessNetFactorizedMoE


MAGIC_WEIGHTS = 0x32454F4D  # "MOE2"
MAGIC_INPUTS = 0x32504E49  # "INP2"
MAGIC_REFS = 0x32464552  # "REF2"
VERSION = 1
VERSION_V2 = 2
VERSION_V3 = 3
MAX_BRANCH_PLANES = 10
POOL_TO_CODE = {
    "flat": 0,
    "gap": 1,
    "pool2avg": 2,
    "pool2max": 3,
}
GLOBAL_INJECT_TO_CODE = {
    "mixer": 0,
    "hidden": 1,
}


def _extract_state_dict(ckpt_obj: object) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt_obj, dict):
        if "model" in ckpt_obj and isinstance(ckpt_obj["model"], dict):
            sd = ckpt_obj["model"]
        elif "state_dict" in ckpt_obj and isinstance(ckpt_obj["state_dict"], dict):
            sd = ckpt_obj["state_dict"]
        else:
            sd = ckpt_obj
    else:
        raise ValueError("checkpoint must be a dict/state_dict")

    def strip_prefix_if_present(d: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
        keys = list(d.keys())
        if keys and all(k.startswith(prefix) for k in keys):
            return {k[len(prefix):]: v for k, v in d.items()}
        return d

    sd = strip_prefix_if_present(sd, "_orig_mod.")
    sd = strip_prefix_if_present(sd, "module.")
    sd = strip_prefix_if_present(sd, "model.")
    return sd


def _infer_arch_from_state_dict(sd: Dict[str, torch.Tensor]) -> dict:
    branch_mid = int(sd["branches.0.conv0.weight"].shape[0])
    branch_dim = int(sd["branches.0.conv2.weight"].shape[0])
    mixer_out = int(sd["pointwise_mixer.weight"].shape[0])
    mixer_in = int(sd["pointwise_mixer.weight"].shape[1])
    n_bypass = mixer_in - 12 * branch_dim
    if "experts.0.head_global.weight" in sd:
        global_inject = "hidden"
        n_globals = int(sd["experts.0.head_global.weight"].shape[1])
    else:
        global_inject = "mixer"
        n_globals = int(sd["stem_global.weight"].shape[1])
    expert_bottleneck = int(sd["experts.0.head_conv.weight"].shape[0])
    expert_hidden = int(sd["experts.0.head_hidden.weight"].shape[0])
    expert_hidden2 = (
        int(sd["experts.0.head_hidden2.weight"].shape[0])
        if "experts.0.head_hidden2.weight" in sd
        else 0
    )
    expert_indices = sorted(
        {
            int(k.split(".")[1])
            for k in sd.keys()
            if k.startswith("experts.") and len(k.split(".")) > 2 and k.split(".")[1].isdigit()
        }
    )
    n_experts = len(expert_indices)
    return {
        "branch_mid": branch_mid,
        "branch_dim": branch_dim,
        "mixer_out": mixer_out,
        "n_bypass": n_bypass,
        "n_globals": n_globals,
        "n_experts": n_experts,
        "expert_bottleneck": expert_bottleneck,
        "expert_hidden": expert_hidden,
        "expert_hidden2": expert_hidden2,
        "global_inject": global_inject,
    }


def _write_u32s(f, values):
    f.write(struct.pack("<" + "I" * len(values), *values))


def _write_f32_array(f, arr: np.ndarray):
    np.asarray(arr, dtype=np.float32, order="C").tofile(f)


class OnnxWrapper(nn.Module):
    def __init__(self, model: ChessNetFactorizedMoE):
        super().__init__()
        self.model = model
        self.planes_per_type = list(model.PLANES_PER_TYPE)

    def forward(self, branch_in: torch.Tensor, bypass_in: torch.Tensor, global_in: torch.Tensor):
        planes_list = []
        for i, ch in enumerate(self.planes_per_type):
            planes_list.append(branch_in[:, i, :ch, :, :])
        wdl = self.model(planes_list, bypass_in, global_in)
        return wdl


class OnnxBackboneWrapper(nn.Module):
    def __init__(self, model: ChessNetFactorizedMoE):
        super().__init__()
        self.model = model
        self.planes_per_type = list(model.PLANES_PER_TYPE)

    def forward(self, branch_in: torch.Tensor, bypass_in: torch.Tensor, global_in: torch.Tensor):
        planes_list = []
        for i, ch in enumerate(self.planes_per_type):
            planes_list.append(branch_in[:, i, :ch, :, :])

        branch_outs = []
        for i, branch in enumerate(self.model.branches):
            branch_outs.append(branch(planes_list[i]))

        x = torch.cat(branch_outs + [bypass_in], dim=1)
        x = self.model.pointwise_mixer(x)
        if self.model.stem_global is not None:
            g = self.model.stem_global(global_in).view(-1, x.shape[1], 1, 1)
            x = x + g
        x = self.model.mixer_act(x)
        return x


class OnnxExpertWrapper(nn.Module):
    def __init__(self, expert: nn.Module):
        super().__init__()
        self.expert = expert

    def forward(self, features: torch.Tensor, global_in: torch.Tensor | None = None):
        wdl = self.expert(features, global_v=global_in)
        return wdl


def export_native_weights(out_path: Path, model: ChessNetFactorizedMoE) -> None:
    branch_mid = model.branches[0].conv0.out_channels
    branch_dim = model.branches[0].conv2.out_channels
    mixer_out = model.pointwise_mixer.out_channels
    n_bypass = model.pointwise_mixer.in_channels - 12 * branch_dim
    n_globals = model.n_globals
    n_experts = model.n_experts
    expert_bottleneck = model.experts[0].head_conv.out_channels
    expert_hidden = model.experts[0].head_hidden.out_features
    expert_hidden2 = (
        model.experts[0].head_hidden2.out_features
        if getattr(model.experts[0], "head_hidden2", None) is not None
        else 0
    )
    global_inject = getattr(model, "global_inject", "mixer")
    global_inject_code = GLOBAL_INJECT_TO_CODE[global_inject]
    pool_code = POOL_TO_CODE[model.expert_pool]
    use_v3 = global_inject != "mixer"
    use_v2 = (not use_v3) and ((branch_mid != branch_dim) or (expert_hidden2 > 0))

    with out_path.open("wb") as f:
        if use_v3:
            _write_u32s(
                f,
                [
                    MAGIC_WEIGHTS,
                    VERSION_V3,
                    branch_mid,
                    branch_dim,
                    mixer_out,
                    n_bypass,
                    n_globals,
                    n_experts,
                    expert_bottleneck,
                    expert_hidden,
                    expert_hidden2,
                    global_inject_code,
                    pool_code,
                    12,
                    MAX_BRANCH_PLANES,
                ],
            )
        elif use_v2:
            _write_u32s(
                f,
                [
                    MAGIC_WEIGHTS,
                    VERSION_V2,
                    branch_mid,
                    branch_dim,
                    mixer_out,
                    n_bypass,
                    n_globals,
                    n_experts,
                    expert_bottleneck,
                    expert_hidden,
                    expert_hidden2,
                    pool_code,
                    12,
                    MAX_BRANCH_PLANES,
                ],
            )
        else:
            _write_u32s(
                f,
                [
                    MAGIC_WEIGHTS,
                    VERSION,
                    branch_dim,
                    mixer_out,
                    n_bypass,
                    n_globals,
                    n_experts,
                    expert_bottleneck,
                    expert_hidden,
                    pool_code,
                    12,
                    MAX_BRANCH_PLANES,
                ],
            )
        _write_u32s(f, list(model.PLANES_PER_TYPE))

        for b in range(12):
            branch = model.branches[b]
            conv0_w = branch.conv0.weight.detach().cpu().numpy().astype(np.float32)
            conv0_b = branch.conv0.bias.detach().cpu().numpy().astype(np.float32)
            conv1_w = branch.conv1.weight.detach().cpu().numpy().astype(np.float32)
            conv1_b = branch.conv1.bias.detach().cpu().numpy().astype(np.float32)
            conv2_w = (
                branch.conv2.weight.detach().cpu().numpy().astype(np.float32).reshape(branch_dim, branch_mid)
            )
            conv2_b = branch.conv2.bias.detach().cpu().numpy().astype(np.float32)

            _write_f32_array(f, conv0_w)
            _write_f32_array(f, conv0_b)
            _write_f32_array(f, conv1_w)
            _write_f32_array(f, conv1_b)
            _write_f32_array(f, conv2_w)
            _write_f32_array(f, conv2_b)

        mixer_w = (
            model.pointwise_mixer.weight.detach().cpu().numpy().astype(np.float32).reshape(mixer_out, 12 * branch_dim + n_bypass)
        )
        mixer_b = model.pointwise_mixer.bias.detach().cpu().numpy().astype(np.float32)
        # Kept in file format for backward compatibility with native loader.
        # Routing is no longer learned in Python training, so these are zeros.
        gate_w = np.zeros((n_experts, n_globals), dtype=np.float32)
        gate_b = np.zeros((n_experts,), dtype=np.float32)

        _write_f32_array(f, mixer_w)
        _write_f32_array(f, mixer_b)
        if not use_v3:
            stem_w = model.stem_global.weight.detach().cpu().numpy().astype(np.float32)
            stem_b = model.stem_global.bias.detach().cpu().numpy().astype(np.float32)
            _write_f32_array(f, stem_w)
            _write_f32_array(f, stem_b)
        _write_f32_array(f, gate_w)
        _write_f32_array(f, gate_b)

        for ex in model.experts:
            ex_conv_w = (
                ex.head_conv.weight.detach().cpu().numpy().astype(np.float32).reshape(expert_bottleneck, mixer_out)
            )
            ex_conv_b = ex.head_conv.bias.detach().cpu().numpy().astype(np.float32)
            ex_hidden_w = ex.head_hidden.weight.detach().cpu().numpy().astype(np.float32)
            ex_hidden_b = ex.head_hidden.bias.detach().cpu().numpy().astype(np.float32)
            _write_f32_array(f, ex_conv_w)
            _write_f32_array(f, ex_conv_b)
            _write_f32_array(f, ex_hidden_w)
            _write_f32_array(f, ex_hidden_b)

            if use_v3:
                ex_global_w = ex.head_global.weight.detach().cpu().numpy().astype(np.float32)
                _write_f32_array(f, ex_global_w)

            if expert_hidden2 > 0:
                ex_h2_w = ex.head_hidden2.weight.detach().cpu().numpy().astype(np.float32)
                ex_h2_b = ex.head_hidden2.bias.detach().cpu().numpy().astype(np.float32)
                _write_f32_array(f, ex_h2_w)
                _write_f32_array(f, ex_h2_b)

            ex_wdl_w = ex.head_wdl.weight.detach().cpu().numpy().astype(np.float32)
            ex_wdl_b = ex.head_wdl.bias.detach().cpu().numpy().astype(np.float32)
            _write_f32_array(f, ex_wdl_w)
            _write_f32_array(f, ex_wdl_b)


def _sample_factorized_inputs(
    rng: np.random.Generator,
    planes_per_type: list[int],
    n_samples: int,
    n_bypass: int,
    n_globals: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate deterministic, domain-valid factorized feature tensors (binary bitboards
    and [0, 1] scalars/distances) spanning middlegame/endgame and tactical/quiet
    regimes so routing parity tests exercise all experts and collapse paths.
    """
    branches = np.zeros(
        (n_samples, 12, MAX_BRANCH_PLANES, 8, 8), dtype=np.float32
    )
    for s in range(n_samples):
        tactical = (s % 2) == 1
        att_prob = 0.14 if tactical else 0.02
        for b, ch in enumerate(planes_per_type):
            # Plane 0: PRESENCE (sparse piece occupancy)
            p_occ = (1.0 / 64.0) if (b % 6 == 5) else 0.04
            branches[s, b, 0] = (rng.random((8, 8)) < p_occ).astype(np.float32)
            # Plane 1: MOBILITY
            branches[s, b, 1] = (rng.random((8, 8)) < 0.10).astype(np.float32)
            # Plane 2: ATTACKS
            branches[s, b, 2] = (rng.random((8, 8)) < att_prob).astype(np.float32)
            # Plane 3..ch-1: DEFENDS / X_RAY
            for p in range(3, ch):
                branches[s, b, p] = (rng.random((8, 8)) < 0.08).astype(np.float32)

    bypass = np.zeros((n_samples, n_bypass, 8, 8), dtype=np.float32)
    if n_bypass >= 1:
        bypass[:, 0] = np.round(rng.uniform(0.0, 1.0, (n_samples, 8, 8)) * 255.0).astype(
            np.float32
        ) / 255.0
    if n_bypass >= 2:
        bypass[:, 1] = np.round(rng.uniform(0.0, 1.0, (n_samples, 8, 8)) * 255.0).astype(
            np.float32
        ) / 255.0
    for bp in range(2, n_bypass):
        bypass[:, bp] = (rng.random((n_samples, 8, 8)) < 0.12).astype(np.float32)
    # PackedCompactWeights folds bypass plane 11 (OPEN_LINES_MAP) into plane 4; keep them identical in test refs.
    if n_bypass > 11:
        bypass[:, 11] = bypass[:, 4].copy()

    global_v = np.zeros((n_samples, n_globals), dtype=np.float32)
    for s in range(n_samples):
        regime = s % 4  # 0: opening/mid, 1: mid, 2: major end, 3: minor end
        if n_globals >= 10:
            global_v[s, 0:2] = rng.integers(0, 9, size=2).astype(np.float32) / 8.0
            if regime == 2:
                # Major-heavy endgame
                global_v[s, 2:6] = 0.0
                global_v[s, 6:8] = rng.integers(1, 3, size=2).astype(np.float32) / 2.0
                global_v[s, 8:10] = rng.integers(0, 2, size=2).astype(np.float32)
            elif regime == 3:
                # Minor-only endgame
                global_v[s, 2:6] = rng.integers(0, 3, size=4).astype(np.float32) / 2.0
                global_v[s, 6:10] = 0.0
            else:
                global_v[s, 2:8] = rng.integers(0, 3, size=6).astype(np.float32) / 2.0
                global_v[s, 8:10] = rng.integers(0, 2, size=2).astype(np.float32)
        if n_globals >= 14:
            global_v[s, 10:14] = rng.integers(0, 2, size=4).astype(np.float32)
        if n_globals >= 15:
            # Span both middlegame (<0.65) and endgame (>0.65) including transition zone
            global_v[s, 14] = float(
                rng.uniform(0.10, 0.55) if regime < 2 else rng.uniform(0.66, 0.95)
            )
        if n_globals >= 20:
            global_v[s, 15:20] = rng.integers(0, 2, size=5).astype(np.float32)
        if n_globals >= 21:
            global_v[s, 20] = float(s % 2)

    return branches, bypass, global_v


def export_inputs_and_refs(
    inputs_path: Path,
    refs_path: Path,
    model: ChessNetFactorizedMoE,
    n_samples: int,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    branch_dim = model.branches[0].conv2.out_channels
    n_bypass = model.pointwise_mixer.in_channels - 12 * branch_dim
    n_globals = model.n_globals

    branches, bypass, global_v = _sample_factorized_inputs(
        rng, list(model.PLANES_PER_TYPE), n_samples, n_bypass, n_globals
    )

    refs = np.zeros((n_samples, 3), dtype=np.float32)

    model.eval()
    with torch.no_grad():
        for i in range(n_samples):
            planes_list = []
            for b, ch in enumerate(model.PLANES_PER_TYPE):
                t = torch.from_numpy(branches[i : i + 1, b, :ch, :, :])
                planes_list.append(t)
            t_bypass = torch.from_numpy(bypass[i : i + 1])
            t_global = torch.from_numpy(global_v[i : i + 1])
            wdl = model(planes_list, t_bypass, t_global)
            refs[i, :3] = wdl.squeeze(0).cpu().numpy().astype(np.float32)

    with inputs_path.open("wb") as f:
        _write_u32s(
            f,
            [
                MAGIC_INPUTS,
                VERSION,
                n_samples,
                n_bypass,
                n_globals,
                MAX_BRANCH_PLANES,
                12,
            ],
        )
        _write_u32s(f, list(model.PLANES_PER_TYPE))
        _write_f32_array(f, branches)
        _write_f32_array(f, bypass)
        _write_f32_array(f, global_v)

    with refs_path.open("wb") as f:
        _write_u32s(f, [MAGIC_REFS, VERSION, n_samples, 3])
        _write_f32_array(f, refs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export model parity artifacts")
    parser.add_argument("--out-dir", type=str, default="training/parity_bundle_moe_cache")
    parser.add_argument("--checkpoint", type=str, default="", help="Optional checkpoint path")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--arch", type=str, default="auto", choices=["auto", *sorted(ARCH_PRESETS.keys()), "custom"])
    parser.add_argument("--n-globals", type=int, default=21)
    parser.add_argument("--branch-dim", type=int, default=16)
    parser.add_argument("--branch-mid", type=int, default=0, help="0 = same as branch_dim")
    parser.add_argument("--mixer-out", type=int, default=64)
    parser.add_argument("--n-bypass", type=int, default=12)
    parser.add_argument("--n-experts", type=int, default=4)
    parser.add_argument("--expert-bottleneck", type=int, default=32)
    parser.add_argument("--expert-hidden", type=int, default=128)
    parser.add_argument("--expert-hidden2", type=int, default=0, help="Optional 2nd expert hidden layer (0 disables)")
    parser.add_argument("--expert-pool", type=str, default="flat", choices=["flat", "gap", "pool2avg", "pool2max"])
    parser.add_argument("--global-inject", type=str, default="mixer", choices=["mixer", "hidden"])
    parser.add_argument("--skip-onnx", action="store_true", help="Skip ONNX export and only write native weights + parity inputs/refs")
    parser.add_argument("--require-onnx", action="store_true", help="Fail if ONNX Python dependencies are unavailable")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)

    sd = None
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        sd = _extract_state_dict(ckpt)
        if args.arch == "auto":
            inferred = _infer_arch_from_state_dict(sd)
            arch_cfg = dict(inferred)
            arch_cfg["expert_pool"] = args.expert_pool
        elif args.arch in ARCH_PRESETS:
            arch_cfg = dict(ARCH_PRESETS[args.arch])
            arch_cfg["expert_pool"] = args.expert_pool
        else:
            arch_cfg = {
                "n_globals": args.n_globals,
                "branch_dim": args.branch_dim,
                "branch_mid": args.branch_mid if args.branch_mid > 0 else args.branch_dim,
                "mixer_out": args.mixer_out,
                "n_bypass": args.n_bypass,
                "n_experts": args.n_experts,
                "expert_bottleneck": args.expert_bottleneck,
                "expert_hidden": args.expert_hidden,
                "expert_hidden2": args.expert_hidden2,
                "expert_pool": args.expert_pool,
                "global_inject": args.global_inject,
            }
    elif args.arch in ARCH_PRESETS:
        arch_cfg = dict(ARCH_PRESETS[args.arch])
        arch_cfg["expert_pool"] = args.expert_pool
    else:
        arch_cfg = {
            "n_globals": args.n_globals,
            "branch_dim": args.branch_dim,
            "branch_mid": args.branch_mid if args.branch_mid > 0 else args.branch_dim,
            "mixer_out": args.mixer_out,
            "n_bypass": args.n_bypass,
            "n_experts": args.n_experts,
            "expert_bottleneck": args.expert_bottleneck,
            "expert_hidden": args.expert_hidden,
            "expert_hidden2": args.expert_hidden2,
            "expert_pool": args.expert_pool,
            "global_inject": args.global_inject,
        }

    model = ChessNetFactorizedMoE(**arch_cfg)

    if sd is not None:
        incompatible = model.load_state_dict(sd, strict=False)
        allowed_unexpected = {"gating.weight", "gating.bias"}
        unexpected = set(incompatible.unexpected_keys) - allowed_unexpected
        if incompatible.missing_keys or unexpected:
            raise RuntimeError(
                "Checkpoint/state_dict mismatch: "
                f"missing={incompatible.missing_keys}, unexpected={sorted(unexpected)}"
            )

    model.eval()

    weights_path = out_dir / "native_weights.bin"
    onnx_path = out_dir / "model.onnx"
    backbone_onnx_path = out_dir / "backbone.onnx"
    inputs_path = out_dir / "inputs.bin"
    refs_path = out_dir / "refs.bin"

    export_native_weights(weights_path, model)
    export_inputs_and_refs(inputs_path, refs_path, model, n_samples=args.samples, seed=args.seed + 1)

    print(f"Exported native weights: {weights_path}")
    print(f"Exported inputs: {inputs_path}")
    print(f"Exported refs: {refs_path}")

    if args.skip_onnx:
        print("Skipped ONNX export (--skip-onnx)")
        return

    try:
        import onnx  # noqa: F401
    except ImportError:
        if args.require_onnx:
            raise
        print(
            "[WARN] Python 'onnx' package is not installed; skipping ONNX export "
            "(native_weights.bin, inputs.bin, and refs.bin were exported successfully)."
        )
        return

    wrapper = OnnxWrapper(model).eval()
    dummy_rng = np.random.default_rng(args.seed)
    d_br, d_bp, d_gl = _sample_factorized_inputs(
        dummy_rng, list(model.PLANES_PER_TYPE), 1, args.n_bypass, args.n_globals
    )
    dummy_branch = torch.from_numpy(d_br)
    dummy_bypass = torch.from_numpy(d_bp)
    dummy_global = torch.from_numpy(d_gl)

    onnx_extra_kwargs = {}
    if "dynamo" in torch.onnx.export.__code__.co_varnames:
        onnx_extra_kwargs["dynamo"] = False

    torch.onnx.export(
        wrapper,
        (dummy_branch, dummy_bypass, dummy_global),
        onnx_path.as_posix(),
        input_names=["branch_in", "bypass_in", "global_in"],
        output_names=["wdl"],
        dynamic_axes={
            "branch_in": {0: "batch"},
            "bypass_in": {0: "batch"},
            "global_in": {0: "batch"},
            "wdl": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        **onnx_extra_kwargs,
    )

    backbone_wrapper = OnnxBackboneWrapper(model).eval()
    torch.onnx.export(
        backbone_wrapper,
        (dummy_branch, dummy_bypass, dummy_global),
        backbone_onnx_path.as_posix(),
        input_names=["branch_in", "bypass_in", "global_in"],
        output_names=["features"],
        dynamic_axes={
            "branch_in": {0: "batch"},
            "bypass_in": {0: "batch"},
            "global_in": {0: "batch"},
            "features": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        **onnx_extra_kwargs,
    )

    dummy_features = torch.randn(1, model.mixer_out, 8, 8, dtype=torch.float32)
    for i, expert in enumerate(model.experts):
        expert_wrapper = OnnxExpertWrapper(expert).eval()
        expert_path = out_dir / f"expert{i}.onnx"
        if model.global_inject == "hidden":
            onnx_inputs = (dummy_features, dummy_global)
            in_names = ["features", "global_in"]
            dyn_axes = {
                "features": {0: "batch"},
                "global_in": {0: "batch"},
                "wdl": {0: "batch"},
            }
        else:
            onnx_inputs = (dummy_features,)
            in_names = ["features"]
            dyn_axes = {
                "features": {0: "batch"},
                "wdl": {0: "batch"},
            }
        torch.onnx.export(
            expert_wrapper,
            onnx_inputs,
            expert_path.as_posix(),
            input_names=in_names,
            output_names=["wdl"],
            dynamic_axes=dyn_axes,
            opset_version=17,
            do_constant_folding=True,
            **onnx_extra_kwargs,
        )

    print(f"Exported ONNX (monolithic): {onnx_path}")
    print(f"Exported ONNX backbone: {backbone_onnx_path}")
    for i in range(len(model.experts)):
        print(f"Exported ONNX expert{i}: {out_dir / f'expert{i}.onnx'}")


if __name__ == "__main__":
    main()
