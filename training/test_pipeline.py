#!/usr/bin/env python3
"""End-to-end verification for the retraining pipeline (Step 6)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from binpack_dataset import (
    BinpackBatchLoader,
    BinpackSource,
    featurize_fens,
    inspect_binpack_file,
    write_test_binpack,
)
from loss import compute_binpack_loss
from model import (
    ChessNetFactorizedMoE,
    build_king_dist_lut,
    unpack_compact_batch_gpu,
)
from train_binpack import SANITY_LADDER_FENS, prune_old_wandb_artifacts


def test_arch_param_counts() -> None:
    expected = {"legacy": 1_086_636, "c1": 867_628, "c2": 1_131_852}
    for name, exp_p in expected.items():
        m = ChessNetFactorizedMoE.from_preset(name)
        got = sum(p.numel() for p in m.parameters())
        assert got == exp_p, f"{name}: expected {exp_p}, got {got}"
    print("[PASS] Arch param counts:", expected)


def test_binpack_loader_mix_and_resume(tmp: Path) -> None:
    t80 = tmp / "test80_a.binpack"
    st = tmp / "searchtree_a.binpack"
    write_test_binpack(str(t80), num_games=120, game_plies=30, is_searchtree=False, seed=1)
    write_test_binpack(str(st), num_games=60, game_plies=15, is_searchtree=True, seed=2)

    insp = inspect_binpack_file(str(t80), max_entries=100)
    assert "SUMMARY total=100 legal=100" in insp, insp
    assert "SCORES valid=" in insp and "neg500=" in insp and "pos500=" in insp, insp
    insp_st = inspect_binpack_file(str(st), max_entries=100)
    assert "score_only=100" in insp_st, insp_st

    # Verify featurize_fens helper on the material-ladder sanity FENs
    sb = featurize_fens(SANITY_LADDER_FENS)
    n_san = len(SANITY_LADDER_FENS)
    assert sb["branch_bits"].shape == (n_san, 12, 5)
    assert sb["bypass_bits"].shape == (n_san, 10)
    assert sb["king_sqs"].shape == (n_san, 3)
    assert sb["globals"].shape == (n_san, 21)
    assert sb["top2_weights"].shape == (n_san, 4)
    assert torch.isfinite(sb["globals"]).all() and torch.isfinite(sb["top2_weights"]).all()
    assert torch.allclose(sb["top2_weights"].sum(dim=1), torch.ones(n_san), atol=1e-5)

    sources = [
        BinpackSource(files=[str(t80)], weight=0.85, source_id=0, force_score_only=False),
        BinpackSource(files=[str(st)], weight=0.15, source_id=1, force_score_only=True),
    ]
    loader = BinpackBatchLoader(
        sources=sources,
        batch_size=512,
        shuffle_buffer_size=1024,
        num_threads=2,
        min_ply=4,
        max_abs_score=30000,
        tactical_keep_prob=0.25,
        random_skip_prob=0.3,
        val_mod=0,
        seed=123,
        prefetch=0,
    )
    b1 = loader.next_batch()
    assert b1 is not None and b1["score_cp"].shape[0] == 512
    st_frac = float((b1["is_score_only"] == 1).float().mean().item())
    assert 0.08 <= st_frac <= 0.25, f"Expected ~0.15 searchtree mix, got {st_frac:.3f}"
    # Check diversity: many distinct plies and source IDs inside one batch
    assert len(set(b1["ply"].tolist())) >= 10
    assert (b1["source_id"] == 0).any() and (b1["source_id"] == 1).any()
    # Check GPU unpacker shapes & values
    lut = build_king_dist_lut()
    planes_list, bypass, gv = unpack_compact_batch_gpu(
        b1["branch_bits"], b1["bypass_bits"], b1["king_sqs"], b1["globals"], lut
    )
    assert len(planes_list) == 12
    assert bypass.shape == (512, 12, 8, 8)
    assert gv.shape == (512, 21)
    assert torch.isfinite(bypass).all() and torch.isfinite(gv).all()

    # Check cursor save/restore
    state_json = loader.get_state()
    state = json.loads(state_json)
    assert "sources" in state and len(state["sources"]) == 2
    loader2 = BinpackBatchLoader(
        sources=sources,
        batch_size=256,
        shuffle_buffer_size=512,
        num_threads=2,
        min_ply=4,
        random_skip_prob=0.3,
        val_mod=0,
        seed=123,
        prefetch=0,
    )
    loader2.set_state(state_json)
    b2 = loader2.next_batch()
    assert b2 is not None and b2["score_cp"].shape[0] == 256
    loader.close()
    loader2.close()
    print(f"[PASS] Binpack loader round-trip, mix ({st_frac:.3f} searchtree), diversity, unpack & resume")


def test_losses_and_score_only_invariance() -> None:
    B = 32
    sc = torch.linspace(-600, 600, B)
    res = torch.randint(-1, 2, (B,))
    so = torch.ones(B, dtype=torch.uint8)
    # Verify score-only loss is 100% invariant to game result label
    for ltype in ("ce", "power", "mse"):
        logits = torch.randn(B, 3, requires_grad=True)
        pred = torch.softmax(logits, dim=-1)
        loss1, m1 = compute_binpack_loss(pred, sc, res, so, loss_type=ltype, return_metrics=True)
        assert torch.isfinite(loss1)
        loss1.backward()
        assert logits.grad is not None and torch.isfinite(logits.grad).all()

        loss2, _ = compute_binpack_loss(pred.detach(), sc, -res, so, loss_type=ltype)
        assert torch.allclose(loss1.detach(), loss2, atol=1e-7), f"{ltype}: not invariant to result!"

    # Verify balanced-position weighting emphasizes 0 cp over +2000 cp
    pred_err = torch.tensor([[0.60, 0.30, 0.10], [0.60, 0.30, 0.10]])
    # Equal score error at s=0.5 (0 cp) vs s=0.92 (1000 cp)
    sc_bal = torch.tensor([0.0])
    sc_win = torch.tensor([2000.0])
    s_pred_b = torch.tensor([[0.55, 0.30, 0.15]])  # s=0.70 (err=+0.20 vs 0.50)
    s_pred_w = torch.tensor([[0.79, 0.00, 0.21]])  # s=0.79 (err=-0.20 vs ~0.99)
    l_bal_0, _ = compute_binpack_loss(s_pred_b, sc_bal, torch.tensor([0]), torch.tensor([1]), loss_type="power", balance_weight=0.0)
    l_bal_w, _ = compute_binpack_loss(s_pred_b, sc_bal, torch.tensor([0]), torch.tensor([1]), loss_type="power", balance_weight=0.5)
    # Single-sample normalized weight cancels out, so test on a 2-sample batch with shifted error
    l_mix_0, _ = compute_binpack_loss(
        torch.tensor([[0.50, 0.20, 0.30], [0.99, 0.01, 0.00]]),
        torch.tensor([0.0, 2000.0]), torch.tensor([0, 0]), torch.tensor([1, 1]),
        loss_type="power", balance_weight=0.0,
    )
    l_mix_w, _ = compute_binpack_loss(
        torch.tensor([[0.50, 0.20, 0.30], [0.99, 0.01, 0.00]]),
        torch.tensor([0.0, 2000.0]), torch.tensor([0, 0]), torch.tensor([1, 1]),
        loss_type="power", balance_weight=0.5,
    )
    assert l_mix_w > l_mix_0, f"Expected balance_weight to upweight balanced error ({l_mix_w} vs {l_mix_0})"

    # Also test mixed batch
    so_mix = torch.zeros(B, dtype=torch.uint8)
    so_mix[B // 2 :] = 1
    for ltype in ("ce", "power", "mse"):
        pred = torch.softmax(torch.randn(B, 3), dim=-1)
        loss, metrics = compute_binpack_loss(pred, sc, res, so_mix, loss_type=ltype, return_metrics=True)
        assert torch.isfinite(loss)
        assert int(metrics["t80_count"].item()) == B // 2
        assert int(metrics["so_count"].item()) == B // 2
    print("[PASS] All loss modes (ce, power, mse) finite, grad-valid, and score-only result-invariant")


def test_wandb_artifact_pruning() -> None:
    class FakeArt:
        def __init__(self, name, aliases):
            self.name = name
            self.aliases = aliases
            self.deleted = False

        def delete(self):
            self.deleted = True

    arts = [
        FakeArt("v0", []),
        FakeArt("v1", ["best"]),
        FakeArt("v2", []),
        FakeArt("v3", ["latest"]),
        FakeArt("v4", []),
    ]
    fake_api = SimpleNamespace(artifacts=lambda atype, path: arts)
    deleted = prune_old_wandb_artifacts(fake_api, "ent/proj/ckpt", keep_aliases=("latest", "best"))
    assert deleted == 3
    assert [a.deleted for a in arts] == [True, False, True, False, True]
    print("[PASS] W&B artifact pruning keeps only 'latest' and 'best'")


def test_train_resume_and_export(tmp: Path) -> None:
    t80 = tmp / "t80.binpack"
    g2 = tmp / "game2.binpack"
    write_test_binpack(str(t80), num_games=160, game_plies=25, is_searchtree=False, seed=11)
    write_test_binpack(str(g2), num_games=120, game_plies=25, is_searchtree=False, seed=22)

    run_dir = tmp / "smoke_run"
    cmd_base = [
        sys.executable,
        str(Path(__file__).resolve().parent / "train_binpack.py"),
        "--test80-files", str(t80),
        "--game2-files", str(g2),
        "--test80-weight", "0.50",
        "--game2-weight", "0.50",
        "--arch", "c1",
        "--loss", "mse",
        "--eval-scale", "271.591057",
        "--wdl-lambda", "0.90",
        "--balance-weight", "0.0",
        "--max-abs-score", "30000",
        "--tactical-keep-prob", "0.25",
        "--batch-size", "128",
        "--shuffle-buffer", "512",
        "--loader-threads", "2",
        "--min-ply", "2",
        "--random-skip-prob", "0.0",
        "--val-mod", "2",
        "--val-positions", "256",
        "--val-every-positions", "256",
        "--ckpt-every-positions", "256",
        "--log-every", "1",
        "--device", "cpu",
        "--no-bf16",
        "--out-dir", str(run_dir),
    ]
    # Run Phase 1 only first
    subprocess.run(cmd_base + ["--phases", "1,2,4", "--p1-positions", "256", "--p2-positions", "0", "--p4-positions", "0", "--no-export"], check=True)
    assert (run_dir / "checkpoints" / "latest.pt").is_file()

    # Resume into Phases 2 and 4 and export native_weights.bin
    res = subprocess.run(
        cmd_base + ["--phases", "1,2,4", "--p1-positions", "256", "--p2-positions", "256", "--p4-positions", "256", "--resume", "auto"],
        text=True,
        capture_output=True,
        check=True,
    )
    assert "[Sanity]" in res.stdout, res.stdout
    print(next(l for l in res.stdout.splitlines() if l.startswith("[Sanity]")))
    exported = run_dir / "exported" / "native_weights.bin"
    assert exported.is_file()

    # Verify the exported C1 weights load and search cleanly in the real C++ engine binary
    engine_bin = Path(__file__).resolve().parent.parent / "engine" / "build-pgo" / "io-chess"
    if not engine_bin.is_file():
        engine_bin = Path(__file__).resolve().parent.parent / "engine" / "build" / "io-chess"
    proc = subprocess.run(
        [str(engine_bin), "--model", str(run_dir / "exported")],
        input="uci\nposition startpos\ngo depth 4\nquit\n",
        text=True,
        capture_output=True,
        check=True,
    )
    assert "bestmove " in proc.stdout, proc.stdout + proc.stderr
    print("[PASS] 3-phase train + crash resume + C1 export + live io-chess search")


def main() -> None:
    test_arch_param_counts()
    test_losses_and_score_only_invariance()
    test_wandb_artifact_pruning()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        test_binpack_loader_mix_and_resume(tmp)
        test_train_resume_and_export(tmp)
    print("\nALL PIPELINE TESTS PASSED.")


if __name__ == "__main__":
    main()
