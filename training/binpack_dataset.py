"""
@file binpack_dataset.py
@brief Python ctypes wrapper around training/cpp_loader/libbinpack_loader.{so,dylib}.

Yields bitpacked batches (~650 B/pos) ready for GPU unpacking via
model.unpack_compact_batch_gpu(), with double-buffered background prefetch
and serializable cursor state for crash-safe Colab/W&B resume.
"""

from __future__ import annotations

import ctypes
import queue
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch


def _find_loader_lib() -> Path:
    here = Path(__file__).resolve().parent / "cpp_loader"
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = here / f"libbinpack_loader{ext}"
    if not lib_path.exists():
        raise FileNotFoundError(
            f"C++ binpack loader library not found at {lib_path}. "
            "Build it with: bash training/cpp_loader/build_loader.sh"
        )
    return lib_path


def _load_cdll() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_find_loader_lib()))
    lib.loader_create.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_int,
    ]
    lib.loader_create.restype = ctypes.c_void_p

    lib.loader_destroy.argtypes = [ctypes.c_void_p]
    lib.loader_destroy.restype = None

    lib.loader_next_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.loader_next_batch.restype = ctypes.c_int

    lib.loader_get_state.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    lib.loader_get_state.restype = ctypes.c_int

    lib.loader_set_state.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.loader_set_state.restype = ctypes.c_int

    lib.loader_inspect_file.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.loader_inspect_file.restype = ctypes.c_int

    lib.loader_featurize_fens.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.loader_featurize_fens.restype = ctypes.c_int

    lib.loader_write_test_binpack.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.loader_write_test_binpack.restype = ctypes.c_int
    return lib


@dataclass
class BinpackSource:
    files: Sequence[str]
    weight: float = 1.0
    source_id: int = 0
    force_score_only: bool = False


class BinpackBatchLoader:
    """Streams mixed, reservoir-shuffled, compactly bitpacked training batches."""

    def __init__(
        self,
        sources: Sequence[BinpackSource],
        batch_size: int = 8192,
        shuffle_buffer_size: int = 1_000_000,
        num_threads: int = 4,
        min_ply: int = 8,
        max_abs_score: int = 30000,
        tactical_keep_prob: float = 0.25,
        quiet_only: Optional[bool] = None,
        skip_in_check: bool = True,
        random_skip_prob: float = 0.5,
        val_mod: int = 500,
        is_val_split: bool = False,
        seed: int = 42,
        loop: bool = True,
        pin_memory: bool = False,
        prefetch: int = 2,
    ):
        self._lib = _load_cdll()
        self.batch_size = int(batch_size)
        self.pin_memory = bool(pin_memory and torch.cuda.is_available())
        self.prefetch = max(0, int(prefetch))
        self._closed = False

        n = len(sources)
        c_files = (ctypes.c_char_p * n)()
        c_weights = (ctypes.c_double * n)()
        c_ids = (ctypes.c_uint8 * n)()
        c_so = (ctypes.c_uint8 * n)()
        for i, src in enumerate(sources):
            c_files[i] = ",".join(str(p) for p in src.files).encode("utf-8")
            c_weights[i] = float(src.weight)
            c_ids[i] = int(src.source_id) & 0xFF
            c_so[i] = 1 if src.force_score_only else 0

        eff_tac_prob = float(tactical_keep_prob)
        if quiet_only is not None:
            eff_tac_prob = 0.0 if quiet_only else 1.0

        self._handle = self._lib.loader_create(
            n,
            c_files,
            c_weights,
            c_ids,
            c_so,
            int(shuffle_buffer_size),
            int(num_threads),
            int(min_ply),
            int(max_abs_score),
            eff_tac_prob,
            1 if skip_in_check else 0,
            float(random_skip_prob),
            int(val_mod),
            1 if is_val_split else 0,
            int(seed),
            1 if loop else 0,
        )
        if not self._handle:
            raise RuntimeError("Failed to initialize C++ BinpackMultiLoader")

        self._queue: Optional[queue.Queue] = None
        self._stop_evt: Optional[threading.Event] = None
        self._worker: Optional[threading.Thread] = None

    def _alloc_batch_dict(self) -> Dict[str, torch.Tensor]:
        B = self.batch_size
        kw = {"pin_memory": True} if self.pin_memory else {}
        return {
            "branch_bits": torch.empty((B, 12, 5), dtype=torch.int64, **kw),
            "bypass_bits": torch.empty((B, 10), dtype=torch.int64, **kw),
            "king_sqs": torch.empty((B, 3), dtype=torch.uint8, **kw),
            "globals": torch.empty((B, 21), dtype=torch.float32, **kw),
            "base_weights": torch.empty((B, 4), dtype=torch.float32, **kw),
            "top2_weights": torch.empty((B, 4), dtype=torch.float32, **kw),
            "score_cp": torch.empty((B,), dtype=torch.int16, **kw),
            "result": torch.empty((B,), dtype=torch.int8, **kw),
            "ply": torch.empty((B,), dtype=torch.uint16, **kw),
            "source_id": torch.empty((B,), dtype=torch.uint8, **kw),
            "is_score_only": torch.empty((B,), dtype=torch.uint8, **kw),
        }

    def _fill_batch(self) -> Optional[Dict[str, torch.Tensor]]:
        if self._closed or not self._handle:
            return None
        batch = self._alloc_batch_dict()
        n = self._lib.loader_next_batch(
            self._handle,
            self.batch_size,
            batch["branch_bits"].numpy().ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            batch["bypass_bits"].numpy().ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            batch["king_sqs"].numpy().ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            batch["globals"].numpy().ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            batch["base_weights"].numpy().ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            batch["top2_weights"].numpy().ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            batch["score_cp"].numpy().ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            batch["result"].numpy().ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            batch["ply"].numpy().ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            batch["source_id"].numpy().ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            batch["is_score_only"].numpy().ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if n <= 0:
            return None
        if n < self.batch_size:
            batch = {k: v[:n].contiguous() for k, v in batch.items()}
        return batch

    def start_prefetch(self) -> None:
        if self.prefetch <= 0 or self._worker is not None:
            return
        self._stop_evt = threading.Event()
        self._queue = queue.Queue(maxsize=self.prefetch)

        def _run():
            assert self._stop_evt is not None and self._queue is not None
            while not self._stop_evt.is_set():
                b = self._fill_batch()
                if b is None:
                    self._queue.put(None)
                    return
                while not self._stop_evt.is_set():
                    try:
                        self._queue.put(b, timeout=0.1)
                        break
                    except queue.Full:
                        continue

        self._worker = threading.Thread(target=_run, daemon=True)
        self._worker.start()

    def stop_prefetch(self) -> None:
        if self._stop_evt is not None:
            self._stop_evt.set()
        if self._worker is not None:
            self._worker.join(timeout=2.0)
        self._worker = None
        self._queue = None
        self._stop_evt = None

    def next_batch(self) -> Optional[Dict[str, torch.Tensor]]:
        if self.prefetch > 0:
            if self._worker is None:
                self.start_prefetch()
            assert self._queue is not None
            return self._queue.get()
        return self._fill_batch()

    def get_state(self) -> str:
        # Pause background prefetch so cursor reflects exact state.
        was_prefetching = self._worker is not None
        if was_prefetching:
            self.stop_prefetch()
        buf = ctypes.create_string_buffer(65536)
        rc = self._lib.loader_get_state(self._handle, buf, len(buf))
        if rc < 0:
            raise RuntimeError(f"loader_get_state failed with rc={rc}")
        return buf.value.decode("utf-8")

    def set_state(self, state_json: str) -> None:
        self.stop_prefetch()
        rc = self._lib.loader_set_state(self._handle, state_json.encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"loader_set_state failed with rc={rc}")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.stop_prefetch()
        if self._handle:
            self._lib.loader_destroy(self._handle)
            self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def build_fixed_val_set(
    sources: Sequence[BinpackSource],
    num_positions: int,
    chunk_size: int = 8192,
    num_threads: int = 4,
    max_abs_score: int = 30000,
    tactical_keep_prob: float = 0.25,
    val_mod: int = 500,
    seed: int = 9999,
) -> Dict[str, torch.Tensor]:
    """Load a fixed held-out validation buffer into host RAM once at startup."""
    loader = BinpackBatchLoader(
        sources=sources,
        batch_size=chunk_size,
        shuffle_buffer_size=min(200_000, max(chunk_size, num_positions)),
        num_threads=num_threads,
        max_abs_score=max_abs_score,
        tactical_keep_prob=tactical_keep_prob,
        random_skip_prob=0.0,
        val_mod=val_mod,
        is_val_split=(val_mod > 1),
        seed=seed,
        loop=False,
        pin_memory=False,
        prefetch=0,
    )
    chunks: List[Dict[str, torch.Tensor]] = []
    total = 0
    try:
        while total < num_positions:
            b = loader.next_batch()
            if b is None:
                break
            need = num_positions - total
            if b["score_cp"].size(0) > need:
                b = {k: v[:need].contiguous() for k, v in b.items()}
            chunks.append(b)
            total += b["score_cp"].size(0)
    finally:
        loader.close()

    if not chunks:
        raise RuntimeError(
            "Validation split returned 0 positions. Lower --val-mod or pass --val-binpack."
        )
    keys = list(chunks[0].keys())
    return {k: torch.cat([c[k] for c in chunks], dim=0) for k in keys}


def inspect_binpack_file(path: str, max_entries: int = 200) -> str:
    lib = _load_cdll()
    buf = ctypes.create_string_buffer(65536)
    lib.loader_inspect_file(str(path).encode("utf-8"), int(max_entries), buf, len(buf))
    return buf.value.decode("utf-8", errors="replace")


def featurize_fens(fens: Sequence[str]) -> Dict[str, torch.Tensor]:
    """Extract compact features + exact C++ top-2 routing weights for a list of FENs."""
    n = len(fens)
    if n == 0:
        raise ValueError("fens must be non-empty")
    lib = _load_cdll()
    branch_bits = torch.empty((n, 12, 5), dtype=torch.int64)
    bypass_bits = torch.empty((n, 10), dtype=torch.int64)
    king_sqs = torch.empty((n, 3), dtype=torch.uint8)
    globals_f32 = torch.empty((n, 21), dtype=torch.float32)
    top2_weights = torch.empty((n, 4), dtype=torch.float32)
    payload = "\n".join(fens).encode("utf-8")
    got = lib.loader_featurize_fens(
        payload,
        n,
        branch_bits.numpy().ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        bypass_bits.numpy().ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        king_sqs.numpy().ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        globals_f32.numpy().ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        top2_weights.numpy().ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if got != n:
        raise RuntimeError(f"loader_featurize_fens expected {n} positions, got {got}")
    return {
        "branch_bits": branch_bits,
        "bypass_bits": bypass_bits,
        "king_sqs": king_sqs,
        "globals": globals_f32,
        "top2_weights": top2_weights,
    }


def write_test_binpack(
    path: str, num_games: int, game_plies: int, is_searchtree: bool, seed: int = 42
) -> None:
    lib = _load_cdll()
    rc = lib.loader_write_test_binpack(
        str(path).encode("utf-8"),
        int(num_games),
        int(game_plies),
        1 if is_searchtree else 0,
        int(seed),
    )
    if rc != 0:
        raise RuntimeError(f"loader_write_test_binpack failed for {path}")
