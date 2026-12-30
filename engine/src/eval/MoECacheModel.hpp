/**
 * @file MoECacheModel.hpp
 * @brief Factorized Mixture of Experts (MoE) neural network architecture and
 * inference components.
 * @ingroup engine
 *
 * This file implements the core inference structures for the natively-compiled
 * Factorized MoE network used for position evaluation. The architecture
 * processes a custom 12-branch spatial feature set extracted via
 * `FactorizedFeatureExtractor`, applies a mixer layer, routes the evaluation to
 * specialized expert networks, and computes the final Win/Draw/Loss
 * probabilities.
 *
 * ## Architecture Overview
 * - **Branches**: 12 independent 3x3 convolutional feature branches (e.g.,
 * White Pawns, Black Knights, etc.).
 * - **Mixer**: A fully-connected layer that combines the outputs of all 12
 * branches and global features.
 * - **Router**: A shallow network that selects the most appropriate "Expert"
 * sub-networks for the given position (e.g., Endgame vs Opening).
 * - **Experts**: Specialized fully-connected networks (Bottleneck -> Hidden ->
 * WDL Output).
 *
 * ## Double Accumulator (Incremental Inference)
 * For maximum performance, this file uses a double accumulator pattern
 * (`MoEDoubleAccumulator`):
 * 1. **Base Accumulator**: Stores the state of the network for the current
 * position.
 * 2. **Dirty Accumulator**: When a move is made, instead of running the entire
 * network, we only compute the delta (difference) for the specific pieces that
 * moved or were captured (`dirty_branches`). This reduces the evaluation time
 * from ~20 microseconds (full forward pass) to <1 microsecond (incremental
 * update).
 *
 * @note This file contains both engine evaluation structures
 * (`MoEDoubleAccumulator`) and full-batch multi-threaded evaluation structures
 * (`SharedMoEWeights::forward`) which are strictly retained for the standalone
 * benchmark tools in `src/tools/`.
 */
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__SSE__)
#include <xmmintrin.h>
#endif
#if defined(__SSE3__)
#include <pmmintrin.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

#if defined(__ARM_NEON) && defined(__aarch64__) &&                             \
    defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) &&                           \
    defined(__ARM_FEATURE_FP16_FML)
#define IO_CHESS_HAS_NEON_FP16 1
#else
#define IO_CHESS_HAS_NEON_FP16 0
#endif

#if defined(__AVX2__) && defined(__F16C__)
#define IO_CHESS_HAS_AVX2_F16C 1
#else
#define IO_CHESS_HAS_AVX2_F16C 0
#endif

#define IO_CHESS_HAS_HYBRID_FP16                                               \
  (IO_CHESS_HAS_NEON_FP16 || IO_CHESS_HAS_AVX2_F16C)

#include <chess.hpp>

#include "FactorizedFeatureExtractor.hpp"

using namespace chess;
using Clock = std::chrono::high_resolution_clock;

static constexpr int kDefaultBranchDim = 16;
static constexpr int kDefaultMixerOut = 64;
static constexpr int kDefaultBypass = 12;
static constexpr int kDefaultGlobals = 21;
static constexpr int kDefaultExperts = 4;
static constexpr int kDefaultExpertBottleneck = 32;
static constexpr int kDefaultExpertHidden = 128;

static constexpr int NET_BRANCH_DIM = 16;
static constexpr int NET_MIXER_OUT = 64;
static constexpr int NET_BYPASS = 12;
static constexpr int NET_GLOBALS = 21;
static constexpr int NET_EXPERTS = 4;
static constexpr int NET_EXPERT_BOTTLENECK = 32;
static constexpr int NET_EXPERT_HIDDEN = 128;

// FactorizedInput currently exposes 12 bypass planes and 32 global scalars.
static constexpr int kInputBypassPlanes = 12;
static constexpr int kInputGlobals = 32;

// Upper bounds for runtime-configurable dimensions while keeping static aligned
// storage in the hot path.
static constexpr int kMaxBranchDim = NET_BRANCH_DIM;
static constexpr int kMaxBranchMid = 32;
static constexpr int kMaxMixerOut = NET_MIXER_OUT;
static constexpr int kMaxBypass = NET_BYPASS;
static constexpr int kMaxGlobals = NET_GLOBALS;
static constexpr int kMaxExperts = NET_EXPERTS;
static constexpr int kMaxExpertBottleneck = NET_EXPERT_BOTTLENECK;
static constexpr int kMaxExpertHidden = NET_EXPERT_HIDDEN;
static constexpr int kMaxExpertHidden2 = 64;
static constexpr int kMixerOcTile = 8;
static constexpr float kGlobalProjDeadband = 3e-3f;
static constexpr float kBottleneckDeadband = 4e-3f;

#if defined(__clang__)
#define FORCE_VECTORIZE                                                        \
  _Pragma("clang loop vectorize(enable) interleave(enable)")
#elif defined(__GNUC__) || defined(__GNUG__)
#define FORCE_VECTORIZE _Pragma("GCC ivdep")
#else
#define FORCE_VECTORIZE
#endif

#if defined(_MSC_VER)
#define HOT_RESTRICT __restrict
#else
#define HOT_RESTRICT __restrict__
#endif

static inline double us(Clock::time_point a, Clock::time_point b) {
  return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(b - a)
             .count() /
         1000.0;
}

#if defined(IO_PROFILE_EVAL)
using ProfileTimePoint = Clock::time_point;
static inline ProfileTimePoint profile_now() { return Clock::now(); }
static inline double profile_us(ProfileTimePoint a, ProfileTimePoint b) {
  return us(a, b);
}
#else
struct ProfileTimePoint {};
static inline ProfileTimePoint profile_now() { return {}; }
static inline double profile_us(ProfileTimePoint, ProfileTimePoint) {
  return 0.0;
}
#endif

#include "PersistentThreadPool.hpp"

/**
 * @brief Determines if a specific branch corresponds to a slider piece type
 * (Bishop, Rook, Queen).
 * @param branch_idx The index of the branch (0-11).
 * @return True if the branch represents a slider piece, false otherwise.
 */
static inline bool is_slider_branch_rich(int branch_idx) {
  switch (branch_idx) {
  case 2:
  case 3:
  case 4:
  case 8:
  case 9:
  case 10:
    return true;
  default:
    return false;
  }
}

/**
 * @brief Returns the number of active input feature channels for a given
 * branch.
 * @param branch_idx The index of the branch.
 * @return 5 channels for sliders (includes X-ray features), 4 channels for
 * non-sliders.
 */
static inline int active_channels_for_branch(int branch_idx) {
  // Rich feature policy:
  // - Sliders (B/R/Q): 5 planes (includes X-ray)
  // - Knights: 4 planes
  // - Pawns/Kings: 4 planes
  if (is_slider_branch_rich(branch_idx))
    return 5;
  return 4;
}

/**
 * @brief Checks if a slider piece type (Bishop, Rook, Queen) has become
 * "dirty".
 *
 * A slider is dirty if any piece of that type moved, or if the board occupancy
 * changed in a way that intersects with any of the slider's rays (blocking or
 * unblocking its attack path).
 *
 * @param board The new board state.
 * @param old_board The previous board state.
 * @param side The color of the slider pieces to check.
 * @param pt The piece type (BISHOP, ROOK, or QUEEN).
 * @return True if the slider's features need to be recomputed, false otherwise.
 */
static bool is_slider_dirty(const Board &board, const Board &old_board,
                            Color side, PieceType pt) {
  Bitboard current_sliders = board.pieces(pt, side);
  Bitboard old_sliders = old_board.pieces(pt, side);
  if (current_sliders != old_sliders)
    return true;

  Bitboard changed_occupancy = board.occ() ^ old_board.occ();
  if (!changed_occupancy)
    return false;

  Bitboard sliders_copy = current_sliders;
  while (sliders_copy) {
    Square sq = Square(sliders_copy.pop());
    Bitboard rays = 0;
    if (pt == PieceType::BISHOP || pt == PieceType::QUEEN)
      rays |= attacks::bishop(sq, board.occ());
    if (pt == PieceType::ROOK || pt == PieceType::QUEEN)
      rays |= attacks::rook(sq, board.occ());
    if (rays & changed_occupancy)
      return true;
  }
  return false;
}

/**
 * @brief Marks a specific piece type for a specific color as "dirty" in the
 * dirty mask.
 * @param m The 12-element boolean array mapping to the 12 spatial branches.
 * @param s The color of the piece.
 * @param pt The type of the piece.
 */
static void mark_head(std::array<uint8_t, 12> &m, Color s, PieceType pt) {
  int b = (s == Color::WHITE) ? 0 : 6;
  int i = -1;
  if (pt == PieceType::PAWN)
    i = b;
  else if (pt == PieceType::KNIGHT)
    i = b + 1;
  else if (pt == PieceType::BISHOP)
    i = b + 2;
  else if (pt == PieceType::ROOK)
    i = b + 3;
  else if (pt == PieceType::QUEEN)
    i = b + 4;
  else if (pt == PieceType::KING)
    i = b + 5;
  if (i >= 0)
    m[(size_t)i] = 1;
}

/**
 * @brief Analyzes a chess move to determine exactly which of the 12 spatial
 * branches need recomputing.
 *
 * This is the core of the incremental update logic. It prevents full network
 * re-evaluations by figuring out which specific piece types (e.g., White Pawns,
 * Black Knights) had their board representation changed by the move, including
 * complex cases like discoveries, castling, and en passant.
 *
 * @param old_board The board state before the move.
 * @param new_board The board state after the move.
 * @param mv The move that was just played.
 * @return An array of 12 bytes acting as boolean flags (1 = dirty, 0 = clean)
 * for each branch.
 */
[[maybe_unused]] static std::array<uint8_t, 12>
build_dirty_mask(const Board &old_board, const Board &new_board,
                 const Move &mv) {
  std::array<uint8_t, 12> m{};
  Color mover = old_board.sideToMove();
  Color enemy = ~mover;

  Piece p = old_board.at(mv.from());
  if (p == Piece::NONE) {
    m.fill(1);
    return m;
  }

  mark_head(m, mover, p.type());
  if (mv.typeOf() == Move::PROMOTION)
    mark_head(m, mover, mv.promotionType());
  if (mv.typeOf() == Move::CASTLING)
    mark_head(m, mover, PieceType::ROOK);

  Square cs = Square::NO_SQ;
  Piece cap = Piece::NONE;
  if (mv.typeOf() == Move::ENPASSANT) {
    cs = mv.to().ep_square();
    cap = Piece(PieceType::PAWN, enemy);
  } else if (old_board.isCapture(mv)) {
    cs = mv.to();
    cap = old_board.at(mv.to());
  }
  if (cap != Piece::NONE)
    mark_head(m, enemy, cap.type());

  auto king_touch = [](Square sq, Square k) {
    if (sq == Square::NO_SQ || k == Square::NO_SQ)
      return true;
    return static_cast<bool>((attacks::king(k) | Bitboard(1ULL << k.index())) &
                             Bitboard(1ULL << sq.index()));
  };

  Square wk = old_board.kingSq(Color::WHITE);
  Square bk = old_board.kingSq(Color::BLACK);
  if (king_touch(mv.from(), wk) || king_touch(mv.to(), wk) ||
      king_touch(cs, wk) || p.type() == PieceType::KING) {
    mark_head(m, Color::WHITE, PieceType::KING);
  }
  if (king_touch(mv.from(), bk) || king_touch(mv.to(), bk) ||
      king_touch(cs, bk) || p.type() == PieceType::KING) {
    mark_head(m, Color::BLACK, PieceType::KING);
  }

  // Tight slider invalidation: mark only if slider moved/captured or ray
  // changed.
  for (auto side : {Color::WHITE, Color::BLACK}) {
    if (is_slider_dirty(new_board, old_board, side, PieceType::BISHOP))
      mark_head(m, side, PieceType::BISHOP);
    if (is_slider_dirty(new_board, old_board, side, PieceType::ROOK))
      mark_head(m, side, PieceType::ROOK);
    if (is_slider_dirty(new_board, old_board, side, PieceType::QUEEN))
      mark_head(m, side, PieceType::QUEEN);
  }

  return m;
}

/**
 * @brief Precomputed 256-entry LUT mapping each byte to 8 unit floats (0.0f
 * / 1.0f).
 */
struct ByteToFloatsLut {
  alignas(64) float rows[256][8];
  constexpr ByteToFloatsLut() : rows{} {
    for (int b = 0; b < 256; ++b) {
      for (int k = 0; k < 8; ++k) {
        rows[b][k] = ((b >> k) & 1) ? 1.0f : 0.0f;
      }
    }
  }
};
inline constexpr ByteToFloatsLut kByteToFloats{};

static inline void unpack_bitboard_to_floats(uint64_t bb,
                                             float *HOT_RESTRICT dst) {
  for (int r = 0; r < 8; ++r) {
    const uint8_t byte = static_cast<uint8_t>((bb >> (r * 8)) & 0xFFu);
    std::memcpy(dst + (size_t)r * 8, kByteToFloats.rows[byte],
                8 * sizeof(float));
  }
}

static inline void unpack_bitboard_delta(uint64_t cur_bb, uint64_t prev_bb,
                                         float *HOT_RESTRICT dst) {
  const uint64_t added = cur_bb & ~prev_bb;
  const uint64_t removed = prev_bb & ~cur_bb;
  for (int r = 0; r < 8; ++r) {
    const uint8_t ab = static_cast<uint8_t>((added >> (r * 8)) & 0xFFu);
    const uint8_t rb = static_cast<uint8_t>((removed >> (r * 8)) & 0xFFu);
    const float *ap = kByteToFloats.rows[ab];
    const float *rp = kByteToFloats.rows[rb];
    float *dp = dst + (size_t)r * 8;
#if defined(__ARM_NEON)
    vst1q_f32(dp + 0, vsubq_f32(vld1q_f32(ap + 0), vld1q_f32(rp + 0)));
    vst1q_f32(dp + 4, vsubq_f32(vld1q_f32(ap + 4), vld1q_f32(rp + 4)));
#elif defined(__AVX2__)
    _mm256_store_ps(dp, _mm256_sub_ps(_mm256_load_ps(ap), _mm256_load_ps(rp)));
#else
    for (int c = 0; c < 8; ++c)
      dp[c] = ap[c] - rp[c];
#endif
  }
}

/**
 * @brief Performs a fast byte-level comparison to see if two spatial branch
 * inputs are identical.
 * @param a The old factorized input.
 * @param b The new factorized input.
 * @param branch_idx The index of the branch to check.
 * @return True if the inputs differ, false if they are identical.
 */
static inline bool branch_planes_changed(const FactorizedInput &a,
                                         const FactorizedInput &b,
                                         int branch_idx) {
  const int ch = active_channels_for_branch(branch_idx);
  const size_t bytes = (size_t)ch * 64 * sizeof(float);
  return std::memcmp(&a.branches[branch_idx][0][0],
                     &b.branches[branch_idx][0][0], bytes) != 0;
}

/**
 * @brief SIMD-optimized fused multiply-add (FMA) for adding a scaled vector to
 * a destination vector. dst[i] += src[i] * scale
 * @param dst The accumulator array.
 * @param src The source array to scale and add.
 * @param scale The scalar multiplier.
 * @param n Number of elements.
 */
static inline void simd_add_scaled(float *HOT_RESTRICT dst,
                                   const float *HOT_RESTRICT src, float scale,
                                   int n) {
  FORCE_VECTORIZE
  for (int i = 0; i < n; ++i)
    dst[i] += src[i] * scale;
}

/**
 * @brief Hints the compiler that a pointer is aligned to a 32-byte boundary
 * (for AVX operations).
 */
template <typename T> static inline T *assume_aligned_32(T *ptr) {
#if defined(__clang__) || defined(__GNUC__)
  return static_cast<T *>(__builtin_assume_aligned(ptr, 32));
#else
  return ptr;
#endif
}

template <typename T> static inline const T *assume_aligned_32(const T *ptr) {
#if defined(__clang__) || defined(__GNUC__)
  return static_cast<const T *>(__builtin_assume_aligned(ptr, 32));
#else
  return ptr;
#endif
}

/**
 * @brief Computes a full 3x3 2D convolution for a single input channel and
 * accumulates it into `out_plane`.
 *
 * This avoids boundary checks by breaking the 8x8 chessboard into regions
 * (Center, North/South edges, Corners).
 *
 * @param out_plane The destination 64-element array.
 * @param in_plane The source 64-element array representing the spatial
 * features.
 * @param wk A 9-element array representing the 3x3 convolution weights.
 */
static inline void conv3x3_accumulate_plane(float *HOT_RESTRICT out_plane,
                                            const float *HOT_RESTRICT in_plane,
                                            const float *HOT_RESTRICT wk) {
  // Center (64 contiguous cells)
  const float wC = wk[4];
  FORCE_VECTORIZE
  for (int sq = 0; sq < 64; ++sq)
    out_plane[sq] += in_plane[sq] * wC;

  // North/South as contiguous 1-D slices to avoid short-tail paths.
  const float wN = wk[1];
  FORCE_VECTORIZE
  for (int sq = 8; sq < 64; ++sq)
    out_plane[sq] += in_plane[sq - 8] * wN;

  const float wS = wk[7];
  FORCE_VECTORIZE
  for (int sq = 0; sq < 56; ++sq)
    out_plane[sq] += in_plane[sq + 8] * wS;

  const float wNW = wk[0];
  for (int r = 1; r < 8; ++r) {
    FORCE_VECTORIZE
    for (int c = 1; c < 8; ++c)
      out_plane[r * 8 + c] += in_plane[(r - 1) * 8 + (c - 1)] * wNW;
  }

  const float wNE = wk[2];
  for (int r = 1; r < 8; ++r) {
    FORCE_VECTORIZE
    for (int c = 0; c < 7; ++c)
      out_plane[r * 8 + c] += in_plane[(r - 1) * 8 + (c + 1)] * wNE;
  }

  const float wW = wk[3];
  for (int r = 0; r < 8; ++r) {
    FORCE_VECTORIZE
    for (int c = 1; c < 8; ++c)
      out_plane[r * 8 + c] += in_plane[r * 8 + (c - 1)] * wW;
  }

  const float wE = wk[5];
  for (int r = 0; r < 8; ++r) {
    FORCE_VECTORIZE
    for (int c = 0; c < 7; ++c)
      out_plane[r * 8 + c] += in_plane[r * 8 + (c + 1)] * wE;
  }

  const float wSW = wk[6];
  for (int r = 0; r < 7; ++r) {
    FORCE_VECTORIZE
    for (int c = 1; c < 8; ++c)
      out_plane[r * 8 + c] += in_plane[(r + 1) * 8 + (c - 1)] * wSW;
  }

  const float wSE = wk[8];
  for (int r = 0; r < 7; ++r) {
    FORCE_VECTORIZE
    for (int c = 0; c < 7; ++c)
      out_plane[r * 8 + c] += in_plane[(r + 1) * 8 + (c + 1)] * wSE;
  }
}

/**
 * @brief Computes a 3x3 convolution across multiple input channels (`ic`) to
 * produce a single output channel, followed by ReLU.
 * @param in The flattened input tensor [ic][64].
 * @param w The flattened weights [ic][9].
 * @param b The bias scalar.
 * @param out The destination 64-element array for the output channel.
 * @param ic Number of input channels.
 */
static inline void conv3x3_single_out_relu(const float *HOT_RESTRICT in,
                                           const float *HOT_RESTRICT w, float b,
                                           float *HOT_RESTRICT out, int ic,
                                           uint32_t activePlaneMask = ~0u) {
  FORCE_VECTORIZE
  for (int sq = 0; sq < 64; ++sq)
    out[sq] = b;

  for (int i = 0; i < ic; ++i) {
    if ((activePlaneMask & (1u << i)) == 0u)
      continue;
    const float *wk = &w[(size_t)i * 9];
    const float *in_plane = &in[(size_t)i * 64];
    conv3x3_accumulate_plane(out, in_plane, wk);
  }

  FORCE_VECTORIZE
  for (int sq = 0; sq < 64; ++sq)
    out[sq] = std::max(0.0f, out[sq]);
}

/**
 * @brief Computes a full 3x3 convolution from `ic` input channels to `oc`
 * output channels, followed by ReLU.
 * @param in Flattened input tensor [ic][64].
 * @param w Flattened weights [oc][ic][9].
 * @param b Flattened biases [oc].
 * @param out Flattened output tensor [oc][64].
 * @param ic Number of input channels.
 * @param oc Number of output channels.
 */
static void conv3x3_relu(const float *HOT_RESTRICT in,
                         const float *HOT_RESTRICT w,
                         const float *HOT_RESTRICT b, float *HOT_RESTRICT out,
                         int ic, int oc, uint32_t activePlaneMask = ~0u) {
  const float *aligned_in = assume_aligned_32(in);
  const float *aligned_w = assume_aligned_32(w);
  const float *aligned_b = assume_aligned_32(b);
  float *aligned_out = assume_aligned_32(out);

  for (int o = 0; o < oc; ++o) {
    float *out_plane = &aligned_out[(size_t)o * 64];
    conv3x3_single_out_relu(aligned_in, &aligned_w[(size_t)o * ic * 9],
                            aligned_b[o], out_plane, ic, activePlaneMask);
  }
}

static inline void conv3x3_relu_bd16_dispatch(const float *HOT_RESTRICT in,
                                              const float *HOT_RESTRICT w,
                                              const float *HOT_RESTRICT b,
                                              float *HOT_RESTRICT out, int ic,
                                              int oc = 16) {
  conv3x3_relu(in, w, b, out, ic, oc);
}

#if defined(__wasm_simd128__)
static inline v128_t wasm_fma_n_f32(v128_t acc, v128_t x, float w) {
  return wasm_f32x4_add(acc, wasm_f32x4_mul(x, wasm_f32x4_splat(w)));
}

static inline void conv3x3_row_accumulate_4oc_l0_shifted_wasm(
    const float *w0, const float *w1, const float *w2, const float *w3,
    v128_t v_l0, v128_t v_l1, v128_t v_row_0, v128_t v_row_1, v128_t v_r0,
    v128_t v_r1, v128_t &a00, v128_t &a01, v128_t &a10, v128_t &a11,
    v128_t &a20, v128_t &a21, v128_t &a30, v128_t &a31, int kr) {
  const int base = kr * 3;
  const float wl00 = w0[base + 0], wc00 = w0[base + 1], wr00 = w0[base + 2];
  const float wl10 = w1[base + 0], wc10 = w1[base + 1], wr10 = w1[base + 2];
  const float wl20 = w2[base + 0], wc20 = w2[base + 1], wr20 = w2[base + 2];
  const float wl30 = w3[base + 0], wc30 = w3[base + 1], wr30 = w3[base + 2];

  a00 = wasm_fma_n_f32(a00, v_l0, wl00);
  a01 = wasm_fma_n_f32(a01, v_l1, wl00);
  a00 = wasm_fma_n_f32(a00, v_row_0, wc00);
  a01 = wasm_fma_n_f32(a01, v_row_1, wc00);
  a00 = wasm_fma_n_f32(a00, v_r0, wr00);
  a01 = wasm_fma_n_f32(a01, v_r1, wr00);

  a10 = wasm_fma_n_f32(a10, v_l0, wl10);
  a11 = wasm_fma_n_f32(a11, v_l1, wl10);
  a10 = wasm_fma_n_f32(a10, v_row_0, wc10);
  a11 = wasm_fma_n_f32(a11, v_row_1, wc10);
  a10 = wasm_fma_n_f32(a10, v_r0, wr10);
  a11 = wasm_fma_n_f32(a11, v_r1, wr10);

  a20 = wasm_fma_n_f32(a20, v_l0, wl20);
  a21 = wasm_fma_n_f32(a21, v_l1, wl20);
  a20 = wasm_fma_n_f32(a20, v_row_0, wc20);
  a21 = wasm_fma_n_f32(a21, v_row_1, wc20);
  a20 = wasm_fma_n_f32(a20, v_r0, wr20);
  a21 = wasm_fma_n_f32(a21, v_r1, wr20);

  a30 = wasm_fma_n_f32(a30, v_l0, wl30);
  a31 = wasm_fma_n_f32(a31, v_l1, wl30);
  a30 = wasm_fma_n_f32(a30, v_row_0, wc30);
  a31 = wasm_fma_n_f32(a31, v_row_1, wc30);
  a30 = wasm_fma_n_f32(a30, v_r0, wr30);
  a31 = wasm_fma_n_f32(a31, v_r1, wr30);
}

static inline void conv3x3_relu_bd16_wasm(const float *in, const float *w,
                                          const float *b, float *out,
                                          int ic_total,
                                          uint32_t activePlaneMask = ~0u,
                                          int oc_total = 16) {
  const v128_t vzero = wasm_f32x4_splat(0.0f);
  struct ShiftedRow {
    v128_t l0, l1, c0, c1, r0, r1;
  };
  ShiftedRow shifted[5][8];
  int activeIcs[5];
  int activeCount = 0;

  for (int ic = 0; ic < ic_total; ++ic) {
    if ((activePlaneMask & (1u << ic)) == 0u)
      continue;
    activeIcs[activeCount] = ic;
    const float *in_plane = &in[(size_t)ic * 64];
    for (int r = 0; r < 8; ++r) {
      const float *rowPtr = &in_plane[(size_t)r * 8];
      const v128_t c0 = wasm_v128_load(rowPtr);
      const v128_t c1 = wasm_v128_load(rowPtr + 4);
      shifted[activeCount][r].c0 = c0;
      shifted[activeCount][r].c1 = c1;
      shifted[activeCount][r].l0 = wasm_i32x4_shuffle(vzero, c0, 3, 4, 5, 6);
      shifted[activeCount][r].l1 = wasm_i32x4_shuffle(c0, c1, 3, 4, 5, 6);
      shifted[activeCount][r].r0 = wasm_i32x4_shuffle(c0, c1, 1, 2, 3, 4);
      shifted[activeCount][r].r1 = wasm_i32x4_shuffle(c1, vzero, 1, 2, 3, 4);
    }
    ++activeCount;
  }

  if (activeCount == 0) {
    for (int oc = 0; oc < oc_total; ++oc) {
      const v128_t v = wasm_f32x4_splat(std::max(0.0f, b[oc]));
      float *outPlane = &out[(size_t)oc * 64];
      for (int sq = 0; sq < 64; sq += 4)
        wasm_v128_store(&outPlane[sq], v);
    }
    return;
  }

  for (int oc = 0; oc < oc_total; oc += 4) {
    for (int r = 0; r < 8; ++r) {
      v128_t a00 = wasm_f32x4_splat(b[oc + 0]), a01 = a00;
      v128_t a10 = wasm_f32x4_splat(b[oc + 1]), a11 = a10;
      v128_t a20 = wasm_f32x4_splat(b[oc + 2]), a21 = a20;
      v128_t a30 = wasm_f32x4_splat(b[oc + 3]), a31 = a30;

      for (int k = 0; k < activeCount; ++k) {
        const int ic = activeIcs[k];
        const float *w0 = &w[((size_t)(oc + 0) * ic_total + (size_t)ic) * 9];
        const float *w1 = &w[((size_t)(oc + 1) * ic_total + (size_t)ic) * 9];
        const float *w2 = &w[((size_t)(oc + 2) * ic_total + (size_t)ic) * 9];
        const float *w3 = &w[((size_t)(oc + 3) * ic_total + (size_t)ic) * 9];

        if (r > 0) {
          const auto &sr = shifted[k][r - 1];
          conv3x3_row_accumulate_4oc_l0_shifted_wasm(
              w0, w1, w2, w3, sr.l0, sr.l1, sr.c0, sr.c1, sr.r0, sr.r1, a00,
              a01, a10, a11, a20, a21, a30, a31, 0);
        }
        {
          const auto &sr = shifted[k][r];
          conv3x3_row_accumulate_4oc_l0_shifted_wasm(
              w0, w1, w2, w3, sr.l0, sr.l1, sr.c0, sr.c1, sr.r0, sr.r1, a00,
              a01, a10, a11, a20, a21, a30, a31, 1);
        }
        if (r < 7) {
          const auto &sr = shifted[k][r + 1];
          conv3x3_row_accumulate_4oc_l0_shifted_wasm(
              w0, w1, w2, w3, sr.l0, sr.l1, sr.c0, sr.c1, sr.r0, sr.r1, a00,
              a01, a10, a11, a20, a21, a30, a31, 2);
        }
      }

      const size_t row_base = (size_t)r * 8;
      wasm_v128_store(&out[(size_t)(oc + 0) * 64 + row_base + 0],
                      wasm_f32x4_pmax(vzero, a00));
      wasm_v128_store(&out[(size_t)(oc + 0) * 64 + row_base + 4],
                      wasm_f32x4_pmax(vzero, a01));
      wasm_v128_store(&out[(size_t)(oc + 1) * 64 + row_base + 0],
                      wasm_f32x4_pmax(vzero, a10));
      wasm_v128_store(&out[(size_t)(oc + 1) * 64 + row_base + 4],
                      wasm_f32x4_pmax(vzero, a11));
      wasm_v128_store(&out[(size_t)(oc + 2) * 64 + row_base + 0],
                      wasm_f32x4_pmax(vzero, a20));
      wasm_v128_store(&out[(size_t)(oc + 2) * 64 + row_base + 4],
                      wasm_f32x4_pmax(vzero, a21));
      wasm_v128_store(&out[(size_t)(oc + 3) * 64 + row_base + 0],
                      wasm_f32x4_pmax(vzero, a30));
      wasm_v128_store(&out[(size_t)(oc + 3) * 64 + row_base + 4],
                      wasm_f32x4_pmax(vzero, a31));
    }
  }
}

static inline void depthwise_conv3x3_relu_wasm(const float *HOT_RESTRICT in,
                                               const float *HOT_RESTRICT w,
                                               const float *HOT_RESTRICT b,
                                               float *HOT_RESTRICT out,
                                               int channels) {
  const v128_t vzero = wasm_f32x4_splat(0.0f);
  struct ShiftedRow {
    v128_t l0, l1, c0, c1, r0, r1;
  };
  for (int c = 0; c < channels; ++c) {
    const float *in_plane = &in[(size_t)c * 64];
    float *out_plane = &out[(size_t)c * 64];
    const float *wk = &w[(size_t)c * 9];
    const v128_t vb = wasm_f32x4_splat(b[c]);

    ShiftedRow rows[8];
    for (int r = 0; r < 8; ++r) {
      const float *rp = &in_plane[(size_t)r * 8];
      const v128_t c0 = wasm_v128_load(rp);
      const v128_t c1 = wasm_v128_load(rp + 4);
      rows[r].c0 = c0;
      rows[r].c1 = c1;
      rows[r].l0 = wasm_i32x4_shuffle(vzero, c0, 3, 4, 5, 6);
      rows[r].l1 = wasm_i32x4_shuffle(c0, c1, 3, 4, 5, 6);
      rows[r].r0 = wasm_i32x4_shuffle(c0, c1, 1, 2, 3, 4);
      rows[r].r1 = wasm_i32x4_shuffle(c1, vzero, 1, 2, 3, 4);
    }

    const float w0 = wk[0], w1 = wk[1], w2 = wk[2];
    const float w3 = wk[3], w4 = wk[4], w5 = wk[5];
    const float w6 = wk[6], w7 = wk[7], w8 = wk[8];

    for (int r = 0; r < 8; ++r) {
      v128_t a0 = vb;
      v128_t a1 = vb;
      if (r > 0) {
        const auto &sr = rows[r - 1];
        a0 = wasm_fma_n_f32(a0, sr.l0, w0);
        a1 = wasm_fma_n_f32(a1, sr.l1, w0);
        a0 = wasm_fma_n_f32(a0, sr.c0, w1);
        a1 = wasm_fma_n_f32(a1, sr.c1, w1);
        a0 = wasm_fma_n_f32(a0, sr.r0, w2);
        a1 = wasm_fma_n_f32(a1, sr.r1, w2);
      }
      {
        const auto &sr = rows[r];
        a0 = wasm_fma_n_f32(a0, sr.l0, w3);
        a1 = wasm_fma_n_f32(a1, sr.l1, w3);
        a0 = wasm_fma_n_f32(a0, sr.c0, w4);
        a1 = wasm_fma_n_f32(a1, sr.c1, w4);
        a0 = wasm_fma_n_f32(a0, sr.r0, w5);
        a1 = wasm_fma_n_f32(a1, sr.r1, w5);
      }
      if (r < 7) {
        const auto &sr = rows[r + 1];
        a0 = wasm_fma_n_f32(a0, sr.l0, w6);
        a1 = wasm_fma_n_f32(a1, sr.l1, w6);
        a0 = wasm_fma_n_f32(a0, sr.c0, w7);
        a1 = wasm_fma_n_f32(a1, sr.c1, w7);
        a0 = wasm_fma_n_f32(a0, sr.r0, w8);
        a1 = wasm_fma_n_f32(a1, sr.r1, w8);
      }
      wasm_v128_store(&out_plane[(size_t)r * 8 + 0],
                      wasm_f32x4_pmax(vzero, a0));
      wasm_v128_store(&out_plane[(size_t)r * 8 + 4],
                      wasm_f32x4_pmax(vzero, a1));
    }
  }
}

static inline void conv1x1_bd16_relu_wasm(const float *HOT_RESTRICT in,
                                          const float *HOT_RESTRICT w,
                                          const float *HOT_RESTRICT b,
                                          float *HOT_RESTRICT out,
                                          int ic_total = 16) {
  const v128_t vzero = wasm_f32x4_splat(0.0f);
  for (int oc = 0; oc < 16; oc += 4) {
    const float *w0 = &w[(size_t)(oc + 0) * ic_total];
    const float *w1 = &w[(size_t)(oc + 1) * ic_total];
    const float *w2 = &w[(size_t)(oc + 2) * ic_total];
    const float *w3 = &w[(size_t)(oc + 3) * ic_total];
    for (int sq = 0; sq < 64; sq += 8) {
      v128_t acc00 = wasm_f32x4_splat(b[oc + 0]), acc01 = acc00;
      v128_t acc10 = wasm_f32x4_splat(b[oc + 1]), acc11 = acc10;
      v128_t acc20 = wasm_f32x4_splat(b[oc + 2]), acc21 = acc20;
      v128_t acc30 = wasm_f32x4_splat(b[oc + 3]), acc31 = acc30;
      for (int ic = 0; ic < ic_total; ++ic) {
        const v128_t vin0 =
            wasm_v128_load(&in[(size_t)ic * 64 + (size_t)sq + 0]);
        const v128_t vin1 =
            wasm_v128_load(&in[(size_t)ic * 64 + (size_t)sq + 4]);
        acc00 = wasm_fma_n_f32(acc00, vin0, w0[ic]);
        acc01 = wasm_fma_n_f32(acc01, vin1, w0[ic]);
        acc10 = wasm_fma_n_f32(acc10, vin0, w1[ic]);
        acc11 = wasm_fma_n_f32(acc11, vin1, w1[ic]);
        acc20 = wasm_fma_n_f32(acc20, vin0, w2[ic]);
        acc21 = wasm_fma_n_f32(acc21, vin1, w2[ic]);
        acc30 = wasm_fma_n_f32(acc30, vin0, w3[ic]);
        acc31 = wasm_fma_n_f32(acc31, vin1, w3[ic]);
      }
      wasm_v128_store(&out[(size_t)(oc + 0) * 64 + (size_t)sq + 0],
                      wasm_f32x4_pmax(vzero, acc00));
      wasm_v128_store(&out[(size_t)(oc + 0) * 64 + (size_t)sq + 4],
                      wasm_f32x4_pmax(vzero, acc01));
      wasm_v128_store(&out[(size_t)(oc + 1) * 64 + (size_t)sq + 0],
                      wasm_f32x4_pmax(vzero, acc10));
      wasm_v128_store(&out[(size_t)(oc + 1) * 64 + (size_t)sq + 4],
                      wasm_f32x4_pmax(vzero, acc11));
      wasm_v128_store(&out[(size_t)(oc + 2) * 64 + (size_t)sq + 0],
                      wasm_f32x4_pmax(vzero, acc20));
      wasm_v128_store(&out[(size_t)(oc + 2) * 64 + (size_t)sq + 4],
                      wasm_f32x4_pmax(vzero, acc21));
      wasm_v128_store(&out[(size_t)(oc + 3) * 64 + (size_t)sq + 0],
                      wasm_f32x4_pmax(vzero, acc30));
      wasm_v128_store(&out[(size_t)(oc + 3) * 64 + (size_t)sq + 4],
                      wasm_f32x4_pmax(vzero, acc31));
    }
  }
}
#endif

#if defined(__ARM_NEON)
static inline float32x4_t neon_fma_n(float32x4_t acc, float32x4_t x, float w) {
#if defined(__aarch64__)
  return vfmaq_n_f32(acc, x, w);
#else
  return vmlaq_n_f32(acc, x, w);
#endif
}

static inline void conv3x3_row_accumulate_4oc_l0_shifted(
    const float *w0, const float *w1, const float *w2, const float *w3,
    const float32x4_t &v_l0, const float32x4_t &v_l1,
    const float32x4_t &v_row_0, const float32x4_t &v_row_1,
    const float32x4_t &v_r0, const float32x4_t &v_r1, float32x4_t &a00,
    float32x4_t &a01, float32x4_t &a10, float32x4_t &a11, float32x4_t &a20,
    float32x4_t &a21, float32x4_t &a30, float32x4_t &a31, int kr) {
  const int base = kr * 3;
  const float wl00 = w0[base + 0], wc00 = w0[base + 1], wr00 = w0[base + 2];
  const float wl10 = w1[base + 0], wc10 = w1[base + 1], wr10 = w1[base + 2];
  const float wl20 = w2[base + 0], wc20 = w2[base + 1], wr20 = w2[base + 2];
  const float wl30 = w3[base + 0], wc30 = w3[base + 1], wr30 = w3[base + 2];

  a00 = neon_fma_n(a00, v_l0, wl00);
  a01 = neon_fma_n(a01, v_l1, wl00);
  a00 = neon_fma_n(a00, v_row_0, wc00);
  a01 = neon_fma_n(a01, v_row_1, wc00);
  a00 = neon_fma_n(a00, v_r0, wr00);
  a01 = neon_fma_n(a01, v_r1, wr00);

  a10 = neon_fma_n(a10, v_l0, wl10);
  a11 = neon_fma_n(a11, v_l1, wl10);
  a10 = neon_fma_n(a10, v_row_0, wc10);
  a11 = neon_fma_n(a11, v_row_1, wc10);
  a10 = neon_fma_n(a10, v_r0, wr10);
  a11 = neon_fma_n(a11, v_r1, wr10);

  a20 = neon_fma_n(a20, v_l0, wl20);
  a21 = neon_fma_n(a21, v_l1, wl20);
  a20 = neon_fma_n(a20, v_row_0, wc20);
  a21 = neon_fma_n(a21, v_row_1, wc20);
  a20 = neon_fma_n(a20, v_r0, wr20);
  a21 = neon_fma_n(a21, v_r1, wr20);

  a30 = neon_fma_n(a30, v_l0, wl30);
  a31 = neon_fma_n(a31, v_l1, wl30);
  a30 = neon_fma_n(a30, v_row_0, wc30);
  a31 = neon_fma_n(a31, v_row_1, wc30);
  a30 = neon_fma_n(a30, v_r0, wr30);
  a31 = neon_fma_n(a31, v_r1, wr30);
}

static inline void conv3x3_relu_bd16_neon(const float *in, const float *w,
                                          const float *b, float *out,
                                          int ic_total,
                                          uint32_t activePlaneMask = ~0u,
                                          int oc_total = 16) {
  const float32x4_t vzero = vdupq_n_f32(0.0f);

  // Precompute shifted input rows once for non-zero planes to eliminate
  // 12x redundant loads + vext shifts across rows and oc tiles.
  struct ShiftedRow {
    float32x4_t l0, l1, c0, c1, r0, r1;
  };
  ShiftedRow shifted[5][8];
  int activeIcs[5];
  int activeCount = 0;

  for (int ic = 0; ic < ic_total; ++ic) {
    if ((activePlaneMask & (1u << ic)) == 0u)
      continue;
    activeIcs[activeCount] = ic;
    const float *in_plane = &in[(size_t)ic * 64];
    for (int r = 0; r < 8; ++r) {
      const float *rowPtr = &in_plane[(size_t)r * 8];
      const float32x4_t c0 = vld1q_f32(rowPtr);
      const float32x4_t c1 = vld1q_f32(rowPtr + 4);
      shifted[activeCount][r].c0 = c0;
      shifted[activeCount][r].c1 = c1;
      shifted[activeCount][r].l0 = vextq_f32(vzero, c0, 3);
      shifted[activeCount][r].l1 = vextq_f32(c0, c1, 3);
      shifted[activeCount][r].r0 = vextq_f32(c0, c1, 1);
      shifted[activeCount][r].r1 = vextq_f32(c1, vzero, 1);
    }
    ++activeCount;
  }

  if (activeCount == 0) {
    for (int oc = 0; oc < oc_total; ++oc) {
      const float32x4_t v = vdupq_n_f32(std::max(0.0f, b[oc]));
      float *outPlane = &out[(size_t)oc * 64];
      for (int sq = 0; sq < 64; sq += 4)
        vst1q_f32(&outPlane[sq], v);
    }
    return;
  }

  for (int oc = 0; oc < oc_total; oc += 4) {
    for (int r = 0; r < 8; ++r) {
      float32x4_t a00 = vdupq_n_f32(b[oc + 0]);
      float32x4_t a01 = a00;
      float32x4_t a10 = vdupq_n_f32(b[oc + 1]);
      float32x4_t a11 = a10;
      float32x4_t a20 = vdupq_n_f32(b[oc + 2]);
      float32x4_t a21 = a20;
      float32x4_t a30 = vdupq_n_f32(b[oc + 3]);
      float32x4_t a31 = a30;

      for (int k = 0; k < activeCount; ++k) {
        const int ic = activeIcs[k];
        const float *w0 = &w[((size_t)(oc + 0) * ic_total + (size_t)ic) * 9];
        const float *w1 = &w[((size_t)(oc + 1) * ic_total + (size_t)ic) * 9];
        const float *w2 = &w[((size_t)(oc + 2) * ic_total + (size_t)ic) * 9];
        const float *w3 = &w[((size_t)(oc + 3) * ic_total + (size_t)ic) * 9];

        if (r > 0) {
          const auto &sr = shifted[k][r - 1];
          conv3x3_row_accumulate_4oc_l0_shifted(
              w0, w1, w2, w3, sr.l0, sr.l1, sr.c0, sr.c1, sr.r0, sr.r1, a00,
              a01, a10, a11, a20, a21, a30, a31, 0);
        }
        {
          const auto &sr = shifted[k][r];
          conv3x3_row_accumulate_4oc_l0_shifted(
              w0, w1, w2, w3, sr.l0, sr.l1, sr.c0, sr.c1, sr.r0, sr.r1, a00,
              a01, a10, a11, a20, a21, a30, a31, 1);
        }
        if (r < 7) {
          const auto &sr = shifted[k][r + 1];
          conv3x3_row_accumulate_4oc_l0_shifted(
              w0, w1, w2, w3, sr.l0, sr.l1, sr.c0, sr.c1, sr.r0, sr.r1, a00,
              a01, a10, a11, a20, a21, a30, a31, 2);
        }
      }

      const size_t row_base = (size_t)r * 8;
      vst1q_f32(&out[(size_t)(oc + 0) * 64 + row_base + 0],
                vmaxq_f32(vzero, a00));
      vst1q_f32(&out[(size_t)(oc + 0) * 64 + row_base + 4],
                vmaxq_f32(vzero, a01));
      vst1q_f32(&out[(size_t)(oc + 1) * 64 + row_base + 0],
                vmaxq_f32(vzero, a10));
      vst1q_f32(&out[(size_t)(oc + 1) * 64 + row_base + 4],
                vmaxq_f32(vzero, a11));
      vst1q_f32(&out[(size_t)(oc + 2) * 64 + row_base + 0],
                vmaxq_f32(vzero, a20));
      vst1q_f32(&out[(size_t)(oc + 2) * 64 + row_base + 4],
                vmaxq_f32(vzero, a21));
      vst1q_f32(&out[(size_t)(oc + 3) * 64 + row_base + 0],
                vmaxq_f32(vzero, a30));
      vst1q_f32(&out[(size_t)(oc + 3) * 64 + row_base + 4],
                vmaxq_f32(vzero, a31));
    }
  }
}

static inline void depthwise_conv3x3_relu_neon(const float *HOT_RESTRICT in,
                                               const float *HOT_RESTRICT w,
                                               const float *HOT_RESTRICT b,
                                               float *HOT_RESTRICT out,
                                               int channels) {
  const float32x4_t vzero = vdupq_n_f32(0.0f);
  struct ShiftedRow {
    float32x4_t l0, l1, c0, c1, r0, r1;
  };
  for (int c = 0; c < channels; ++c) {
    const float *in_plane = &in[(size_t)c * 64];
    float *out_plane = &out[(size_t)c * 64];
    const float *wk = &w[(size_t)c * 9];
    const float32x4_t vb = vdupq_n_f32(b[c]);

    ShiftedRow rows[8];
    for (int r = 0; r < 8; ++r) {
      const float *rp = &in_plane[(size_t)r * 8];
      const float32x4_t c0 = vld1q_f32(rp);
      const float32x4_t c1 = vld1q_f32(rp + 4);
      rows[r].c0 = c0;
      rows[r].c1 = c1;
      rows[r].l0 = vextq_f32(vzero, c0, 3);
      rows[r].l1 = vextq_f32(c0, c1, 3);
      rows[r].r0 = vextq_f32(c0, c1, 1);
      rows[r].r1 = vextq_f32(c1, vzero, 1);
    }

    const float w0 = wk[0], w1 = wk[1], w2 = wk[2];
    const float w3 = wk[3], w4 = wk[4], w5 = wk[5];
    const float w6 = wk[6], w7 = wk[7], w8 = wk[8];

    for (int r = 0; r < 8; ++r) {
      float32x4_t a0 = vb;
      float32x4_t a1 = vb;
      if (r > 0) {
        const auto &sr = rows[r - 1];
        a0 = neon_fma_n(a0, sr.l0, w0);
        a1 = neon_fma_n(a1, sr.l1, w0);
        a0 = neon_fma_n(a0, sr.c0, w1);
        a1 = neon_fma_n(a1, sr.c1, w1);
        a0 = neon_fma_n(a0, sr.r0, w2);
        a1 = neon_fma_n(a1, sr.r1, w2);
      }
      {
        const auto &sr = rows[r];
        a0 = neon_fma_n(a0, sr.l0, w3);
        a1 = neon_fma_n(a1, sr.l1, w3);
        a0 = neon_fma_n(a0, sr.c0, w4);
        a1 = neon_fma_n(a1, sr.c1, w4);
        a0 = neon_fma_n(a0, sr.r0, w5);
        a1 = neon_fma_n(a1, sr.r1, w5);
      }
      if (r < 7) {
        const auto &sr = rows[r + 1];
        a0 = neon_fma_n(a0, sr.l0, w6);
        a1 = neon_fma_n(a1, sr.l1, w6);
        a0 = neon_fma_n(a0, sr.c0, w7);
        a1 = neon_fma_n(a1, sr.c1, w7);
        a0 = neon_fma_n(a0, sr.r0, w8);
        a1 = neon_fma_n(a1, sr.r1, w8);
      }
      vst1q_f32(&out_plane[(size_t)r * 8 + 0], vmaxq_f32(vzero, a0));
      vst1q_f32(&out_plane[(size_t)r * 8 + 4], vmaxq_f32(vzero, a1));
    }
  }
}
#endif

/**
 * @brief Computes a depthwise 3x3 convolution followed by a ReLU activation.
 *
 * In a depthwise convolution, each input channel is convolved with its own set
 * of spatial weights, producing exactly one output channel per input channel,
 * without mixing information across channels.
 *
 * @param in Flattened input tensor [channels][64].
 * @param w Flattened depthwise weights [channels][9].
 * @param b Flattened biases [channels].
 * @param out Flattened output tensor [channels][64].
 * @param channels Number of channels (both input and output).
 */
static inline void depthwise_conv3x3_relu(const float *HOT_RESTRICT in,
                                          const float *HOT_RESTRICT w,
                                          const float *HOT_RESTRICT b,
                                          float *HOT_RESTRICT out,
                                          int channels) {
  for (int c = 0; c < channels; ++c) {
    const float *in_plane = &in[(size_t)c * 64];
    float *out_plane = &out[(size_t)c * 64];
    const float *wk = &w[(size_t)c * 9];

    FORCE_VECTORIZE
    for (int sq = 0; sq < 64; ++sq)
      out_plane[sq] = b[c];

    conv3x3_accumulate_plane(out_plane, in_plane, wk);

    FORCE_VECTORIZE
    for (int sq = 0; sq < 64; ++sq)
      out_plane[sq] = std::max(0.0f, out_plane[sq]);
  }
}

/**
 * @brief Computes a 1x1 convolution (pointwise convolution) across the spatial
 * grid, followed by ReLU.
 *
 * This operation mixes features across channels for every spatial square
 * independently.
 *
 * @param in Flattened input tensor [ic][64].
 * @param w Flattened weights [oc][ic].
 * @param b Flattened biases [oc].
 * @param out Flattened output tensor [oc][64].
 * @param ic Number of input channels.
 * @param oc Number of output channels.
 */
static void conv1x1_relu(const float *HOT_RESTRICT in,
                         const float *HOT_RESTRICT w,
                         const float *HOT_RESTRICT b, float *HOT_RESTRICT out,
                         int ic, int oc) {
  const float *aligned_in = assume_aligned_32(in);
  const float *aligned_w = assume_aligned_32(w);
  const float *aligned_b = assume_aligned_32(b);
  float *aligned_out = assume_aligned_32(out);

  // 1) Initialize output with bias.
  for (int o = 0; o < oc; ++o) {
    const float bias = aligned_b[o];
    float *out_plane = &aligned_out[(size_t)o * 64];
    FORCE_VECTORIZE
    for (int sq = 0; sq < 64; ++sq)
      out_plane[sq] = bias;
  }

  // 2) Accumulate 1x1 products.
  for (int o = 0; o < oc; ++o) {
    float *out_plane = &aligned_out[(size_t)o * 64];
    for (int i = 0; i < ic; ++i) {
      const float weight = aligned_w[(size_t)o * ic + i];
      const float *in_plane = &aligned_in[(size_t)i * 64];
      FORCE_VECTORIZE
      for (int sq = 0; sq < 64; ++sq)
        out_plane[sq] += in_plane[sq] * weight;
    }
  }

  // 3) Apply ReLU.
  for (int o = 0; o < oc; ++o) {
    float *out_plane = &aligned_out[(size_t)o * 64];
    FORCE_VECTORIZE
    for (int sq = 0; sq < 64; ++sq)
      out_plane[sq] = std::max(0.0f, out_plane[sq]);
  }
}

#if defined(__ARM_NEON)
static inline void conv1x1_bd16_relu_neon(const float *HOT_RESTRICT in,
                                          const float *HOT_RESTRICT w,
                                          const float *HOT_RESTRICT b,
                                          float *HOT_RESTRICT out,
                                          int ic_total = 16) {
  const float32x4_t vzero = vdupq_n_f32(0.0f);

  for (int oc = 0; oc < 16; oc += 4) {
    const float *w0 = &w[(size_t)(oc + 0) * ic_total];
    const float *w1 = &w[(size_t)(oc + 1) * ic_total];
    const float *w2 = &w[(size_t)(oc + 2) * ic_total];
    const float *w3 = &w[(size_t)(oc + 3) * ic_total];

    for (int sq = 0; sq < 64; sq += 8) {
      float32x4_t acc00 = vdupq_n_f32(b[oc + 0]);
      float32x4_t acc01 = acc00;
      float32x4_t acc10 = vdupq_n_f32(b[oc + 1]);
      float32x4_t acc11 = acc10;
      float32x4_t acc20 = vdupq_n_f32(b[oc + 2]);
      float32x4_t acc21 = acc20;
      float32x4_t acc30 = vdupq_n_f32(b[oc + 3]);
      float32x4_t acc31 = acc30;

      for (int ic = 0; ic < ic_total; ++ic) {
        const float32x4_t vin0 =
            vld1q_f32(&in[(size_t)ic * 64 + (size_t)sq + 0]);
        const float32x4_t vin1 =
            vld1q_f32(&in[(size_t)ic * 64 + (size_t)sq + 4]);
#if defined(__aarch64__)
        acc00 = vfmaq_n_f32(acc00, vin0, w0[ic]);
        acc01 = vfmaq_n_f32(acc01, vin1, w0[ic]);
        acc10 = vfmaq_n_f32(acc10, vin0, w1[ic]);
        acc11 = vfmaq_n_f32(acc11, vin1, w1[ic]);
        acc20 = vfmaq_n_f32(acc20, vin0, w2[ic]);
        acc21 = vfmaq_n_f32(acc21, vin1, w2[ic]);
        acc30 = vfmaq_n_f32(acc30, vin0, w3[ic]);
        acc31 = vfmaq_n_f32(acc31, vin1, w3[ic]);
#else
        acc00 = vmlaq_n_f32(acc00, vin0, w0[ic]);
        acc01 = vmlaq_n_f32(acc01, vin1, w0[ic]);
        acc10 = vmlaq_n_f32(acc10, vin0, w1[ic]);
        acc11 = vmlaq_n_f32(acc11, vin1, w1[ic]);
        acc20 = vmlaq_n_f32(acc20, vin0, w2[ic]);
        acc21 = vmlaq_n_f32(acc21, vin1, w2[ic]);
        acc30 = vmlaq_n_f32(acc30, vin0, w3[ic]);
        acc31 = vmlaq_n_f32(acc31, vin1, w3[ic]);
#endif
      }

      vst1q_f32(&out[(size_t)(oc + 0) * 64 + (size_t)sq + 0],
                vmaxq_f32(vzero, acc00));
      vst1q_f32(&out[(size_t)(oc + 0) * 64 + (size_t)sq + 4],
                vmaxq_f32(vzero, acc01));
      vst1q_f32(&out[(size_t)(oc + 1) * 64 + (size_t)sq + 0],
                vmaxq_f32(vzero, acc10));
      vst1q_f32(&out[(size_t)(oc + 1) * 64 + (size_t)sq + 4],
                vmaxq_f32(vzero, acc11));
      vst1q_f32(&out[(size_t)(oc + 2) * 64 + (size_t)sq + 0],
                vmaxq_f32(vzero, acc20));
      vst1q_f32(&out[(size_t)(oc + 2) * 64 + (size_t)sq + 4],
                vmaxq_f32(vzero, acc21));
      vst1q_f32(&out[(size_t)(oc + 3) * 64 + (size_t)sq + 0],
                vmaxq_f32(vzero, acc30));
      vst1q_f32(&out[(size_t)(oc + 3) * 64 + (size_t)sq + 4],
                vmaxq_f32(vzero, acc31));
    }
  }
}
#endif

#if defined(__AVX2__)
static inline __m256 avx2_fmadd_ps(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__)
  return _mm256_fmadd_ps(a, b, c);
#else
  return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

static inline float avx2_hsum_ps(__m256 v) {
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_movehdup_ps(s));
  return _mm_cvtss_f32(s);
}

static inline float avx2_hmax_ps(__m256 v) {
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 m = _mm_max_ps(lo, hi);
  m = _mm_max_ps(m, _mm_movehl_ps(m, m));
  m = _mm_max_ss(m, _mm_movehdup_ps(m));
  return _mm_cvtss_f32(m);
}

static inline void conv3x3_relu_bd16_avx2(const float *HOT_RESTRICT in,
                                          const float *HOT_RESTRICT w,
                                          const float *HOT_RESTRICT b,
                                          float *HOT_RESTRICT out, int ic_total,
                                          uint32_t activePlaneMask = ~0u,
                                          int oc_total = 16) {
  const __m256 vzero = _mm256_setzero_ps();
  const __m256i idxL = _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6);
  const __m256i idxR = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 7);

  struct ShiftedRow {
    __m256 l, c, r;
  };
  ShiftedRow shifted[5][8];
  int activeIcs[5];
  int activeCount = 0;

  for (int ic = 0; ic < ic_total; ++ic) {
    if ((activePlaneMask & (1u << ic)) == 0u)
      continue;
    activeIcs[activeCount] = ic;
    const float *in_plane = &in[(size_t)ic * 64];
    for (int r = 0; r < 8; ++r) {
      const __m256 c = _mm256_loadu_ps(&in_plane[(size_t)r * 8]);
      shifted[activeCount][r].c = c;
      shifted[activeCount][r].l =
          _mm256_blend_ps(_mm256_permutevar8x32_ps(c, idxL), vzero, 0x01);
      shifted[activeCount][r].r =
          _mm256_blend_ps(_mm256_permutevar8x32_ps(c, idxR), vzero, 0x80);
    }
    ++activeCount;
  }

  if (activeCount == 0) {
    for (int oc = 0; oc < oc_total; ++oc) {
      const __m256 v = _mm256_set1_ps(std::max(0.0f, b[oc]));
      float *outPlane = &out[(size_t)oc * 64];
      for (int sq = 0; sq < 64; sq += 8)
        _mm256_storeu_ps(&outPlane[sq], v);
    }
    return;
  }

  for (int oc = 0; oc < oc_total; oc += 4) {
    for (int r = 0; r < 8; ++r) {
      __m256 a0 = _mm256_set1_ps(b[oc + 0]);
      __m256 a1 = _mm256_set1_ps(b[oc + 1]);
      __m256 a2 = _mm256_set1_ps(b[oc + 2]);
      __m256 a3 = _mm256_set1_ps(b[oc + 3]);

      for (int k = 0; k < activeCount; ++k) {
        const int ic = activeIcs[k];
        const float *w0 = &w[((size_t)(oc + 0) * ic_total + (size_t)ic) * 9];
        const float *w1 = &w[((size_t)(oc + 1) * ic_total + (size_t)ic) * 9];
        const float *w2 = &w[((size_t)(oc + 2) * ic_total + (size_t)ic) * 9];
        const float *w3 = &w[((size_t)(oc + 3) * ic_total + (size_t)ic) * 9];

        auto accum_kr = [&](const ShiftedRow &sr, int kr) {
          const int base = kr * 3;
          a0 = avx2_fmadd_ps(sr.l, _mm256_set1_ps(w0[base + 0]), a0);
          a0 = avx2_fmadd_ps(sr.c, _mm256_set1_ps(w0[base + 1]), a0);
          a0 = avx2_fmadd_ps(sr.r, _mm256_set1_ps(w0[base + 2]), a0);

          a1 = avx2_fmadd_ps(sr.l, _mm256_set1_ps(w1[base + 0]), a1);
          a1 = avx2_fmadd_ps(sr.c, _mm256_set1_ps(w1[base + 1]), a1);
          a1 = avx2_fmadd_ps(sr.r, _mm256_set1_ps(w1[base + 2]), a1);

          a2 = avx2_fmadd_ps(sr.l, _mm256_set1_ps(w2[base + 0]), a2);
          a2 = avx2_fmadd_ps(sr.c, _mm256_set1_ps(w2[base + 1]), a2);
          a2 = avx2_fmadd_ps(sr.r, _mm256_set1_ps(w2[base + 2]), a2);

          a3 = avx2_fmadd_ps(sr.l, _mm256_set1_ps(w3[base + 0]), a3);
          a3 = avx2_fmadd_ps(sr.c, _mm256_set1_ps(w3[base + 1]), a3);
          a3 = avx2_fmadd_ps(sr.r, _mm256_set1_ps(w3[base + 2]), a3);
        };

        if (r > 0)
          accum_kr(shifted[k][r - 1], 0);
        accum_kr(shifted[k][r], 1);
        if (r < 7)
          accum_kr(shifted[k][r + 1], 2);
      }

      const size_t rb = (size_t)r * 8;
      _mm256_storeu_ps(&out[(size_t)(oc + 0) * 64 + rb],
                       _mm256_max_ps(vzero, a0));
      _mm256_storeu_ps(&out[(size_t)(oc + 1) * 64 + rb],
                       _mm256_max_ps(vzero, a1));
      _mm256_storeu_ps(&out[(size_t)(oc + 2) * 64 + rb],
                       _mm256_max_ps(vzero, a2));
      _mm256_storeu_ps(&out[(size_t)(oc + 3) * 64 + rb],
                       _mm256_max_ps(vzero, a3));
    }
  }
}

static inline void depthwise_conv3x3_relu_avx2(const float *HOT_RESTRICT in,
                                               const float *HOT_RESTRICT w,
                                               const float *HOT_RESTRICT b,
                                               float *HOT_RESTRICT out,
                                               int channels) {
  const __m256 vzero = _mm256_setzero_ps();
  const __m256i idxL = _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6);
  const __m256i idxR = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 7);
  struct ShiftedRow {
    __m256 l, c, r;
  };
  for (int c = 0; c < channels; ++c) {
    const float *in_plane = &in[(size_t)c * 64];
    float *out_plane = &out[(size_t)c * 64];
    const float *wk = &w[(size_t)c * 9];
    const __m256 vb = _mm256_set1_ps(b[c]);

    ShiftedRow rows[8];
    for (int r = 0; r < 8; ++r) {
      const __m256 vc = _mm256_loadu_ps(&in_plane[(size_t)r * 8]);
      rows[r].c = vc;
      rows[r].l =
          _mm256_blend_ps(_mm256_permutevar8x32_ps(vc, idxL), vzero, 0x01);
      rows[r].r =
          _mm256_blend_ps(_mm256_permutevar8x32_ps(vc, idxR), vzero, 0x80);
    }

    const __m256 vw0 = _mm256_set1_ps(wk[0]), vw1 = _mm256_set1_ps(wk[1]),
                 vw2 = _mm256_set1_ps(wk[2]);
    const __m256 vw3 = _mm256_set1_ps(wk[3]), vw4 = _mm256_set1_ps(wk[4]),
                 vw5 = _mm256_set1_ps(wk[5]);
    const __m256 vw6 = _mm256_set1_ps(wk[6]), vw7 = _mm256_set1_ps(wk[7]),
                 vw8 = _mm256_set1_ps(wk[8]);

    for (int r = 0; r < 8; ++r) {
      __m256 acc = vb;
      if (r > 0) {
        acc = avx2_fmadd_ps(rows[r - 1].l, vw0, acc);
        acc = avx2_fmadd_ps(rows[r - 1].c, vw1, acc);
        acc = avx2_fmadd_ps(rows[r - 1].r, vw2, acc);
      }
      acc = avx2_fmadd_ps(rows[r].l, vw3, acc);
      acc = avx2_fmadd_ps(rows[r].c, vw4, acc);
      acc = avx2_fmadd_ps(rows[r].r, vw5, acc);
      if (r < 7) {
        acc = avx2_fmadd_ps(rows[r + 1].l, vw6, acc);
        acc = avx2_fmadd_ps(rows[r + 1].c, vw7, acc);
        acc = avx2_fmadd_ps(rows[r + 1].r, vw8, acc);
      }
      _mm256_storeu_ps(&out_plane[(size_t)r * 8], _mm256_max_ps(vzero, acc));
    }
  }
}

static inline void conv1x1_bd16_relu_avx2(const float *HOT_RESTRICT in,
                                          const float *HOT_RESTRICT w,
                                          const float *HOT_RESTRICT b,
                                          float *HOT_RESTRICT out,
                                          int ic_total = 16) {
  const __m256 vzero = _mm256_setzero_ps();
  assert((reinterpret_cast<uintptr_t>(in) & 31u) == 0u);
  assert((reinterpret_cast<uintptr_t>(out) & 31u) == 0u);

  for (int oc = 0; oc < 16; oc += 4) {
    const float *w0 = &w[(size_t)(oc + 0) * ic_total];
    const float *w1 = &w[(size_t)(oc + 1) * ic_total];
    const float *w2 = &w[(size_t)(oc + 2) * ic_total];
    const float *w3 = &w[(size_t)(oc + 3) * ic_total];

    for (int sq = 0; sq < 64; sq += 8) {
      __m256 acc0 = _mm256_set1_ps(b[oc + 0]);
      __m256 acc1 = _mm256_set1_ps(b[oc + 1]);
      __m256 acc2 = _mm256_set1_ps(b[oc + 2]);
      __m256 acc3 = _mm256_set1_ps(b[oc + 3]);

      for (int ic = 0; ic < ic_total; ++ic) {
        const __m256 vin = _mm256_load_ps(&in[(size_t)ic * 64 + (size_t)sq]);
        acc0 = avx2_fmadd_ps(vin, _mm256_set1_ps(w0[ic]), acc0);
        acc1 = avx2_fmadd_ps(vin, _mm256_set1_ps(w1[ic]), acc1);
        acc2 = avx2_fmadd_ps(vin, _mm256_set1_ps(w2[ic]), acc2);
        acc3 = avx2_fmadd_ps(vin, _mm256_set1_ps(w3[ic]), acc3);
      }

      _mm256_store_ps(&out[(size_t)(oc + 0) * 64 + (size_t)sq],
                      _mm256_max_ps(vzero, acc0));
      _mm256_store_ps(&out[(size_t)(oc + 1) * 64 + (size_t)sq],
                      _mm256_max_ps(vzero, acc1));
      _mm256_store_ps(&out[(size_t)(oc + 2) * 64 + (size_t)sq],
                      _mm256_max_ps(vzero, acc2));
      _mm256_store_ps(&out[(size_t)(oc + 3) * 64 + (size_t)sq],
                      _mm256_max_ps(vzero, acc3));
    }
  }
}
#endif

// ============================================================================
// High-throughput L1-resident SIMD kernels for Mixer, Bottleneck, Hidden, Head
// ============================================================================

static inline uint8_t quad_mask_from_u64(uint64_t m) {
  return static_cast<uint8_t>(((m & 0xFFFFULL) ? 1u : 0u) |
                              (((m >> 16) & 0xFFFFULL) ? 2u : 0u) |
                              (((m >> 32) & 0xFFFFULL) ? 4u : 0u) |
                              (((m >> 48) & 0xFFFFULL) ? 8u : 0u));
}

static inline void mixer_accum_planes_quad_simd(
    float *HOT_RESTRICT mixerLinearAccum, const float *const *planes,
    const float *const *wRows, const uint8_t *planeQuadMasks, int numPlanes,
    int nf) {
  const float *qPlanes[12 * NET_BRANCH_DIM + NET_BYPASS];
  const float *qWRows[12 * NET_BRANCH_DIM + NET_BYPASS];

  for (int q = 0; q < 4; ++q) {
    const int sq0 = q * 16;
    const uint8_t qBit = static_cast<uint8_t>(1u << q);
    int qCount = 0;
    for (int p = 0; p < numPlanes; ++p) {
      if (planeQuadMasks[p] & qBit) {
        qPlanes[qCount] = planes[p] + sq0;
        qWRows[qCount] = wRows[p];
        ++qCount;
      }
    }
    if (qCount == 0)
      continue;

    for (int oc = 0; oc < nf; oc += 4) {
#if defined(__ARM_NEON) && defined(__aarch64__)
      float32x4_t a00 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 0]);
      float32x4_t a01 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 4]);
      float32x4_t a02 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 8]);
      float32x4_t a03 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 12]);

      float32x4_t a10 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 0]);
      float32x4_t a11 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 4]);
      float32x4_t a12 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 8]);
      float32x4_t a13 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 12]);

      float32x4_t a20 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 0]);
      float32x4_t a21 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 4]);
      float32x4_t a22 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 8]);
      float32x4_t a23 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 12]);

      float32x4_t a30 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 0]);
      float32x4_t a31 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 4]);
      float32x4_t a32 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 8]);
      float32x4_t a33 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 12]);

      for (int p = 0; p < qCount; ++p) {
        const float *inP = qPlanes[p];
        const float32x4_t x0 = vld1q_f32(inP + 0);
        const float32x4_t x1 = vld1q_f32(inP + 4);
        const float32x4_t x2 = vld1q_f32(inP + 8);
        const float32x4_t x3 = vld1q_f32(inP + 12);
        const float32x4_t vw = vld1q_f32(qWRows[p] + oc);

        a00 = vfmaq_laneq_f32(a00, x0, vw, 0);
        a01 = vfmaq_laneq_f32(a01, x1, vw, 0);
        a02 = vfmaq_laneq_f32(a02, x2, vw, 0);
        a03 = vfmaq_laneq_f32(a03, x3, vw, 0);

        a10 = vfmaq_laneq_f32(a10, x0, vw, 1);
        a11 = vfmaq_laneq_f32(a11, x1, vw, 1);
        a12 = vfmaq_laneq_f32(a12, x2, vw, 1);
        a13 = vfmaq_laneq_f32(a13, x3, vw, 1);

        a20 = vfmaq_laneq_f32(a20, x0, vw, 2);
        a21 = vfmaq_laneq_f32(a21, x1, vw, 2);
        a22 = vfmaq_laneq_f32(a22, x2, vw, 2);
        a23 = vfmaq_laneq_f32(a23, x3, vw, 2);

        a30 = vfmaq_laneq_f32(a30, x0, vw, 3);
        a31 = vfmaq_laneq_f32(a31, x1, vw, 3);
        a32 = vfmaq_laneq_f32(a32, x2, vw, 3);
        a33 = vfmaq_laneq_f32(a33, x3, vw, 3);
      }

      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 0], a00);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 4], a01);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 8], a02);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 12], a03);

      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 0], a10);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 4], a11);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 8], a12);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 12], a13);

      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 0], a20);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 4], a21);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 8], a22);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 12], a23);

      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 0], a30);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 4], a31);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 8], a32);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 12], a33);
#elif defined(__AVX2__)
      __m256 a00 =
          _mm256_load_ps(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 0]);
      __m256 a01 =
          _mm256_load_ps(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 8]);
      __m256 a10 =
          _mm256_load_ps(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 0]);
      __m256 a11 =
          _mm256_load_ps(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 8]);
      __m256 a20 =
          _mm256_load_ps(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 0]);
      __m256 a21 =
          _mm256_load_ps(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 8]);
      __m256 a30 =
          _mm256_load_ps(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 0]);
      __m256 a31 =
          _mm256_load_ps(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 8]);

      for (int p = 0; p < qCount; ++p) {
        const float *inP = qPlanes[p];
        const __m256 x0 = _mm256_load_ps(inP + 0);
        const __m256 x1 = _mm256_load_ps(inP + 8);
        const float *w = qWRows[p] + oc;
        a00 = avx2_fmadd_ps(x0, _mm256_set1_ps(w[0]), a00);
        a01 = avx2_fmadd_ps(x1, _mm256_set1_ps(w[0]), a01);
        a10 = avx2_fmadd_ps(x0, _mm256_set1_ps(w[1]), a10);
        a11 = avx2_fmadd_ps(x1, _mm256_set1_ps(w[1]), a11);
        a20 = avx2_fmadd_ps(x0, _mm256_set1_ps(w[2]), a20);
        a21 = avx2_fmadd_ps(x1, _mm256_set1_ps(w[2]), a21);
        a30 = avx2_fmadd_ps(x0, _mm256_set1_ps(w[3]), a30);
        a31 = avx2_fmadd_ps(x1, _mm256_set1_ps(w[3]), a31);
      }

      _mm256_store_ps(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 0], a00);
      _mm256_store_ps(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 8], a01);
      _mm256_store_ps(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 0], a10);
      _mm256_store_ps(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 8], a11);
      _mm256_store_ps(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 0], a20);
      _mm256_store_ps(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 8], a21);
      _mm256_store_ps(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 0], a30);
      _mm256_store_ps(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 8], a31);
#elif defined(__wasm_simd128__)
      for (int sub = 0; sub < 4; sub += 2) {
        const int o0 = oc + sub + 0;
        const int o1 = oc + sub + 1;
        v128_t a00 =
            wasm_v128_load(&mixerLinearAccum[(size_t)o0 * 64 + sq0 + 0]);
        v128_t a01 =
            wasm_v128_load(&mixerLinearAccum[(size_t)o0 * 64 + sq0 + 4]);
        v128_t a02 =
            wasm_v128_load(&mixerLinearAccum[(size_t)o0 * 64 + sq0 + 8]);
        v128_t a03 =
            wasm_v128_load(&mixerLinearAccum[(size_t)o0 * 64 + sq0 + 12]);
        v128_t a10 =
            wasm_v128_load(&mixerLinearAccum[(size_t)o1 * 64 + sq0 + 0]);
        v128_t a11 =
            wasm_v128_load(&mixerLinearAccum[(size_t)o1 * 64 + sq0 + 4]);
        v128_t a12 =
            wasm_v128_load(&mixerLinearAccum[(size_t)o1 * 64 + sq0 + 8]);
        v128_t a13 =
            wasm_v128_load(&mixerLinearAccum[(size_t)o1 * 64 + sq0 + 12]);
        for (int p = 0; p < qCount; ++p) {
          const float *inP = qPlanes[p];
          const v128_t x0 = wasm_v128_load(inP + 0);
          const v128_t x1 = wasm_v128_load(inP + 4);
          const v128_t x2 = wasm_v128_load(inP + 8);
          const v128_t x3 = wasm_v128_load(inP + 12);
          const v128_t vw0 = wasm_f32x4_splat(qWRows[p][o0]);
          const v128_t vw1 = wasm_f32x4_splat(qWRows[p][o1]);
          a00 = wasm_f32x4_add(a00, wasm_f32x4_mul(x0, vw0));
          a01 = wasm_f32x4_add(a01, wasm_f32x4_mul(x1, vw0));
          a02 = wasm_f32x4_add(a02, wasm_f32x4_mul(x2, vw0));
          a03 = wasm_f32x4_add(a03, wasm_f32x4_mul(x3, vw0));
          a10 = wasm_f32x4_add(a10, wasm_f32x4_mul(x0, vw1));
          a11 = wasm_f32x4_add(a11, wasm_f32x4_mul(x1, vw1));
          a12 = wasm_f32x4_add(a12, wasm_f32x4_mul(x2, vw1));
          a13 = wasm_f32x4_add(a13, wasm_f32x4_mul(x3, vw1));
        }
        wasm_v128_store(&mixerLinearAccum[(size_t)o0 * 64 + sq0 + 0], a00);
        wasm_v128_store(&mixerLinearAccum[(size_t)o0 * 64 + sq0 + 4], a01);
        wasm_v128_store(&mixerLinearAccum[(size_t)o0 * 64 + sq0 + 8], a02);
        wasm_v128_store(&mixerLinearAccum[(size_t)o0 * 64 + sq0 + 12], a03);
        wasm_v128_store(&mixerLinearAccum[(size_t)o1 * 64 + sq0 + 0], a10);
        wasm_v128_store(&mixerLinearAccum[(size_t)o1 * 64 + sq0 + 4], a11);
        wasm_v128_store(&mixerLinearAccum[(size_t)o1 * 64 + sq0 + 8], a12);
        wasm_v128_store(&mixerLinearAccum[(size_t)o1 * 64 + sq0 + 12], a13);
      }
#else
      for (int t = 0; t < 4; ++t) {
        float *HOT_RESTRICT m = &mixerLinearAccum[(size_t)(oc + t) * 64 + sq0];
        for (int p = 0; p < qCount; ++p) {
          const float w = qWRows[p][oc + t];
          const float *HOT_RESTRICT inP = qPlanes[p];
          FORCE_VECTORIZE
          for (int sq = 0; sq < 16; ++sq)
            m[sq] += inP[sq] * w;
        }
      }
#endif
    }
  }
}

static inline void mixer_accum_planes_simd(float *HOT_RESTRICT mixerLinearAccum,
                                           const float *const *planes,
                                           const float *const *wRows,
                                           int numPlanes, int nf) {
  // sq0 outer keeps all plane slices for [sq0..sq0+15] resident in L1D!
  for (int sq0 = 0; sq0 < 64; sq0 += 16) {
    for (int oc = 0; oc < nf; oc += 4) {
#if defined(__ARM_NEON) && defined(__aarch64__)
      float32x4_t a00 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 0]);
      float32x4_t a01 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 4]);
      float32x4_t a02 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 8]);
      float32x4_t a03 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 12]);

      float32x4_t a10 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 0]);
      float32x4_t a11 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 4]);
      float32x4_t a12 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 8]);
      float32x4_t a13 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 12]);

      float32x4_t a20 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 0]);
      float32x4_t a21 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 4]);
      float32x4_t a22 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 8]);
      float32x4_t a23 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 12]);

      float32x4_t a30 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 0]);
      float32x4_t a31 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 4]);
      float32x4_t a32 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 8]);
      float32x4_t a33 =
          vld1q_f32(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 12]);

      for (int p = 0; p < numPlanes; ++p) {
        const float *inP = planes[p] + sq0;
        const float32x4_t x0 = vld1q_f32(inP + 0);
        const float32x4_t x1 = vld1q_f32(inP + 4);
        const float32x4_t x2 = vld1q_f32(inP + 8);
        const float32x4_t x3 = vld1q_f32(inP + 12);
        const float32x4_t vw = vld1q_f32(wRows[p] + oc);

        a00 = vfmaq_laneq_f32(a00, x0, vw, 0);
        a01 = vfmaq_laneq_f32(a01, x1, vw, 0);
        a02 = vfmaq_laneq_f32(a02, x2, vw, 0);
        a03 = vfmaq_laneq_f32(a03, x3, vw, 0);

        a10 = vfmaq_laneq_f32(a10, x0, vw, 1);
        a11 = vfmaq_laneq_f32(a11, x1, vw, 1);
        a12 = vfmaq_laneq_f32(a12, x2, vw, 1);
        a13 = vfmaq_laneq_f32(a13, x3, vw, 1);

        a20 = vfmaq_laneq_f32(a20, x0, vw, 2);
        a21 = vfmaq_laneq_f32(a21, x1, vw, 2);
        a22 = vfmaq_laneq_f32(a22, x2, vw, 2);
        a23 = vfmaq_laneq_f32(a23, x3, vw, 2);

        a30 = vfmaq_laneq_f32(a30, x0, vw, 3);
        a31 = vfmaq_laneq_f32(a31, x1, vw, 3);
        a32 = vfmaq_laneq_f32(a32, x2, vw, 3);
        a33 = vfmaq_laneq_f32(a33, x3, vw, 3);
      }

      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 0], a00);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 4], a01);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 8], a02);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 12], a03);

      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 0], a10);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 4], a11);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 8], a12);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 12], a13);

      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 0], a20);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 4], a21);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 8], a22);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 12], a23);

      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 0], a30);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 4], a31);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 8], a32);
      vst1q_f32(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 12], a33);
#elif defined(__AVX2__)
      __m256 a00 =
          _mm256_load_ps(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 0]);
      __m256 a01 =
          _mm256_load_ps(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 8]);
      __m256 a10 =
          _mm256_load_ps(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 0]);
      __m256 a11 =
          _mm256_load_ps(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 8]);
      __m256 a20 =
          _mm256_load_ps(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 0]);
      __m256 a21 =
          _mm256_load_ps(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 8]);
      __m256 a30 =
          _mm256_load_ps(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 0]);
      __m256 a31 =
          _mm256_load_ps(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 8]);

      for (int p = 0; p < numPlanes; ++p) {
        const float *inP = planes[p] + sq0;
        const __m256 x0 = _mm256_load_ps(inP + 0);
        const __m256 x1 = _mm256_load_ps(inP + 8);
        const float *w = wRows[p] + oc;
        a00 = avx2_fmadd_ps(x0, _mm256_set1_ps(w[0]), a00);
        a01 = avx2_fmadd_ps(x1, _mm256_set1_ps(w[0]), a01);
        a10 = avx2_fmadd_ps(x0, _mm256_set1_ps(w[1]), a10);
        a11 = avx2_fmadd_ps(x1, _mm256_set1_ps(w[1]), a11);
        a20 = avx2_fmadd_ps(x0, _mm256_set1_ps(w[2]), a20);
        a21 = avx2_fmadd_ps(x1, _mm256_set1_ps(w[2]), a21);
        a30 = avx2_fmadd_ps(x0, _mm256_set1_ps(w[3]), a30);
        a31 = avx2_fmadd_ps(x1, _mm256_set1_ps(w[3]), a31);
      }

      _mm256_store_ps(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 0], a00);
      _mm256_store_ps(&mixerLinearAccum[(size_t)(oc + 0) * 64 + sq0 + 8], a01);
      _mm256_store_ps(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 0], a10);
      _mm256_store_ps(&mixerLinearAccum[(size_t)(oc + 1) * 64 + sq0 + 8], a11);
      _mm256_store_ps(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 0], a20);
      _mm256_store_ps(&mixerLinearAccum[(size_t)(oc + 2) * 64 + sq0 + 8], a21);
      _mm256_store_ps(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 0], a30);
      _mm256_store_ps(&mixerLinearAccum[(size_t)(oc + 3) * 64 + sq0 + 8], a31);
#else
      for (int t = 0; t < 4; ++t) {
        float *m = &mixerLinearAccum[(size_t)(oc + t) * 64 + sq0];
        for (int p = 0; p < numPlanes; ++p) {
          const float w = wRows[p][oc + t];
          const float *inP = planes[p] + sq0;
          for (int sq = 0; sq < 16; ++sq)
            m[sq] += inP[sq] * w;
        }
      }
#endif
    }
  }
}

static inline void mixer_full_accum_relu_simd(
    const float *mixerB, const float *gproj, const float *const *planes,
    const float *const *wRows, int numPlanes, int nf,
    float *HOT_RESTRICT mixerLinearAccum, float *HOT_RESTRICT mixerReluCache) {
  for (int sq0 = 0; sq0 < 64; sq0 += 16) {
    for (int oc = 0; oc < nf; oc += 4) {
#if defined(__ARM_NEON) && defined(__aarch64__)
      const float32x4_t vzero = vdupq_n_f32(0.0f);
      float32x4_t a00 = vdupq_n_f32(mixerB[oc + 0]), a01 = a00, a02 = a00,
                  a03 = a00;
      float32x4_t a10 = vdupq_n_f32(mixerB[oc + 1]), a11 = a10, a12 = a10,
                  a13 = a10;
      float32x4_t a20 = vdupq_n_f32(mixerB[oc + 2]), a21 = a20, a22 = a20,
                  a23 = a20;
      float32x4_t a30 = vdupq_n_f32(mixerB[oc + 3]), a31 = a30, a32 = a30,
                  a33 = a30;

      for (int p = 0; p < numPlanes; ++p) {
        const float *inP = planes[p] + sq0;
        const float32x4_t x0 = vld1q_f32(inP + 0);
        const float32x4_t x1 = vld1q_f32(inP + 4);
        const float32x4_t x2 = vld1q_f32(inP + 8);
        const float32x4_t x3 = vld1q_f32(inP + 12);
        const float32x4_t vw = vld1q_f32(wRows[p] + oc);

        a00 = vfmaq_laneq_f32(a00, x0, vw, 0);
        a01 = vfmaq_laneq_f32(a01, x1, vw, 0);
        a02 = vfmaq_laneq_f32(a02, x2, vw, 0);
        a03 = vfmaq_laneq_f32(a03, x3, vw, 0);

        a10 = vfmaq_laneq_f32(a10, x0, vw, 1);
        a11 = vfmaq_laneq_f32(a11, x1, vw, 1);
        a12 = vfmaq_laneq_f32(a12, x2, vw, 1);
        a13 = vfmaq_laneq_f32(a13, x3, vw, 1);

        a20 = vfmaq_laneq_f32(a20, x0, vw, 2);
        a21 = vfmaq_laneq_f32(a21, x1, vw, 2);
        a22 = vfmaq_laneq_f32(a22, x2, vw, 2);
        a23 = vfmaq_laneq_f32(a23, x3, vw, 2);

        a30 = vfmaq_laneq_f32(a30, x0, vw, 3);
        a31 = vfmaq_laneq_f32(a31, x1, vw, 3);
        a32 = vfmaq_laneq_f32(a32, x2, vw, 3);
        a33 = vfmaq_laneq_f32(a33, x3, vw, 3);
      }

      auto store_pair = [&](int o, float32x4_t v0, float32x4_t v1,
                            float32x4_t v2, float32x4_t v3) {
        const size_t base = (size_t)o * 64 + sq0;
        vst1q_f32(&mixerLinearAccum[base + 0], v0);
        vst1q_f32(&mixerLinearAccum[base + 4], v1);
        vst1q_f32(&mixerLinearAccum[base + 8], v2);
        vst1q_f32(&mixerLinearAccum[base + 12], v3);
        const float32x4_t g = vdupq_n_f32(gproj[o]);
        vst1q_f32(&mixerReluCache[base + 0],
                  vmaxq_f32(vzero, vaddq_f32(v0, g)));
        vst1q_f32(&mixerReluCache[base + 4],
                  vmaxq_f32(vzero, vaddq_f32(v1, g)));
        vst1q_f32(&mixerReluCache[base + 8],
                  vmaxq_f32(vzero, vaddq_f32(v2, g)));
        vst1q_f32(&mixerReluCache[base + 12],
                  vmaxq_f32(vzero, vaddq_f32(v3, g)));
      };
      store_pair(oc + 0, a00, a01, a02, a03);
      store_pair(oc + 1, a10, a11, a12, a13);
      store_pair(oc + 2, a20, a21, a22, a23);
      store_pair(oc + 3, a30, a31, a32, a33);
#elif defined(__AVX2__)
      const __m256 vzero = _mm256_setzero_ps();
      __m256 a00 = _mm256_set1_ps(mixerB[oc + 0]), a01 = a00;
      __m256 a10 = _mm256_set1_ps(mixerB[oc + 1]), a11 = a10;
      __m256 a20 = _mm256_set1_ps(mixerB[oc + 2]), a21 = a20;
      __m256 a30 = _mm256_set1_ps(mixerB[oc + 3]), a31 = a30;

      for (int p = 0; p < numPlanes; ++p) {
        const float *inP = planes[p] + sq0;
        const __m256 x0 = _mm256_load_ps(inP + 0);
        const __m256 x1 = _mm256_load_ps(inP + 8);
        const float *w = wRows[p] + oc;
        a00 = avx2_fmadd_ps(x0, _mm256_set1_ps(w[0]), a00);
        a01 = avx2_fmadd_ps(x1, _mm256_set1_ps(w[0]), a01);
        a10 = avx2_fmadd_ps(x0, _mm256_set1_ps(w[1]), a10);
        a11 = avx2_fmadd_ps(x1, _mm256_set1_ps(w[1]), a11);
        a20 = avx2_fmadd_ps(x0, _mm256_set1_ps(w[2]), a20);
        a21 = avx2_fmadd_ps(x1, _mm256_set1_ps(w[2]), a21);
        a30 = avx2_fmadd_ps(x0, _mm256_set1_ps(w[3]), a30);
        a31 = avx2_fmadd_ps(x1, _mm256_set1_ps(w[3]), a31);
      }
      auto store_pair = [&](int o, __m256 v0, __m256 v1) {
        const size_t base = (size_t)o * 64 + sq0;
        _mm256_store_ps(&mixerLinearAccum[base + 0], v0);
        _mm256_store_ps(&mixerLinearAccum[base + 8], v1);
        const __m256 g = _mm256_set1_ps(gproj[o]);
        _mm256_store_ps(&mixerReluCache[base + 0],
                        _mm256_max_ps(vzero, _mm256_add_ps(v0, g)));
        _mm256_store_ps(&mixerReluCache[base + 8],
                        _mm256_max_ps(vzero, _mm256_add_ps(v1, g)));
      };
      store_pair(oc + 0, a00, a01);
      store_pair(oc + 1, a10, a11);
      store_pair(oc + 2, a20, a21);
      store_pair(oc + 3, a30, a31);
#elif defined(__wasm_simd128__)
      const v128_t vzero = wasm_f32x4_splat(0.0f);
      for (int sub = 0; sub < 4; sub += 2) {
        const int o0 = oc + sub + 0;
        const int o1 = oc + sub + 1;
        v128_t a00 = wasm_f32x4_splat(mixerB[o0]), a01 = a00, a02 = a00,
               a03 = a00;
        v128_t a10 = wasm_f32x4_splat(mixerB[o1]), a11 = a10, a12 = a10,
               a13 = a10;
        for (int p = 0; p < numPlanes; ++p) {
          const float *inP = planes[p] + sq0;
          const v128_t x0 = wasm_v128_load(inP + 0);
          const v128_t x1 = wasm_v128_load(inP + 4);
          const v128_t x2 = wasm_v128_load(inP + 8);
          const v128_t x3 = wasm_v128_load(inP + 12);
          const v128_t vw0 = wasm_f32x4_splat(wRows[p][o0]);
          const v128_t vw1 = wasm_f32x4_splat(wRows[p][o1]);
          a00 = wasm_f32x4_add(a00, wasm_f32x4_mul(x0, vw0));
          a01 = wasm_f32x4_add(a01, wasm_f32x4_mul(x1, vw0));
          a02 = wasm_f32x4_add(a02, wasm_f32x4_mul(x2, vw0));
          a03 = wasm_f32x4_add(a03, wasm_f32x4_mul(x3, vw0));
          a10 = wasm_f32x4_add(a10, wasm_f32x4_mul(x0, vw1));
          a11 = wasm_f32x4_add(a11, wasm_f32x4_mul(x1, vw1));
          a12 = wasm_f32x4_add(a12, wasm_f32x4_mul(x2, vw1));
          a13 = wasm_f32x4_add(a13, wasm_f32x4_mul(x3, vw1));
        }
        auto store_pair = [&](int o, v128_t v0, v128_t v1, v128_t v2,
                              v128_t v3) {
          const size_t base = (size_t)o * 64 + sq0;
          wasm_v128_store(&mixerLinearAccum[base + 0], v0);
          wasm_v128_store(&mixerLinearAccum[base + 4], v1);
          wasm_v128_store(&mixerLinearAccum[base + 8], v2);
          wasm_v128_store(&mixerLinearAccum[base + 12], v3);
          const v128_t g = wasm_f32x4_splat(gproj[o]);
          wasm_v128_store(&mixerReluCache[base + 0],
                          wasm_f32x4_pmax(vzero, wasm_f32x4_add(v0, g)));
          wasm_v128_store(&mixerReluCache[base + 4],
                          wasm_f32x4_pmax(vzero, wasm_f32x4_add(v1, g)));
          wasm_v128_store(&mixerReluCache[base + 8],
                          wasm_f32x4_pmax(vzero, wasm_f32x4_add(v2, g)));
          wasm_v128_store(&mixerReluCache[base + 12],
                          wasm_f32x4_pmax(vzero, wasm_f32x4_add(v3, g)));
        };
        store_pair(o0, a00, a01, a02, a03);
        store_pair(o1, a10, a11, a12, a13);
      }
#else
      for (int t = 0; t < 4; ++t) {
        const int o = oc + t;
        float *lin = &mixerLinearAccum[(size_t)o * 64 + sq0];
        float *rel = &mixerReluCache[(size_t)o * 64 + sq0];
        const float b = mixerB[o];
        for (int sq = 0; sq < 16; ++sq)
          lin[sq] = b;
        for (int p = 0; p < numPlanes; ++p) {
          const float w = wRows[p][o];
          const float *inP = planes[p] + sq0;
          for (int sq = 0; sq < 16; ++sq)
            lin[sq] += inP[sq] * w;
        }
        const float gb = gproj[o];
        for (int sq = 0; sq < 16; ++sq)
          rel[sq] = std::max(0.0f, lin[sq] + gb);
      }
#endif
    }
  }
}

static inline uint64_t mixer_relu_dense_channel_simd(
    const float *HOT_RESTRICT lin, float gb, float *HOT_RESTRICT rel,
    float *HOT_RESTRICT deltaRelu, uint8_t quadMask = 0xFu) {
  uint64_t chDeltaSqMask = 0ULL;
#if defined(__ARM_NEON) && defined(__aarch64__)
  const float32x4_t vzero = vdupq_n_f32(0.0f);
  const float32x4_t vgb = vdupq_n_f32(gb);
  const uint32x4_t kBitMask = {1u, 2u, 4u, 8u};
  for (int q = 0; q < 4; ++q) {
    const int sq = q * 16;
    if (!(quadMask & (1u << q))) {
      vst1q_f32(&deltaRelu[sq + 0], vzero);
      vst1q_f32(&deltaRelu[sq + 4], vzero);
      vst1q_f32(&deltaRelu[sq + 8], vzero);
      vst1q_f32(&deltaRelu[sq + 12], vzero);
      continue;
    }
    const float32x4_t l0 = vld1q_f32(&lin[sq + 0]);
    const float32x4_t l1 = vld1q_f32(&lin[sq + 4]);
    const float32x4_t l2 = vld1q_f32(&lin[sq + 8]);
    const float32x4_t l3 = vld1q_f32(&lin[sq + 12]);

    const float32x4_t n0 = vmaxq_f32(vzero, vaddq_f32(l0, vgb));
    const float32x4_t n1 = vmaxq_f32(vzero, vaddq_f32(l1, vgb));
    const float32x4_t n2 = vmaxq_f32(vzero, vaddq_f32(l2, vgb));
    const float32x4_t n3 = vmaxq_f32(vzero, vaddq_f32(l3, vgb));

    const float32x4_t d0 = vsubq_f32(n0, vld1q_f32(&rel[sq + 0]));
    const float32x4_t d1 = vsubq_f32(n1, vld1q_f32(&rel[sq + 4]));
    const float32x4_t d2 = vsubq_f32(n2, vld1q_f32(&rel[sq + 8]));
    const float32x4_t d3 = vsubq_f32(n3, vld1q_f32(&rel[sq + 12]));

    vst1q_f32(&rel[sq + 0], n0);
    vst1q_f32(&rel[sq + 4], n1);
    vst1q_f32(&rel[sq + 8], n2);
    vst1q_f32(&rel[sq + 12], n3);

    vst1q_f32(&deltaRelu[sq + 0], d0);
    vst1q_f32(&deltaRelu[sq + 4], d1);
    vst1q_f32(&deltaRelu[sq + 8], d2);
    vst1q_f32(&deltaRelu[sq + 12], d3);

    const uint32_t m0 =
        vaddvq_u32(vandq_u32(vmvnq_u32(vceqq_f32(d0, vzero)), kBitMask));
    const uint32_t m1 =
        vaddvq_u32(vandq_u32(vmvnq_u32(vceqq_f32(d1, vzero)), kBitMask));
    const uint32_t m2 =
        vaddvq_u32(vandq_u32(vmvnq_u32(vceqq_f32(d2, vzero)), kBitMask));
    const uint32_t m3 =
        vaddvq_u32(vandq_u32(vmvnq_u32(vceqq_f32(d3, vzero)), kBitMask));
    const uint64_t m16 = m0 | (m1 << 4) | (m2 << 8) | (m3 << 12);
    chDeltaSqMask |= (m16 << sq);
  }
#elif defined(__AVX2__)
  const __m256 vzero = _mm256_setzero_ps();
  const __m256 vgb = _mm256_set1_ps(gb);
  for (int q = 0; q < 4; ++q) {
    const int sq0 = q * 16;
    if (!(quadMask & (1u << q))) {
      _mm256_store_ps(&deltaRelu[sq0 + 0], vzero);
      _mm256_store_ps(&deltaRelu[sq0 + 8], vzero);
      continue;
    }
    for (int sq = sq0; sq < sq0 + 16; sq += 8) {
      const __m256 l = _mm256_load_ps(&lin[sq]);
      const __m256 nv = _mm256_max_ps(vzero, _mm256_add_ps(l, vgb));
      const __m256 dv = _mm256_sub_ps(nv, _mm256_load_ps(&rel[sq]));
      _mm256_store_ps(&rel[sq], nv);
      _mm256_store_ps(&deltaRelu[sq], dv);
      const uint32_t m8 = static_cast<uint32_t>(
          _mm256_movemask_ps(_mm256_cmp_ps(dv, vzero, _CMP_NEQ_OQ)));
      chDeltaSqMask |= (static_cast<uint64_t>(m8) << sq);
    }
  }
#elif defined(__wasm_simd128__)
  const v128_t vzero = wasm_f32x4_splat(0.0f);
  const v128_t vgb = wasm_f32x4_splat(gb);
  for (int q = 0; q < 4; ++q) {
    const int sq0 = q * 16;
    if (!(quadMask & (1u << q))) {
      wasm_v128_store(&deltaRelu[sq0 + 0], vzero);
      wasm_v128_store(&deltaRelu[sq0 + 4], vzero);
      wasm_v128_store(&deltaRelu[sq0 + 8], vzero);
      wasm_v128_store(&deltaRelu[sq0 + 12], vzero);
      continue;
    }
    for (int sq = sq0; sq < sq0 + 16; sq += 4) {
      const v128_t l = wasm_v128_load(&lin[sq]);
      const v128_t nv = wasm_f32x4_pmax(vzero, wasm_f32x4_add(l, vgb));
      const v128_t dv = wasm_f32x4_sub(nv, wasm_v128_load(&rel[sq]));
      wasm_v128_store(&rel[sq], nv);
      wasm_v128_store(&deltaRelu[sq], dv);
      const uint32_t m4 =
          static_cast<uint32_t>(wasm_i32x4_bitmask(wasm_f32x4_ne(dv, vzero)));
      chDeltaSqMask |= (static_cast<uint64_t>(m4) << sq);
    }
  }
#else
  for (int q = 0; q < 4; ++q) {
    const int sq0 = q * 16;
    if (!(quadMask & (1u << q))) {
      std::memset(&deltaRelu[sq0], 0, 16 * sizeof(float));
      continue;
    }
    for (int sq = sq0; sq < sq0 + 16; ++sq) {
      const float nv = std::max(0.0f, lin[sq] + gb);
      const float d = nv - rel[sq];
      rel[sq] = nv;
      deltaRelu[sq] = d;
      if (d != 0.0f)
        chDeltaSqMask |= (1ULL << sq);
    }
  }
#endif
  return chDeltaSqMask;
}

static inline void expert_hidden_accum_from_nz_simd(
    const float *HOT_RESTRICT wHT, const uint16_t *nzIdx, const float *nzVal,
    int nzCount, int eh, float *HOT_RESTRICT hacc) {
#if defined(__ARM_NEON) && defined(__aarch64__)
  int out = 0;
  for (; out + 64 <= eh; out += 64) {
    float32x4_t a0 = vld1q_f32(&hacc[out + 0]);
    float32x4_t a1 = vld1q_f32(&hacc[out + 4]);
    float32x4_t a2 = vld1q_f32(&hacc[out + 8]);
    float32x4_t a3 = vld1q_f32(&hacc[out + 12]);
    float32x4_t a4 = vld1q_f32(&hacc[out + 16]);
    float32x4_t a5 = vld1q_f32(&hacc[out + 20]);
    float32x4_t a6 = vld1q_f32(&hacc[out + 24]);
    float32x4_t a7 = vld1q_f32(&hacc[out + 28]);
    float32x4_t a8 = vld1q_f32(&hacc[out + 32]);
    float32x4_t a9 = vld1q_f32(&hacc[out + 36]);
    float32x4_t a10 = vld1q_f32(&hacc[out + 40]);
    float32x4_t a11 = vld1q_f32(&hacc[out + 44]);
    float32x4_t a12 = vld1q_f32(&hacc[out + 48]);
    float32x4_t a13 = vld1q_f32(&hacc[out + 52]);
    float32x4_t a14 = vld1q_f32(&hacc[out + 56]);
    float32x4_t a15 = vld1q_f32(&hacc[out + 60]);

    int k = 0;
    for (; k + 4 <= nzCount; k += 4) {
      if (k + 8 < nzCount) {
        __builtin_prefetch(&wHT[(size_t)nzIdx[k + 4] * eh + out]);
        __builtin_prefetch(&wHT[(size_t)nzIdx[k + 5] * eh + out]);
        __builtin_prefetch(&wHT[(size_t)nzIdx[k + 6] * eh + out]);
        __builtin_prefetch(&wHT[(size_t)nzIdx[k + 7] * eh + out]);
      }
      const float d0 = nzVal[k + 0];
      const float d1 = nzVal[k + 1];
      const float d2 = nzVal[k + 2];
      const float d3 = nzVal[k + 3];
      const float *w0 = &wHT[(size_t)nzIdx[k + 0] * eh + out];
      const float *w1 = &wHT[(size_t)nzIdx[k + 1] * eh + out];
      const float *w2 = &wHT[(size_t)nzIdx[k + 2] * eh + out];
      const float *w3 = &wHT[(size_t)nzIdx[k + 3] * eh + out];

      auto accum_row = [&](const float *wp, float d) {
        a0 = vfmaq_n_f32(a0, vld1q_f32(wp + 0), d);
        a1 = vfmaq_n_f32(a1, vld1q_f32(wp + 4), d);
        a2 = vfmaq_n_f32(a2, vld1q_f32(wp + 8), d);
        a3 = vfmaq_n_f32(a3, vld1q_f32(wp + 12), d);
        a4 = vfmaq_n_f32(a4, vld1q_f32(wp + 16), d);
        a5 = vfmaq_n_f32(a5, vld1q_f32(wp + 20), d);
        a6 = vfmaq_n_f32(a6, vld1q_f32(wp + 24), d);
        a7 = vfmaq_n_f32(a7, vld1q_f32(wp + 28), d);
        a8 = vfmaq_n_f32(a8, vld1q_f32(wp + 32), d);
        a9 = vfmaq_n_f32(a9, vld1q_f32(wp + 36), d);
        a10 = vfmaq_n_f32(a10, vld1q_f32(wp + 40), d);
        a11 = vfmaq_n_f32(a11, vld1q_f32(wp + 44), d);
        a12 = vfmaq_n_f32(a12, vld1q_f32(wp + 48), d);
        a13 = vfmaq_n_f32(a13, vld1q_f32(wp + 52), d);
        a14 = vfmaq_n_f32(a14, vld1q_f32(wp + 56), d);
        a15 = vfmaq_n_f32(a15, vld1q_f32(wp + 60), d);
      };
      accum_row(w0, d0);
      accum_row(w1, d1);
      accum_row(w2, d2);
      accum_row(w3, d3);
    }
    for (; k < nzCount; ++k) {
      const float d0 = nzVal[k];
      const float *w0 = &wHT[(size_t)nzIdx[k] * eh + out];
      a0 = vfmaq_n_f32(a0, vld1q_f32(w0 + 0), d0);
      a1 = vfmaq_n_f32(a1, vld1q_f32(w0 + 4), d0);
      a2 = vfmaq_n_f32(a2, vld1q_f32(w0 + 8), d0);
      a3 = vfmaq_n_f32(a3, vld1q_f32(w0 + 12), d0);
      a4 = vfmaq_n_f32(a4, vld1q_f32(w0 + 16), d0);
      a5 = vfmaq_n_f32(a5, vld1q_f32(w0 + 20), d0);
      a6 = vfmaq_n_f32(a6, vld1q_f32(w0 + 24), d0);
      a7 = vfmaq_n_f32(a7, vld1q_f32(w0 + 28), d0);
      a8 = vfmaq_n_f32(a8, vld1q_f32(w0 + 32), d0);
      a9 = vfmaq_n_f32(a9, vld1q_f32(w0 + 36), d0);
      a10 = vfmaq_n_f32(a10, vld1q_f32(w0 + 40), d0);
      a11 = vfmaq_n_f32(a11, vld1q_f32(w0 + 44), d0);
      a12 = vfmaq_n_f32(a12, vld1q_f32(w0 + 48), d0);
      a13 = vfmaq_n_f32(a13, vld1q_f32(w0 + 52), d0);
      a14 = vfmaq_n_f32(a14, vld1q_f32(w0 + 56), d0);
      a15 = vfmaq_n_f32(a15, vld1q_f32(w0 + 60), d0);
    }

    vst1q_f32(&hacc[out + 0], a0);
    vst1q_f32(&hacc[out + 4], a1);
    vst1q_f32(&hacc[out + 8], a2);
    vst1q_f32(&hacc[out + 12], a3);
    vst1q_f32(&hacc[out + 16], a4);
    vst1q_f32(&hacc[out + 20], a5);
    vst1q_f32(&hacc[out + 24], a6);
    vst1q_f32(&hacc[out + 28], a7);
    vst1q_f32(&hacc[out + 32], a8);
    vst1q_f32(&hacc[out + 36], a9);
    vst1q_f32(&hacc[out + 40], a10);
    vst1q_f32(&hacc[out + 44], a11);
    vst1q_f32(&hacc[out + 48], a12);
    vst1q_f32(&hacc[out + 52], a13);
    vst1q_f32(&hacc[out + 56], a14);
    vst1q_f32(&hacc[out + 60], a15);
  }
  for (; out < eh; out += 8) {
    float32x4_t a0 = vld1q_f32(&hacc[out + 0]);
    float32x4_t a1 = vld1q_f32(&hacc[out + 4]);
    for (int k = 0; k < nzCount; ++k) {
      const float d0 = nzVal[k];
      const float *w0 = &wHT[(size_t)nzIdx[k] * eh + out];
      a0 = vfmaq_n_f32(a0, vld1q_f32(w0 + 0), d0);
      a1 = vfmaq_n_f32(a1, vld1q_f32(w0 + 4), d0);
    }
    vst1q_f32(&hacc[out + 0], a0);
    vst1q_f32(&hacc[out + 4], a1);
  }
#elif defined(__AVX2__)
  int out = 0;
  for (; out + 64 <= eh; out += 64) {
    __m256 a0 = _mm256_load_ps(&hacc[out + 0]);
    __m256 a1 = _mm256_load_ps(&hacc[out + 8]);
    __m256 a2 = _mm256_load_ps(&hacc[out + 16]);
    __m256 a3 = _mm256_load_ps(&hacc[out + 24]);
    __m256 a4 = _mm256_load_ps(&hacc[out + 32]);
    __m256 a5 = _mm256_load_ps(&hacc[out + 40]);
    __m256 a6 = _mm256_load_ps(&hacc[out + 48]);
    __m256 a7 = _mm256_load_ps(&hacc[out + 56]);

    int k = 0;
    for (; k + 4 <= nzCount; k += 4) {
      if (k + 8 < nzCount) {
        __builtin_prefetch(&wHT[(size_t)nzIdx[k + 4] * eh + out]);
        __builtin_prefetch(&wHT[(size_t)nzIdx[k + 5] * eh + out]);
        __builtin_prefetch(&wHT[(size_t)nzIdx[k + 6] * eh + out]);
        __builtin_prefetch(&wHT[(size_t)nzIdx[k + 7] * eh + out]);
      }
      const __m256 vd0 = _mm256_set1_ps(nzVal[k + 0]);
      const __m256 vd1 = _mm256_set1_ps(nzVal[k + 1]);
      const __m256 vd2 = _mm256_set1_ps(nzVal[k + 2]);
      const __m256 vd3 = _mm256_set1_ps(nzVal[k + 3]);
      const float *w0 = &wHT[(size_t)nzIdx[k + 0] * eh + out];
      const float *w1 = &wHT[(size_t)nzIdx[k + 1] * eh + out];
      const float *w2 = &wHT[(size_t)nzIdx[k + 2] * eh + out];
      const float *w3 = &wHT[(size_t)nzIdx[k + 3] * eh + out];

      auto accum_row = [&](const float *wp, __m256 vd) {
        a0 = avx2_fmadd_ps(_mm256_load_ps(wp + 0), vd, a0);
        a1 = avx2_fmadd_ps(_mm256_load_ps(wp + 8), vd, a1);
        a2 = avx2_fmadd_ps(_mm256_load_ps(wp + 16), vd, a2);
        a3 = avx2_fmadd_ps(_mm256_load_ps(wp + 24), vd, a3);
        a4 = avx2_fmadd_ps(_mm256_load_ps(wp + 32), vd, a4);
        a5 = avx2_fmadd_ps(_mm256_load_ps(wp + 40), vd, a5);
        a6 = avx2_fmadd_ps(_mm256_load_ps(wp + 48), vd, a6);
        a7 = avx2_fmadd_ps(_mm256_load_ps(wp + 56), vd, a7);
      };
      accum_row(w0, vd0);
      accum_row(w1, vd1);
      accum_row(w2, vd2);
      accum_row(w3, vd3);
    }
    for (; k < nzCount; ++k) {
      const __m256 vd0 = _mm256_set1_ps(nzVal[k]);
      const float *w0 = &wHT[(size_t)nzIdx[k] * eh + out];
      a0 = avx2_fmadd_ps(_mm256_load_ps(w0 + 0), vd0, a0);
      a1 = avx2_fmadd_ps(_mm256_load_ps(w0 + 8), vd0, a1);
      a2 = avx2_fmadd_ps(_mm256_load_ps(w0 + 16), vd0, a2);
      a3 = avx2_fmadd_ps(_mm256_load_ps(w0 + 24), vd0, a3);
      a4 = avx2_fmadd_ps(_mm256_load_ps(w0 + 32), vd0, a4);
      a5 = avx2_fmadd_ps(_mm256_load_ps(w0 + 40), vd0, a5);
      a6 = avx2_fmadd_ps(_mm256_load_ps(w0 + 48), vd0, a6);
      a7 = avx2_fmadd_ps(_mm256_load_ps(w0 + 56), vd0, a7);
    }

    _mm256_store_ps(&hacc[out + 0], a0);
    _mm256_store_ps(&hacc[out + 8], a1);
    _mm256_store_ps(&hacc[out + 16], a2);
    _mm256_store_ps(&hacc[out + 24], a3);
    _mm256_store_ps(&hacc[out + 32], a4);
    _mm256_store_ps(&hacc[out + 40], a5);
    _mm256_store_ps(&hacc[out + 48], a6);
    _mm256_store_ps(&hacc[out + 56], a7);
  }
  for (; out < eh; out += 8) {
    __m256 a = _mm256_load_ps(&hacc[out]);
    for (int k = 0; k < nzCount; ++k) {
      a = avx2_fmadd_ps(_mm256_load_ps(&wHT[(size_t)nzIdx[k] * eh + out]),
                        _mm256_set1_ps(nzVal[k]), a);
    }
    _mm256_store_ps(&hacc[out], a);
  }
#elif defined(__wasm_simd128__)
  int out = 0;
  for (; out + 32 <= eh; out += 32) {
    v128_t a0 = wasm_v128_load(&hacc[out + 0]);
    v128_t a1 = wasm_v128_load(&hacc[out + 4]);
    v128_t a2 = wasm_v128_load(&hacc[out + 8]);
    v128_t a3 = wasm_v128_load(&hacc[out + 12]);
    v128_t a4 = wasm_v128_load(&hacc[out + 16]);
    v128_t a5 = wasm_v128_load(&hacc[out + 20]);
    v128_t a6 = wasm_v128_load(&hacc[out + 24]);
    v128_t a7 = wasm_v128_load(&hacc[out + 28]);
    for (int k = 0; k < nzCount; ++k) {
      const v128_t vd = wasm_f32x4_splat(nzVal[k]);
      const float *w0 = &wHT[(size_t)nzIdx[k] * eh + out];
      a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(wasm_v128_load(w0 + 0), vd));
      a1 = wasm_f32x4_add(a1, wasm_f32x4_mul(wasm_v128_load(w0 + 4), vd));
      a2 = wasm_f32x4_add(a2, wasm_f32x4_mul(wasm_v128_load(w0 + 8), vd));
      a3 = wasm_f32x4_add(a3, wasm_f32x4_mul(wasm_v128_load(w0 + 12), vd));
      a4 = wasm_f32x4_add(a4, wasm_f32x4_mul(wasm_v128_load(w0 + 16), vd));
      a5 = wasm_f32x4_add(a5, wasm_f32x4_mul(wasm_v128_load(w0 + 20), vd));
      a6 = wasm_f32x4_add(a6, wasm_f32x4_mul(wasm_v128_load(w0 + 24), vd));
      a7 = wasm_f32x4_add(a7, wasm_f32x4_mul(wasm_v128_load(w0 + 28), vd));
    }
    wasm_v128_store(&hacc[out + 0], a0);
    wasm_v128_store(&hacc[out + 4], a1);
    wasm_v128_store(&hacc[out + 8], a2);
    wasm_v128_store(&hacc[out + 12], a3);
    wasm_v128_store(&hacc[out + 16], a4);
    wasm_v128_store(&hacc[out + 20], a5);
    wasm_v128_store(&hacc[out + 24], a6);
    wasm_v128_store(&hacc[out + 28], a7);
  }
  for (; out < eh; out += 4) {
    v128_t a = wasm_v128_load(&hacc[out]);
    for (int k = 0; k < nzCount; ++k) {
      a = wasm_f32x4_add(
          a, wasm_f32x4_mul(wasm_v128_load(&wHT[(size_t)nzIdx[k] * eh + out]),
                            wasm_f32x4_splat(nzVal[k])));
    }
    wasm_v128_store(&hacc[out], a);
  }
#else
  int out = 0;
  for (; out + 8 <= eh; out += 8) {
    float a0 = hacc[out + 0], a1 = hacc[out + 1], a2 = hacc[out + 2],
          a3 = hacc[out + 3];
    float a4 = hacc[out + 4], a5 = hacc[out + 5], a6 = hacc[out + 6],
          a7 = hacc[out + 7];
    for (int k = 0; k < nzCount; ++k) {
      const float d0 = nzVal[k];
      const float *HOT_RESTRICT w0 = &wHT[(size_t)nzIdx[k] * eh + out];
      a0 += d0 * w0[0];
      a1 += d0 * w0[1];
      a2 += d0 * w0[2];
      a3 += d0 * w0[3];
      a4 += d0 * w0[4];
      a5 += d0 * w0[5];
      a6 += d0 * w0[6];
      a7 += d0 * w0[7];
    }
    hacc[out + 0] = a0;
    hacc[out + 1] = a1;
    hacc[out + 2] = a2;
    hacc[out + 3] = a3;
    hacc[out + 4] = a4;
    hacc[out + 5] = a5;
    hacc[out + 6] = a6;
    hacc[out + 7] = a7;
  }
  for (; out < eh; ++out) {
    float a = hacc[out];
    for (int k = 0; k < nzCount; ++k)
      a += nzVal[k] * wHT[(size_t)nzIdx[k] * eh + out];
    hacc[out] = a;
  }
#endif
}

#if IO_CHESS_HAS_AVX2_F16C
static inline void expert_hidden_accum_from_nz_f16c_simd(
    const uint16_t *HOT_RESTRICT wHT, const uint16_t *nzIdx, const float *nzVal,
    int nzCount, int eh, float *HOT_RESTRICT hacc) {
  int out = 0;
  for (; out + 64 <= eh; out += 64) {
    __m256 a0 = _mm256_load_ps(&hacc[out + 0]);
    __m256 a1 = _mm256_load_ps(&hacc[out + 8]);
    __m256 a2 = _mm256_load_ps(&hacc[out + 16]);
    __m256 a3 = _mm256_load_ps(&hacc[out + 24]);
    __m256 a4 = _mm256_load_ps(&hacc[out + 32]);
    __m256 a5 = _mm256_load_ps(&hacc[out + 40]);
    __m256 a6 = _mm256_load_ps(&hacc[out + 48]);
    __m256 a7 = _mm256_load_ps(&hacc[out + 56]);

    int k = 0;
    for (; k + 4 <= nzCount; k += 4) {
      if (k + 8 < nzCount) {
        __builtin_prefetch(&wHT[(size_t)nzIdx[k + 4] * eh + out]);
        __builtin_prefetch(&wHT[(size_t)nzIdx[k + 5] * eh + out]);
        __builtin_prefetch(&wHT[(size_t)nzIdx[k + 6] * eh + out]);
        __builtin_prefetch(&wHT[(size_t)nzIdx[k + 7] * eh + out]);
      }
      const __m256 vd0 = _mm256_set1_ps(nzVal[k + 0]);
      const __m256 vd1 = _mm256_set1_ps(nzVal[k + 1]);
      const __m256 vd2 = _mm256_set1_ps(nzVal[k + 2]);
      const __m256 vd3 = _mm256_set1_ps(nzVal[k + 3]);
      const uint16_t *w0 = &wHT[(size_t)nzIdx[k + 0] * eh + out];
      const uint16_t *w1 = &wHT[(size_t)nzIdx[k + 1] * eh + out];
      const uint16_t *w2 = &wHT[(size_t)nzIdx[k + 2] * eh + out];
      const uint16_t *w3 = &wHT[(size_t)nzIdx[k + 3] * eh + out];

      auto accum_row = [&](const uint16_t *wp, __m256 vd) {
        a0 = avx2_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(
                               reinterpret_cast<const __m128i *>(wp + 0))),
                           vd, a0);
        a1 = avx2_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(
                               reinterpret_cast<const __m128i *>(wp + 8))),
                           vd, a1);
        a2 = avx2_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(
                               reinterpret_cast<const __m128i *>(wp + 16))),
                           vd, a2);
        a3 = avx2_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(
                               reinterpret_cast<const __m128i *>(wp + 24))),
                           vd, a3);
        a4 = avx2_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(
                               reinterpret_cast<const __m128i *>(wp + 32))),
                           vd, a4);
        a5 = avx2_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(
                               reinterpret_cast<const __m128i *>(wp + 40))),
                           vd, a5);
        a6 = avx2_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(
                               reinterpret_cast<const __m128i *>(wp + 48))),
                           vd, a6);
        a7 = avx2_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(
                               reinterpret_cast<const __m128i *>(wp + 56))),
                           vd, a7);
      };
      accum_row(w0, vd0);
      accum_row(w1, vd1);
      accum_row(w2, vd2);
      accum_row(w3, vd3);
    }
    for (; k < nzCount; ++k) {
      const __m256 vd0 = _mm256_set1_ps(nzVal[k]);
      const uint16_t *w0 = &wHT[(size_t)nzIdx[k] * eh + out];
      a0 = avx2_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(
                             reinterpret_cast<const __m128i *>(w0 + 0))),
                         vd0, a0);
      a1 = avx2_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(
                             reinterpret_cast<const __m128i *>(w0 + 8))),
                         vd0, a1);
      a2 = avx2_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(
                             reinterpret_cast<const __m128i *>(w0 + 16))),
                         vd0, a2);
      a3 = avx2_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(
                             reinterpret_cast<const __m128i *>(w0 + 24))),
                         vd0, a3);
      a4 = avx2_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(
                             reinterpret_cast<const __m128i *>(w0 + 32))),
                         vd0, a4);
      a5 = avx2_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(
                             reinterpret_cast<const __m128i *>(w0 + 40))),
                         vd0, a5);
      a6 = avx2_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(
                             reinterpret_cast<const __m128i *>(w0 + 48))),
                         vd0, a6);
      a7 = avx2_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(
                             reinterpret_cast<const __m128i *>(w0 + 56))),
                         vd0, a7);
    }

    _mm256_store_ps(&hacc[out + 0], a0);
    _mm256_store_ps(&hacc[out + 8], a1);
    _mm256_store_ps(&hacc[out + 16], a2);
    _mm256_store_ps(&hacc[out + 24], a3);
    _mm256_store_ps(&hacc[out + 32], a4);
    _mm256_store_ps(&hacc[out + 40], a5);
    _mm256_store_ps(&hacc[out + 48], a6);
    _mm256_store_ps(&hacc[out + 56], a7);
  }
  for (; out < eh; out += 8) {
    __m256 a = _mm256_load_ps(&hacc[out]);
    for (int k = 0; k < nzCount; ++k) {
      a = avx2_fmadd_ps(
          _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(
              &wHT[(size_t)nzIdx[k] * eh + out]))),
          _mm256_set1_ps(nzVal[k]), a);
    }
    _mm256_store_ps(&hacc[out], a);
  }
}
#endif // IO_CHESS_HAS_AVX2_F16C

static inline void run_expert_head_simd(const float *HOT_RESTRICT hacc,
                                        const float *HOT_RESTRICT wWdl,
                                        const float *HOT_RESTRICT bWdl, int eh,
                                        float out_wdl[3],
                                        const float *HOT_RESTRICT wH2 = nullptr,
                                        const float *HOT_RESTRICT bH2 = nullptr,
                                        int eh2 = 0,
                                        const float *HOT_RESTRICT wH2T = nullptr
#if IO_CHESS_HAS_AVX2_F16C
                                        ,
                                        const uint16_t *HOT_RESTRICT wH2T_f16 = nullptr
#endif
) {
  float wdl_logits[3] = {bWdl[0], bWdl[1], bWdl[2]};
  if (eh2 == 64 && bH2 != nullptr &&
      (wH2T != nullptr
#if IO_CHESS_HAS_AVX2_F16C
       || wH2T_f16 != nullptr
#endif
       )) {
#if defined(__ARM_NEON) && defined(__aarch64__)
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const uint32x4_t kMask4 = {1u, 2u, 4u, 8u};
    float32x4_t a0 = vld1q_f32(&bH2[0]);
    float32x4_t a1 = vld1q_f32(&bH2[4]);
    float32x4_t a2 = vld1q_f32(&bH2[8]);
    float32x4_t a3 = vld1q_f32(&bH2[12]);
    float32x4_t a4 = vld1q_f32(&bH2[16]);
    float32x4_t a5 = vld1q_f32(&bH2[20]);
    float32x4_t a6 = vld1q_f32(&bH2[24]);
    float32x4_t a7 = vld1q_f32(&bH2[28]);
    float32x4_t a8 = vld1q_f32(&bH2[32]);
    float32x4_t a9 = vld1q_f32(&bH2[36]);
    float32x4_t a10 = vld1q_f32(&bH2[40]);
    float32x4_t a11 = vld1q_f32(&bH2[44]);
    float32x4_t a12 = vld1q_f32(&bH2[48]);
    float32x4_t a13 = vld1q_f32(&bH2[52]);
    float32x4_t a14 = vld1q_f32(&bH2[56]);
    float32x4_t a15 = vld1q_f32(&bH2[60]);
    for (int h = 0; h < eh; h += 4) {
      const float32x4_t v = vld1q_f32(&hacc[h]);
      uint32_t m = vaddvq_u32(vandq_u32(vcgtq_f32(v, vzero), kMask4));
      if (m) {
        alignas(16) float buf[4];
        vst1q_f32(buf, v);
        while (m) {
          const int lane = __builtin_ctz(m);
          m &= (m - 1u);
          const float hv = buf[lane];
          const float *wp = &wH2T[(size_t)(h + lane) * 64];
          a0 = vfmaq_n_f32(a0, vld1q_f32(wp + 0), hv);
          a1 = vfmaq_n_f32(a1, vld1q_f32(wp + 4), hv);
          a2 = vfmaq_n_f32(a2, vld1q_f32(wp + 8), hv);
          a3 = vfmaq_n_f32(a3, vld1q_f32(wp + 12), hv);
          a4 = vfmaq_n_f32(a4, vld1q_f32(wp + 16), hv);
          a5 = vfmaq_n_f32(a5, vld1q_f32(wp + 20), hv);
          a6 = vfmaq_n_f32(a6, vld1q_f32(wp + 24), hv);
          a7 = vfmaq_n_f32(a7, vld1q_f32(wp + 28), hv);
          a8 = vfmaq_n_f32(a8, vld1q_f32(wp + 32), hv);
          a9 = vfmaq_n_f32(a9, vld1q_f32(wp + 36), hv);
          a10 = vfmaq_n_f32(a10, vld1q_f32(wp + 40), hv);
          a11 = vfmaq_n_f32(a11, vld1q_f32(wp + 44), hv);
          a12 = vfmaq_n_f32(a12, vld1q_f32(wp + 48), hv);
          a13 = vfmaq_n_f32(a13, vld1q_f32(wp + 52), hv);
          a14 = vfmaq_n_f32(a14, vld1q_f32(wp + 56), hv);
          a15 = vfmaq_n_f32(a15, vld1q_f32(wp + 60), hv);
        }
      }
    }
    const float *w0 = &wWdl[0];
    const float *w1 = &wWdl[64];
    const float *w2 = &wWdl[128];
    float32x4_t o0 = vzero, o1 = vzero, o2 = vzero;
    auto acc_wdl = [&](float32x4_t reg, int idx) {
      const float32x4_t hv = vmaxq_f32(vzero, reg);
      o0 = vfmaq_f32(o0, hv, vld1q_f32(&w0[idx]));
      o1 = vfmaq_f32(o1, hv, vld1q_f32(&w1[idx]));
      o2 = vfmaq_f32(o2, hv, vld1q_f32(&w2[idx]));
    };
    acc_wdl(a0, 0);
    acc_wdl(a1, 4);
    acc_wdl(a2, 8);
    acc_wdl(a3, 12);
    acc_wdl(a4, 16);
    acc_wdl(a5, 20);
    acc_wdl(a6, 24);
    acc_wdl(a7, 28);
    acc_wdl(a8, 32);
    acc_wdl(a9, 36);
    acc_wdl(a10, 40);
    acc_wdl(a11, 44);
    acc_wdl(a12, 48);
    acc_wdl(a13, 52);
    acc_wdl(a14, 56);
    acc_wdl(a15, 60);
    wdl_logits[0] += vaddvq_f32(o0);
    wdl_logits[1] += vaddvq_f32(o1);
    wdl_logits[2] += vaddvq_f32(o2);
#elif defined(__AVX2__)
    const __m256 vzero = _mm256_setzero_ps();
    __m256 a0 = _mm256_loadu_ps(&bH2[0]);
    __m256 a1 = _mm256_loadu_ps(&bH2[8]);
    __m256 a2 = _mm256_loadu_ps(&bH2[16]);
    __m256 a3 = _mm256_loadu_ps(&bH2[24]);
    __m256 a4 = _mm256_loadu_ps(&bH2[32]);
    __m256 a5 = _mm256_loadu_ps(&bH2[40]);
    __m256 a6 = _mm256_loadu_ps(&bH2[48]);
    __m256 a7 = _mm256_loadu_ps(&bH2[56]);
    for (int h = 0; h < eh; h += 8) {
      const __m256 v = _mm256_loadu_ps(&hacc[h]);
      uint32_t m = static_cast<uint32_t>(
          _mm256_movemask_ps(_mm256_cmp_ps(v, vzero, _CMP_GT_OQ)));
      while (m) {
        const int lane = __builtin_ctz(m);
        m &= (m - 1u);
        const __m256 hv = _mm256_set1_ps(hacc[h + lane]);
#if IO_CHESS_HAS_AVX2_F16C
        if (wH2T_f16 != nullptr) {
          const uint16_t *wp = &wH2T_f16[(size_t)(h + lane) * 64];
          a0 = avx2_fmadd_ps(hv, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wp + 0))), a0);
          a1 = avx2_fmadd_ps(hv, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wp + 8))), a1);
          a2 = avx2_fmadd_ps(hv, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wp + 16))), a2);
          a3 = avx2_fmadd_ps(hv, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wp + 24))), a3);
          a4 = avx2_fmadd_ps(hv, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wp + 32))), a4);
          a5 = avx2_fmadd_ps(hv, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wp + 40))), a5);
          a6 = avx2_fmadd_ps(hv, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wp + 48))), a6);
          a7 = avx2_fmadd_ps(hv, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wp + 56))), a7);
          continue;
        }
#endif
        const float *wp = &wH2T[(size_t)(h + lane) * 64];
        a0 = avx2_fmadd_ps(hv, _mm256_loadu_ps(wp + 0), a0);
        a1 = avx2_fmadd_ps(hv, _mm256_loadu_ps(wp + 8), a1);
        a2 = avx2_fmadd_ps(hv, _mm256_loadu_ps(wp + 16), a2);
        a3 = avx2_fmadd_ps(hv, _mm256_loadu_ps(wp + 24), a3);
        a4 = avx2_fmadd_ps(hv, _mm256_loadu_ps(wp + 32), a4);
        a5 = avx2_fmadd_ps(hv, _mm256_loadu_ps(wp + 40), a5);
        a6 = avx2_fmadd_ps(hv, _mm256_loadu_ps(wp + 48), a6);
        a7 = avx2_fmadd_ps(hv, _mm256_loadu_ps(wp + 56), a7);
      }
    }
    const float *w0 = &wWdl[0];
    const float *w1 = &wWdl[64];
    const float *w2 = &wWdl[128];
    __m256 o0 = vzero, o1 = vzero, o2 = vzero;
    auto acc_wdl = [&](__m256 reg, int idx) {
      const __m256 hv = _mm256_max_ps(vzero, reg);
      o0 = avx2_fmadd_ps(hv, _mm256_loadu_ps(&w0[idx]), o0);
      o1 = avx2_fmadd_ps(hv, _mm256_loadu_ps(&w1[idx]), o1);
      o2 = avx2_fmadd_ps(hv, _mm256_loadu_ps(&w2[idx]), o2);
    };
    acc_wdl(a0, 0);
    acc_wdl(a1, 8);
    acc_wdl(a2, 16);
    acc_wdl(a3, 24);
    acc_wdl(a4, 32);
    acc_wdl(a5, 40);
    acc_wdl(a6, 48);
    acc_wdl(a7, 56);
    wdl_logits[0] += avx2_hsum_ps(o0);
    wdl_logits[1] += avx2_hsum_ps(o1);
    wdl_logits[2] += avx2_hsum_ps(o2);
#else
    alignas(32) float h2[64];
    for (int j = 0; j < 64; ++j)
      h2[j] = bH2[j];
    for (int h = 0; h < eh; ++h) {
      const float hv = hacc[h];
      if (hv > 0.0f) {
        const float *wp = &wH2T[(size_t)h * 64];
        for (int j = 0; j < 64; ++j)
          h2[j] += hv * wp[j];
      }
    }
    const float *w0 = &wWdl[0];
    const float *w1 = &wWdl[64];
    const float *w2 = &wWdl[128];
    for (int j = 0; j < 64; ++j) {
      const float hv = std::max(0.0f, h2[j]);
      wdl_logits[0] += hv * w0[j];
      wdl_logits[1] += hv * w1[j];
      wdl_logits[2] += hv * w2[j];
    }
#endif
  } else if (eh2 > 0 && wH2 != nullptr && bH2 != nullptr) {
    alignas(32) float h1[kMaxExpertHidden];
    alignas(32) float h2[kMaxExpertHidden2];
#if defined(__ARM_NEON) && defined(__aarch64__)
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    for (int h = 0; h < eh; h += 4) {
      vst1q_f32(&h1[h], vmaxq_f32(vzero, vld1q_f32(&hacc[h])));
    }
    for (int j = 0; j < eh2; ++j) {
      const float *wj = &wH2[(size_t)j * eh];
      float32x4_t s0 = vzero, s1 = vzero;
      for (int h = 0; h < eh; h += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(&h1[h + 0]), vld1q_f32(&wj[h + 0]));
        s1 = vfmaq_f32(s1, vld1q_f32(&h1[h + 4]), vld1q_f32(&wj[h + 4]));
      }
      const float v = bH2[j] + vaddvq_f32(vaddq_f32(s0, s1));
      h2[j] = v > 0.0f ? v : 0.0f;
    }
    const float *w0 = &wWdl[0];
    const float *w1 = &wWdl[(size_t)eh2];
    const float *w2 = &wWdl[(size_t)2 * eh2];
    float32x4_t o0 = vzero, o1 = vzero, o2 = vzero;
    for (int j = 0; j < eh2; j += 4) {
      const float32x4_t hv = vld1q_f32(&h2[j]);
      o0 = vfmaq_f32(o0, hv, vld1q_f32(&w0[j]));
      o1 = vfmaq_f32(o1, hv, vld1q_f32(&w1[j]));
      o2 = vfmaq_f32(o2, hv, vld1q_f32(&w2[j]));
    }
    wdl_logits[0] += vaddvq_f32(o0);
    wdl_logits[1] += vaddvq_f32(o1);
    wdl_logits[2] += vaddvq_f32(o2);
#elif defined(__AVX2__)
    const __m256 vzero = _mm256_setzero_ps();
    for (int h = 0; h < eh; h += 8) {
      _mm256_store_ps(&h1[h], _mm256_max_ps(vzero, _mm256_load_ps(&hacc[h])));
    }
    for (int j = 0; j < eh2; ++j) {
      const float *wj = &wH2[(size_t)j * eh];
      __m256 acc = vzero;
      for (int h = 0; h < eh; h += 8) {
        acc = avx2_fmadd_ps(_mm256_load_ps(&h1[h]), _mm256_load_ps(&wj[h]), acc);
      }
      const float v = bH2[j] + avx2_hsum_ps(acc);
      h2[j] = v > 0.0f ? v : 0.0f;
    }
    const float *w0 = &wWdl[0];
    const float *w1 = &wWdl[(size_t)eh2];
    const float *w2 = &wWdl[(size_t)2 * eh2];
    __m256 o0 = vzero, o1 = vzero, o2 = vzero;
    for (int j = 0; j < eh2; j += 8) {
      const __m256 hv = _mm256_load_ps(&h2[j]);
      o0 = avx2_fmadd_ps(hv, _mm256_loadu_ps(&w0[j]), o0);
      o1 = avx2_fmadd_ps(hv, _mm256_loadu_ps(&w1[j]), o1);
      o2 = avx2_fmadd_ps(hv, _mm256_loadu_ps(&w2[j]), o2);
    }
    wdl_logits[0] += avx2_hsum_ps(o0);
    wdl_logits[1] += avx2_hsum_ps(o1);
    wdl_logits[2] += avx2_hsum_ps(o2);
#else
    for (int h = 0; h < eh; ++h)
      h1[h] = std::max(0.0f, hacc[h]);
    for (int j = 0; j < eh2; ++j) {
      const float *wj = &wH2[(size_t)j * eh];
      float sum = bH2[j];
      for (int h = 0; h < eh; ++h)
        sum += h1[h] * wj[h];
      h2[j] = std::max(0.0f, sum);
    }
    const float *w0 = &wWdl[0];
    const float *w1 = &wWdl[(size_t)eh2];
    const float *w2 = &wWdl[(size_t)2 * eh2];
    for (int j = 0; j < eh2; ++j) {
      wdl_logits[0] += h2[j] * w0[j];
      wdl_logits[1] += h2[j] * w1[j];
      wdl_logits[2] += h2[j] * w2[j];
    }
#endif
  } else {
    const float *w0 = &wWdl[0];
    const float *w1 = &wWdl[(size_t)eh];
    const float *w2 = &wWdl[(size_t)2 * eh];
#if defined(__ARM_NEON) && defined(__aarch64__)
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    float32x4_t s0 = vzero, s1 = vzero, s2 = vzero;
    float32x4_t t0 = vzero, t1 = vzero, t2 = vzero;
    for (int h = 0; h < eh; h += 8) {
      const float32x4_t h0 = vmaxq_f32(vzero, vld1q_f32(&hacc[h + 0]));
      const float32x4_t h1 = vmaxq_f32(vzero, vld1q_f32(&hacc[h + 4]));
      s0 = vfmaq_f32(s0, h0, vld1q_f32(&w0[h + 0]));
      t0 = vfmaq_f32(t0, h1, vld1q_f32(&w0[h + 4]));
      s1 = vfmaq_f32(s1, h0, vld1q_f32(&w1[h + 0]));
      t1 = vfmaq_f32(t1, h1, vld1q_f32(&w1[h + 4]));
      s2 = vfmaq_f32(s2, h0, vld1q_f32(&w2[h + 0]));
      t2 = vfmaq_f32(t2, h1, vld1q_f32(&w2[h + 4]));
    }
    wdl_logits[0] += vaddvq_f32(vaddq_f32(s0, t0));
    wdl_logits[1] += vaddvq_f32(vaddq_f32(s1, t1));
    wdl_logits[2] += vaddvq_f32(vaddq_f32(s2, t2));
#elif defined(__AVX2__)
    const __m256 vzero = _mm256_setzero_ps();
    __m256 s0 = vzero, s1 = vzero, s2 = vzero;
    for (int h = 0; h < eh; h += 8) {
      const __m256 hv = _mm256_max_ps(vzero, _mm256_load_ps(&hacc[h]));
      s0 = avx2_fmadd_ps(hv, _mm256_load_ps(&w0[h]), s0);
      s1 = avx2_fmadd_ps(hv, _mm256_load_ps(&w1[h]), s1);
      s2 = avx2_fmadd_ps(hv, _mm256_load_ps(&w2[h]), s2);
    }
    wdl_logits[0] += avx2_hsum_ps(s0);
    wdl_logits[1] += avx2_hsum_ps(s1);
    wdl_logits[2] += avx2_hsum_ps(s2);
#else
    for (int h = 0; h < eh; ++h) {
      const float hv = std::max(0.0f, hacc[h]);
      wdl_logits[0] += hv * w0[h];
      wdl_logits[1] += hv * w1[h];
      wdl_logits[2] += hv * w2[h];
    }
#endif
  }

  const float mx =
      std::max(wdl_logits[0], std::max(wdl_logits[1], wdl_logits[2]));
  float s = 0.0f;
  float wdl_prob[3];
  for (int o = 0; o < 3; ++o) {
    wdl_prob[o] = std::exp(wdl_logits[o] - mx);
    s += wdl_prob[o];
  }
  if (std::isfinite(s) && s > 1e-20f) {
    const float inv = 1.0f / s;
    for (float &p : wdl_prob)
      p *= inv;
    out_wdl[0] = wdl_prob[0];
    out_wdl[1] = wdl_prob[1];
    out_wdl[2] = wdl_prob[2];
  } else {
    out_wdl[0] = 0.25f;
    out_wdl[1] = 0.50f;
    out_wdl[2] = 0.25f;
  }
}

// Rebuilds Flat-mode expert pre-accumulators and collects non-zero ReLU
// activations directly into nzIdx/nzVal (4 bo x 16 sq register tiling in L1).
static inline int expert_bottleneck_flat_rebuild_simd(
    const float *HOT_RESTRICT mixerReluCache, const float *HOT_RESTRICT wConvT,
    const float *HOT_RESTRICT bConv, float *HOT_RESTRICT exPreAccum,
    float *HOT_RESTRICT exPropRelu, uint16_t *HOT_RESTRICT nzIdx,
    float *HOT_RESTRICT nzVal, int nf, int ebo) {
  // wConvT has layout [nf][ebo]
  int nzCount = 0;

  for (int sq0 = 0; sq0 < 64; sq0 += 16) {
    for (int bo = 0; bo < ebo; bo += 4) {
#if defined(__ARM_NEON) && defined(__aarch64__)
      const float32x4_t vzero = vdupq_n_f32(0.0f);
      const float32x4_t vmin = vdupq_n_f32(1e-7f);
      const uint32x4_t kBitMask = {1u, 2u, 4u, 8u};
      float32x4_t a00 = vdupq_n_f32(bConv[bo + 0]), a01 = a00, a02 = a00,
                  a03 = a00;
      float32x4_t a10 = vdupq_n_f32(bConv[bo + 1]), a11 = a10, a12 = a10,
                  a13 = a10;
      float32x4_t a20 = vdupq_n_f32(bConv[bo + 2]), a21 = a20, a22 = a20,
                  a23 = a20;
      float32x4_t a30 = vdupq_n_f32(bConv[bo + 3]), a31 = a30, a32 = a30,
                  a33 = a30;

      for (int ic = 0; ic < nf; ++ic) {
        const float *inP = &mixerReluCache[(size_t)ic * 64 + sq0];
        const float32x4_t x0 = vld1q_f32(inP + 0);
        const float32x4_t x1 = vld1q_f32(inP + 4);
        const float32x4_t x2 = vld1q_f32(inP + 8);
        const float32x4_t x3 = vld1q_f32(inP + 12);
        const float32x4_t vw = vld1q_f32(&wConvT[(size_t)ic * ebo + bo]);

        a00 = vfmaq_laneq_f32(a00, x0, vw, 0);
        a01 = vfmaq_laneq_f32(a01, x1, vw, 0);
        a02 = vfmaq_laneq_f32(a02, x2, vw, 0);
        a03 = vfmaq_laneq_f32(a03, x3, vw, 0);

        a10 = vfmaq_laneq_f32(a10, x0, vw, 1);
        a11 = vfmaq_laneq_f32(a11, x1, vw, 1);
        a12 = vfmaq_laneq_f32(a12, x2, vw, 1);
        a13 = vfmaq_laneq_f32(a13, x3, vw, 1);

        a20 = vfmaq_laneq_f32(a20, x0, vw, 2);
        a21 = vfmaq_laneq_f32(a21, x1, vw, 2);
        a22 = vfmaq_laneq_f32(a22, x2, vw, 2);
        a23 = vfmaq_laneq_f32(a23, x3, vw, 2);

        a30 = vfmaq_laneq_f32(a30, x0, vw, 3);
        a31 = vfmaq_laneq_f32(a31, x1, vw, 3);
        a32 = vfmaq_laneq_f32(a32, x2, vw, 3);
        a33 = vfmaq_laneq_f32(a33, x3, vw, 3);
      }

      auto store_bo = [&](int bidx, float32x4_t v0, float32x4_t v1,
                          float32x4_t v2, float32x4_t v3) {
        const size_t base = (size_t)bidx * 64 + sq0;
        vst1q_f32(&exPreAccum[base + 0], v0);
        vst1q_f32(&exPreAccum[base + 4], v1);
        vst1q_f32(&exPreAccum[base + 8], v2);
        vst1q_f32(&exPreAccum[base + 12], v3);
        const float32x4_t r0 = vmaxq_f32(vzero, v0);
        const float32x4_t r1 = vmaxq_f32(vzero, v1);
        const float32x4_t r2 = vmaxq_f32(vzero, v2);
        const float32x4_t r3 = vmaxq_f32(vzero, v3);
        const uint32x4_t e0 = vcgeq_f32(r0, vmin);
        const uint32x4_t e1 = vcgeq_f32(r1, vmin);
        const uint32x4_t e2 = vcgeq_f32(r2, vmin);
        const uint32x4_t e3 = vcgeq_f32(r3, vmin);
        vst1q_f32(&exPropRelu[base + 0], vbslq_f32(e0, r0, vzero));
        vst1q_f32(&exPropRelu[base + 4], vbslq_f32(e1, r1, vzero));
        vst1q_f32(&exPropRelu[base + 8], vbslq_f32(e2, r2, vzero));
        vst1q_f32(&exPropRelu[base + 12], vbslq_f32(e3, r3, vzero));
        uint32_t mask = vaddvq_u32(vandq_u32(e0, kBitMask)) |
                        (vaddvq_u32(vandq_u32(e1, kBitMask)) << 4) |
                        (vaddvq_u32(vandq_u32(e2, kBitMask)) << 8) |
                        (vaddvq_u32(vandq_u32(e3, kBitMask)) << 12);
        if (mask) {
          alignas(16) float rBuf[16];
          vst1q_f32(rBuf + 0, r0);
          vst1q_f32(rBuf + 4, r1);
          vst1q_f32(rBuf + 8, r2);
          vst1q_f32(rBuf + 12, r3);
          while (mask) {
            const int sqOff = __builtin_ctz(mask);
            mask &= (mask - 1);
            nzIdx[nzCount] = static_cast<uint16_t>(base + sqOff);
            nzVal[nzCount] = rBuf[sqOff];
            ++nzCount;
          }
        }
      };
      store_bo(bo + 0, a00, a01, a02, a03);
      store_bo(bo + 1, a10, a11, a12, a13);
      store_bo(bo + 2, a20, a21, a22, a23);
      store_bo(bo + 3, a30, a31, a32, a33);
#elif defined(__AVX2__)
      const __m256 vzero = _mm256_setzero_ps();
      const __m256 vmin = _mm256_set1_ps(1e-7f);
      __m256 a00 = _mm256_set1_ps(bConv[bo + 0]), a01 = a00;
      __m256 a10 = _mm256_set1_ps(bConv[bo + 1]), a11 = a10;
      __m256 a20 = _mm256_set1_ps(bConv[bo + 2]), a21 = a20;
      __m256 a30 = _mm256_set1_ps(bConv[bo + 3]), a31 = a30;

      for (int ic = 0; ic < nf; ++ic) {
        const float *inP = &mixerReluCache[(size_t)ic * 64 + sq0];
        const __m256 x0 = _mm256_load_ps(inP + 0);
        const __m256 x1 = _mm256_load_ps(inP + 8);
        const float *w = &wConvT[(size_t)ic * ebo + bo];
        a00 = avx2_fmadd_ps(x0, _mm256_set1_ps(w[0]), a00);
        a01 = avx2_fmadd_ps(x1, _mm256_set1_ps(w[0]), a01);
        a10 = avx2_fmadd_ps(x0, _mm256_set1_ps(w[1]), a10);
        a11 = avx2_fmadd_ps(x1, _mm256_set1_ps(w[1]), a11);
        a20 = avx2_fmadd_ps(x0, _mm256_set1_ps(w[2]), a20);
        a21 = avx2_fmadd_ps(x1, _mm256_set1_ps(w[2]), a21);
        a30 = avx2_fmadd_ps(x0, _mm256_set1_ps(w[3]), a30);
        a31 = avx2_fmadd_ps(x1, _mm256_set1_ps(w[3]), a31);
      }
      auto store_bo = [&](int bidx, __m256 v0, __m256 v1) {
        const size_t base = (size_t)bidx * 64 + sq0;
        _mm256_store_ps(&exPreAccum[base + 0], v0);
        _mm256_store_ps(&exPreAccum[base + 8], v1);
        const __m256 r0 = _mm256_max_ps(vzero, v0);
        const __m256 r1 = _mm256_max_ps(vzero, v1);
        const __m256 e0 = _mm256_cmp_ps(r0, vmin, _CMP_GE_OQ);
        const __m256 e1 = _mm256_cmp_ps(r1, vmin, _CMP_GE_OQ);
        _mm256_store_ps(&exPropRelu[base + 0], _mm256_and_ps(r0, e0));
        _mm256_store_ps(&exPropRelu[base + 8], _mm256_and_ps(r1, e1));
        uint32_t mask = static_cast<uint32_t>(_mm256_movemask_ps(e0)) |
                        (static_cast<uint32_t>(_mm256_movemask_ps(e1)) << 8);
        if (mask) {
          alignas(32) float rBuf[16];
          _mm256_store_ps(rBuf + 0, r0);
          _mm256_store_ps(rBuf + 8, r1);
          while (mask) {
            const int sqOff = __builtin_ctz(mask);
            mask &= (mask - 1);
            nzIdx[nzCount] = static_cast<uint16_t>(base + sqOff);
            nzVal[nzCount] = rBuf[sqOff];
            ++nzCount;
          }
        }
      };
      store_bo(bo + 0, a00, a01);
      store_bo(bo + 1, a10, a11);
      store_bo(bo + 2, a20, a21);
      store_bo(bo + 3, a30, a31);
#elif defined(__wasm_simd128__)
      const v128_t vzero = wasm_f32x4_splat(0.0f);
      const v128_t vmin = wasm_f32x4_splat(1e-7f);
      for (int sub = 0; sub < 4; sub += 2) {
        const int b0 = bo + sub + 0;
        const int b1 = bo + sub + 1;
        v128_t a00 = wasm_f32x4_splat(bConv[b0]), a01 = a00, a02 = a00,
               a03 = a00;
        v128_t a10 = wasm_f32x4_splat(bConv[b1]), a11 = a10, a12 = a10,
               a13 = a10;
        for (int ic = 0; ic < nf; ++ic) {
          const float *inP = &mixerReluCache[(size_t)ic * 64 + sq0];
          const v128_t x0 = wasm_v128_load(inP + 0);
          const v128_t x1 = wasm_v128_load(inP + 4);
          const v128_t x2 = wasm_v128_load(inP + 8);
          const v128_t x3 = wasm_v128_load(inP + 12);
          const v128_t vw0 = wasm_f32x4_splat(wConvT[(size_t)ic * ebo + b0]);
          const v128_t vw1 = wasm_f32x4_splat(wConvT[(size_t)ic * ebo + b1]);
          a00 = wasm_f32x4_add(a00, wasm_f32x4_mul(x0, vw0));
          a01 = wasm_f32x4_add(a01, wasm_f32x4_mul(x1, vw0));
          a02 = wasm_f32x4_add(a02, wasm_f32x4_mul(x2, vw0));
          a03 = wasm_f32x4_add(a03, wasm_f32x4_mul(x3, vw0));
          a10 = wasm_f32x4_add(a10, wasm_f32x4_mul(x0, vw1));
          a11 = wasm_f32x4_add(a11, wasm_f32x4_mul(x1, vw1));
          a12 = wasm_f32x4_add(a12, wasm_f32x4_mul(x2, vw1));
          a13 = wasm_f32x4_add(a13, wasm_f32x4_mul(x3, vw1));
        }
        auto store_bo = [&](int bidx, v128_t v0, v128_t v1, v128_t v2,
                            v128_t v3) {
          const size_t base = (size_t)bidx * 64 + sq0;
          wasm_v128_store(&exPreAccum[base + 0], v0);
          wasm_v128_store(&exPreAccum[base + 4], v1);
          wasm_v128_store(&exPreAccum[base + 8], v2);
          wasm_v128_store(&exPreAccum[base + 12], v3);
          const v128_t r0 = wasm_f32x4_pmax(vzero, v0);
          const v128_t r1 = wasm_f32x4_pmax(vzero, v1);
          const v128_t r2 = wasm_f32x4_pmax(vzero, v2);
          const v128_t r3 = wasm_f32x4_pmax(vzero, v3);
          const v128_t e0 = wasm_f32x4_ge(r0, vmin);
          const v128_t e1 = wasm_f32x4_ge(r1, vmin);
          const v128_t e2 = wasm_f32x4_ge(r2, vmin);
          const v128_t e3 = wasm_f32x4_ge(r3, vmin);
          wasm_v128_store(&exPropRelu[base + 0], wasm_v128_and(r0, e0));
          wasm_v128_store(&exPropRelu[base + 4], wasm_v128_and(r1, e1));
          wasm_v128_store(&exPropRelu[base + 8], wasm_v128_and(r2, e2));
          wasm_v128_store(&exPropRelu[base + 12], wasm_v128_and(r3, e3));
          uint32_t mask = static_cast<uint32_t>(wasm_i32x4_bitmask(e0)) |
                          (static_cast<uint32_t>(wasm_i32x4_bitmask(e1)) << 4) |
                          (static_cast<uint32_t>(wasm_i32x4_bitmask(e2)) << 8) |
                          (static_cast<uint32_t>(wasm_i32x4_bitmask(e3)) << 12);
          if (mask) {
            alignas(16) float rBuf[16];
            wasm_v128_store(rBuf + 0, r0);
            wasm_v128_store(rBuf + 4, r1);
            wasm_v128_store(rBuf + 8, r2);
            wasm_v128_store(rBuf + 12, r3);
            while (mask) {
              const int sqOff = __builtin_ctz(mask);
              mask &= (mask - 1);
              nzIdx[nzCount] = static_cast<uint16_t>(base + sqOff);
              nzVal[nzCount] = rBuf[sqOff];
              ++nzCount;
            }
          }
        };
        store_bo(b0, a00, a01, a02, a03);
        store_bo(b1, a10, a11, a12, a13);
      }
#else
      for (int t = 0; t < 4; ++t) {
        const int bidx = bo + t;
        float *p = &exPreAccum[(size_t)bidx * 64 + sq0];
        float *prop = &exPropRelu[(size_t)bidx * 64 + sq0];
        const float bias = bConv[bidx];
        for (int sq = 0; sq < 16; ++sq)
          p[sq] = bias;
        for (int ic = 0; ic < nf; ++ic) {
          const float w = wConvT[(size_t)ic * ebo + bidx];
          const float *inP = &mixerReluCache[(size_t)ic * 64 + sq0];
          for (int sq = 0; sq < 16; ++sq)
            p[sq] += inP[sq] * w;
        }
        for (int sq = 0; sq < 16; ++sq) {
          const float v = std::max(0.0f, p[sq]);
          const bool emit = (v >= 1e-7f);
          prop[sq] = emit ? v : 0.0f;
          nzIdx[nzCount] = static_cast<uint16_t>((size_t)bidx * 64 + sq0 + sq);
          nzVal[nzCount] = v;
          nzCount += emit;
        }
      }
#endif
    }
  }

  return nzCount;
}

static inline int expert_bottleneck_flat_inc_dense_simd(
    const float *HOT_RESTRICT deltaRelu, uint64_t dirtyOcMask,
    const float *HOT_RESTRICT wConvT, float *HOT_RESTRICT exPreAccum,
    float *HOT_RESTRICT exPropRelu, uint16_t *HOT_RESTRICT nzIdx,
    float *HOT_RESTRICT nzVal, int ebo) {
  int dirtyIcs[64];
  int nDirtyIcs = 0;
  uint64_t m = dirtyOcMask;
  while (m) {
#if defined(__clang__) || defined(__GNUC__)
    dirtyIcs[nDirtyIcs++] = __builtin_ctzll(m);
#else
    dirtyIcs[nDirtyIcs++] = chess::Bitboard(m).lsb();
#endif
    m &= (m - 1);
  }
  if (nDirtyIcs == 0)
    return 0;

  int nzCount = 0;
  for (int sq0 = 0; sq0 < 64; sq0 += 16) {
    for (int bo = 0; bo < ebo; bo += 4) {
#if defined(__ARM_NEON) && defined(__aarch64__)
      const float32x4_t vzero = vdupq_n_f32(0.0f);
      const float32x4_t vdb = vdupq_n_f32(kBottleneckDeadband);
      const uint32x4_t kBitMask = {1u, 2u, 4u, 8u};
      float32x4_t p00 = vld1q_f32(&exPreAccum[(size_t)(bo + 0) * 64 + sq0 + 0]);
      float32x4_t p01 = vld1q_f32(&exPreAccum[(size_t)(bo + 0) * 64 + sq0 + 4]);
      float32x4_t p02 = vld1q_f32(&exPreAccum[(size_t)(bo + 0) * 64 + sq0 + 8]);
      float32x4_t p03 =
          vld1q_f32(&exPreAccum[(size_t)(bo + 0) * 64 + sq0 + 12]);

      float32x4_t p10 = vld1q_f32(&exPreAccum[(size_t)(bo + 1) * 64 + sq0 + 0]);
      float32x4_t p11 = vld1q_f32(&exPreAccum[(size_t)(bo + 1) * 64 + sq0 + 4]);
      float32x4_t p12 = vld1q_f32(&exPreAccum[(size_t)(bo + 1) * 64 + sq0 + 8]);
      float32x4_t p13 =
          vld1q_f32(&exPreAccum[(size_t)(bo + 1) * 64 + sq0 + 12]);

      float32x4_t p20 = vld1q_f32(&exPreAccum[(size_t)(bo + 2) * 64 + sq0 + 0]);
      float32x4_t p21 = vld1q_f32(&exPreAccum[(size_t)(bo + 2) * 64 + sq0 + 4]);
      float32x4_t p22 = vld1q_f32(&exPreAccum[(size_t)(bo + 2) * 64 + sq0 + 8]);
      float32x4_t p23 =
          vld1q_f32(&exPreAccum[(size_t)(bo + 2) * 64 + sq0 + 12]);

      float32x4_t p30 = vld1q_f32(&exPreAccum[(size_t)(bo + 3) * 64 + sq0 + 0]);
      float32x4_t p31 = vld1q_f32(&exPreAccum[(size_t)(bo + 3) * 64 + sq0 + 4]);
      float32x4_t p32 = vld1q_f32(&exPreAccum[(size_t)(bo + 3) * 64 + sq0 + 8]);
      float32x4_t p33 =
          vld1q_f32(&exPreAccum[(size_t)(bo + 3) * 64 + sq0 + 12]);

      for (int k = 0; k < nDirtyIcs; ++k) {
        const int ic = dirtyIcs[k];
        const float *inP = &deltaRelu[(size_t)ic * 64 + sq0];
        const float32x4_t x0 = vld1q_f32(inP + 0);
        const float32x4_t x1 = vld1q_f32(inP + 4);
        const float32x4_t x2 = vld1q_f32(inP + 8);
        const float32x4_t x3 = vld1q_f32(inP + 12);
        const float32x4_t vw = vld1q_f32(&wConvT[(size_t)ic * ebo + bo]);

        p00 = vfmaq_laneq_f32(p00, x0, vw, 0);
        p01 = vfmaq_laneq_f32(p01, x1, vw, 0);
        p02 = vfmaq_laneq_f32(p02, x2, vw, 0);
        p03 = vfmaq_laneq_f32(p03, x3, vw, 0);

        p10 = vfmaq_laneq_f32(p10, x0, vw, 1);
        p11 = vfmaq_laneq_f32(p11, x1, vw, 1);
        p12 = vfmaq_laneq_f32(p12, x2, vw, 1);
        p13 = vfmaq_laneq_f32(p13, x3, vw, 1);

        p20 = vfmaq_laneq_f32(p20, x0, vw, 2);
        p21 = vfmaq_laneq_f32(p21, x1, vw, 2);
        p22 = vfmaq_laneq_f32(p22, x2, vw, 2);
        p23 = vfmaq_laneq_f32(p23, x3, vw, 2);

        p30 = vfmaq_laneq_f32(p30, x0, vw, 3);
        p31 = vfmaq_laneq_f32(p31, x1, vw, 3);
        p32 = vfmaq_laneq_f32(p32, x2, vw, 3);
        p33 = vfmaq_laneq_f32(p33, x3, vw, 3);
      }

      auto finish_bo = [&](int bidx, float32x4_t np0, float32x4_t np1,
                           float32x4_t np2, float32x4_t np3) {
        const size_t base = (size_t)bidx * 64 + sq0;
        vst1q_f32(&exPreAccum[base + 0], np0);
        vst1q_f32(&exPreAccum[base + 4], np1);
        vst1q_f32(&exPreAccum[base + 8], np2);
        vst1q_f32(&exPreAccum[base + 12], np3);
        const float32x4_t r0 = vmaxq_f32(vzero, np0);
        const float32x4_t r1 = vmaxq_f32(vzero, np1);
        const float32x4_t r2 = vmaxq_f32(vzero, np2);
        const float32x4_t r3 = vmaxq_f32(vzero, np3);
        const float32x4_t pr0 = vld1q_f32(&exPropRelu[base + 0]);
        const float32x4_t pr1 = vld1q_f32(&exPropRelu[base + 4]);
        const float32x4_t pr2 = vld1q_f32(&exPropRelu[base + 8]);
        const float32x4_t pr3 = vld1q_f32(&exPropRelu[base + 12]);
        const float32x4_t d0 = vsubq_f32(r0, pr0);
        const float32x4_t d1 = vsubq_f32(r1, pr1);
        const float32x4_t d2 = vsubq_f32(r2, pr2);
        const float32x4_t d3 = vsubq_f32(r3, pr3);
        const uint32x4_t e0 = vorrq_u32(
            vcgtq_f32(vabsq_f32(d0), vdb),
            vandq_u32(vceqq_f32(r0, vzero), vmvnq_u32(vceqq_f32(pr0, vzero))));
        const uint32x4_t e1 = vorrq_u32(
            vcgtq_f32(vabsq_f32(d1), vdb),
            vandq_u32(vceqq_f32(r1, vzero), vmvnq_u32(vceqq_f32(pr1, vzero))));
        const uint32x4_t e2 = vorrq_u32(
            vcgtq_f32(vabsq_f32(d2), vdb),
            vandq_u32(vceqq_f32(r2, vzero), vmvnq_u32(vceqq_f32(pr2, vzero))));
        const uint32x4_t e3 = vorrq_u32(
            vcgtq_f32(vabsq_f32(d3), vdb),
            vandq_u32(vceqq_f32(r3, vzero), vmvnq_u32(vceqq_f32(pr3, vzero))));
        uint32_t mask = vaddvq_u32(vandq_u32(e0, kBitMask)) |
                        (vaddvq_u32(vandq_u32(e1, kBitMask)) << 4) |
                        (vaddvq_u32(vandq_u32(e2, kBitMask)) << 8) |
                        (vaddvq_u32(vandq_u32(e3, kBitMask)) << 12);
        if (mask) {
          vst1q_f32(&exPropRelu[base + 0], vbslq_f32(e0, r0, pr0));
          vst1q_f32(&exPropRelu[base + 4], vbslq_f32(e1, r1, pr1));
          vst1q_f32(&exPropRelu[base + 8], vbslq_f32(e2, r2, pr2));
          vst1q_f32(&exPropRelu[base + 12], vbslq_f32(e3, r3, pr3));
          alignas(16) float dBuf[16];
          vst1q_f32(dBuf + 0, d0);
          vst1q_f32(dBuf + 4, d1);
          vst1q_f32(dBuf + 8, d2);
          vst1q_f32(dBuf + 12, d3);
          while (mask) {
            const int sqOff = __builtin_ctz(mask);
            mask &= (mask - 1);
            nzIdx[nzCount] = static_cast<uint16_t>(base + sqOff);
            nzVal[nzCount] = dBuf[sqOff];
            ++nzCount;
          }
        }
      };
      finish_bo(bo + 0, p00, p01, p02, p03);
      finish_bo(bo + 1, p10, p11, p12, p13);
      finish_bo(bo + 2, p20, p21, p22, p23);
      finish_bo(bo + 3, p30, p31, p32, p33);
#elif defined(__AVX2__)
      const __m256 vzero = _mm256_setzero_ps();
      const __m256 vsign = _mm256_set1_ps(-0.0f);
      const __m256 vdb = _mm256_set1_ps(kBottleneckDeadband);
      __m256 p00 = _mm256_load_ps(&exPreAccum[(size_t)(bo + 0) * 64 + sq0 + 0]);
      __m256 p01 = _mm256_load_ps(&exPreAccum[(size_t)(bo + 0) * 64 + sq0 + 8]);
      __m256 p10 = _mm256_load_ps(&exPreAccum[(size_t)(bo + 1) * 64 + sq0 + 0]);
      __m256 p11 = _mm256_load_ps(&exPreAccum[(size_t)(bo + 1) * 64 + sq0 + 8]);
      __m256 p20 = _mm256_load_ps(&exPreAccum[(size_t)(bo + 2) * 64 + sq0 + 0]);
      __m256 p21 = _mm256_load_ps(&exPreAccum[(size_t)(bo + 2) * 64 + sq0 + 8]);
      __m256 p30 = _mm256_load_ps(&exPreAccum[(size_t)(bo + 3) * 64 + sq0 + 0]);
      __m256 p31 = _mm256_load_ps(&exPreAccum[(size_t)(bo + 3) * 64 + sq0 + 8]);
      for (int k = 0; k < nDirtyIcs; ++k) {
        const int ic = dirtyIcs[k];
        const float *inP = &deltaRelu[(size_t)ic * 64 + sq0];
        const __m256 x0 = _mm256_load_ps(inP + 0);
        const __m256 x1 = _mm256_load_ps(inP + 8);
        const float *w = &wConvT[(size_t)ic * ebo + bo];
        p00 = avx2_fmadd_ps(x0, _mm256_set1_ps(w[0]), p00);
        p01 = avx2_fmadd_ps(x1, _mm256_set1_ps(w[0]), p01);
        p10 = avx2_fmadd_ps(x0, _mm256_set1_ps(w[1]), p10);
        p11 = avx2_fmadd_ps(x1, _mm256_set1_ps(w[1]), p11);
        p20 = avx2_fmadd_ps(x0, _mm256_set1_ps(w[2]), p20);
        p21 = avx2_fmadd_ps(x1, _mm256_set1_ps(w[2]), p21);
        p30 = avx2_fmadd_ps(x0, _mm256_set1_ps(w[3]), p30);
        p31 = avx2_fmadd_ps(x1, _mm256_set1_ps(w[3]), p31);
      }
      auto finish_bo = [&](int bidx, __m256 np0, __m256 np1) {
        const size_t base = (size_t)bidx * 64 + sq0;
        _mm256_store_ps(&exPreAccum[base + 0], np0);
        _mm256_store_ps(&exPreAccum[base + 8], np1);
        const __m256 r0 = _mm256_max_ps(vzero, np0);
        const __m256 r1 = _mm256_max_ps(vzero, np1);
        const __m256 pr0 = _mm256_load_ps(&exPropRelu[base + 0]);
        const __m256 pr1 = _mm256_load_ps(&exPropRelu[base + 8]);
        const __m256 d0 = _mm256_sub_ps(r0, pr0);
        const __m256 d1 = _mm256_sub_ps(r1, pr1);
        const __m256 e0 = _mm256_or_ps(
            _mm256_cmp_ps(_mm256_andnot_ps(vsign, d0), vdb, _CMP_GT_OQ),
            _mm256_and_ps(_mm256_cmp_ps(r0, vzero, _CMP_EQ_OQ),
                          _mm256_cmp_ps(pr0, vzero, _CMP_NEQ_OQ)));
        const __m256 e1 = _mm256_or_ps(
            _mm256_cmp_ps(_mm256_andnot_ps(vsign, d1), vdb, _CMP_GT_OQ),
            _mm256_and_ps(_mm256_cmp_ps(r1, vzero, _CMP_EQ_OQ),
                          _mm256_cmp_ps(pr1, vzero, _CMP_NEQ_OQ)));
        uint32_t mask = static_cast<uint32_t>(_mm256_movemask_ps(e0)) |
                        (static_cast<uint32_t>(_mm256_movemask_ps(e1)) << 8);
        if (mask) {
          _mm256_store_ps(&exPropRelu[base + 0], _mm256_blendv_ps(pr0, r0, e0));
          _mm256_store_ps(&exPropRelu[base + 8], _mm256_blendv_ps(pr1, r1, e1));
          alignas(32) float dBuf[16];
          _mm256_store_ps(dBuf + 0, d0);
          _mm256_store_ps(dBuf + 8, d1);
          while (mask) {
            const int sqOff = __builtin_ctz(mask);
            mask &= (mask - 1);
            nzIdx[nzCount] = static_cast<uint16_t>(base + sqOff);
            nzVal[nzCount] = dBuf[sqOff];
            ++nzCount;
          }
        }
      };
      finish_bo(bo + 0, p00, p01);
      finish_bo(bo + 1, p10, p11);
      finish_bo(bo + 2, p20, p21);
      finish_bo(bo + 3, p30, p31);
#elif defined(__wasm_simd128__)
      const v128_t vzero = wasm_f32x4_splat(0.0f);
      const v128_t vdb = wasm_f32x4_splat(kBottleneckDeadband);
      for (int sub = 0; sub < 4; sub += 2) {
        const int b0 = bo + sub + 0;
        const int b1 = bo + sub + 1;
        v128_t p00 = wasm_v128_load(&exPreAccum[(size_t)b0 * 64 + sq0 + 0]);
        v128_t p01 = wasm_v128_load(&exPreAccum[(size_t)b0 * 64 + sq0 + 4]);
        v128_t p02 = wasm_v128_load(&exPreAccum[(size_t)b0 * 64 + sq0 + 8]);
        v128_t p03 = wasm_v128_load(&exPreAccum[(size_t)b0 * 64 + sq0 + 12]);
        v128_t p10 = wasm_v128_load(&exPreAccum[(size_t)b1 * 64 + sq0 + 0]);
        v128_t p11 = wasm_v128_load(&exPreAccum[(size_t)b1 * 64 + sq0 + 4]);
        v128_t p12 = wasm_v128_load(&exPreAccum[(size_t)b1 * 64 + sq0 + 8]);
        v128_t p13 = wasm_v128_load(&exPreAccum[(size_t)b1 * 64 + sq0 + 12]);
        for (int k = 0; k < nDirtyIcs; ++k) {
          const int ic = dirtyIcs[k];
          const float *inP = &deltaRelu[(size_t)ic * 64 + sq0];
          const v128_t x0 = wasm_v128_load(inP + 0);
          const v128_t x1 = wasm_v128_load(inP + 4);
          const v128_t x2 = wasm_v128_load(inP + 8);
          const v128_t x3 = wasm_v128_load(inP + 12);
          const v128_t vw0 = wasm_f32x4_splat(wConvT[(size_t)ic * ebo + b0]);
          const v128_t vw1 = wasm_f32x4_splat(wConvT[(size_t)ic * ebo + b1]);
          p00 = wasm_f32x4_add(p00, wasm_f32x4_mul(x0, vw0));
          p01 = wasm_f32x4_add(p01, wasm_f32x4_mul(x1, vw0));
          p02 = wasm_f32x4_add(p02, wasm_f32x4_mul(x2, vw0));
          p03 = wasm_f32x4_add(p03, wasm_f32x4_mul(x3, vw0));
          p10 = wasm_f32x4_add(p10, wasm_f32x4_mul(x0, vw1));
          p11 = wasm_f32x4_add(p11, wasm_f32x4_mul(x1, vw1));
          p12 = wasm_f32x4_add(p12, wasm_f32x4_mul(x2, vw1));
          p13 = wasm_f32x4_add(p13, wasm_f32x4_mul(x3, vw1));
        }
        auto finish_bo = [&](int bidx, v128_t np0, v128_t np1, v128_t np2,
                             v128_t np3) {
          const size_t base = (size_t)bidx * 64 + sq0;
          wasm_v128_store(&exPreAccum[base + 0], np0);
          wasm_v128_store(&exPreAccum[base + 4], np1);
          wasm_v128_store(&exPreAccum[base + 8], np2);
          wasm_v128_store(&exPreAccum[base + 12], np3);
          const v128_t r0 = wasm_f32x4_pmax(vzero, np0);
          const v128_t r1 = wasm_f32x4_pmax(vzero, np1);
          const v128_t r2 = wasm_f32x4_pmax(vzero, np2);
          const v128_t r3 = wasm_f32x4_pmax(vzero, np3);
          const v128_t pr0 = wasm_v128_load(&exPropRelu[base + 0]);
          const v128_t pr1 = wasm_v128_load(&exPropRelu[base + 4]);
          const v128_t pr2 = wasm_v128_load(&exPropRelu[base + 8]);
          const v128_t pr3 = wasm_v128_load(&exPropRelu[base + 12]);
          const v128_t d0 = wasm_f32x4_sub(r0, pr0);
          const v128_t d1 = wasm_f32x4_sub(r1, pr1);
          const v128_t d2 = wasm_f32x4_sub(r2, pr2);
          const v128_t d3 = wasm_f32x4_sub(r3, pr3);
          const v128_t e0 =
              wasm_v128_or(wasm_f32x4_gt(wasm_f32x4_abs(d0), vdb),
                           wasm_v128_and(wasm_f32x4_eq(r0, vzero),
                                         wasm_f32x4_ne(pr0, vzero)));
          const v128_t e1 =
              wasm_v128_or(wasm_f32x4_gt(wasm_f32x4_abs(d1), vdb),
                           wasm_v128_and(wasm_f32x4_eq(r1, vzero),
                                         wasm_f32x4_ne(pr1, vzero)));
          const v128_t e2 =
              wasm_v128_or(wasm_f32x4_gt(wasm_f32x4_abs(d2), vdb),
                           wasm_v128_and(wasm_f32x4_eq(r2, vzero),
                                         wasm_f32x4_ne(pr2, vzero)));
          const v128_t e3 =
              wasm_v128_or(wasm_f32x4_gt(wasm_f32x4_abs(d3), vdb),
                           wasm_v128_and(wasm_f32x4_eq(r3, vzero),
                                         wasm_f32x4_ne(pr3, vzero)));
          uint32_t mask = static_cast<uint32_t>(wasm_i32x4_bitmask(e0)) |
                          (static_cast<uint32_t>(wasm_i32x4_bitmask(e1)) << 4) |
                          (static_cast<uint32_t>(wasm_i32x4_bitmask(e2)) << 8) |
                          (static_cast<uint32_t>(wasm_i32x4_bitmask(e3)) << 12);
          if (mask) {
            wasm_v128_store(&exPropRelu[base + 0],
                            wasm_v128_bitselect(r0, pr0, e0));
            wasm_v128_store(&exPropRelu[base + 4],
                            wasm_v128_bitselect(r1, pr1, e1));
            wasm_v128_store(&exPropRelu[base + 8],
                            wasm_v128_bitselect(r2, pr2, e2));
            wasm_v128_store(&exPropRelu[base + 12],
                            wasm_v128_bitselect(r3, pr3, e3));
            alignas(16) float dBuf[16];
            wasm_v128_store(dBuf + 0, d0);
            wasm_v128_store(dBuf + 4, d1);
            wasm_v128_store(dBuf + 8, d2);
            wasm_v128_store(dBuf + 12, d3);
            while (mask) {
              const int sqOff = __builtin_ctz(mask);
              mask &= (mask - 1);
              nzIdx[nzCount] = static_cast<uint16_t>(base + sqOff);
              nzVal[nzCount] = dBuf[sqOff];
              ++nzCount;
            }
          }
        };
        finish_bo(b0, p00, p01, p02, p03);
        finish_bo(b1, p10, p11, p12, p13);
      }
#else
      for (int t = 0; t < 4; ++t) {
        const int bidx = bo + t;
        float *HOT_RESTRICT p = &exPreAccum[(size_t)bidx * 64 + sq0];
        float *HOT_RESTRICT prop = &exPropRelu[(size_t)bidx * 64 + sq0];
        for (int k = 0; k < nDirtyIcs; ++k) {
          const int ic = dirtyIcs[k];
          const float w = wConvT[(size_t)ic * ebo + bidx];
          const float *HOT_RESTRICT inP = &deltaRelu[(size_t)ic * 64 + sq0];
          FORCE_VECTORIZE
          for (int sq = 0; sq < 16; ++sq)
            p[sq] += inP[sq] * w;
        }
        for (int sq = 0; sq < 16; ++sq) {
          const float nv = p[sq];
          const float nr = std::max(0.0f, nv);
          const float prev = prop[sq];
          const float d = nr - prev;
          const bool emit = (std::abs(d) > kBottleneckDeadband) ||
                            (nr == 0.0f && prev != 0.0f);
          prop[sq] = emit ? nr : prev;
          nzIdx[nzCount] = static_cast<uint16_t>((size_t)bidx * 64 + sq0 + sq);
          nzVal[nzCount] = d;
          nzCount += emit;
        }
      }
#endif
    }
  }

  return nzCount;
}

static inline int expert_bottleneck_flat_inc_sparse_simd(
    const float *HOT_RESTRICT deltaRelu, uint64_t dirtyOcMask,
    const int *dirtySqIdx, int dirtySqCount, const float *HOT_RESTRICT wConvT,
    float *HOT_RESTRICT exPreAccum, float *HOT_RESTRICT exPropRelu,
    uint16_t *HOT_RESTRICT nzIdx, float *HOT_RESTRICT nzVal, int ebo) {
  int dirtyIcs[64];
  int nDirtyIcs = 0;
  uint64_t m = dirtyOcMask;
  while (m) {
#if defined(__clang__) || defined(__GNUC__)
    dirtyIcs[nDirtyIcs++] = __builtin_ctzll(m);
#else
    dirtyIcs[nDirtyIcs++] = chess::Bitboard(m).lsb();
#endif
    m &= (m - 1);
  }
  if (nDirtyIcs == 0 || dirtySqCount == 0)
    return 0;

  int nzCount = 0;
  alignas(64) float dBuf[NET_EXPERT_BOTTLENECK];

  // Column-broadcast across [ebo]: zero gathering, zero repacking, zero hsums.
  for (int k = 0; k < dirtySqCount; ++k) {
    const int sq = dirtySqIdx[k];
#if defined(__ARM_NEON) && defined(__aarch64__)
    if (ebo == 32) {
      float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
      float32x4_t d2 = vdupq_n_f32(0.0f), d3 = vdupq_n_f32(0.0f);
      float32x4_t d4 = vdupq_n_f32(0.0f), d5 = vdupq_n_f32(0.0f);
      float32x4_t d6 = vdupq_n_f32(0.0f), d7 = vdupq_n_f32(0.0f);
      for (int i = 0; i < nDirtyIcs; ++i) {
        const int ic = dirtyIcs[i];
        const float dv = deltaRelu[(size_t)ic * 64 + sq];
        if (dv == 0.0f)
          continue;
        const float *w = &wConvT[(size_t)ic * 32];
        d0 = vfmaq_n_f32(d0, vld1q_f32(w + 0), dv);
        d1 = vfmaq_n_f32(d1, vld1q_f32(w + 4), dv);
        d2 = vfmaq_n_f32(d2, vld1q_f32(w + 8), dv);
        d3 = vfmaq_n_f32(d3, vld1q_f32(w + 12), dv);
        d4 = vfmaq_n_f32(d4, vld1q_f32(w + 16), dv);
        d5 = vfmaq_n_f32(d5, vld1q_f32(w + 20), dv);
        d6 = vfmaq_n_f32(d6, vld1q_f32(w + 24), dv);
        d7 = vfmaq_n_f32(d7, vld1q_f32(w + 28), dv);
      }
      vst1q_f32(dBuf + 0, d0);
      vst1q_f32(dBuf + 4, d1);
      vst1q_f32(dBuf + 8, d2);
      vst1q_f32(dBuf + 12, d3);
      vst1q_f32(dBuf + 16, d4);
      vst1q_f32(dBuf + 20, d5);
      vst1q_f32(dBuf + 24, d6);
      vst1q_f32(dBuf + 28, d7);
    } else if (ebo == 24) {
      float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
      float32x4_t d2 = vdupq_n_f32(0.0f), d3 = vdupq_n_f32(0.0f);
      float32x4_t d4 = vdupq_n_f32(0.0f), d5 = vdupq_n_f32(0.0f);
      for (int i = 0; i < nDirtyIcs; ++i) {
        const int ic = dirtyIcs[i];
        const float dv = deltaRelu[(size_t)ic * 64 + sq];
        if (dv == 0.0f)
          continue;
        const float *w = &wConvT[(size_t)ic * 24];
        d0 = vfmaq_n_f32(d0, vld1q_f32(w + 0), dv);
        d1 = vfmaq_n_f32(d1, vld1q_f32(w + 4), dv);
        d2 = vfmaq_n_f32(d2, vld1q_f32(w + 8), dv);
        d3 = vfmaq_n_f32(d3, vld1q_f32(w + 12), dv);
        d4 = vfmaq_n_f32(d4, vld1q_f32(w + 16), dv);
        d5 = vfmaq_n_f32(d5, vld1q_f32(w + 20), dv);
      }
      vst1q_f32(dBuf + 0, d0);
      vst1q_f32(dBuf + 4, d1);
      vst1q_f32(dBuf + 8, d2);
      vst1q_f32(dBuf + 12, d3);
      vst1q_f32(dBuf + 16, d4);
      vst1q_f32(dBuf + 20, d5);
    } else {
      std::memset(dBuf, 0, sizeof(float) * (size_t)ebo);
      for (int i = 0; i < nDirtyIcs; ++i) {
        const int ic = dirtyIcs[i];
        const float dv = deltaRelu[(size_t)ic * 64 + sq];
        if (dv == 0.0f)
          continue;
        const float *w = &wConvT[(size_t)ic * ebo];
        for (int bo = 0; bo < ebo; bo += 4)
          vst1q_f32(dBuf + bo, vfmaq_n_f32(vld1q_f32(dBuf + bo), vld1q_f32(w + bo), dv));
      }
    }
#elif defined(__AVX2__)
    if (ebo == 32) {
      __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
      __m256 d2 = _mm256_setzero_ps(), d3 = _mm256_setzero_ps();
      for (int i = 0; i < nDirtyIcs; ++i) {
        const int ic = dirtyIcs[i];
        const float dv = deltaRelu[(size_t)ic * 64 + sq];
        if (dv == 0.0f)
          continue;
        const __m256 vd = _mm256_set1_ps(dv);
        const float *w = &wConvT[(size_t)ic * 32];
        d0 = avx2_fmadd_ps(vd, _mm256_loadu_ps(w + 0), d0);
        d1 = avx2_fmadd_ps(vd, _mm256_loadu_ps(w + 8), d1);
        d2 = avx2_fmadd_ps(vd, _mm256_loadu_ps(w + 16), d2);
        d3 = avx2_fmadd_ps(vd, _mm256_loadu_ps(w + 24), d3);
      }
      _mm256_store_ps(dBuf + 0, d0);
      _mm256_store_ps(dBuf + 8, d1);
      _mm256_store_ps(dBuf + 16, d2);
      _mm256_store_ps(dBuf + 24, d3);
    } else if (ebo == 24) {
      __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
      __m256 d2 = _mm256_setzero_ps();
      for (int i = 0; i < nDirtyIcs; ++i) {
        const int ic = dirtyIcs[i];
        const float dv = deltaRelu[(size_t)ic * 64 + sq];
        if (dv == 0.0f)
          continue;
        const __m256 vd = _mm256_set1_ps(dv);
        const float *w = &wConvT[(size_t)ic * 24];
        d0 = avx2_fmadd_ps(vd, _mm256_loadu_ps(w + 0), d0);
        d1 = avx2_fmadd_ps(vd, _mm256_loadu_ps(w + 8), d1);
        d2 = avx2_fmadd_ps(vd, _mm256_loadu_ps(w + 16), d2);
      }
      _mm256_store_ps(dBuf + 0, d0);
      _mm256_store_ps(dBuf + 8, d1);
      _mm256_store_ps(dBuf + 16, d2);
    } else {
      std::memset(dBuf, 0, sizeof(float) * (size_t)ebo);
      for (int i = 0; i < nDirtyIcs; ++i) {
        const int ic = dirtyIcs[i];
        const float dv = deltaRelu[(size_t)ic * 64 + sq];
        if (dv == 0.0f)
          continue;
        const __m256 vd = _mm256_set1_ps(dv);
        const float *w = &wConvT[(size_t)ic * ebo];
        for (int bo = 0; bo < ebo; bo += 8)
          _mm256_store_ps(dBuf + bo, avx2_fmadd_ps(vd, _mm256_loadu_ps(w + bo), _mm256_load_ps(dBuf + bo)));
      }
    }
#else
    std::memset(dBuf, 0, sizeof(float) * (size_t)ebo);
    for (int i = 0; i < nDirtyIcs; ++i) {
      const int ic = dirtyIcs[i];
      const float dv = deltaRelu[(size_t)ic * 64 + sq];
      if (dv == 0.0f)
        continue;
      const float *w = &wConvT[(size_t)ic * ebo];
      for (int bo = 0; bo < ebo; ++bo)
        dBuf[bo] += dv * w[bo];
    }
#endif
    for (int bo = 0; bo < ebo; ++bo) {
      const size_t idx = (size_t)bo * 64 + sq;
      const float new_pre = exPreAccum[idx] + dBuf[bo];
      exPreAccum[idx] = new_pre;
      const float new_r = std::max(0.0f, new_pre);
      const float prev_r = exPropRelu[idx];
      const float dr = new_r - prev_r;
      const bool emit = (std::abs(dr) > kBottleneckDeadband) ||
                        (new_r == 0.0f && prev_r != 0.0f);
      if (emit) {
        exPropRelu[idx] = new_r;
        nzIdx[nzCount] = static_cast<uint16_t>(idx);
        nzVal[nzCount] = dr;
        ++nzCount;
      }
    }
  }
  return nzCount;
}

/**
 * @enum GlobalInjectMode
 * @brief Controls where the 21 global features are injected.
 */
enum class GlobalInjectMode : uint32_t {
  Mixer = 0,        // Broadcast into 8x8 mixer before ReLU (MOE2 v1/v2)
  ExpertHidden = 1, // Per-expert FC 21->128 added on-the-fly before ReLU (MOE2 v3)
};

static constexpr int kDenseDirtySqThreshold = 24;

/**
 * @enum ExpertPoolMode
 * @brief Defines how spatial features are pooled before entering the
 * fully-connected expert networks.
 */
enum class ExpertPoolMode {
  Flat,
  Gap,
  Pool2x2Avg,
  Pool2x2Max,
};

static constexpr int kPool2x2Regions = 16;

static inline const char *expert_pool_mode_name(ExpertPoolMode mode) {
  switch (mode) {
  case ExpertPoolMode::Flat:
    return "flat";
  case ExpertPoolMode::Gap:
    return "gap";
  case ExpertPoolMode::Pool2x2Avg:
    return "pool2avg";
  case ExpertPoolMode::Pool2x2Max:
    return "pool2max";
  }
  return "flat";
}

static inline int pool2x2_region_from_sq(int sq) {
  const int r = sq >> 3;
  const int c = sq & 7;
  return ((r >> 1) << 2) | (c >> 1);
}

static inline void pool2x2_region_base(int region, int &r0, int &c0) {
  r0 = (region >> 2) * 2;
  c0 = (region & 3) * 2;
}

struct BenchConfig {
  int nGames = 20;
  int nPlies = 40;
  unsigned seed = 42;
  int nThreads = 1;
  int minParallelDirtyHeads = 4;
  int minParallelActiveExperts = 3;
  int denseDirtySqThreshold = 16;
  ExpertPoolMode expertPoolMode = ExpertPoolMode::Flat;
  GlobalInjectMode globalInjectMode = GlobalInjectMode::Mixer;
  bool routeSlowGlobals = false;

  int branchConvLayers = 3;
  int branchMid = kDefaultBranchDim;
  int branchDim = kDefaultBranchDim;
  int mixerOut = kDefaultMixerOut;
  int nBypass = kDefaultBypass;
  int nGlobals = kDefaultGlobals;
  int nExperts = kDefaultExperts;
  int expertBottleneck = kDefaultExpertBottleneck;
  int expertHidden = kDefaultExpertHidden;
  int expertHidden2 = 0;
};

struct BenchResult {
  std::string name;
  double fullUs = 0.0;
  long long fullPlies = 0;
  double incUs = 0.0;
  long long incPlies = 0;
  long long incDirtyHeads = 0;
  long long incEvents = 0;

  // Pre-generation costs (outside timed inference loop).
  double prepPlayUs = 0.0;
  double prepFeatureUs = 0.0;
  double prepDirtyUs = 0.0;

  // Timed inference breakdown.
  double fullRouteUs = 0.0;
  double fullUpdateUs = 0.0;
  double fullExpertUs = 0.0;
  double incRouteUs = 0.0;
  double incUpdateUs = 0.0;
  double incExpertUs = 0.0;

  // Full rebuild internal breakdown.
  double fullBranchForwardUs = 0.0;
  double fullMixerAccumUs = 0.0;
  double fullMixerReluUs = 0.0;
  double fullExpertCacheUs = 0.0;

  // Incremental update internal breakdown.
  double incBranchDeltaUs = 0.0;
  double incBypassDeltaUs = 0.0;
  double incGlobalReluUs = 0.0;
  double incExpertBottleneckUs = 0.0;
  double incHiddenDeltaUs = 0.0;
  double incExpertCacheRebuildUs = 0.0;

  double fullNps() const {
    return fullUs > 0 ? (fullPlies * 1e6 / fullUs) : 0.0;
  }
  double incNps() const { return incUs > 0 ? (incPlies * 1e6 / incUs) : 0.0; }
  double avgDirtyHeads() const {
    return incEvents > 0 ? (double)incDirtyHeads / (double)incEvents : 0.0;
  }
};

struct BranchLayer {
  int ic = 0;
  int oc = 0;
  alignas(32) std::array<float, (size_t)5 * kMaxBranchMid * 9> w{};
  alignas(32) std::array<float, kMaxBranchMid> b{};
};

struct Branch {
  BranchLayer l0;
  BranchLayer l1;
  BranchLayer l2;
};

struct Expert {
  alignas(32) std::array<float, (size_t)NET_EXPERT_BOTTLENECK *
                                    NET_MIXER_OUT> wConv{};     // [ebo][nf]
  alignas(32) std::array<float, NET_EXPERT_BOTTLENECK> bConv{}; // [ebo]

  std::vector<float> wHG{};  // [eh][ebo] (GAP pooled hidden path)
  std::vector<float> wHGT{}; // [ebo][eh] (transposed wHG)

  std::vector<float> wH16{};  // [eh][ebo*16] (2x2 pooled hidden path)
  std::vector<float> wH16T{}; // [ebo*16][eh] (transposed wH16)

  std::vector<float> wH{}; // [eh][ebo*64]
  alignas(32) std::array<float, (size_t)NET_EXPERT_BOTTLENECK * 64 *
                                    NET_EXPERT_HIDDEN> wHT{}; // [ebo*64][eh]
                                                              // (transposed wH)
  alignas(32) std::array<float, NET_EXPERT_HIDDEN> bH{};      // [eh]
  alignas(64) std::array<float, (size_t)NET_EXPERT_HIDDEN *
                                    NET_GLOBALS> wGlobal{}; // [eh][nGlobals] (MOE2 v3)

  int eh2 = 0;
  alignas(32) std::array<float, (size_t)kMaxExpertHidden2 *
                                    NET_EXPERT_HIDDEN> wH2{}; // [eh2][eh]
  alignas(32) std::array<float, kMaxExpertHidden2> bH2{};     // [eh2]

  alignas(
      32) std::array<float, (size_t)3 * NET_EXPERT_HIDDEN> wWdl{}; // [3][eh or eh2]
  alignas(32) std::array<float, 3> bWdl{};                         // [3]
};

/**
 * @struct SharedMoEWeights
 * @brief Contains the globally shared, read-only weights for the Factorized MoE
 * network.
 *
 * This struct stores the pre-trained weights for all convolution branches, the
 * mixer layer, the router gate, and the individual expert networks. In the
 * engine, these weights are loaded once into memory and shared across all
 * search threads.
 *
 * @note Includes `forward()`, a full-batch non-incremental evaluation function
 * strictly used by benchmark tools. The engine does not use `forward()`.
 */
struct SharedMoEWeights {
  static constexpr int bd = NET_BRANCH_DIM;
  static constexpr int nf = NET_MIXER_OUT;
  static constexpr int nBypass = NET_BYPASS;
  static constexpr int nGlobals = NET_GLOBALS;
  static constexpr int nExperts = NET_EXPERTS;
  static constexpr int eh = NET_EXPERT_HIDDEN;
  int branchMid = NET_BRANCH_DIM;
  int ebo = NET_EXPERT_BOTTLENECK;
  int eh2 = 0;
  GlobalInjectMode globalInjectMode = GlobalInjectMode::Mixer;

  std::array<Branch, 12> branches{};

  alignas(64) std::array<float, (size_t)12 * NET_MIXER_OUT *
                                    NET_BRANCH_DIM> mixerWBr{}; // [12][nf][bd]
  alignas(64) std::array<float, (size_t)NET_BYPASS *
                                    NET_MIXER_OUT> mixerWBp{}; // [nBypass][nf]
  alignas(64) std::array<float, NET_MIXER_OUT> mixerB{};       // [nf]

  alignas(64) std::array<float, (size_t)NET_MIXER_OUT *
                                    NET_GLOBALS> globalW{}; // [nf][nGlobals]
  alignas(64) std::array<float, NET_MIXER_OUT> globalB{};   // [nf]

  alignas(64) std::array<
      float, (size_t)NET_EXPERTS * NET_GLOBALS> gateW{}; // [nExperts][nGlobals]
  alignas(64) std::array<float, NET_EXPERTS> gateB{};    // [nExperts]

  std::array<Expert, NET_EXPERTS> experts{};

  void init_architecture(int branchConvLayers, int mid = NET_BRANCH_DIM,
                         int bottleneck = NET_EXPERT_BOTTLENECK,
                         int hidden2 = 0,
                         GlobalInjectMode gMode = GlobalInjectMode::Mixer) {
    branchMid = mid;
    ebo = bottleneck;
    eh2 = hidden2;
    globalInjectMode = gMode;
    auto init_branch = [&](int ic) {
      Branch br;
      br.l0.ic = ic;
      br.l0.oc = (branchConvLayers >= 2) ? mid : bd;

      if (branchConvLayers >= 2) {
        br.l1.ic = mid;
        br.l1.oc = (branchConvLayers >= 3) ? mid : bd;
      }

      if (branchConvLayers >= 3) {
        br.l2.ic = mid;
        br.l2.oc = bd;
      }
      return br;
    };

    for (int b = 0; b < 12; ++b)
      branches[(size_t)b] = init_branch(active_channels_for_branch(b));
    for (auto &ex : experts)
      ex.eh2 = hidden2;
  }
};

struct PackedCompactWeights {
  alignas(64) std::array<float, (size_t)12 * NET_BRANCH_DIM *
                                    NET_MIXER_OUT> mixerWBrCol{}; // [b][c][nf]
  alignas(64) std::array<
      float,
      (size_t)NET_BYPASS *
          NET_MIXER_OUT> mixerWBpFolded{}; // [bp][nf] with OPEN_LINES_MAP
                                           // folded into TOTAL_CONTROL
  alignas(64) std::array<
      std::array<float, (size_t)NET_MIXER_OUT * NET_EXPERT_BOTTLENECK>,
      NET_EXPERTS> exWConvT{}; // [e][nf][ebo]
  alignas(64) std::array<
      std::array<float, (size_t)NET_EXPERT_HIDDEN * kMaxExpertHidden2>,
      NET_EXPERTS> exWH2T{}; // [e][eh][eh2]
  alignas(64) std::array<float, (size_t)NET_GLOBALS *
                                    NET_MIXER_OUT> globalWT{}; // [nGlobals][nf]
  alignas(64) std::array<
      std::array<float, (size_t)NET_GLOBALS * NET_EXPERT_HIDDEN>,
      NET_EXPERTS> exWGlobalT{}; // [e][nGlobals][eh] (MOE2 v3)

  void build(const SharedMoEWeights &w) {
    constexpr int nf = NET_MIXER_OUT;
    constexpr int bd = NET_BRANCH_DIM;
    const int ebo = w.ebo;
    static_assert(NET_BYPASS > FactorizedFeatureExtractor::OPEN_LINES_MAP,
                  "Expected OPEN_LINES_MAP within NET_BYPASS");
    for (int b = 0; b < 12; ++b) {
      for (int oc = 0; oc < nf; ++oc) {
        for (int c = 0; c < bd; ++c) {
          mixerWBrCol[((size_t)b * bd + c) * nf + oc] =
              w.mixerWBr[((size_t)b * nf + oc) * bd + c];
        }
      }
    }
    for (size_t i = 0; i < w.mixerWBp.size(); ++i)
      mixerWBpFolded[i] = w.mixerWBp[i];
    for (int oc = 0; oc < nf; ++oc) {
      mixerWBpFolded[(size_t)FactorizedFeatureExtractor::TOTAL_CONTROL * nf +
                     oc] +=
          w.mixerWBp[(size_t)FactorizedFeatureExtractor::OPEN_LINES_MAP * nf +
                     oc];
      mixerWBpFolded[(size_t)FactorizedFeatureExtractor::OPEN_LINES_MAP * nf +
                     oc] = 0.0f;
    }
    for (int e = 0; e < NET_EXPERTS; ++e) {
      for (int bo = 0; bo < ebo; ++bo) {
        for (int ic = 0; ic < nf; ++ic) {
          exWConvT[(size_t)e][(size_t)ic * ebo + bo] =
              w.experts[(size_t)e].wConv[(size_t)bo * nf + ic];
        }
      }
      if (w.eh2 > 0) {
        const auto &ex = w.experts[(size_t)e];
        auto &wH2T = exWH2T[(size_t)e];
        for (int j = 0; j < w.eh2; ++j) {
          for (int h = 0; h < NET_EXPERT_HIDDEN; ++h) {
            wH2T[(size_t)h * w.eh2 + j] =
                ex.wH2[(size_t)j * NET_EXPERT_HIDDEN + h];
          }
        }
      }
    }
    for (int i = 0; i < NET_GLOBALS; ++i) {
      for (int oc = 0; oc < nf; ++oc) {
        globalWT[(size_t)i * nf + oc] =
            w.globalW[(size_t)oc * NET_GLOBALS + i];
      }
    }
    if (w.globalInjectMode == GlobalInjectMode::ExpertHidden) {
      for (int e = 0; e < NET_EXPERTS; ++e) {
        const auto &ex = w.experts[(size_t)e];
        auto &wGT = exWGlobalT[(size_t)e];
        for (int i = 0; i < NET_GLOBALS; ++i) {
          for (int h = 0; h < NET_EXPERT_HIDDEN; ++h) {
            wGT[(size_t)i * NET_EXPERT_HIDDEN + h] =
                ex.wGlobal[(size_t)h * NET_GLOBALS + i];
          }
        }
      }
    }
  }
};

#if IO_CHESS_HAS_AVX2_F16C
struct PackedWeightsF16C {
  alignas(64) std::array<std::array<uint16_t, (size_t)NET_EXPERT_BOTTLENECK *
                                                  64 * NET_EXPERT_HIDDEN>,
                         NET_EXPERTS> exWHT{};
  alignas(64) std::array<
      std::array<uint16_t, (size_t)NET_EXPERT_HIDDEN * kMaxExpertHidden2>,
      NET_EXPERTS> exWH2T{};

  void build(const SharedMoEWeights &w) {
    for (int e = 0; e < NET_EXPERTS; ++e) {
      const float *src = w.experts[(size_t)e].wHT.data();
      uint16_t *dst = exWHT[(size_t)e].data();
      const size_t n = w.experts[(size_t)e].wHT.size();
      size_t i = 0;
      for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        const __m128i h =
            _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), h);
      }
      for (; i < n; ++i) {
        dst[i] =
            _cvtss_sh(src[i], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      }
      if (w.eh2 > 0) {
        const auto &ex = w.experts[(size_t)e];
        uint16_t *dstH2 = exWH2T[(size_t)e].data();
        for (int j = 0; j < w.eh2; ++j) {
          for (int h = 0; h < NET_EXPERT_HIDDEN; ++h) {
            dstH2[(size_t)h * w.eh2 + j] = _cvtss_sh(
                ex.wH2[(size_t)j * NET_EXPERT_HIDDEN + h],
                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
          }
        }
      }
    }
  }
};
#endif // IO_CHESS_HAS_AVX2_F16C

// Compact per-ply/STM incremental state (~118 KB) for Flat MoE mode.
// Omits exReluCache (recomputed in registers as max(0, exPreAccum)) and
// parallel scratch.
struct alignas(64) MoECompactState {
  alignas(64) std::array<float, (size_t)12 * NET_BRANCH_DIM * 64> branchCache{};
  alignas(64) std::array<float, (size_t)NET_MIXER_OUT * 64> mixerLinearAccum{};
  alignas(64) std::array<float, (size_t)NET_MIXER_OUT * 64> mixerReluCache{};
  alignas(64) std::array<std::array<float, (size_t)NET_EXPERT_BOTTLENECK * 64>,
                         NET_EXPERTS> exPreAccum{};
  alignas(64) std::array<std::array<float, (size_t)NET_EXPERT_BOTTLENECK * 64>,
                         NET_EXPERTS> exPropRelu{};
  alignas(64)
      std::array<std::array<float, NET_EXPERT_HIDDEN>, NET_EXPERTS> hiddenAcc{};
  alignas(64) std::array<float, NET_GLOBALS> oldGlobalV{};
  alignas(64) std::array<float, NET_MIXER_OUT> oldGproj{};
  std::array<uint8_t, NET_EXPERTS> exValid{};
  CompactFactorizedInput prevInput{};
  uint32_t evalsSinceFull = 0;
  bool valid = false;
};

struct alignas(64) MoECompactScratch {
  alignas(64) std::array<float, (size_t)5 * 64> branchPlanes{};
  alignas(64) std::array<float, (size_t)kMaxBranchMid * 64> t0{};
  alignas(64) std::array<float, (size_t)kMaxBranchMid * 64> t1{};
  alignas(64) std::array<float, (size_t)NET_BRANCH_DIM * 64> newBranch{};
  alignas(
      64) std::array<float, (size_t)12 * NET_BRANCH_DIM * 64> branchDeltas{};
  alignas(64) std::array<float, (size_t)NET_BYPASS * 64> bypassPlanes{};
  alignas(64) std::array<float, (size_t)NET_MIXER_OUT * 64> deltaRelu{};
  alignas(64) std::array<float, NET_MIXER_OUT> newGproj{};
  alignas(64) std::array<uint16_t, (size_t)NET_EXPERT_BOTTLENECK * 64> nzIdx{};
  alignas(64) std::array<float, (size_t)NET_EXPERT_BOTTLENECK * 64> nzVal{};
};

// Per-thread 2-way x 32-set (64 slots x 12 branches) bitboard-keyed cache of
// branch convolution outputs. A branch output depends purely on its branch
// index and its <=5 bitboard planes, so transpositions, sibling nodes, and
// moves leaving a piece family untouched hit directly without re-running
// conv3x3.
struct alignas(64) BranchOutputCache {
  static constexpr int kSets = 32;
  static constexpr int kWays = 2;
  struct alignas(64) Slot {
    uint64_t hash = 0;
    uint64_t bits[5]{};
    uint8_t valid = 0;
    alignas(64) std::array<float, (size_t)NET_BRANCH_DIM * 64> out{};
  };
  struct BranchSet {
    std::array<Slot, kWays> ways{};
    uint8_t nextWay = 0;
  };
  std::array<std::array<BranchSet, kSets>, 12> branches{};

  void clear() {
    for (auto &br : branches) {
      for (auto &s : br) {
        s.nextWay = 0;
        for (auto &w : s.ways)
          w.valid = 0;
      }
    }
  }

  static inline uint64_t hash_branch_bits(const uint64_t branchBits[5],
                                          int ic) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(ic);
    for (int c = 0; c < ic; ++c) {
      uint64_t x = branchBits[c];
      x ^= x >> 30;
      x *= 0xbf58476d1ce4e5b9ULL;
      x ^= x >> 27;
      x *= 0x94d049bb133111ebULL;
      x ^= x >> 31;
      h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
  }

  inline const float *lookup(int branchIdx, const uint64_t branchBits[5],
                             int ic, uint64_t hash) {
    BranchSet &set = branches[(size_t)branchIdx][(size_t)(hash & (kSets - 1))];
    for (int w = 0; w < kWays; ++w) {
      const Slot &slot = set.ways[(size_t)w];
      if (!slot.valid || slot.hash != hash)
        continue;
      bool match = true;
      for (int c = 0; c < ic; ++c) {
        if (slot.bits[c] != branchBits[c]) {
          match = false;
          break;
        }
      }
      if (match) {
        set.nextWay = static_cast<uint8_t>(w ^ 1);
        return slot.out.data();
      }
    }
    return nullptr;
  }

  inline float *allocate_slot(int branchIdx, const uint64_t branchBits[5],
                              int ic, uint64_t hash) {
    BranchSet &set = branches[(size_t)branchIdx][(size_t)(hash & (kSets - 1))];
    int targetWay = -1;
    for (int w = 0; w < kWays; ++w) {
      if (!set.ways[(size_t)w].valid) {
        targetWay = w;
        break;
      }
    }
    if (targetWay < 0) {
      targetWay = set.nextWay & 1;
      set.nextWay ^= 1;
    }
    Slot &slot = set.ways[(size_t)targetWay];
    slot.hash = hash;
    for (int c = 0; c < ic; ++c)
      slot.bits[c] = branchBits[c];
    for (int c = ic; c < 5; ++c)
      slot.bits[c] = 0ULL;
    slot.valid = 1;
    return slot.out.data();
  }

  inline void store(int branchIdx, const uint64_t branchBits[5], int ic,
                    uint64_t hash, const float *out) {
    float *dst = allocate_slot(branchIdx, branchBits, ic, hash);
    std::memcpy(dst, out, (size_t)NET_BRANCH_DIM * 64 * sizeof(float));
  }
};

static inline void branch_forward_compact(const Branch &br,
                                          const uint64_t branchBits[5],
                                          float *HOT_RESTRICT branchPlanes,
                                          float *HOT_RESTRICT out,
                                          float *HOT_RESTRICT t0,
                                          float *HOT_RESTRICT t1) {
  const int ic = br.l0.ic;
  const int mid = br.l0.oc;
  uint32_t activeMask = 0u;
  for (int c = 0; c < ic; ++c) {
    const uint64_t bb = branchBits[c];
    if (bb != 0ULL) {
      activeMask |= (1u << c);
      unpack_bitboard_to_floats(bb, &branchPlanes[(size_t)c * 64]);
    }
  }
#if defined(__ARM_NEON)
  conv3x3_relu_bd16_neon(branchPlanes, br.l0.w.data(), br.l0.b.data(), t0, ic,
                         activeMask, mid);
  depthwise_conv3x3_relu_neon(t0, br.l1.w.data(), br.l1.b.data(), t1, mid);
  conv1x1_bd16_relu_neon(t1, br.l2.w.data(), br.l2.b.data(), out, mid);
#elif defined(__AVX2__)
  conv3x3_relu_bd16_avx2(branchPlanes, br.l0.w.data(), br.l0.b.data(), t0, ic,
                         activeMask, mid);
  depthwise_conv3x3_relu_avx2(t0, br.l1.w.data(), br.l1.b.data(), t1, mid);
  conv1x1_bd16_relu_avx2(t1, br.l2.w.data(), br.l2.b.data(), out, mid);
#elif defined(__wasm_simd128__)
  conv3x3_relu_bd16_wasm(branchPlanes, br.l0.w.data(), br.l0.b.data(), t0, ic,
                         activeMask, mid);
  depthwise_conv3x3_relu_wasm(t0, br.l1.w.data(), br.l1.b.data(), t1, mid);
  conv1x1_bd16_relu_wasm(t1, br.l2.w.data(), br.l2.b.data(), out, mid);
#else
  conv3x3_relu(branchPlanes, br.l0.w.data(), br.l0.b.data(), t0, ic, mid,
               activeMask);
  depthwise_conv3x3_relu(t0, br.l1.w.data(), br.l1.b.data(), t1, mid);
  conv1x1_relu(t1, br.l2.w.data(), br.l2.b.data(), out, mid, 16);
#endif
}

static inline void compute_global_projs(const SharedMoEWeights &shared,
                                        const float *g, float *outGproj) {
  for (int oc = 0; oc < NET_MIXER_OUT; ++oc) {
    float s = shared.globalB[(size_t)oc];
    const float *w = &shared.globalW[(size_t)oc * NET_GLOBALS];
    for (int i = 0; i < NET_GLOBALS; ++i)
      s += w[i] * g[i];
    outGproj[oc] = s;
  }
}

static inline void compute_global_projs_simd(const float *HOT_RESTRICT globalB,
                                             const float *HOT_RESTRICT globalWT,
                                             const float *HOT_RESTRICT g,
                                             float *HOT_RESTRICT outGproj) {
#if defined(__ARM_NEON) && defined(__aarch64__)
  float32x4_t a0 = vld1q_f32(&globalB[0]);
  float32x4_t a1 = vld1q_f32(&globalB[4]);
  float32x4_t a2 = vld1q_f32(&globalB[8]);
  float32x4_t a3 = vld1q_f32(&globalB[12]);
  float32x4_t a4 = vld1q_f32(&globalB[16]);
  float32x4_t a5 = vld1q_f32(&globalB[20]);
  float32x4_t a6 = vld1q_f32(&globalB[24]);
  float32x4_t a7 = vld1q_f32(&globalB[28]);
  float32x4_t a8 = vld1q_f32(&globalB[32]);
  float32x4_t a9 = vld1q_f32(&globalB[36]);
  float32x4_t a10 = vld1q_f32(&globalB[40]);
  float32x4_t a11 = vld1q_f32(&globalB[44]);
  float32x4_t a12 = vld1q_f32(&globalB[48]);
  float32x4_t a13 = vld1q_f32(&globalB[52]);
  float32x4_t a14 = vld1q_f32(&globalB[56]);
  float32x4_t a15 = vld1q_f32(&globalB[60]);
  for (int i = 0; i < NET_GLOBALS; ++i) {
    const float gv = g[i];
    if (gv == 0.0f)
      continue;
    const float *w = &globalWT[(size_t)i * NET_MIXER_OUT];
    a0 = vfmaq_n_f32(a0, vld1q_f32(w + 0), gv);
    a1 = vfmaq_n_f32(a1, vld1q_f32(w + 4), gv);
    a2 = vfmaq_n_f32(a2, vld1q_f32(w + 8), gv);
    a3 = vfmaq_n_f32(a3, vld1q_f32(w + 12), gv);
    a4 = vfmaq_n_f32(a4, vld1q_f32(w + 16), gv);
    a5 = vfmaq_n_f32(a5, vld1q_f32(w + 20), gv);
    a6 = vfmaq_n_f32(a6, vld1q_f32(w + 24), gv);
    a7 = vfmaq_n_f32(a7, vld1q_f32(w + 28), gv);
    a8 = vfmaq_n_f32(a8, vld1q_f32(w + 32), gv);
    a9 = vfmaq_n_f32(a9, vld1q_f32(w + 36), gv);
    a10 = vfmaq_n_f32(a10, vld1q_f32(w + 40), gv);
    a11 = vfmaq_n_f32(a11, vld1q_f32(w + 44), gv);
    a12 = vfmaq_n_f32(a12, vld1q_f32(w + 48), gv);
    a13 = vfmaq_n_f32(a13, vld1q_f32(w + 52), gv);
    a14 = vfmaq_n_f32(a14, vld1q_f32(w + 56), gv);
    a15 = vfmaq_n_f32(a15, vld1q_f32(w + 60), gv);
  }
  vst1q_f32(&outGproj[0], a0);
  vst1q_f32(&outGproj[4], a1);
  vst1q_f32(&outGproj[8], a2);
  vst1q_f32(&outGproj[12], a3);
  vst1q_f32(&outGproj[16], a4);
  vst1q_f32(&outGproj[20], a5);
  vst1q_f32(&outGproj[24], a6);
  vst1q_f32(&outGproj[28], a7);
  vst1q_f32(&outGproj[32], a8);
  vst1q_f32(&outGproj[36], a9);
  vst1q_f32(&outGproj[40], a10);
  vst1q_f32(&outGproj[44], a11);
  vst1q_f32(&outGproj[48], a12);
  vst1q_f32(&outGproj[52], a13);
  vst1q_f32(&outGproj[56], a14);
  vst1q_f32(&outGproj[60], a15);
#elif defined(__AVX2__)
  __m256 a0 = _mm256_load_ps(&globalB[0]);
  __m256 a1 = _mm256_load_ps(&globalB[8]);
  __m256 a2 = _mm256_load_ps(&globalB[16]);
  __m256 a3 = _mm256_load_ps(&globalB[24]);
  __m256 a4 = _mm256_load_ps(&globalB[32]);
  __m256 a5 = _mm256_load_ps(&globalB[40]);
  __m256 a6 = _mm256_load_ps(&globalB[48]);
  __m256 a7 = _mm256_load_ps(&globalB[56]);
  for (int i = 0; i < NET_GLOBALS; ++i) {
    const float gv = g[i];
    if (gv == 0.0f)
      continue;
    const __m256 vg = _mm256_set1_ps(gv);
    const float *w = &globalWT[(size_t)i * NET_MIXER_OUT];
    a0 = avx2_fmadd_ps(_mm256_load_ps(w + 0), vg, a0);
    a1 = avx2_fmadd_ps(_mm256_load_ps(w + 8), vg, a1);
    a2 = avx2_fmadd_ps(_mm256_load_ps(w + 16), vg, a2);
    a3 = avx2_fmadd_ps(_mm256_load_ps(w + 24), vg, a3);
    a4 = avx2_fmadd_ps(_mm256_load_ps(w + 32), vg, a4);
    a5 = avx2_fmadd_ps(_mm256_load_ps(w + 40), vg, a5);
    a6 = avx2_fmadd_ps(_mm256_load_ps(w + 48), vg, a6);
    a7 = avx2_fmadd_ps(_mm256_load_ps(w + 56), vg, a7);
  }
  _mm256_store_ps(&outGproj[0], a0);
  _mm256_store_ps(&outGproj[8], a1);
  _mm256_store_ps(&outGproj[16], a2);
  _mm256_store_ps(&outGproj[24], a3);
  _mm256_store_ps(&outGproj[32], a4);
  _mm256_store_ps(&outGproj[40], a5);
  _mm256_store_ps(&outGproj[48], a6);
  _mm256_store_ps(&outGproj[56], a7);
#else
  std::memcpy(outGproj, globalB, sizeof(float) * NET_MIXER_OUT);
  for (int i = 0; i < NET_GLOBALS; ++i) {
    const float gv = g[i];
    if (gv == 0.0f)
      continue;
    const float *w = &globalWT[(size_t)i * NET_MIXER_OUT];
    FORCE_VECTORIZE
    for (int oc = 0; oc < NET_MIXER_OUT; ++oc)
      outGproj[oc] += w[oc] * gv;
  }
#endif
}

alignas(64) inline constexpr float kZeroMixerGproj[NET_MIXER_OUT]{};

// Adds per-expert global projection into hiddenAcc[0..NET_EXPERT_HIDDEN-1]
// on-the-fly without mutating the cached spatial hiddenAcc buffer.
static inline void add_expert_global_proj_simd(
    const float *HOT_RESTRICT hacc, const float *HOT_RESTRICT wGlobalT,
    const float *HOT_RESTRICT g, float *HOT_RESTRICT hOut) {
  static_assert((NET_EXPERT_HIDDEN % 64) == 0,
                "NET_EXPERT_HIDDEN must be a multiple of 64");
#if defined(__ARM_NEON) && defined(__aarch64__)
  for (int out = 0; out < NET_EXPERT_HIDDEN; out += 64) {
    float32x4_t a0 = vld1q_f32(&hacc[out + 0]);
    float32x4_t a1 = vld1q_f32(&hacc[out + 4]);
    float32x4_t a2 = vld1q_f32(&hacc[out + 8]);
    float32x4_t a3 = vld1q_f32(&hacc[out + 12]);
    float32x4_t a4 = vld1q_f32(&hacc[out + 16]);
    float32x4_t a5 = vld1q_f32(&hacc[out + 20]);
    float32x4_t a6 = vld1q_f32(&hacc[out + 24]);
    float32x4_t a7 = vld1q_f32(&hacc[out + 28]);
    float32x4_t a8 = vld1q_f32(&hacc[out + 32]);
    float32x4_t a9 = vld1q_f32(&hacc[out + 36]);
    float32x4_t a10 = vld1q_f32(&hacc[out + 40]);
    float32x4_t a11 = vld1q_f32(&hacc[out + 44]);
    float32x4_t a12 = vld1q_f32(&hacc[out + 48]);
    float32x4_t a13 = vld1q_f32(&hacc[out + 52]);
    float32x4_t a14 = vld1q_f32(&hacc[out + 56]);
    float32x4_t a15 = vld1q_f32(&hacc[out + 60]);
    for (int i = 0; i < NET_GLOBALS; ++i) {
      const float gv = g[i];
      if (gv == 0.0f)
        continue;
      const float *w = &wGlobalT[(size_t)i * NET_EXPERT_HIDDEN + out];
      a0 = vfmaq_n_f32(a0, vld1q_f32(w + 0), gv);
      a1 = vfmaq_n_f32(a1, vld1q_f32(w + 4), gv);
      a2 = vfmaq_n_f32(a2, vld1q_f32(w + 8), gv);
      a3 = vfmaq_n_f32(a3, vld1q_f32(w + 12), gv);
      a4 = vfmaq_n_f32(a4, vld1q_f32(w + 16), gv);
      a5 = vfmaq_n_f32(a5, vld1q_f32(w + 20), gv);
      a6 = vfmaq_n_f32(a6, vld1q_f32(w + 24), gv);
      a7 = vfmaq_n_f32(a7, vld1q_f32(w + 28), gv);
      a8 = vfmaq_n_f32(a8, vld1q_f32(w + 32), gv);
      a9 = vfmaq_n_f32(a9, vld1q_f32(w + 36), gv);
      a10 = vfmaq_n_f32(a10, vld1q_f32(w + 40), gv);
      a11 = vfmaq_n_f32(a11, vld1q_f32(w + 44), gv);
      a12 = vfmaq_n_f32(a12, vld1q_f32(w + 48), gv);
      a13 = vfmaq_n_f32(a13, vld1q_f32(w + 52), gv);
      a14 = vfmaq_n_f32(a14, vld1q_f32(w + 56), gv);
      a15 = vfmaq_n_f32(a15, vld1q_f32(w + 60), gv);
    }
    vst1q_f32(&hOut[out + 0], a0);
    vst1q_f32(&hOut[out + 4], a1);
    vst1q_f32(&hOut[out + 8], a2);
    vst1q_f32(&hOut[out + 12], a3);
    vst1q_f32(&hOut[out + 16], a4);
    vst1q_f32(&hOut[out + 20], a5);
    vst1q_f32(&hOut[out + 24], a6);
    vst1q_f32(&hOut[out + 28], a7);
    vst1q_f32(&hOut[out + 32], a8);
    vst1q_f32(&hOut[out + 36], a9);
    vst1q_f32(&hOut[out + 40], a10);
    vst1q_f32(&hOut[out + 44], a11);
    vst1q_f32(&hOut[out + 48], a12);
    vst1q_f32(&hOut[out + 52], a13);
    vst1q_f32(&hOut[out + 56], a14);
    vst1q_f32(&hOut[out + 60], a15);
  }
#elif defined(__AVX2__)
  for (int out = 0; out < NET_EXPERT_HIDDEN; out += 64) {
    __m256 a0 = _mm256_load_ps(&hacc[out + 0]);
    __m256 a1 = _mm256_load_ps(&hacc[out + 8]);
    __m256 a2 = _mm256_load_ps(&hacc[out + 16]);
    __m256 a3 = _mm256_load_ps(&hacc[out + 24]);
    __m256 a4 = _mm256_load_ps(&hacc[out + 32]);
    __m256 a5 = _mm256_load_ps(&hacc[out + 40]);
    __m256 a6 = _mm256_load_ps(&hacc[out + 48]);
    __m256 a7 = _mm256_load_ps(&hacc[out + 56]);
    for (int i = 0; i < NET_GLOBALS; ++i) {
      const float gv = g[i];
      if (gv == 0.0f)
        continue;
      const __m256 vg = _mm256_set1_ps(gv);
      const float *w = &wGlobalT[(size_t)i * NET_EXPERT_HIDDEN + out];
      a0 = avx2_fmadd_ps(_mm256_load_ps(w + 0), vg, a0);
      a1 = avx2_fmadd_ps(_mm256_load_ps(w + 8), vg, a1);
      a2 = avx2_fmadd_ps(_mm256_load_ps(w + 16), vg, a2);
      a3 = avx2_fmadd_ps(_mm256_load_ps(w + 24), vg, a3);
      a4 = avx2_fmadd_ps(_mm256_load_ps(w + 32), vg, a4);
      a5 = avx2_fmadd_ps(_mm256_load_ps(w + 40), vg, a5);
      a6 = avx2_fmadd_ps(_mm256_load_ps(w + 48), vg, a6);
      a7 = avx2_fmadd_ps(_mm256_load_ps(w + 56), vg, a7);
    }
    _mm256_store_ps(&hOut[out + 0], a0);
    _mm256_store_ps(&hOut[out + 8], a1);
    _mm256_store_ps(&hOut[out + 16], a2);
    _mm256_store_ps(&hOut[out + 24], a3);
    _mm256_store_ps(&hOut[out + 32], a4);
    _mm256_store_ps(&hOut[out + 40], a5);
    _mm256_store_ps(&hOut[out + 48], a6);
    _mm256_store_ps(&hOut[out + 56], a7);
  }
#elif defined(__wasm_simd128__)
  for (int out = 0; out < NET_EXPERT_HIDDEN; out += 16) {
    v128_t a0 = wasm_v128_load(&hacc[out + 0]);
    v128_t a1 = wasm_v128_load(&hacc[out + 4]);
    v128_t a2 = wasm_v128_load(&hacc[out + 8]);
    v128_t a3 = wasm_v128_load(&hacc[out + 12]);
    for (int i = 0; i < NET_GLOBALS; ++i) {
      const float gv = g[i];
      if (gv == 0.0f)
        continue;
      const v128_t vg = wasm_f32x4_splat(gv);
      const float *w = &wGlobalT[(size_t)i * NET_EXPERT_HIDDEN + out];
      a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(wasm_v128_load(w + 0), vg));
      a1 = wasm_f32x4_add(a1, wasm_f32x4_mul(wasm_v128_load(w + 4), vg));
      a2 = wasm_f32x4_add(a2, wasm_f32x4_mul(wasm_v128_load(w + 8), vg));
      a3 = wasm_f32x4_add(a3, wasm_f32x4_mul(wasm_v128_load(w + 12), vg));
    }
    wasm_v128_store(&hOut[out + 0], a0);
    wasm_v128_store(&hOut[out + 4], a1);
    wasm_v128_store(&hOut[out + 8], a2);
    wasm_v128_store(&hOut[out + 12], a3);
  }
#else
  std::memcpy(hOut, hacc, sizeof(float) * NET_EXPERT_HIDDEN);
  for (int i = 0; i < NET_GLOBALS; ++i) {
    const float gv = g[i];
    if (gv == 0.0f)
      continue;
    const float *w = &wGlobalT[(size_t)i * NET_EXPERT_HIDDEN];
    FORCE_VECTORIZE
    for (int h = 0; h < NET_EXPERT_HIDDEN; ++h)
      hOut[h] += w[h] * gv;
  }
#endif
}

static inline void
rebuild_compact_expert(const SharedMoEWeights &shared,
                       const PackedCompactWeights &packed, MoECompactState &st,
                       MoECompactScratch &sc, int e
#if IO_CHESS_HAS_AVX2_F16C
                       ,
                       const PackedWeightsF16C *f16c = nullptr
#endif
) {
  const auto &ex = shared.experts[(size_t)e];
  const int nzCount = expert_bottleneck_flat_rebuild_simd(
      st.mixerReluCache.data(), packed.exWConvT[(size_t)e].data(),
      ex.bConv.data(), st.exPreAccum[(size_t)e].data(),
      st.exPropRelu[(size_t)e].data(), sc.nzIdx.data(), sc.nzVal.data(),
      NET_MIXER_OUT, shared.ebo);
  std::memcpy(st.hiddenAcc[(size_t)e].data(), ex.bH.data(),
              sizeof(float) * NET_EXPERT_HIDDEN);
  if (nzCount > 0) {
#if IO_CHESS_HAS_AVX2_F16C
    if (f16c) {
      expert_hidden_accum_from_nz_f16c_simd(
          f16c->exWHT[(size_t)e].data(), sc.nzIdx.data(), sc.nzVal.data(),
          nzCount, NET_EXPERT_HIDDEN, st.hiddenAcc[(size_t)e].data());
    } else
#endif
    {
      expert_hidden_accum_from_nz_simd(
          ex.wHT.data(), sc.nzIdx.data(), sc.nzVal.data(), nzCount,
          NET_EXPERT_HIDDEN, st.hiddenAcc[(size_t)e].data());
    }
  }
  st.exValid[(size_t)e] = 1;
}

static inline void
full_rebuild_compact(const SharedMoEWeights &shared,
                     const PackedCompactWeights &packed, MoECompactState &st,
                     MoECompactScratch &sc, const CompactFactorizedInput &inp,
                     const int *active_experts, int active_count,
                     BranchOutputCache *branchCache = nullptr
#if IO_CHESS_HAS_AVX2_F16C
                     ,
                     const PackedWeightsF16C *f16c = nullptr
#endif
) {
  constexpr int bd = NET_BRANCH_DIM;
  constexpr int nf = NET_MIXER_OUT;
  constexpr int nBypass = NET_BYPASS;

  const float *planes[12 * bd + nBypass];
  const float *wRows[12 * bd + nBypass];
  int numPlanes = 0;

  for (int b = 0; b < 12; ++b) {
    float *bout = &st.branchCache[(size_t)b * bd * 64];
    const int ic = shared.branches[(size_t)b].l0.ic;
    if (branchCache) {
      const uint64_t h =
          BranchOutputCache::hash_branch_bits(inp.branchBits[b], ic);
      if (const float *hit = branchCache->lookup(b, inp.branchBits[b], ic, h)) {
        std::memcpy(bout, hit, (size_t)bd * 64 * sizeof(float));
      } else {
        branch_forward_compact(shared.branches[(size_t)b], inp.branchBits[b],
                               sc.branchPlanes.data(), bout, sc.t0.data(),
                               sc.t1.data());
        branchCache->store(b, inp.branchBits[b], ic, h, bout);
      }
    } else {
      branch_forward_compact(shared.branches[(size_t)b], inp.branchBits[b],
                             sc.branchPlanes.data(), bout, sc.t0.data(),
                             sc.t1.data());
    }
    for (int c = 0; c < bd; ++c) {
      const float *bp = &bout[(size_t)c * 64];
      // Skip completely dead branch channels after ReLU.
      float mx = 0.0f;
#if defined(__ARM_NEON) && defined(__aarch64__)
      float32x4_t vmax = vdupq_n_f32(0.0f);
      for (int sq = 0; sq < 64; sq += 4)
        vmax = vmaxq_f32(vmax, vld1q_f32(bp + sq));
      mx = vmaxvq_f32(vmax);
#elif defined(__AVX2__)
      __m256 vmax0 =
          _mm256_max_ps(_mm256_load_ps(bp + 0), _mm256_load_ps(bp + 8));
      __m256 vmax1 =
          _mm256_max_ps(_mm256_load_ps(bp + 16), _mm256_load_ps(bp + 24));
      __m256 vmax2 =
          _mm256_max_ps(_mm256_load_ps(bp + 32), _mm256_load_ps(bp + 40));
      __m256 vmax3 =
          _mm256_max_ps(_mm256_load_ps(bp + 48), _mm256_load_ps(bp + 56));
      __m256 vmax = _mm256_max_ps(_mm256_max_ps(vmax0, vmax1),
                                  _mm256_max_ps(vmax2, vmax3));
      mx = avx2_hmax_ps(_mm256_max_ps(vmax, _mm256_setzero_ps()));
#else
      for (int sq = 0; sq < 64; ++sq)
        mx = std::max(mx, bp[sq]);
#endif
      if (mx > 0.0f) {
        planes[numPlanes] = bp;
        wRows[numPlanes] = &packed.mixerWBrCol[((size_t)b * bd + c) * nf];
        ++numPlanes;
      }
    }
  }

  // Bypass planes: 0..1 are King Chebyshev distances, 2..11 are binary
  // bitboards.
  planes[numPlanes] =
      FactorizedFeatureExtractor::king_dist_plane(inp.chebIdx, inp.usKingSq);
  wRows[numPlanes] = &shared.mixerWBp[(size_t)0 * nf];
  ++numPlanes;

  planes[numPlanes] =
      FactorizedFeatureExtractor::king_dist_plane(inp.chebIdx, inp.themKingSq);
  wRows[numPlanes] = &shared.mixerWBp[(size_t)1 * nf];
  ++numPlanes;

  for (int bp = 2; bp < nBypass; ++bp) {
    if (bp == FactorizedFeatureExtractor::OPEN_LINES_MAP)
      continue;
    if (inp.bypassBits[bp] != 0ULL) {
      float *dst = &sc.bypassPlanes[(size_t)bp * 64];
      unpack_bitboard_to_floats(inp.bypassBits[bp], dst);
      planes[numPlanes] = dst;
      wRows[numPlanes] = &packed.mixerWBpFolded[(size_t)bp * nf];
      ++numPlanes;
    }
  }

  const bool globalsInHead =
      (shared.globalInjectMode == GlobalInjectMode::ExpertHidden);
  if (!globalsInHead) {
    compute_global_projs_simd(shared.globalB.data(), packed.globalWT.data(),
                              inp.global, st.oldGproj.data());
    std::memcpy(st.oldGlobalV.data(), inp.global, sizeof(float) * NET_GLOBALS);
  }

  mixer_full_accum_relu_simd(
      shared.mixerB.data(), globalsInHead ? kZeroMixerGproj : st.oldGproj.data(),
      planes, wRows, numPlanes, nf, st.mixerLinearAccum.data(),
      st.mixerReluCache.data());

  st.exValid.fill(0);
  for (int i = 0; i < active_count; ++i) {
    rebuild_compact_expert(shared, packed, st, sc, active_experts[i]
#if IO_CHESS_HAS_AVX2_F16C
                           ,
                           f16c
#endif
    );
  }

  st.prevInput = inp;
  st.evalsSinceFull = 0;
  st.valid = true;
}

static inline void update_incremental_compact(
    const SharedMoEWeights &shared, const PackedCompactWeights &packed,
    MoECompactState &st, MoECompactScratch &sc,
    const CompactFactorizedInput &cur, const int *dirty_branches,
    int dirty_count, const int *active_experts, int active_count,
    BranchOutputCache *branchCache = nullptr
#if IO_CHESS_HAS_AVX2_F16C
    ,
    const PackedWeightsF16C *f16c = nullptr
#endif
) {
  constexpr int bd = NET_BRANCH_DIM;
  constexpr int nf = NET_MIXER_OUT;
  constexpr int nBypass = NET_BYPASS;

  if (!st.valid) {
    full_rebuild_compact(shared, packed, st, sc, cur, active_experts,
                         active_count, branchCache
#if IO_CHESS_HAS_AVX2_F16C
                         ,
                         f16c
#endif
    );
    return;
  }

  // Instant exact-state short-circuit (e.g., transpositions to identical
  // features).
  const bool globalsInHead =
      (shared.globalInjectMode == GlobalInjectMode::ExpertHidden);
  if (dirty_count == 0 && cur.usKingSq == st.prevInput.usKingSq &&
      cur.themKingSq == st.prevInput.themKingSq &&
      cur.chebIdx == st.prevInput.chebIdx &&
      std::memcmp(cur.bypassBits, st.prevInput.bypassBits,
                  sizeof(cur.bypassBits)) == 0 &&
      (globalsInHead || std::memcmp(cur.global, st.oldGlobalV.data(),
                                    sizeof(float) * NET_GLOBALS) == 0)) {
    st.prevInput = cur;
    for (int i = 0; i < active_count; ++i) {
      const int e = active_experts[i];
      if (!st.exValid[(size_t)e]) {
        rebuild_compact_expert(shared, packed, st, sc, e
#if IO_CHESS_HAS_AVX2_F16C
                               ,
                               f16c
#endif
        );
      }
    }
    return;
  }

  const float *planes[12 * bd + nBypass];
  const float *wRows[12 * bd + nBypass];
  uint8_t planeQuadMasks[12 * bd + nBypass];
  int numActivePlanes = 0;
  uint64_t dirty_sq_mask = 0ULL;

  // A) Dirty branches -> delta planes
  for (int i = 0; i < dirty_count; ++i) {
    const int b = dirty_branches[i];
    const float *newB = nullptr;
    const int ic = shared.branches[(size_t)b].l0.ic;
    if (branchCache) {
      const uint64_t h =
          BranchOutputCache::hash_branch_bits(cur.branchBits[b], ic);
      newB = branchCache->lookup(b, cur.branchBits[b], ic, h);
      if (!newB) {
        float *slotOut = branchCache->allocate_slot(b, cur.branchBits[b], ic, h);
        branch_forward_compact(shared.branches[(size_t)b], cur.branchBits[b],
                               sc.branchPlanes.data(), slotOut, sc.t0.data(),
                               sc.t1.data());
        newB = slotOut;
      }
    } else {
      float *scratchB = sc.newBranch.data();
      branch_forward_compact(shared.branches[(size_t)b], cur.branchBits[b],
                             sc.branchPlanes.data(), scratchB, sc.t0.data(),
                             sc.t1.data());
      newB = scratchB;
    }

    float *oldB = &st.branchCache[(size_t)b * bd * 64];
    float *deltaB = &sc.branchDeltas[(size_t)i * bd * 64];

    for (int c = 0; c < bd; ++c) {
      const float *np = &newB[(size_t)c * 64];
      const float *op = &oldB[(size_t)c * 64];
      float *dp = &deltaB[(size_t)c * 64];

      uint64_t chMask = 0ULL;
#if defined(__ARM_NEON) && defined(__aarch64__)
      const float32x4_t veps = vdupq_n_f32(1e-9f);
      const uint32x4_t kBitMask = {1u, 2u, 4u, 8u};
      for (int sq = 0; sq < 64; sq += 16) {
        const float32x4_t d0 =
            vsubq_f32(vld1q_f32(np + sq + 0), vld1q_f32(op + sq + 0));
        const float32x4_t d1 =
            vsubq_f32(vld1q_f32(np + sq + 4), vld1q_f32(op + sq + 4));
        const float32x4_t d2 =
            vsubq_f32(vld1q_f32(np + sq + 8), vld1q_f32(op + sq + 8));
        const float32x4_t d3 =
            vsubq_f32(vld1q_f32(np + sq + 12), vld1q_f32(op + sq + 12));
        vst1q_f32(dp + sq + 0, d0);
        vst1q_f32(dp + sq + 4, d1);
        vst1q_f32(dp + sq + 8, d2);
        vst1q_f32(dp + sq + 12, d3);
        const uint32_t m0 =
            vaddvq_u32(vandq_u32(vcgtq_f32(vabsq_f32(d0), veps), kBitMask));
        const uint32_t m1 =
            vaddvq_u32(vandq_u32(vcgtq_f32(vabsq_f32(d1), veps), kBitMask));
        const uint32_t m2 =
            vaddvq_u32(vandq_u32(vcgtq_f32(vabsq_f32(d2), veps), kBitMask));
        const uint32_t m3 =
            vaddvq_u32(vandq_u32(vcgtq_f32(vabsq_f32(d3), veps), kBitMask));
        const uint64_t m16 = m0 | (m1 << 4) | (m2 << 8) | (m3 << 12);
        chMask |= (m16 << sq);
      }
#elif defined(__AVX2__)
      const __m256 vsign = _mm256_set1_ps(-0.0f);
      const __m256 veps = _mm256_set1_ps(1e-9f);
      for (int sq = 0; sq < 64; sq += 8) {
        const __m256 d =
            _mm256_sub_ps(_mm256_load_ps(np + sq), _mm256_load_ps(op + sq));
        _mm256_store_ps(dp + sq, d);
        const __m256 ad = _mm256_andnot_ps(vsign, d);
        const uint32_t m8 = static_cast<uint32_t>(
            _mm256_movemask_ps(_mm256_cmp_ps(ad, veps, _CMP_GT_OQ)));
        chMask |= (static_cast<uint64_t>(m8) << sq);
      }
#elif defined(__wasm_simd128__)
      const v128_t veps = wasm_f32x4_splat(1e-9f);
      for (int sq = 0; sq < 64; sq += 4) {
        const v128_t d =
            wasm_f32x4_sub(wasm_v128_load(np + sq), wasm_v128_load(op + sq));
        wasm_v128_store(dp + sq, d);
        const uint32_t m4 = static_cast<uint32_t>(
            wasm_i32x4_bitmask(wasm_f32x4_gt(wasm_f32x4_abs(d), veps)));
        chMask |= (static_cast<uint64_t>(m4) << sq);
      }
#else
      for (int sq = 0; sq < 64; ++sq) {
        const float d = np[sq] - op[sq];
        dp[sq] = d;
        if (std::abs(d) > 1e-9f)
          chMask |= (1ULL << sq);
      }
#endif
      if (chMask != 0ULL) {
        dirty_sq_mask |= chMask;
        planes[numActivePlanes] = dp;
        wRows[numActivePlanes] = &packed.mixerWBrCol[((size_t)b * bd + c) * nf];
        planeQuadMasks[numActivePlanes] = quad_mask_from_u64(chMask);
        ++numActivePlanes;
      }
    }
    std::memcpy(oldB, newB, (size_t)bd * 64 * sizeof(float));
  }

  // B) Bypass deltas -> delta planes
  if (cur.usKingSq != st.prevInput.usKingSq ||
      cur.chebIdx != st.prevInput.chebIdx) {
    const float *cp =
        FactorizedFeatureExtractor::king_dist_plane(cur.chebIdx, cur.usKingSq);
    const float *pp = FactorizedFeatureExtractor::king_dist_plane(
        st.prevInput.chebIdx, st.prevInput.usKingSq);
    float *dp = &sc.bypassPlanes[(size_t)0 * 64];
    uint64_t chMask = 0ULL;
    for (int sq = 0; sq < 64; ++sq) {
      const float d = cp[sq] - pp[sq];
      dp[sq] = d;
      if (std::abs(d) > 1e-9f)
        chMask |= (1ULL << sq);
    }
    if (chMask != 0ULL) {
      dirty_sq_mask |= chMask;
      planes[numActivePlanes] = dp;
      wRows[numActivePlanes] = &shared.mixerWBp[(size_t)0 * nf];
      planeQuadMasks[numActivePlanes] = quad_mask_from_u64(chMask);
      ++numActivePlanes;
    }
  }

  if (cur.themKingSq != st.prevInput.themKingSq ||
      cur.chebIdx != st.prevInput.chebIdx) {
    const float *cp = FactorizedFeatureExtractor::king_dist_plane(
        cur.chebIdx, cur.themKingSq);
    const float *pp = FactorizedFeatureExtractor::king_dist_plane(
        st.prevInput.chebIdx, st.prevInput.themKingSq);
    float *dp = &sc.bypassPlanes[(size_t)1 * 64];
    uint64_t chMask = 0ULL;
    for (int sq = 0; sq < 64; ++sq) {
      const float d = cp[sq] - pp[sq];
      dp[sq] = d;
      if (std::abs(d) > 1e-9f)
        chMask |= (1ULL << sq);
    }
    if (chMask != 0ULL) {
      dirty_sq_mask |= chMask;
      planes[numActivePlanes] = dp;
      wRows[numActivePlanes] = &shared.mixerWBp[(size_t)1 * nf];
      planeQuadMasks[numActivePlanes] = quad_mask_from_u64(chMask);
      ++numActivePlanes;
    }
  }

  for (int bp = 2; bp < nBypass; ++bp) {
    if (bp == FactorizedFeatureExtractor::OPEN_LINES_MAP)
      continue;
    const uint64_t diff = cur.bypassBits[bp] ^ st.prevInput.bypassBits[bp];
    if (diff != 0ULL) {
      dirty_sq_mask |= diff;
      float *dp = &sc.bypassPlanes[(size_t)bp * 64];
      unpack_bitboard_delta(cur.bypassBits[bp], st.prevInput.bypassBits[bp],
                            dp);
      planes[numActivePlanes] = dp;
      wRows[numActivePlanes] = &packed.mixerWBpFolded[(size_t)bp * nf];
      planeQuadMasks[numActivePlanes] = quad_mask_from_u64(diff);
      ++numActivePlanes;
    }
  }

  if (numActivePlanes > 0) {
    mixer_accum_planes_quad_simd(st.mixerLinearAccum.data(), planes, wRows,
                                 planeQuadMasks, numActivePlanes, nf);
  }

  // C) Global deltas (mixer mode) or pure-spatial mixer ReLU delta (head mode)
  uint64_t dirty_oc_mask = 0ULL;
  uint64_t delta_sq_mask = 0ULL;
  if (globalsInHead) {
    if (dirty_sq_mask == 0ULL) {
      st.prevInput = cur;
      for (int i = 0; i < active_count; ++i) {
        const int e = active_experts[i];
        if (!st.exValid[(size_t)e]) {
          rebuild_compact_expert(shared, packed, st, sc, e
#if IO_CHESS_HAS_AVX2_F16C
                                 ,
                                 f16c
#endif
          );
        }
      }
      return;
    }
    const uint8_t dirtyQuadMask = quad_mask_from_u64(dirty_sq_mask);
    for (int oc = 0; oc < nf; ++oc) {
      const uint64_t chDeltaSq = mixer_relu_dense_channel_simd(
          &st.mixerLinearAccum[(size_t)oc * 64], 0.0f,
          &st.mixerReluCache[(size_t)oc * 64], &sc.deltaRelu[(size_t)oc * 64],
          dirtyQuadMask);
      if (chDeltaSq != 0ULL) {
        dirty_oc_mask |= (1ULL << oc);
        delta_sq_mask |= chDeltaSq;
      }
    }
  } else {
    const bool rawGlobalsMatch = (std::memcmp(cur.global, st.oldGlobalV.data(),
                                              sizeof(float) * NET_GLOBALS) == 0);
    if (!rawGlobalsMatch) {
      compute_global_projs_simd(shared.globalB.data(), packed.globalWT.data(),
                                cur.global, sc.newGproj.data());
    }

    const uint8_t dirtyQuadMask = quad_mask_from_u64(dirty_sq_mask);
    for (int oc = 0; oc < nf; ++oc) {
      const bool gChanged =
          !rawGlobalsMatch &&
          (std::abs(sc.newGproj[(size_t)oc] - st.oldGproj[(size_t)oc]) >
           kGlobalProjDeadband);
      if (!gChanged && dirty_sq_mask == 0ULL) {
        continue;
      }
      const float gb =
          gChanged ? sc.newGproj[(size_t)oc] : st.oldGproj[(size_t)oc];
      if (gChanged) {
        st.oldGproj[(size_t)oc] = gb;
      }
      const uint64_t chDeltaSq = mixer_relu_dense_channel_simd(
          &st.mixerLinearAccum[(size_t)oc * 64], gb,
          &st.mixerReluCache[(size_t)oc * 64], &sc.deltaRelu[(size_t)oc * 64],
          gChanged ? uint8_t{0xFu} : dirtyQuadMask);
      if (chDeltaSq != 0ULL) {
        dirty_oc_mask |= (1ULL << oc);
        delta_sq_mask |= chDeltaSq;
      }
    }

    if (!rawGlobalsMatch) {
      std::memcpy(st.oldGlobalV.data(), cur.global, sizeof(float) * NET_GLOBALS);
    }
  }
  st.prevInput = cur;

  if (dirty_oc_mask == 0ULL || delta_sq_mask == 0ULL) {
    for (int i = 0; i < active_count; ++i) {
      const int e = active_experts[i];
      if (!st.exValid[(size_t)e]) {
        rebuild_compact_expert(shared, packed, st, sc, e
#if IO_CHESS_HAS_AVX2_F16C
                               ,
                               f16c
#endif
        );
      }
    }
    return;
  }

#if defined(__clang__) || defined(__GNUC__)
  const int dirtySqCount = __builtin_popcountll(delta_sq_mask);
#else
  const int dirtySqCount = chess::Bitboard(delta_sq_mask).count();
#endif
  const bool dense_dirty = (dirtySqCount >= kDenseDirtySqThreshold);
  int dirtySqIdx[32];
  if (!dense_dirty) {
    uint64_t work = delta_sq_mask;
    int idxCount = 0;
    while (work) {
#if defined(__clang__) || defined(__GNUC__)
      dirtySqIdx[idxCount++] = __builtin_ctzll(work);
#else
      dirtySqIdx[idxCount++] = chess::Bitboard(work).lsb();
#endif
      work &= (work - 1);
    }
  }

  // D) Update active experts incrementally (or rebuild newly activated ones).
  std::array<uint8_t, NET_EXPERTS> newValid{};
  for (int i = 0; i < active_count; ++i) {
    const int e = active_experts[i];
    if (!st.exValid[(size_t)e]) {
      rebuild_compact_expert(shared, packed, st, sc, e
#if IO_CHESS_HAS_AVX2_F16C
                             ,
                             f16c
#endif
      );
      newValid[(size_t)e] = 1;
      continue;
    }
    const auto &ex = shared.experts[(size_t)e];
    int nzCount = 0;
    if (dense_dirty) {
      nzCount = expert_bottleneck_flat_inc_dense_simd(
          sc.deltaRelu.data(), dirty_oc_mask, packed.exWConvT[(size_t)e].data(),
          st.exPreAccum[(size_t)e].data(), st.exPropRelu[(size_t)e].data(),
          sc.nzIdx.data(), sc.nzVal.data(), shared.ebo);
    } else {
      nzCount = expert_bottleneck_flat_inc_sparse_simd(
          sc.deltaRelu.data(), dirty_oc_mask, dirtySqIdx, dirtySqCount,
          packed.exWConvT[(size_t)e].data(), st.exPreAccum[(size_t)e].data(),
          st.exPropRelu[(size_t)e].data(), sc.nzIdx.data(), sc.nzVal.data(),
          shared.ebo);
    }
    if (nzCount > 0) {
#if IO_CHESS_HAS_AVX2_F16C
      if (f16c) {
        expert_hidden_accum_from_nz_f16c_simd(
            f16c->exWHT[(size_t)e].data(), sc.nzIdx.data(), sc.nzVal.data(),
            nzCount, NET_EXPERT_HIDDEN, st.hiddenAcc[(size_t)e].data());
      } else
#endif
      {
        expert_hidden_accum_from_nz_simd(
            ex.wHT.data(), sc.nzIdx.data(), sc.nzVal.data(), nzCount,
            NET_EXPERT_HIDDEN, st.hiddenAcc[(size_t)e].data());
      }
    }
    newValid[(size_t)e] = 1;
  }
  st.exValid = newValid;
}

static inline void run_active_expert_compact(const SharedMoEWeights &shared,
                                             const MoECompactState &st, int e,
                                             float out_wdl[3],
                                             const PackedCompactWeights *packed = nullptr,
                                             const float *curGlobal = nullptr
#if IO_CHESS_HAS_AVX2_F16C
                                             ,
                                             const PackedWeightsF16C *f16c = nullptr
#endif
) {
  const auto &ex = shared.experts[(size_t)e];
  const float *hIn = st.hiddenAcc[(size_t)e].data();
  alignas(64) float hWithGlobal[NET_EXPERT_HIDDEN];
  if (shared.globalInjectMode == GlobalInjectMode::ExpertHidden) {
    if (packed) {
      add_expert_global_proj_simd(hIn, packed->exWGlobalT[(size_t)e].data(),
                                  curGlobal, hWithGlobal);
    } else {
      for (int h = 0; h < NET_EXPERT_HIDDEN; ++h) {
        float s = hIn[h];
        const float *w = &ex.wGlobal[(size_t)h * NET_GLOBALS];
        for (int i = 0; i < NET_GLOBALS; ++i)
          s += w[i] * curGlobal[i];
        hWithGlobal[h] = s;
      }
    }
    hIn = hWithGlobal;
  }
  const float *wH2T = packed ? packed->exWH2T[(size_t)e].data() : nullptr;
#if IO_CHESS_HAS_AVX2_F16C
  const uint16_t *wH2T_f16 = f16c ? f16c->exWH2T[(size_t)e].data() : nullptr;
  run_expert_head_simd(hIn, ex.wWdl.data(),
                       ex.bWdl.data(), NET_EXPERT_HIDDEN, out_wdl,
                       ex.wH2.data(), ex.bH2.data(), ex.eh2, wH2T, wH2T_f16);
#else
  run_expert_head_simd(hIn, ex.wWdl.data(),
                       ex.bWdl.data(), NET_EXPERT_HIDDEN, out_wdl,
                       ex.wH2.data(), ex.bH2.data(), ex.eh2, wH2T);
#endif
}

static inline void run_top2_experts_compact(const SharedMoEWeights &shared,
                                            const MoECompactState &st, int e0,
                                            int e1, float w0, float w1,
                                            float out_wdl[3],
                                            const PackedCompactWeights *packed = nullptr,
                                            const float *curGlobal = nullptr
#if IO_CHESS_HAS_AVX2_F16C
                                            ,
                                            const PackedWeightsF16C *f16c = nullptr
#endif
) {
  float wdl0[3], wdl1[3];
#if IO_CHESS_HAS_AVX2_F16C
  run_active_expert_compact(shared, st, e0, wdl0, packed, curGlobal, f16c);
  run_active_expert_compact(shared, st, e1, wdl1, packed, curGlobal, f16c);
#else
  run_active_expert_compact(shared, st, e0, wdl0, packed, curGlobal);
  run_active_expert_compact(shared, st, e1, wdl1, packed, curGlobal);
#endif
  for (int o = 0; o < 3; ++o)
    out_wdl[o] = w0 * wdl0[o] + w1 * wdl1[o];
}

#if IO_CHESS_HAS_NEON_FP16
// ============================================================================
// Hybrid FP16 Inference with FP32 Persistent Accumulators + FHM (ARM64 NEON)
// Keeps Global projection, Router, and final WDL head in exact FP32.
// ============================================================================
struct ByteToF16Lut {
  alignas(16) float16_t rows[256][8]{};
  constexpr ByteToF16Lut() {
    for (int b = 0; b < 256; ++b) {
      for (int k = 0; k < 8; ++k) {
        rows[b][k] = ((b >> k) & 1) ? static_cast<float16_t>(1.0f)
                                    : static_cast<float16_t>(0.0f);
      }
    }
  }
};
inline constexpr ByteToF16Lut kByteToF16{};

static inline void unpack_bitboard_to_f16(uint64_t bb,
                                          float16_t *HOT_RESTRICT dst) {
  for (int r = 0; r < 8; ++r) {
    const uint8_t byte = static_cast<uint8_t>((bb >> (r * 8)) & 0xFFu);
    std::memcpy(dst + (size_t)r * 8, kByteToF16.rows[byte],
                8 * sizeof(float16_t));
  }
}

static inline void unpack_bitboard_delta_f16(uint64_t cur_bb, uint64_t prev_bb,
                                             float16_t *HOT_RESTRICT dst) {
  const uint64_t added = cur_bb & ~prev_bb;
  const uint64_t removed = prev_bb & ~cur_bb;
  for (int r = 0; r < 8; ++r) {
    const uint8_t ab = static_cast<uint8_t>((added >> (r * 8)) & 0xFFu);
    const uint8_t rb = static_cast<uint8_t>((removed >> (r * 8)) & 0xFFu);
    vst1q_f16(dst + (size_t)r * 8, vsubq_f16(vld1q_f16(kByteToF16.rows[ab]),
                                             vld1q_f16(kByteToF16.rows[rb])));
  }
}

struct F16Branch {
  int ic = 0;
  int mid = NET_BRANCH_DIM;
  // Packed as [ocTile=0..(mid/8-1)][ic=0..4][k=0..8][ocInTile=0..7]
  alignas(64) std::array<float16_t, (size_t)(kMaxBranchMid / 8) * 5 * 9 * 8> l0w{};
  alignas(64) std::array<float16_t, kMaxBranchMid> l0b{};
  alignas(64) std::array<float16_t, (size_t)kMaxBranchMid * 9> l1w{};
  alignas(64) std::array<float16_t, kMaxBranchMid> l1b{};
  // Transposed as [ic=0..mid-1][oc=0..15] for vector loads + vfmaq_laneq_f16
  alignas(
      64) std::array<float16_t, (size_t)kMaxBranchMid * NET_BRANCH_DIM> l2w{};
  alignas(64) std::array<float16_t, NET_BRANCH_DIM> l2b{};
};

struct PackedWeightsF16 {
  static constexpr int bd = NET_BRANCH_DIM;
  static constexpr int nf = NET_MIXER_OUT;
  static constexpr int nBypass = NET_BYPASS;
  static constexpr int nExperts = NET_EXPERTS;
  static constexpr int ebo = NET_EXPERT_BOTTLENECK;
  static constexpr int eh = NET_EXPERT_HIDDEN;

  std::array<F16Branch, 12> branches{};
  alignas(64) std::array<float16_t, (size_t)12 * bd * nf> mixerWBrCol{};
  alignas(64) std::array<float16_t, (size_t)nBypass * nf> mixerWBpFolded{};
  alignas(64) std::array<std::array<float16_t, (size_t)65 * 64>,
                         2> kingDistF16{}; // index 64 is zero plane for missing
                                           // king fallback
  alignas(64) std::array<float, (size_t)NET_GLOBALS *
                                    NET_MIXER_OUT> globalWT{}; // [nGlobals][nf]
  alignas(64) std::array<
      std::array<float, (size_t)NET_GLOBALS * NET_EXPERT_HIDDEN>,
      NET_EXPERTS> exWGlobalT{}; // [e][nGlobals][eh] (MOE2 v3)

  struct ExpertF16 {
    alignas(64) std::array<float16_t, (size_t)nf * ebo> wConvT{};
    alignas(64) std::array<float16_t, (size_t)ebo * nf> wConv{};
    alignas(64) std::array<float16_t, (size_t)ebo * 64 * eh> wHT{};
    alignas(64) std::array<float16_t, (size_t)eh * kMaxExpertHidden2> wH2T{};
  };
  std::array<ExpertF16, nExperts> experts{};

  const float16_t *king_dist_plane(uint8_t chebIdx, uint8_t sq) const {
    return &kingDistF16[chebIdx & 1][(size_t)(sq < 64 ? sq : 64) * 64];
  }

  void build(const SharedMoEWeights &shared,
             const PackedCompactWeights &packed) {
    auto cvt_arr = [](const float *src, float16_t *dst, size_t n) {
      for (size_t i = 0; i < n; ++i)
        dst[i] = static_cast<float16_t>(src[i]);
    };
    for (int b = 0; b < 12; ++b) {
      const auto &sb = shared.branches[(size_t)b];
      auto &db = branches[(size_t)b];
      db.ic = sb.l0.ic;
      db.mid = sb.l0.oc;
      const int icTotal = sb.l0.ic;
      const int mid = sb.l0.oc;
      const int ocTiles = mid / 8;
      for (int ocTile = 0; ocTile < ocTiles; ++ocTile) {
        for (int ic = 0; ic < icTotal; ++ic) {
          for (int k = 0; k < 9; ++k) {
            for (int ocIn = 0; ocIn < 8; ++ocIn) {
              const int oc = ocTile * 8 + ocIn;
              db.l0w[(((size_t)ocTile * icTotal + ic) * 9 + k) * 8 + ocIn] =
                  static_cast<float16_t>(
                      sb.l0.w[((size_t)oc * icTotal + ic) * 9 + k]);
            }
          }
        }
      }
      cvt_arr(sb.l0.b.data(), db.l0b.data(), (size_t)mid);
      cvt_arr(sb.l1.w.data(), db.l1w.data(), (size_t)mid * 9);
      cvt_arr(sb.l1.b.data(), db.l1b.data(), (size_t)mid);
      for (int ic = 0; ic < mid; ++ic) {
        for (int oc = 0; oc < bd; ++oc) {
          db.l2w[(size_t)ic * bd + oc] =
              static_cast<float16_t>(sb.l2.w[(size_t)oc * mid + ic]);
        }
      }
      cvt_arr(sb.l2.b.data(), db.l2b.data(), (size_t)bd);
    }
    cvt_arr(packed.mixerWBrCol.data(), mixerWBrCol.data(),
            packed.mixerWBrCol.size());
    cvt_arr(packed.mixerWBpFolded.data(), mixerWBpFolded.data(),
            packed.mixerWBpFolded.size());

    for (uint8_t cheb = 0; cheb < 2; ++cheb) {
      for (uint8_t sq = 0; sq < 64; ++sq) {
        const float *kp = FactorizedFeatureExtractor::king_dist_plane(cheb, sq);
        cvt_arr(kp, &kingDistF16[cheb][(size_t)sq * 64], 64);
      }
      std::fill_n(&kingDistF16[cheb][(size_t)64 * 64], 64,
                  static_cast<float16_t>(0.0f));
    }

    for (int e = 0; e < nExperts; ++e) {
      const auto &se = shared.experts[(size_t)e];
      auto &de = experts[(size_t)e];
      cvt_arr(packed.exWConvT[(size_t)e].data(), de.wConvT.data(),
              de.wConvT.size());
      cvt_arr(se.wConv.data(), de.wConv.data(), de.wConv.size());
      cvt_arr(se.wHT.data(), de.wHT.data(), de.wHT.size());
      if (shared.eh2 > 0) {
        cvt_arr(packed.exWH2T[(size_t)e].data(), de.wH2T.data(),
                (size_t)eh * (size_t)shared.eh2);
      }
    }
    globalWT = packed.globalWT;
    exWGlobalT = packed.exWGlobalT;
  }
};

struct alignas(64) MoECompactStateF16F32Acc {
  alignas(
      64) std::array<float16_t, (size_t)12 * NET_BRANCH_DIM * 64> branchCache{};
  alignas(64) std::array<float, (size_t)NET_MIXER_OUT * 64> mixerLinearAccum{};
  alignas(
      64) std::array<float16_t, (size_t)NET_MIXER_OUT * 64> mixerReluCache{};
  alignas(64) std::array<std::array<float, (size_t)NET_EXPERT_BOTTLENECK * 64>,
                         NET_EXPERTS> exPreAccum{};
  alignas(
      64) std::array<std::array<float16_t, (size_t)NET_EXPERT_BOTTLENECK * 64>,
                     NET_EXPERTS> exPropRelu{};
  alignas(64)
      std::array<std::array<float, NET_EXPERT_HIDDEN>, NET_EXPERTS> hiddenAcc{};
  alignas(64) std::array<float, NET_GLOBALS> oldGlobalV{};
  alignas(64) std::array<float, NET_MIXER_OUT> oldGproj{};
  std::array<uint8_t, NET_EXPERTS> exValid{};
  CompactFactorizedInput prevInput{};
  uint32_t evalsSinceFull = 0;
  bool valid = false;
};

struct alignas(64) MoECompactScratchF16 {
  alignas(64) std::array<float16_t, (size_t)5 * 64> f16BranchPlanes{};
  alignas(64) std::array<float16_t, (size_t)kMaxBranchMid * 64> f16T0{};
  alignas(64) std::array<float16_t, (size_t)kMaxBranchMid * 64> f16T1{};
  alignas(64) std::array<float16_t, (size_t)NET_BRANCH_DIM * 64> newBranch{};
  alignas(64)
      std::array<float16_t, (size_t)12 * NET_BRANCH_DIM * 64> branchDeltas{};
  alignas(64) std::array<float16_t, (size_t)NET_BYPASS * 64> bypassPlanes{};
  alignas(64) std::array<float16_t, (size_t)NET_MIXER_OUT * 64> deltaRelu{};
  alignas(64) std::array<float, NET_MIXER_OUT> newGproj{};
  alignas(64) std::array<uint16_t, (size_t)NET_EXPERT_BOTTLENECK * 64> nzIdx{};
  alignas(64) std::array<float16_t, (size_t)NET_EXPERT_BOTTLENECK * 64> nzVal{};
};

struct alignas(64) BranchOutputCacheF16 {
  static constexpr int kSets = 64;
  static constexpr int kWays = 2;
  struct alignas(64) Slot {
    uint64_t hash = 0;
    uint64_t bits[5]{};
    uint8_t valid = 0;
    alignas(64) std::array<float16_t, (size_t)NET_BRANCH_DIM * 64> out{};
  };
  struct BranchSet {
    std::array<Slot, kWays> ways{};
    uint8_t nextWay = 0;
  };
  std::array<std::array<BranchSet, kSets>, 12> branches{};

  void clear() {
    for (auto &br : branches) {
      for (auto &s : br) {
        s.nextWay = 0;
        for (auto &w : s.ways)
          w.valid = 0;
      }
    }
  }

  inline const float16_t *lookup(int branchIdx, const uint64_t branchBits[5],
                                 int ic, uint64_t hash) {
    BranchSet &set = branches[(size_t)branchIdx][(size_t)(hash & (kSets - 1))];
    for (int w = 0; w < kWays; ++w) {
      const Slot &slot = set.ways[(size_t)w];
      if (!slot.valid || slot.hash != hash)
        continue;
      bool match = true;
      for (int c = 0; c < ic; ++c) {
        if (slot.bits[c] != branchBits[c]) {
          match = false;
          break;
        }
      }
      if (match) {
        set.nextWay = static_cast<uint8_t>(w ^ 1);
        return slot.out.data();
      }
    }
    return nullptr;
  }

  inline float16_t *allocate_slot(int branchIdx, const uint64_t branchBits[5],
                                  int ic, uint64_t hash) {
    BranchSet &set = branches[(size_t)branchIdx][(size_t)(hash & (kSets - 1))];
    int targetWay = -1;
    for (int w = 0; w < kWays; ++w) {
      if (!set.ways[(size_t)w].valid) {
        targetWay = w;
        break;
      }
    }
    if (targetWay < 0) {
      targetWay = set.nextWay & 1;
      set.nextWay ^= 1;
    }
    Slot &slot = set.ways[(size_t)targetWay];
    slot.hash = hash;
    for (int c = 0; c < ic; ++c)
      slot.bits[c] = branchBits[c];
    for (int c = ic; c < 5; ++c)
      slot.bits[c] = 0ULL;
    slot.valid = 1;
    return slot.out.data();
  }

  inline void store(int branchIdx, const uint64_t branchBits[5], int ic,
                    uint64_t hash, const float16_t *out) {
    float16_t *dst = allocate_slot(branchIdx, branchBits, ic, hash);
    std::memcpy(dst, out, (size_t)NET_BRANCH_DIM * 64 * sizeof(float16_t));
  }
};

static inline void conv3x3_relu_bd16_f16(const float16_t *HOT_RESTRICT in,
                                         const float16_t *HOT_RESTRICT w,
                                         const float16_t *HOT_RESTRICT b,
                                         float16_t *HOT_RESTRICT out,
                                         int ic_total, uint32_t activeMask,
                                         int oc_total = 16) {
  const float16x8_t vzero = vdupq_n_f16(static_cast<float16_t>(0.0f));
  struct ShiftedRow {
    float16x8_t l, c, r;
  };
  ShiftedRow shifted[5][8];
  int activeIcs[5];
  int activeCount = 0;

  for (int ic = 0; ic < ic_total; ++ic) {
    if ((activeMask & (1u << ic)) == 0u)
      continue;
    activeIcs[activeCount] = ic;
    const float16_t *in_plane = &in[(size_t)ic * 64];
    for (int r = 0; r < 8; ++r) {
      const float16x8_t c = vld1q_f16(&in_plane[(size_t)r * 8]);
      shifted[activeCount][r].c = c;
      shifted[activeCount][r].l = vextq_f16(vzero, c, 7);
      shifted[activeCount][r].r = vextq_f16(c, vzero, 1);
    }
    ++activeCount;
  }

  if (activeCount == 0) {
    for (int oc = 0; oc < oc_total; ++oc) {
      const float16x8_t v =
          vdupq_n_f16(std::max<float>(0.0f, static_cast<float>(b[oc])));
      float16_t *outPlane = &out[(size_t)oc * 64];
      for (int r = 0; r < 8; ++r)
        vst1q_f16(&outPlane[r * 8], v);
    }
    return;
  }

  const int ocTiles = oc_total / 8;
  for (int ocTile = 0; ocTile < ocTiles; ++ocTile) {
    const int oc = ocTile * 8;
    for (int r = 0; r < 8; ++r) {
      float16x8_t a0 = vdupq_n_f16(b[oc + 0]);
      float16x8_t a1 = vdupq_n_f16(b[oc + 1]);
      float16x8_t a2 = vdupq_n_f16(b[oc + 2]);
      float16x8_t a3 = vdupq_n_f16(b[oc + 3]);
      float16x8_t a4 = vdupq_n_f16(b[oc + 4]);
      float16x8_t a5 = vdupq_n_f16(b[oc + 5]);
      float16x8_t a6 = vdupq_n_f16(b[oc + 6]);
      float16x8_t a7 = vdupq_n_f16(b[oc + 7]);

      for (int k = 0; k < activeCount; ++k) {
        const int ic = activeIcs[k];
        const float16_t *wp = &w[((size_t)ocTile * ic_total + (size_t)ic) * 72];

        auto accum_kr = [&](const ShiftedRow &sr, int kr) {
          const float16_t *rk = &wp[(size_t)kr * 24];
          const float16x8_t wl = vld1q_f16(rk + 0);
          const float16x8_t wc = vld1q_f16(rk + 8);
          const float16x8_t wr = vld1q_f16(rk + 16);
          a0 = vfmaq_laneq_f16(a0, sr.l, wl, 0);
          a1 = vfmaq_laneq_f16(a1, sr.l, wl, 1);
          a2 = vfmaq_laneq_f16(a2, sr.l, wl, 2);
          a3 = vfmaq_laneq_f16(a3, sr.l, wl, 3);
          a4 = vfmaq_laneq_f16(a4, sr.l, wl, 4);
          a5 = vfmaq_laneq_f16(a5, sr.l, wl, 5);
          a6 = vfmaq_laneq_f16(a6, sr.l, wl, 6);
          a7 = vfmaq_laneq_f16(a7, sr.l, wl, 7);

          a0 = vfmaq_laneq_f16(a0, sr.c, wc, 0);
          a1 = vfmaq_laneq_f16(a1, sr.c, wc, 1);
          a2 = vfmaq_laneq_f16(a2, sr.c, wc, 2);
          a3 = vfmaq_laneq_f16(a3, sr.c, wc, 3);
          a4 = vfmaq_laneq_f16(a4, sr.c, wc, 4);
          a5 = vfmaq_laneq_f16(a5, sr.c, wc, 5);
          a6 = vfmaq_laneq_f16(a6, sr.c, wc, 6);
          a7 = vfmaq_laneq_f16(a7, sr.c, wc, 7);

          a0 = vfmaq_laneq_f16(a0, sr.r, wr, 0);
          a1 = vfmaq_laneq_f16(a1, sr.r, wr, 1);
          a2 = vfmaq_laneq_f16(a2, sr.r, wr, 2);
          a3 = vfmaq_laneq_f16(a3, sr.r, wr, 3);
          a4 = vfmaq_laneq_f16(a4, sr.r, wr, 4);
          a5 = vfmaq_laneq_f16(a5, sr.r, wr, 5);
          a6 = vfmaq_laneq_f16(a6, sr.r, wr, 6);
          a7 = vfmaq_laneq_f16(a7, sr.r, wr, 7);
        };
        if (r > 0)
          accum_kr(shifted[k][r - 1], 0);
        accum_kr(shifted[k][r], 1);
        if (r < 7)
          accum_kr(shifted[k][r + 1], 2);
      }
      const size_t rb = (size_t)r * 8;
      vst1q_f16(&out[(size_t)(oc + 0) * 64 + rb], vmaxq_f16(vzero, a0));
      vst1q_f16(&out[(size_t)(oc + 1) * 64 + rb], vmaxq_f16(vzero, a1));
      vst1q_f16(&out[(size_t)(oc + 2) * 64 + rb], vmaxq_f16(vzero, a2));
      vst1q_f16(&out[(size_t)(oc + 3) * 64 + rb], vmaxq_f16(vzero, a3));
      vst1q_f16(&out[(size_t)(oc + 4) * 64 + rb], vmaxq_f16(vzero, a4));
      vst1q_f16(&out[(size_t)(oc + 5) * 64 + rb], vmaxq_f16(vzero, a5));
      vst1q_f16(&out[(size_t)(oc + 6) * 64 + rb], vmaxq_f16(vzero, a6));
      vst1q_f16(&out[(size_t)(oc + 7) * 64 + rb], vmaxq_f16(vzero, a7));
    }
  }
}

static inline void depthwise_conv3x3_relu_f16(const float16_t *HOT_RESTRICT in,
                                              const float16_t *HOT_RESTRICT w,
                                              const float16_t *HOT_RESTRICT b,
                                              float16_t *HOT_RESTRICT out,
                                              int channels) {
  const float16x8_t vzero = vdupq_n_f16(static_cast<float16_t>(0.0f));
  struct ShiftedRow {
    float16x8_t l, c, r;
  };
  for (int c = 0; c < channels; ++c) {
    const float16_t *in_plane = &in[(size_t)c * 64];
    float16_t *out_plane = &out[(size_t)c * 64];
    const float16_t *wk = &w[(size_t)c * 9];
    const float16x8_t vb = vdupq_n_f16(b[c]);

    ShiftedRow rows[8];
    for (int r = 0; r < 8; ++r) {
      const float16x8_t vc = vld1q_f16(&in_plane[(size_t)r * 8]);
      rows[r].c = vc;
      rows[r].l = vextq_f16(vzero, vc, 7);
      rows[r].r = vextq_f16(vc, vzero, 1);
    }

    const float16_t w0 = wk[0], w1 = wk[1], w2 = wk[2];
    const float16_t w3 = wk[3], w4 = wk[4], w5 = wk[5];
    const float16_t w6 = wk[6], w7 = wk[7], w8 = wk[8];

    for (int r = 0; r < 8; ++r) {
      float16x8_t a = vb;
      if (r > 0) {
        const auto &sr = rows[r - 1];
        a = vfmaq_n_f16(a, sr.l, w0);
        a = vfmaq_n_f16(a, sr.c, w1);
        a = vfmaq_n_f16(a, sr.r, w2);
      }
      {
        const auto &sr = rows[r];
        a = vfmaq_n_f16(a, sr.l, w3);
        a = vfmaq_n_f16(a, sr.c, w4);
        a = vfmaq_n_f16(a, sr.r, w5);
      }
      if (r < 7) {
        const auto &sr = rows[r + 1];
        a = vfmaq_n_f16(a, sr.l, w6);
        a = vfmaq_n_f16(a, sr.c, w7);
        a = vfmaq_n_f16(a, sr.r, w8);
      }
      vst1q_f16(&out_plane[(size_t)r * 8], vmaxq_f16(vzero, a));
    }
  }
}

static inline void conv1x1_bd16_relu_f16(const float16_t *HOT_RESTRICT in,
                                         const float16_t *HOT_RESTRICT wT,
                                         const float16_t *HOT_RESTRICT b,
                                         float16_t *HOT_RESTRICT out,
                                         int ic_total = 16) {
  const float16x8_t vzero = vdupq_n_f16(static_cast<float16_t>(0.0f));
  for (int oc = 0; oc < 16; oc += 8) {
    for (int sq = 0; sq < 64; sq += 16) {
      float16x8_t a00 = vdupq_n_f16(b[oc + 0]), a01 = a00;
      float16x8_t a10 = vdupq_n_f16(b[oc + 1]), a11 = a10;
      float16x8_t a20 = vdupq_n_f16(b[oc + 2]), a21 = a20;
      float16x8_t a30 = vdupq_n_f16(b[oc + 3]), a31 = a30;
      float16x8_t a40 = vdupq_n_f16(b[oc + 4]), a41 = a40;
      float16x8_t a50 = vdupq_n_f16(b[oc + 5]), a51 = a50;
      float16x8_t a60 = vdupq_n_f16(b[oc + 6]), a61 = a60;
      float16x8_t a70 = vdupq_n_f16(b[oc + 7]), a71 = a70;

      for (int ic = 0; ic < ic_total; ++ic) {
        const float16x8_t x0 = vld1q_f16(&in[(size_t)ic * 64 + sq + 0]);
        const float16x8_t x1 = vld1q_f16(&in[(size_t)ic * 64 + sq + 8]);
        const float16x8_t vw = vld1q_f16(&wT[(size_t)ic * 16 + oc]);
        a00 = vfmaq_laneq_f16(a00, x0, vw, 0);
        a01 = vfmaq_laneq_f16(a01, x1, vw, 0);
        a10 = vfmaq_laneq_f16(a10, x0, vw, 1);
        a11 = vfmaq_laneq_f16(a11, x1, vw, 1);
        a20 = vfmaq_laneq_f16(a20, x0, vw, 2);
        a21 = vfmaq_laneq_f16(a21, x1, vw, 2);
        a30 = vfmaq_laneq_f16(a30, x0, vw, 3);
        a31 = vfmaq_laneq_f16(a31, x1, vw, 3);
        a40 = vfmaq_laneq_f16(a40, x0, vw, 4);
        a41 = vfmaq_laneq_f16(a41, x1, vw, 4);
        a50 = vfmaq_laneq_f16(a50, x0, vw, 5);
        a51 = vfmaq_laneq_f16(a51, x1, vw, 5);
        a60 = vfmaq_laneq_f16(a60, x0, vw, 6);
        a61 = vfmaq_laneq_f16(a61, x1, vw, 6);
        a70 = vfmaq_laneq_f16(a70, x0, vw, 7);
        a71 = vfmaq_laneq_f16(a71, x1, vw, 7);
      }

      vst1q_f16(&out[(size_t)(oc + 0) * 64 + sq + 0], vmaxq_f16(vzero, a00));
      vst1q_f16(&out[(size_t)(oc + 0) * 64 + sq + 8], vmaxq_f16(vzero, a01));
      vst1q_f16(&out[(size_t)(oc + 1) * 64 + sq + 0], vmaxq_f16(vzero, a10));
      vst1q_f16(&out[(size_t)(oc + 1) * 64 + sq + 8], vmaxq_f16(vzero, a11));
      vst1q_f16(&out[(size_t)(oc + 2) * 64 + sq + 0], vmaxq_f16(vzero, a20));
      vst1q_f16(&out[(size_t)(oc + 2) * 64 + sq + 8], vmaxq_f16(vzero, a21));
      vst1q_f16(&out[(size_t)(oc + 3) * 64 + sq + 0], vmaxq_f16(vzero, a30));
      vst1q_f16(&out[(size_t)(oc + 3) * 64 + sq + 8], vmaxq_f16(vzero, a31));
      vst1q_f16(&out[(size_t)(oc + 4) * 64 + sq + 0], vmaxq_f16(vzero, a40));
      vst1q_f16(&out[(size_t)(oc + 4) * 64 + sq + 8], vmaxq_f16(vzero, a41));
      vst1q_f16(&out[(size_t)(oc + 5) * 64 + sq + 0], vmaxq_f16(vzero, a50));
      vst1q_f16(&out[(size_t)(oc + 5) * 64 + sq + 8], vmaxq_f16(vzero, a51));
      vst1q_f16(&out[(size_t)(oc + 6) * 64 + sq + 0], vmaxq_f16(vzero, a60));
      vst1q_f16(&out[(size_t)(oc + 6) * 64 + sq + 8], vmaxq_f16(vzero, a61));
      vst1q_f16(&out[(size_t)(oc + 7) * 64 + sq + 0], vmaxq_f16(vzero, a70));
      vst1q_f16(&out[(size_t)(oc + 7) * 64 + sq + 8], vmaxq_f16(vzero, a71));
    }
  }
}

static inline void branch_forward_f16(const F16Branch &f16br,
                                      const uint64_t branchBits[5],
                                      MoECompactScratchF16 &sc,
                                      float16_t *HOT_RESTRICT outF16) {
  const int ic = f16br.ic;
  const int mid = f16br.mid;
  uint32_t activeMask = 0u;
  for (int c = 0; c < ic; ++c) {
    const uint64_t bb = branchBits[c];
    if (bb != 0ULL) {
      activeMask |= (1u << c);
      unpack_bitboard_to_f16(bb, &sc.f16BranchPlanes[(size_t)c * 64]);
    }
  }
  conv3x3_relu_bd16_f16(sc.f16BranchPlanes.data(), f16br.l0w.data(),
                        f16br.l0b.data(), sc.f16T0.data(), ic, activeMask, mid);
  depthwise_conv3x3_relu_f16(sc.f16T0.data(), f16br.l1w.data(),
                             f16br.l1b.data(), sc.f16T1.data(), mid);
  conv1x1_bd16_relu_f16(sc.f16T1.data(), f16br.l2w.data(), f16br.l2b.data(),
                        outF16, mid);
}

static inline void mixer_accum_planes_half_f16_to_f32_simd(
    float *HOT_RESTRICT mixerLinearAccum, const float16_t *const *planes,
    const float16_t *const *wRows, const uint8_t *planeHalfMasks, int numPlanes,
    int nf) {
  const float16x8_t vzero16 = vdupq_n_f16(static_cast<float16_t>(0.0f));
  const float16_t *hPlanes[12 * NET_BRANCH_DIM + NET_BYPASS];
  const float16_t *hWRows[12 * NET_BRANCH_DIM + NET_BYPASS];
  alignas(64) float16_t tile[4][32];

  for (int h = 0; h < 2; ++h) {
    const int sq0 = h * 32;
    const uint8_t hBit = static_cast<uint8_t>(1u << h);
    int hCount = 0;
    for (int p = 0; p < numPlanes; ++p) {
      if (planeHalfMasks[p] & hBit) {
        hPlanes[hCount] = planes[p] + sq0;
        hWRows[hCount] = wRows[p];
        ++hCount;
      }
    }
    if (hCount == 0)
      continue;

    // 32 squares (4 float16x8_t) x 4 output channels: keeps a single float16x4_t
    // weight register in v0..v15 (AArch64 FMLA-by-element constraint) and writes
    // full 128B cache lines per channel, decoupled via tile[4][32] to prevent spills.
    for (int oc = 0; oc < nf; oc += 4) {
      float16x8_t d00 = vzero16, d01 = vzero16, d02 = vzero16, d03 = vzero16;
      float16x8_t d10 = vzero16, d11 = vzero16, d12 = vzero16, d13 = vzero16;
      float16x8_t d20 = vzero16, d21 = vzero16, d22 = vzero16, d23 = vzero16;
      float16x8_t d30 = vzero16, d31 = vzero16, d32 = vzero16, d33 = vzero16;

      for (int p = 0; p < hCount; ++p) {
        const float16_t *inP = hPlanes[p];
        const float16x8_t x0 = vld1q_f16(inP + 0);
        const float16x8_t x1 = vld1q_f16(inP + 8);
        const float16x8_t x2 = vld1q_f16(inP + 16);
        const float16x8_t x3 = vld1q_f16(inP + 24);
        const float16x4_t vw = vld1_f16(hWRows[p] + oc);

        d00 = vfmaq_lane_f16(d00, x0, vw, 0);
        d01 = vfmaq_lane_f16(d01, x1, vw, 0);
        d02 = vfmaq_lane_f16(d02, x2, vw, 0);
        d03 = vfmaq_lane_f16(d03, x3, vw, 0);
        d10 = vfmaq_lane_f16(d10, x0, vw, 1);
        d11 = vfmaq_lane_f16(d11, x1, vw, 1);
        d12 = vfmaq_lane_f16(d12, x2, vw, 1);
        d13 = vfmaq_lane_f16(d13, x3, vw, 1);
        d20 = vfmaq_lane_f16(d20, x0, vw, 2);
        d21 = vfmaq_lane_f16(d21, x1, vw, 2);
        d22 = vfmaq_lane_f16(d22, x2, vw, 2);
        d23 = vfmaq_lane_f16(d23, x3, vw, 2);
        d30 = vfmaq_lane_f16(d30, x0, vw, 3);
        d31 = vfmaq_lane_f16(d31, x1, vw, 3);
        d32 = vfmaq_lane_f16(d32, x2, vw, 3);
        d33 = vfmaq_lane_f16(d33, x3, vw, 3);
      }

      vst1q_f16(tile[0] + 0, d00);
      vst1q_f16(tile[0] + 8, d01);
      vst1q_f16(tile[0] + 16, d02);
      vst1q_f16(tile[0] + 24, d03);
      vst1q_f16(tile[1] + 0, d10);
      vst1q_f16(tile[1] + 8, d11);
      vst1q_f16(tile[1] + 16, d12);
      vst1q_f16(tile[1] + 24, d13);
      vst1q_f16(tile[2] + 0, d20);
      vst1q_f16(tile[2] + 8, d21);
      vst1q_f16(tile[2] + 16, d22);
      vst1q_f16(tile[2] + 24, d23);
      vst1q_f16(tile[3] + 0, d30);
      vst1q_f16(tile[3] + 8, d31);
      vst1q_f16(tile[3] + 16, d32);
      vst1q_f16(tile[3] + 24, d33);

      for (int j = 0; j < 4; ++j) {
        float *dst = &mixerLinearAccum[(size_t)(oc + j) * 64 + sq0];
        for (int s = 0; s < 32; s += 8) {
          const float16x8_t v = vld1q_f16(tile[j] + s);
          vst1q_f32(dst + s + 0, vaddq_f32(vld1q_f32(dst + s + 0),
                                           vcvt_f32_f16(vget_low_f16(v))));
          vst1q_f32(dst + s + 4, vaddq_f32(vld1q_f32(dst + s + 4),
                                           vcvt_f32_f16(vget_high_f16(v))));
        }
      }
    }
  }
}

static inline int expert_bottleneck_half_f16_to_f32_simd(
    const float16_t *HOT_RESTRICT deltaRelu, const uint64_t halfDirtyOc[2],
    const float16_t *HOT_RESTRICT wConvT, float *HOT_RESTRICT exPreAccum,
    float16_t *HOT_RESTRICT exPropRelu, uint16_t *HOT_RESTRICT nzIdx,
    float16_t *HOT_RESTRICT nzVal, int ebo) {
  const float16x8_t vzero16 = vdupq_n_f16(static_cast<float16_t>(0.0f));
  const float16x8_t vdb16 =
      vdupq_n_f16(static_cast<float16_t>(kBottleneckDeadband));
  const float32x4_t vzero32 = vdupq_n_f32(0.0f);
  const uint16x8_t kBitMask = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u};
  int nzCount = 0;
  const float16_t *hIn[64];
  const float16_t *hW[64];
  alignas(64) float16_t tile[4][32];
  uint32_t masks[4];

  for (int h = 0; h < 2; ++h) {
    uint64_t m = halfDirtyOc[h];
    if (!m)
      continue;

    const int sq0 = h * 32;
    int nDirtyIcs = 0;
    while (m) {
      const int ic = __builtin_ctzll(m);
      m &= (m - 1);
      hIn[nDirtyIcs] = &deltaRelu[(size_t)ic * 64 + sq0];
      hW[nDirtyIcs] = &wConvT[(size_t)ic * ebo];
      ++nDirtyIcs;
    }

    for (int bo = 0; bo < ebo; bo += 4) {
      float16x8_t d00 = vzero16, d01 = vzero16, d02 = vzero16, d03 = vzero16;
      float16x8_t d10 = vzero16, d11 = vzero16, d12 = vzero16, d13 = vzero16;
      float16x8_t d20 = vzero16, d21 = vzero16, d22 = vzero16, d23 = vzero16;
      float16x8_t d30 = vzero16, d31 = vzero16, d32 = vzero16, d33 = vzero16;

      for (int k = 0; k < nDirtyIcs; ++k) {
        const float16_t *inP = hIn[k];
        const float16x8_t x0 = vld1q_f16(inP + 0);
        const float16x8_t x1 = vld1q_f16(inP + 8);
        const float16x8_t x2 = vld1q_f16(inP + 16);
        const float16x8_t x3 = vld1q_f16(inP + 24);
        const float16x4_t vw = vld1_f16(hW[k] + bo);

        d00 = vfmaq_lane_f16(d00, x0, vw, 0);
        d01 = vfmaq_lane_f16(d01, x1, vw, 0);
        d02 = vfmaq_lane_f16(d02, x2, vw, 0);
        d03 = vfmaq_lane_f16(d03, x3, vw, 0);
        d10 = vfmaq_lane_f16(d10, x0, vw, 1);
        d11 = vfmaq_lane_f16(d11, x1, vw, 1);
        d12 = vfmaq_lane_f16(d12, x2, vw, 1);
        d13 = vfmaq_lane_f16(d13, x3, vw, 1);
        d20 = vfmaq_lane_f16(d20, x0, vw, 2);
        d21 = vfmaq_lane_f16(d21, x1, vw, 2);
        d22 = vfmaq_lane_f16(d22, x2, vw, 2);
        d23 = vfmaq_lane_f16(d23, x3, vw, 2);
        d30 = vfmaq_lane_f16(d30, x0, vw, 3);
        d31 = vfmaq_lane_f16(d31, x1, vw, 3);
        d32 = vfmaq_lane_f16(d32, x2, vw, 3);
        d33 = vfmaq_lane_f16(d33, x3, vw, 3);
      }

      vst1q_f16(tile[0] + 0, d00);
      vst1q_f16(tile[0] + 8, d01);
      vst1q_f16(tile[0] + 16, d02);
      vst1q_f16(tile[0] + 24, d03);
      vst1q_f16(tile[1] + 0, d10);
      vst1q_f16(tile[1] + 8, d11);
      vst1q_f16(tile[1] + 16, d12);
      vst1q_f16(tile[1] + 24, d13);
      vst1q_f16(tile[2] + 0, d20);
      vst1q_f16(tile[2] + 8, d21);
      vst1q_f16(tile[2] + 16, d22);
      vst1q_f16(tile[2] + 24, d23);
      vst1q_f16(tile[3] + 0, d30);
      vst1q_f16(tile[3] + 8, d31);
      vst1q_f16(tile[3] + 16, d32);
      vst1q_f16(tile[3] + 24, d33);

      uint32_t anyMask = 0;
      for (int j = 0; j < 4; ++j) {
        const size_t base = (size_t)(bo + j) * 64 + sq0;
        uint32_t mk = 0;
        for (int s = 0; s < 32; s += 8) {
          const float16x8_t dv = vld1q_f16(tile[j] + s);
          const float32x4_t n0 = vaddq_f32(vld1q_f32(&exPreAccum[base + s + 0]),
                                           vcvt_f32_f16(vget_low_f16(dv)));
          const float32x4_t n1 = vaddq_f32(vld1q_f32(&exPreAccum[base + s + 4]),
                                           vcvt_f32_f16(vget_high_f16(dv)));
          vst1q_f32(&exPreAccum[base + s + 0], n0);
          vst1q_f32(&exPreAccum[base + s + 4], n1);

          const float16x8_t r0 =
              vcombine_f16(vcvt_f16_f32(vmaxq_f32(vzero32, n0)),
                           vcvt_f16_f32(vmaxq_f32(vzero32, n1)));
          const float16x8_t p0 = vld1q_f16(&exPropRelu[base + s]);
          const float16x8_t dd = vsubq_f16(r0, p0);
          const uint16x8_t e0 =
              vorrq_u16(vcgtq_f16(vabsq_f16(dd), vdb16),
                        vandq_u16(vceqq_f16(r0, vzero16),
                                  vcgtq_f16(p0, vzero16)));
          vst1q_f16(&exPropRelu[base + s], vbslq_f16(e0, r0, p0));
          vst1q_f16(tile[j] + s, dd);
          mk |= static_cast<uint32_t>(vaddvq_u16(vandq_u16(e0, kBitMask))) << s;
        }
        masks[j] = mk;
        anyMask |= mk;
      }

      if (anyMask) {
        for (int j = 0; j < 4; ++j) {
          uint32_t mk = masks[j];
          if (!mk)
            continue;
          const uint16_t base = static_cast<uint16_t>((bo + j) * 64 + sq0);
          const float16_t *db = tile[j];
          while (mk) {
            const int sqOff = __builtin_ctz(mk);
            mk &= (mk - 1);
            nzIdx[nzCount] = static_cast<uint16_t>(base + sqOff);
            nzVal[nzCount] = db[sqOff];
            ++nzCount;
          }
        }
      }
    }
  }

  return nzCount;
}

static inline void mixer_accum_planes_f16_to_f32_simd(
    float *HOT_RESTRICT mixerLinearAccum, const float16_t *const *planes,
    const float16_t *const *wRows, int numPlanes, int nf) {
  uint8_t allHalves[12 * NET_BRANCH_DIM + NET_BYPASS];
  std::memset(allHalves, 0x03u, static_cast<size_t>(numPlanes));
  mixer_accum_planes_half_f16_to_f32_simd(mixerLinearAccum, planes, wRows,
                                          allHalves, numPlanes, nf);
}

static inline void mixer_full_accum_relu_f16_to_f32_simd(
    const float *mixerB, const float *gproj, const float16_t *const *planes,
    const float16_t *const *wRows, int numPlanes, int nf,
    float *HOT_RESTRICT mixerLinearAccum,
    float16_t *HOT_RESTRICT mixerReluCache) {
  const float32x4_t vzero32 = vdupq_n_f32(0.0f);
  auto store_quad = [&](int o, int sq0, float32x4_t a0, float32x4_t a1,
                        float32x4_t a2, float32x4_t a3) {
    const size_t base = (size_t)o * 64 + sq0;
    const float32x4_t vb = vdupq_n_f32(mixerB[o]);
    const float32x4_t vg = vdupq_n_f32(gproj[o]);
    const float32x4_t f0 = vaddq_f32(a0, vb);
    const float32x4_t f1 = vaddq_f32(a1, vb);
    const float32x4_t f2 = vaddq_f32(a2, vb);
    const float32x4_t f3 = vaddq_f32(a3, vb);
    vst1q_f32(&mixerLinearAccum[base + 0], f0);
    vst1q_f32(&mixerLinearAccum[base + 4], f1);
    vst1q_f32(&mixerLinearAccum[base + 8], f2);
    vst1q_f32(&mixerLinearAccum[base + 12], f3);
    const float16x8_t r01 =
        vcombine_f16(vcvt_f16_f32(vmaxq_f32(vzero32, vaddq_f32(f0, vg))),
                     vcvt_f16_f32(vmaxq_f32(vzero32, vaddq_f32(f1, vg))));
    const float16x8_t r23 =
        vcombine_f16(vcvt_f16_f32(vmaxq_f32(vzero32, vaddq_f32(f2, vg))),
                     vcvt_f16_f32(vmaxq_f32(vzero32, vaddq_f32(f3, vg))));
    vst1q_f16(&mixerReluCache[base + 0], r01);
    vst1q_f16(&mixerReluCache[base + 8], r23);
  };
  for (int sq0 = 0; sq0 < 64; sq0 += 16) {
#if defined(__ARM_FEATURE_FP16_FML)
    for (int oc = 0; oc < nf; oc += 4) {
      float32x4_t f00 = vzero32, f01 = vzero32, f02 = vzero32, f03 = vzero32;
      float32x4_t f10 = vzero32, f11 = vzero32, f12 = vzero32, f13 = vzero32;
      float32x4_t f20 = vzero32, f21 = vzero32, f22 = vzero32, f23 = vzero32;
      float32x4_t f30 = vzero32, f31 = vzero32, f32 = vzero32, f33 = vzero32;

      for (int p = 0; p < numPlanes; ++p) {
        const float16_t *inP = planes[p] + sq0;
        const float16x8_t x0 = vld1q_f16(inP + 0);
        const float16x8_t x1 = vld1q_f16(inP + 8);
        const float16x4_t vw = vld1_f16(wRows[p] + oc);

        f00 = vfmlalq_lane_low_f16(f00, x0, vw, 0);
        f01 = vfmlalq_lane_high_f16(f01, x0, vw, 0);
        f02 = vfmlalq_lane_low_f16(f02, x1, vw, 0);
        f03 = vfmlalq_lane_high_f16(f03, x1, vw, 0);
        f10 = vfmlalq_lane_low_f16(f10, x0, vw, 1);
        f11 = vfmlalq_lane_high_f16(f11, x0, vw, 1);
        f12 = vfmlalq_lane_low_f16(f12, x1, vw, 1);
        f13 = vfmlalq_lane_high_f16(f13, x1, vw, 1);
        f20 = vfmlalq_lane_low_f16(f20, x0, vw, 2);
        f21 = vfmlalq_lane_high_f16(f21, x0, vw, 2);
        f22 = vfmlalq_lane_low_f16(f22, x1, vw, 2);
        f23 = vfmlalq_lane_high_f16(f23, x1, vw, 2);
        f30 = vfmlalq_lane_low_f16(f30, x0, vw, 3);
        f31 = vfmlalq_lane_high_f16(f31, x0, vw, 3);
        f32 = vfmlalq_lane_low_f16(f32, x1, vw, 3);
        f33 = vfmlalq_lane_high_f16(f33, x1, vw, 3);
      }

      store_quad(oc + 0, sq0, f00, f01, f02, f03);
      store_quad(oc + 1, sq0, f10, f11, f12, f13);
      store_quad(oc + 2, sq0, f20, f21, f22, f23);
      store_quad(oc + 3, sq0, f30, f31, f32, f33);
    }
#else
    const float16x8_t vzero16 = vdupq_n_f16(static_cast<float16_t>(0.0f));
    for (int oc = 0; oc < nf; oc += 8) {
      float16x8_t a00 = vzero16, a01 = vzero16, a10 = vzero16, a11 = vzero16;
      float16x8_t a20 = vzero16, a21 = vzero16, a30 = vzero16, a31 = vzero16;
      float16x8_t a40 = vzero16, a41 = vzero16, a50 = vzero16, a51 = vzero16;
      float16x8_t a60 = vzero16, a61 = vzero16, a70 = vzero16, a71 = vzero16;

      for (int p = 0; p < numPlanes; ++p) {
        const float16_t *inP = planes[p] + sq0;
        const float16x8_t x0 = vld1q_f16(inP + 0);
        const float16x8_t x1 = vld1q_f16(inP + 8);
        const float16x8_t vw = vld1q_f16(wRows[p] + oc);

        a00 = vfmaq_laneq_f16(a00, x0, vw, 0);
        a01 = vfmaq_laneq_f16(a01, x1, vw, 0);
        a10 = vfmaq_laneq_f16(a10, x0, vw, 1);
        a11 = vfmaq_laneq_f16(a11, x1, vw, 1);
        a20 = vfmaq_laneq_f16(a20, x0, vw, 2);
        a21 = vfmaq_laneq_f16(a21, x1, vw, 2);
        a30 = vfmaq_laneq_f16(a30, x0, vw, 3);
        a31 = vfmaq_laneq_f16(a31, x1, vw, 3);
        a40 = vfmaq_laneq_f16(a40, x0, vw, 4);
        a41 = vfmaq_laneq_f16(a41, x1, vw, 4);
        a50 = vfmaq_laneq_f16(a50, x0, vw, 5);
        a51 = vfmaq_laneq_f16(a51, x1, vw, 5);
        a60 = vfmaq_laneq_f16(a60, x0, vw, 6);
        a61 = vfmaq_laneq_f16(a61, x1, vw, 6);
        a70 = vfmaq_laneq_f16(a70, x0, vw, 7);
        a71 = vfmaq_laneq_f16(a71, x1, vw, 7);
      }

      auto store_pair = [&](int o, float16x8_t v0, float16x8_t v1) {
        store_quad(o, sq0, vcvt_f32_f16(vget_low_f16(v0)),
                   vcvt_f32_f16(vget_high_f16(v0)),
                   vcvt_f32_f16(vget_low_f16(v1)),
                   vcvt_f32_f16(vget_high_f16(v1)));
      };
      store_pair(oc + 0, a00, a01);
      store_pair(oc + 1, a10, a11);
      store_pair(oc + 2, a20, a21);
      store_pair(oc + 3, a30, a31);
      store_pair(oc + 4, a40, a41);
      store_pair(oc + 5, a50, a51);
      store_pair(oc + 6, a60, a61);
      store_pair(oc + 7, a70, a71);
    }
#endif
  }
}

static inline uint64_t mixer_relu_dense_channel_f16_from_f32_simd(
    const float *HOT_RESTRICT lin, float gb, float16_t *HOT_RESTRICT rel,
    float16_t *HOT_RESTRICT deltaRelu, uint8_t quadMask = 0xFu) {
  const float32x4_t vzero32 = vdupq_n_f32(0.0f);
  const float16x8_t vzero16 = vdupq_n_f16(static_cast<float16_t>(0.0f));
  const float32x4_t vgb = vdupq_n_f32(gb);
  const uint16x8_t kBitMask = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u};
  uint64_t chDeltaSqMask = 0ULL;
  for (int q = 0; q < 4; ++q) {
    const int sq0 = q * 16;
    if (!(quadMask & (1u << q))) {
      vst1q_f16(&deltaRelu[sq0 + 0], vzero16);
      vst1q_f16(&deltaRelu[sq0 + 8], vzero16);
      continue;
    }
    for (int sq = sq0; sq < sq0 + 16; sq += 8) {
      const float32x4_t r0 =
          vmaxq_f32(vzero32, vaddq_f32(vld1q_f32(&lin[sq + 0]), vgb));
      const float32x4_t r1 =
          vmaxq_f32(vzero32, vaddq_f32(vld1q_f32(&lin[sq + 4]), vgb));
      const float16x8_t n = vcombine_f16(vcvt_f16_f32(r0), vcvt_f16_f32(r1));
      const float16x8_t o = vld1q_f16(&rel[sq]);
      const float16x8_t d = vsubq_f16(n, o);
      vst1q_f16(&rel[sq], n);
      vst1q_f16(&deltaRelu[sq], d);
      const uint32_t m8 =
          vaddvq_u16(vandq_u16(vmvnq_u16(vceqq_f16(d, vzero16)), kBitMask));
      chDeltaSqMask |= (static_cast<uint64_t>(m8) << sq);
    }
  }
  return chDeltaSqMask;
}

static inline int expert_bottleneck_flat_rebuild_f16_to_f32_simd(
    const float16_t *HOT_RESTRICT mixerReluCache,
    const float16_t *HOT_RESTRICT wConvT, const float *HOT_RESTRICT bConv,
    float *HOT_RESTRICT exPreAccum, float16_t *HOT_RESTRICT exPropRelu,
    uint16_t *HOT_RESTRICT nzIdx, float16_t *HOT_RESTRICT nzVal, int nf,
    int ebo) {
  const float16x8_t vzero16 = vdupq_n_f16(static_cast<float16_t>(0.0f));
  const float32x4_t vzero32 = vdupq_n_f32(0.0f);
  const uint16x8_t kBitMask = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u};
  int nzCount = 0;

  for (int sq0 = 0; sq0 < 64; sq0 += 16) {
    auto store_bo_f32 = [&](int bidx, float32x4_t a0, float32x4_t a1,
                            float32x4_t a2, float32x4_t a3) {
      const size_t base = (size_t)bidx * 64 + sq0;
      const float32x4_t vb = vdupq_n_f32(bConv[bidx]);
      const float32x4_t f0 = vaddq_f32(a0, vb);
      const float32x4_t f1 = vaddq_f32(a1, vb);
      const float32x4_t f2 = vaddq_f32(a2, vb);
      const float32x4_t f3 = vaddq_f32(a3, vb);
      vst1q_f32(&exPreAccum[base + 0], f0);
      vst1q_f32(&exPreAccum[base + 4], f1);
      vst1q_f32(&exPreAccum[base + 8], f2);
      vst1q_f32(&exPreAccum[base + 12], f3);
      const float16x8_t r0 = vcombine_f16(vcvt_f16_f32(vmaxq_f32(vzero32, f0)),
                                          vcvt_f16_f32(vmaxq_f32(vzero32, f1)));
      const float16x8_t r1 = vcombine_f16(vcvt_f16_f32(vmaxq_f32(vzero32, f2)),
                                          vcvt_f16_f32(vmaxq_f32(vzero32, f3)));
      const uint16x8_t e0 = vcgtq_f16(r0, vzero16);
      const uint16x8_t e1 = vcgtq_f16(r1, vzero16);
      vst1q_f16(&exPropRelu[base + 0], vbslq_f16(e0, r0, vzero16));
      vst1q_f16(&exPropRelu[base + 8], vbslq_f16(e1, r1, vzero16));
      uint32_t mask =
          vaddvq_u16(vandq_u16(e0, kBitMask)) |
          (static_cast<uint32_t>(vaddvq_u16(vandq_u16(e1, kBitMask))) << 8);
      if (mask) {
        alignas(16) float16_t rBuf[16];
        vst1q_f16(rBuf + 0, r0);
        vst1q_f16(rBuf + 8, r1);
        while (mask) {
          const int sqOff = __builtin_ctz(mask);
          mask &= (mask - 1);
          nzIdx[nzCount] = static_cast<uint16_t>(base + sqOff);
          nzVal[nzCount] = rBuf[sqOff];
          ++nzCount;
        }
      }
    };
#if defined(__ARM_FEATURE_FP16_FML)
    for (int bo = 0; bo < ebo; bo += 4) {
      float32x4_t f00 = vzero32, f01 = vzero32, f02 = vzero32, f03 = vzero32;
      float32x4_t f10 = vzero32, f11 = vzero32, f12 = vzero32, f13 = vzero32;
      float32x4_t f20 = vzero32, f21 = vzero32, f22 = vzero32, f23 = vzero32;
      float32x4_t f30 = vzero32, f31 = vzero32, f32 = vzero32, f33 = vzero32;

      for (int ic = 0; ic < nf; ++ic) {
        const float16_t *inP = &mixerReluCache[(size_t)ic * 64 + sq0];
        const float16x8_t x0 = vld1q_f16(inP + 0);
        const float16x8_t x1 = vld1q_f16(inP + 8);
        const float16x4_t vw = vld1_f16(&wConvT[(size_t)ic * ebo + bo]);

        f00 = vfmlalq_lane_low_f16(f00, x0, vw, 0);
        f01 = vfmlalq_lane_high_f16(f01, x0, vw, 0);
        f02 = vfmlalq_lane_low_f16(f02, x1, vw, 0);
        f03 = vfmlalq_lane_high_f16(f03, x1, vw, 0);
        f10 = vfmlalq_lane_low_f16(f10, x0, vw, 1);
        f11 = vfmlalq_lane_high_f16(f11, x0, vw, 1);
        f12 = vfmlalq_lane_low_f16(f12, x1, vw, 1);
        f13 = vfmlalq_lane_high_f16(f13, x1, vw, 1);
        f20 = vfmlalq_lane_low_f16(f20, x0, vw, 2);
        f21 = vfmlalq_lane_high_f16(f21, x0, vw, 2);
        f22 = vfmlalq_lane_low_f16(f22, x1, vw, 2);
        f23 = vfmlalq_lane_high_f16(f23, x1, vw, 2);
        f30 = vfmlalq_lane_low_f16(f30, x0, vw, 3);
        f31 = vfmlalq_lane_high_f16(f31, x0, vw, 3);
        f32 = vfmlalq_lane_low_f16(f32, x1, vw, 3);
        f33 = vfmlalq_lane_high_f16(f33, x1, vw, 3);
      }

      store_bo_f32(bo + 0, f00, f01, f02, f03);
      store_bo_f32(bo + 1, f10, f11, f12, f13);
      store_bo_f32(bo + 2, f20, f21, f22, f23);
      store_bo_f32(bo + 3, f30, f31, f32, f33);
    }
#else
    for (int bo = 0; bo < ebo; bo += 8) {
      float16x8_t a00 = vzero16, a01 = vzero16, a10 = vzero16, a11 = vzero16;
      float16x8_t a20 = vzero16, a21 = vzero16, a30 = vzero16, a31 = vzero16;
      float16x8_t a40 = vzero16, a41 = vzero16, a50 = vzero16, a51 = vzero16;
      float16x8_t a60 = vzero16, a61 = vzero16, a70 = vzero16, a71 = vzero16;

      for (int ic = 0; ic < nf; ++ic) {
        const float16_t *inP = &mixerReluCache[(size_t)ic * 64 + sq0];
        const float16x8_t x0 = vld1q_f16(inP + 0);
        const float16x8_t x1 = vld1q_f16(inP + 8);
        const float16x8_t vw = vld1q_f16(&wConvT[(size_t)ic * ebo + bo]);

        a00 = vfmaq_laneq_f16(a00, x0, vw, 0);
        a01 = vfmaq_laneq_f16(a01, x1, vw, 0);
        a10 = vfmaq_laneq_f16(a10, x0, vw, 1);
        a11 = vfmaq_laneq_f16(a11, x1, vw, 1);
        a20 = vfmaq_laneq_f16(a20, x0, vw, 2);
        a21 = vfmaq_laneq_f16(a21, x1, vw, 2);
        a30 = vfmaq_laneq_f16(a30, x0, vw, 3);
        a31 = vfmaq_laneq_f16(a31, x1, vw, 3);
        a40 = vfmaq_laneq_f16(a40, x0, vw, 4);
        a41 = vfmaq_laneq_f16(a41, x1, vw, 4);
        a50 = vfmaq_laneq_f16(a50, x0, vw, 5);
        a51 = vfmaq_laneq_f16(a51, x1, vw, 5);
        a60 = vfmaq_laneq_f16(a60, x0, vw, 6);
        a61 = vfmaq_laneq_f16(a61, x1, vw, 6);
        a70 = vfmaq_laneq_f16(a70, x0, vw, 7);
        a71 = vfmaq_laneq_f16(a71, x1, vw, 7);
      }

      auto store_bo = [&](int bidx, float16x8_t v0, float16x8_t v1) {
        store_bo_f32(bidx, vcvt_f32_f16(vget_low_f16(v0)),
                     vcvt_f32_f16(vget_high_f16(v0)),
                     vcvt_f32_f16(vget_low_f16(v1)),
                     vcvt_f32_f16(vget_high_f16(v1)));
      };
      store_bo(bo + 0, a00, a01);
      store_bo(bo + 1, a10, a11);
      store_bo(bo + 2, a20, a21);
      store_bo(bo + 3, a30, a31);
      store_bo(bo + 4, a40, a41);
      store_bo(bo + 5, a50, a51);
      store_bo(bo + 6, a60, a61);
      store_bo(bo + 7, a70, a71);
    }
#endif
  }

  return nzCount;
}

static inline int expert_bottleneck_flat_inc_dense_f16_to_f32_simd(
    const float16_t *HOT_RESTRICT deltaRelu, uint64_t dirtyOcMask,
    const float16_t *HOT_RESTRICT wConvT, float *HOT_RESTRICT exPreAccum,
    float16_t *HOT_RESTRICT exPropRelu, uint16_t *HOT_RESTRICT nzIdx,
    float16_t *HOT_RESTRICT nzVal, int ebo) {
  const uint64_t halfDirtyOc[2] = {dirtyOcMask, dirtyOcMask};
  return expert_bottleneck_half_f16_to_f32_simd(
      deltaRelu, halfDirtyOc, wConvT, exPreAccum, exPropRelu, nzIdx, nzVal,
      ebo);
}

static inline int expert_bottleneck_flat_inc_sparse_f16_to_f32_simd(
    const float16_t *HOT_RESTRICT deltaRelu, uint64_t dirtyOcMask,
    const int *dirtySqIdx, int dirtySqCount,
    const float16_t *HOT_RESTRICT wConvT, float *HOT_RESTRICT exPreAccum,
    float16_t *HOT_RESTRICT exPropRelu, uint16_t *HOT_RESTRICT nzIdx,
    float16_t *HOT_RESTRICT nzVal, int ebo) {
  int dirtyIcs[64];
  int nDirtyIcs = 0;
  uint64_t m = dirtyOcMask;
  while (m) {
    dirtyIcs[nDirtyIcs++] = __builtin_ctzll(m);
    m &= (m - 1);
  }
  if (nDirtyIcs == 0 || dirtySqCount == 0)
    return 0;

  const float16_t kZero16 = static_cast<float16_t>(0.0f);
  const float16_t kPosDb = static_cast<float16_t>(kBottleneckDeadband);
  const float16_t kNegDb = static_cast<float16_t>(-kBottleneckDeadband);
  const float16x8_t vzero16 = vdupq_n_f16(kZero16);
  alignas(16) float16_t dBuf[NET_EXPERT_BOTTLENECK];
  int nzCount = 0;

  // Column-broadcast across [ebo]: zero gathering, zero repacking, zero hsums,
  // and skips channels whose delta is zero on this specific square.
  for (int k = 0; k < dirtySqCount; ++k) {
    const int sq = dirtySqIdx[k];
    if (ebo == 32) {
      float16x8_t d0 = vzero16, d1 = vzero16, d2 = vzero16, d3 = vzero16;
      for (int i = 0; i < nDirtyIcs; ++i) {
        const int ic = dirtyIcs[i];
        const float16_t dv = deltaRelu[(size_t)ic * 64 + sq];
        if (dv == kZero16)
          continue;
        const float16_t *w = &wConvT[(size_t)ic * 32];
        d0 = vfmaq_n_f16(d0, vld1q_f16(w + 0), dv);
        d1 = vfmaq_n_f16(d1, vld1q_f16(w + 8), dv);
        d2 = vfmaq_n_f16(d2, vld1q_f16(w + 16), dv);
        d3 = vfmaq_n_f16(d3, vld1q_f16(w + 24), dv);
      }
      vst1q_f16(dBuf + 0, d0);
      vst1q_f16(dBuf + 8, d1);
      vst1q_f16(dBuf + 16, d2);
      vst1q_f16(dBuf + 24, d3);
    } else if (ebo == 24) {
      float16x8_t d0 = vzero16, d1 = vzero16, d2 = vzero16;
      for (int i = 0; i < nDirtyIcs; ++i) {
        const int ic = dirtyIcs[i];
        const float16_t dv = deltaRelu[(size_t)ic * 64 + sq];
        if (dv == kZero16)
          continue;
        const float16_t *w = &wConvT[(size_t)ic * 24];
        d0 = vfmaq_n_f16(d0, vld1q_f16(w + 0), dv);
        d1 = vfmaq_n_f16(d1, vld1q_f16(w + 8), dv);
        d2 = vfmaq_n_f16(d2, vld1q_f16(w + 16), dv);
      }
      vst1q_f16(dBuf + 0, d0);
      vst1q_f16(dBuf + 8, d1);
      vst1q_f16(dBuf + 16, d2);
    } else {
      for (int bo = 0; bo < ebo; bo += 8)
        vst1q_f16(dBuf + bo, vzero16);
      for (int i = 0; i < nDirtyIcs; ++i) {
        const int ic = dirtyIcs[i];
        const float16_t dv = deltaRelu[(size_t)ic * 64 + sq];
        if (dv == kZero16)
          continue;
        const float16_t *w = &wConvT[(size_t)ic * ebo];
        for (int bo = 0; bo < ebo; bo += 8)
          vst1q_f16(dBuf + bo,
                    vfmaq_n_f16(vld1q_f16(dBuf + bo), vld1q_f16(w + bo), dv));
      }
    }

    for (int bo = 0; bo < ebo; ++bo) {
      const size_t idx = (size_t)bo * 64 + sq;
      const float new_pre = exPreAccum[idx] + static_cast<float>(dBuf[bo]);
      exPreAccum[idx] = new_pre;
      const float16_t new_r = static_cast<float16_t>(std::max(0.0f, new_pre));
      const float16_t prev_r = exPropRelu[idx];
      const float16_t dr = new_r - prev_r;
      if ((dr > kPosDb) || (dr < kNegDb) ||
          (new_r == kZero16 && prev_r != kZero16)) {
        exPropRelu[idx] = new_r;
        nzIdx[nzCount] = static_cast<uint16_t>(idx);
        nzVal[nzCount] = dr;
        ++nzCount;
      }
    }
  }
  return nzCount;
}

static inline void expert_hidden_accum_from_nz_fhm_simd(
    const float16_t *HOT_RESTRICT wHT, const uint16_t *nzIdx,
    const float16_t *nzVal, int nzCount, int eh, float *HOT_RESTRICT hacc) {
  int out = 0;
  for (; out + 64 <= eh; out += 64) {
    float32x4_t a0 = vld1q_f32(&hacc[out + 0]);
    float32x4_t a1 = vld1q_f32(&hacc[out + 4]);
    float32x4_t a2 = vld1q_f32(&hacc[out + 8]);
    float32x4_t a3 = vld1q_f32(&hacc[out + 12]);
    float32x4_t a4 = vld1q_f32(&hacc[out + 16]);
    float32x4_t a5 = vld1q_f32(&hacc[out + 20]);
    float32x4_t a6 = vld1q_f32(&hacc[out + 24]);
    float32x4_t a7 = vld1q_f32(&hacc[out + 28]);
    float32x4_t a8 = vld1q_f32(&hacc[out + 32]);
    float32x4_t a9 = vld1q_f32(&hacc[out + 36]);
    float32x4_t a10 = vld1q_f32(&hacc[out + 40]);
    float32x4_t a11 = vld1q_f32(&hacc[out + 44]);
    float32x4_t a12 = vld1q_f32(&hacc[out + 48]);
    float32x4_t a13 = vld1q_f32(&hacc[out + 52]);
    float32x4_t a14 = vld1q_f32(&hacc[out + 56]);
    float32x4_t a15 = vld1q_f32(&hacc[out + 60]);

    int k = 0;
    for (; k + 4 <= nzCount; k += 4) {
      if (k + 8 < nzCount) {
        __builtin_prefetch(&wHT[(size_t)nzIdx[k + 4] * eh + out]);
        __builtin_prefetch(&wHT[(size_t)nzIdx[k + 5] * eh + out]);
        __builtin_prefetch(&wHT[(size_t)nzIdx[k + 6] * eh + out]);
        __builtin_prefetch(&wHT[(size_t)nzIdx[k + 7] * eh + out]);
      }
      const float16x4_t vd = vld1_f16(&nzVal[k]);
      const float16_t *w0 = &wHT[(size_t)nzIdx[k + 0] * eh + out];
      const float16_t *w1 = &wHT[(size_t)nzIdx[k + 1] * eh + out];
      const float16_t *w2 = &wHT[(size_t)nzIdx[k + 2] * eh + out];
      const float16_t *w3 = &wHT[(size_t)nzIdx[k + 3] * eh + out];

      auto accum_row = [&](const float16_t *wp, auto laneTag) {
        constexpr int lane = decltype(laneTag)::value;
        const float16x8_t v0 = vld1q_f16(wp + 0);
        const float16x8_t v1 = vld1q_f16(wp + 8);
        const float16x8_t v2 = vld1q_f16(wp + 16);
        const float16x8_t v3 = vld1q_f16(wp + 24);
        a0 = vfmlalq_lane_low_f16(a0, v0, vd, lane);
        a1 = vfmlalq_lane_high_f16(a1, v0, vd, lane);
        a2 = vfmlalq_lane_low_f16(a2, v1, vd, lane);
        a3 = vfmlalq_lane_high_f16(a3, v1, vd, lane);
        a4 = vfmlalq_lane_low_f16(a4, v2, vd, lane);
        a5 = vfmlalq_lane_high_f16(a5, v2, vd, lane);
        a6 = vfmlalq_lane_low_f16(a6, v3, vd, lane);
        a7 = vfmlalq_lane_high_f16(a7, v3, vd, lane);
        const float16x8_t v4 = vld1q_f16(wp + 32);
        const float16x8_t v5 = vld1q_f16(wp + 40);
        const float16x8_t v6 = vld1q_f16(wp + 48);
        const float16x8_t v7 = vld1q_f16(wp + 56);
        a8 = vfmlalq_lane_low_f16(a8, v4, vd, lane);
        a9 = vfmlalq_lane_high_f16(a9, v4, vd, lane);
        a10 = vfmlalq_lane_low_f16(a10, v5, vd, lane);
        a11 = vfmlalq_lane_high_f16(a11, v5, vd, lane);
        a12 = vfmlalq_lane_low_f16(a12, v6, vd, lane);
        a13 = vfmlalq_lane_high_f16(a13, v6, vd, lane);
        a14 = vfmlalq_lane_low_f16(a14, v7, vd, lane);
        a15 = vfmlalq_lane_high_f16(a15, v7, vd, lane);
      };
      accum_row(w0, std::integral_constant<int, 0>{});
      accum_row(w1, std::integral_constant<int, 1>{});
      accum_row(w2, std::integral_constant<int, 2>{});
      accum_row(w3, std::integral_constant<int, 3>{});
    }
    for (; k < nzCount; ++k) {
      const float16x8_t vd = vdupq_n_f16(nzVal[k]);
      const float16_t *wp = &wHT[(size_t)nzIdx[k] * eh + out];
      const float16x8_t v0 = vld1q_f16(wp + 0);
      const float16x8_t v1 = vld1q_f16(wp + 8);
      const float16x8_t v2 = vld1q_f16(wp + 16);
      const float16x8_t v3 = vld1q_f16(wp + 24);
      const float16x8_t v4 = vld1q_f16(wp + 32);
      const float16x8_t v5 = vld1q_f16(wp + 40);
      const float16x8_t v6 = vld1q_f16(wp + 48);
      const float16x8_t v7 = vld1q_f16(wp + 56);
      a0 = vfmlalq_low_f16(a0, v0, vd);
      a1 = vfmlalq_high_f16(a1, v0, vd);
      a2 = vfmlalq_low_f16(a2, v1, vd);
      a3 = vfmlalq_high_f16(a3, v1, vd);
      a4 = vfmlalq_low_f16(a4, v2, vd);
      a5 = vfmlalq_high_f16(a5, v2, vd);
      a6 = vfmlalq_low_f16(a6, v3, vd);
      a7 = vfmlalq_high_f16(a7, v3, vd);
      a8 = vfmlalq_low_f16(a8, v4, vd);
      a9 = vfmlalq_high_f16(a9, v4, vd);
      a10 = vfmlalq_low_f16(a10, v5, vd);
      a11 = vfmlalq_high_f16(a11, v5, vd);
      a12 = vfmlalq_low_f16(a12, v6, vd);
      a13 = vfmlalq_high_f16(a13, v6, vd);
      a14 = vfmlalq_low_f16(a14, v7, vd);
      a15 = vfmlalq_high_f16(a15, v7, vd);
    }

    vst1q_f32(&hacc[out + 0], a0);
    vst1q_f32(&hacc[out + 4], a1);
    vst1q_f32(&hacc[out + 8], a2);
    vst1q_f32(&hacc[out + 12], a3);
    vst1q_f32(&hacc[out + 16], a4);
    vst1q_f32(&hacc[out + 20], a5);
    vst1q_f32(&hacc[out + 24], a6);
    vst1q_f32(&hacc[out + 28], a7);
    vst1q_f32(&hacc[out + 32], a8);
    vst1q_f32(&hacc[out + 36], a9);
    vst1q_f32(&hacc[out + 40], a10);
    vst1q_f32(&hacc[out + 44], a11);
    vst1q_f32(&hacc[out + 48], a12);
    vst1q_f32(&hacc[out + 52], a13);
    vst1q_f32(&hacc[out + 56], a14);
    vst1q_f32(&hacc[out + 60], a15);
  }
  for (; out < eh; out += 8) {
    float32x4_t a0 = vld1q_f32(&hacc[out + 0]);
    float32x4_t a1 = vld1q_f32(&hacc[out + 4]);
    for (int k = 0; k < nzCount; ++k) {
      const float16x8_t vd0 = vdupq_n_f16(nzVal[k]);
      const float16x8_t vw0 = vld1q_f16(&wHT[(size_t)nzIdx[k] * eh + out]);
      a0 = vfmlalq_low_f16(a0, vw0, vd0);
      a1 = vfmlalq_high_f16(a1, vw0, vd0);
    }
    vst1q_f32(&hacc[out + 0], a0);
    vst1q_f32(&hacc[out + 4], a1);
  }
}

static inline void rebuild_compact_expert_f16_f32acc(
    const SharedMoEWeights &shared, const PackedWeightsF16 &pw,
    MoECompactStateF16F32Acc &st, MoECompactScratchF16 &sc, int e) {
  const auto &fex = shared.experts[(size_t)e];
  const auto &ex = pw.experts[(size_t)e];
  const int nzCount = expert_bottleneck_flat_rebuild_f16_to_f32_simd(
      st.mixerReluCache.data(), ex.wConvT.data(), fex.bConv.data(),
      st.exPreAccum[(size_t)e].data(), st.exPropRelu[(size_t)e].data(),
      sc.nzIdx.data(), sc.nzVal.data(), NET_MIXER_OUT, shared.ebo);
  std::memcpy(st.hiddenAcc[(size_t)e].data(), fex.bH.data(),
              sizeof(float) * NET_EXPERT_HIDDEN);
  if (nzCount > 0) {
    expert_hidden_accum_from_nz_fhm_simd(
        ex.wHT.data(), sc.nzIdx.data(), sc.nzVal.data(), nzCount,
        NET_EXPERT_HIDDEN, st.hiddenAcc[(size_t)e].data());
  }
  st.exValid[(size_t)e] = 1;
}

static inline void full_rebuild_f16_f32acc(
    const SharedMoEWeights &shared, const PackedWeightsF16 &pw,
    MoECompactStateF16F32Acc &st, MoECompactScratchF16 &sc,
    const CompactFactorizedInput &inp, const int *active_experts,
    int active_count, BranchOutputCacheF16 *branchCache = nullptr) {
  constexpr int bd = NET_BRANCH_DIM;
  constexpr int nf = NET_MIXER_OUT;
  constexpr int nBypass = NET_BYPASS;

  const float16_t *planes[12 * bd + nBypass];
  const float16_t *wRows[12 * bd + nBypass];
  int numPlanes = 0;

  for (int b = 0; b < 12; ++b) {
    float16_t *bout = &st.branchCache[(size_t)b * bd * 64];
    const int ic = shared.branches[(size_t)b].l0.ic;
    if (branchCache) {
      const uint64_t h =
          BranchOutputCache::hash_branch_bits(inp.branchBits[b], ic);
      if (const float16_t *hit =
              branchCache->lookup(b, inp.branchBits[b], ic, h)) {
        std::memcpy(bout, hit, (size_t)bd * 64 * sizeof(float16_t));
      } else {
        branch_forward_f16(pw.branches[(size_t)b], inp.branchBits[b], sc, bout);
        branchCache->store(b, inp.branchBits[b], ic, h, bout);
      }
    } else {
      branch_forward_f16(pw.branches[(size_t)b], inp.branchBits[b], sc, bout);
    }

    const float16x8_t vzero = vdupq_n_f16(static_cast<float16_t>(0.0f));
    for (int c = 0; c < bd; ++c) {
      const float16_t *bp = &bout[(size_t)c * 64];
      float16x8_t vmax = vzero;
      for (int sq = 0; sq < 64; sq += 8)
        vmax = vmaxq_f16(vmax, vld1q_f16(bp + sq));
      if (vmaxvq_f16(vmax) > static_cast<float16_t>(0.0f)) {
        planes[numPlanes] = bp;
        wRows[numPlanes] = &pw.mixerWBrCol[((size_t)b * bd + c) * nf];
        ++numPlanes;
      }
    }
  }

  planes[numPlanes] = pw.king_dist_plane(inp.chebIdx, inp.usKingSq);
  wRows[numPlanes] = &pw.mixerWBpFolded[(size_t)0 * nf];
  ++numPlanes;

  planes[numPlanes] = pw.king_dist_plane(inp.chebIdx, inp.themKingSq);
  wRows[numPlanes] = &pw.mixerWBpFolded[(size_t)1 * nf];
  ++numPlanes;

  for (int bp = 2; bp < nBypass; ++bp) {
    if (bp == FactorizedFeatureExtractor::OPEN_LINES_MAP)
      continue;
    if (inp.bypassBits[bp] != 0ULL) {
      float16_t *dst = &sc.bypassPlanes[(size_t)bp * 64];
      unpack_bitboard_to_f16(inp.bypassBits[bp], dst);
      planes[numPlanes] = dst;
      wRows[numPlanes] = &pw.mixerWBpFolded[(size_t)bp * nf];
      ++numPlanes;
    }
  }

  const bool globalsInHead =
      (shared.globalInjectMode == GlobalInjectMode::ExpertHidden);
  if (!globalsInHead) {
    compute_global_projs_simd(shared.globalB.data(), pw.globalWT.data(),
                              inp.global, st.oldGproj.data());
    std::memcpy(st.oldGlobalV.data(), inp.global, sizeof(float) * NET_GLOBALS);
  }

  mixer_full_accum_relu_f16_to_f32_simd(
      shared.mixerB.data(), globalsInHead ? kZeroMixerGproj : st.oldGproj.data(),
      planes, wRows, numPlanes, nf, st.mixerLinearAccum.data(),
      st.mixerReluCache.data());

  st.exValid.fill(0);
  for (int i = 0; i < active_count; ++i)
    rebuild_compact_expert_f16_f32acc(shared, pw, st, sc, active_experts[i]);

  st.prevInput = inp;
  st.evalsSinceFull = 0;
  st.valid = true;
}

static inline void update_incremental_f16_f32acc(
    const SharedMoEWeights &shared, const PackedWeightsF16 &pw,
    MoECompactStateF16F32Acc &st, MoECompactScratchF16 &sc,
    const CompactFactorizedInput &cur, const int *dirty_branches,
    int dirty_count, const int *active_experts, int active_count,
    BranchOutputCacheF16 *branchCache = nullptr) {
  constexpr int bd = NET_BRANCH_DIM;
  constexpr int nf = NET_MIXER_OUT;
  constexpr int nBypass = NET_BYPASS;

  if (!st.valid) {
    full_rebuild_f16_f32acc(shared, pw, st, sc, cur, active_experts,
                            active_count, branchCache);
    return;
  }

  const bool globalsInHead =
      (shared.globalInjectMode == GlobalInjectMode::ExpertHidden);
  if (dirty_count == 0 && cur.usKingSq == st.prevInput.usKingSq &&
      cur.themKingSq == st.prevInput.themKingSq &&
      cur.chebIdx == st.prevInput.chebIdx &&
      std::memcmp(cur.bypassBits, st.prevInput.bypassBits,
                  sizeof(cur.bypassBits)) == 0 &&
      (globalsInHead || std::memcmp(cur.global, st.oldGlobalV.data(),
                                    sizeof(float) * NET_GLOBALS) == 0)) {
    st.prevInput = cur;
    for (int i = 0; i < active_count; ++i) {
      const int e = active_experts[i];
      if (!st.exValid[(size_t)e])
        rebuild_compact_expert_f16_f32acc(shared, pw, st, sc, e);
    }
    return;
  }

  const float16_t *planes[12 * bd + nBypass];
  const float16_t *wRows[12 * bd + nBypass];
  uint8_t planeHalfMasks[12 * bd + nBypass];
  int numActivePlanes = 0;
  uint8_t dirty_quad_mask = 0;

  for (int i = 0; i < dirty_count; ++i) {
    const int b = dirty_branches[i];
    const int ic = shared.branches[(size_t)b].l0.ic;
    const float16_t *newB = nullptr;
    if (branchCache) {
      const uint64_t h =
          BranchOutputCache::hash_branch_bits(cur.branchBits[b], ic);
      newB = branchCache->lookup(b, cur.branchBits[b], ic, h);
      if (!newB) {
        float16_t *slotOut =
            branchCache->allocate_slot(b, cur.branchBits[b], ic, h);
        branch_forward_f16(pw.branches[(size_t)b], cur.branchBits[b], sc,
                           slotOut);
        newB = slotOut;
      }
    } else {
      float16_t *scratchB = sc.newBranch.data();
      branch_forward_f16(pw.branches[(size_t)b], cur.branchBits[b], sc,
                         scratchB);
      newB = scratchB;
    }

    float16_t *oldB = &st.branchCache[(size_t)b * bd * 64];
    float16_t *deltaB = &sc.branchDeltas[(size_t)i * bd * 64];
    for (int c = 0; c < bd; ++c) {
      const float16_t *np = &newB[(size_t)c * 64];
      float16_t *op = &oldB[(size_t)c * 64];
      float16_t *dp = &deltaB[(size_t)c * 64];
      uint8_t chQuadMask = 0;
      for (int q = 0; q < 4; ++q) {
        const int sq = q * 16;
        const float16x8_t n0 = vld1q_f16(np + sq + 0);
        const float16x8_t n1 = vld1q_f16(np + sq + 8);
        const float16x8_t o0 = vld1q_f16(op + sq + 0);
        const float16x8_t o1 = vld1q_f16(op + sq + 8);
        vst1q_f16(op + sq + 0, n0);
        vst1q_f16(op + sq + 8, n1);
        vst1q_f16(dp + sq + 0, vsubq_f16(n0, o0));
        vst1q_f16(dp + sq + 8, vsubq_f16(n1, o1));
        const uint32x4_t eq = vreinterpretq_u32_u16(
            vandq_u16(vceqq_f16(n0, o0), vceqq_f16(n1, o1)));
        chQuadMask |=
            static_cast<uint8_t>((vminvq_u32(eq) != 0xFFFFFFFFu) << q);
      }
      if (chQuadMask != 0) {
        dirty_quad_mask |= chQuadMask;
        planes[numActivePlanes] = dp;
        wRows[numActivePlanes] = &pw.mixerWBrCol[((size_t)b * bd + c) * nf];
        planeHalfMasks[numActivePlanes] = static_cast<uint8_t>(
            ((chQuadMask & 0x3u) ? 1u : 0u) | ((chQuadMask & 0xCu) ? 2u : 0u));
        ++numActivePlanes;
      }
    }
  }

  for (int bp = 0; bp < 2; ++bp) {
    const uint8_t curSq = (bp == 0) ? cur.usKingSq : cur.themKingSq;
    const uint8_t prevSq =
        (bp == 0) ? st.prevInput.usKingSq : st.prevInput.themKingSq;
    if (curSq != prevSq || cur.chebIdx != st.prevInput.chebIdx) {
      const float16_t *cp = pw.king_dist_plane(cur.chebIdx, curSq);
      const float16_t *pp = pw.king_dist_plane(st.prevInput.chebIdx, prevSq);
      float16_t *dp = &sc.bypassPlanes[(size_t)bp * 64];
      uint8_t chQuadMask = 0;
      for (int q = 0; q < 4; ++q) {
        const int sq = q * 16;
        const float16x8_t c0 = vld1q_f16(cp + sq + 0);
        const float16x8_t c1 = vld1q_f16(cp + sq + 8);
        const float16x8_t p0 = vld1q_f16(pp + sq + 0);
        const float16x8_t p1 = vld1q_f16(pp + sq + 8);
        vst1q_f16(dp + sq + 0, vsubq_f16(c0, p0));
        vst1q_f16(dp + sq + 8, vsubq_f16(c1, p1));
        const uint32x4_t eq = vreinterpretq_u32_u16(
            vandq_u16(vceqq_f16(c0, p0), vceqq_f16(c1, p1)));
        chQuadMask |=
            static_cast<uint8_t>((vminvq_u32(eq) != 0xFFFFFFFFu) << q);
      }
      if (chQuadMask != 0) {
        dirty_quad_mask |= chQuadMask;
        planes[numActivePlanes] = dp;
        wRows[numActivePlanes] = &pw.mixerWBpFolded[(size_t)bp * nf];
        planeHalfMasks[numActivePlanes] = static_cast<uint8_t>(
            ((chQuadMask & 0x3u) ? 1u : 0u) | ((chQuadMask & 0xCu) ? 2u : 0u));
        ++numActivePlanes;
      }
    }
  }

  for (int bp = 2; bp < nBypass; ++bp) {
    if (bp == FactorizedFeatureExtractor::OPEN_LINES_MAP)
      continue;
    const uint64_t diff = cur.bypassBits[bp] ^ st.prevInput.bypassBits[bp];
    if (diff != 0ULL) {
      const uint8_t qMask = quad_mask_from_u64(diff);
      dirty_quad_mask |= qMask;
      float16_t *dp = &sc.bypassPlanes[(size_t)bp * 64];
      unpack_bitboard_delta_f16(cur.bypassBits[bp], st.prevInput.bypassBits[bp],
                                dp);
      planes[numActivePlanes] = dp;
      wRows[numActivePlanes] = &pw.mixerWBpFolded[(size_t)bp * nf];
      planeHalfMasks[numActivePlanes] = static_cast<uint8_t>(
          ((qMask & 0x3u) ? 1u : 0u) | ((qMask & 0xCu) ? 2u : 0u));
      ++numActivePlanes;
    }
  }

  if (numActivePlanes > 0) {
    mixer_accum_planes_half_f16_to_f32_simd(st.mixerLinearAccum.data(), planes,
                                            wRows, planeHalfMasks,
                                            numActivePlanes, nf);
  }

  uint64_t dirty_oc_mask = 0ULL;
  uint64_t delta_sq_mask = 0ULL;
  uint64_t halfDirtyOc[2]{};
  if (globalsInHead) {
    if (dirty_quad_mask == 0) {
      st.prevInput = cur;
      for (int i = 0; i < active_count; ++i) {
        const int e = active_experts[i];
        if (!st.exValid[(size_t)e])
          rebuild_compact_expert_f16_f32acc(shared, pw, st, sc, e);
      }
      return;
    }
    for (int oc = 0; oc < nf; ++oc) {
      const uint64_t chDeltaSq = mixer_relu_dense_channel_f16_from_f32_simd(
          &st.mixerLinearAccum[(size_t)oc * 64], 0.0f,
          &st.mixerReluCache[(size_t)oc * 64], &sc.deltaRelu[(size_t)oc * 64],
          dirty_quad_mask);
      if (chDeltaSq != 0ULL) {
        const uint64_t ocBit = (1ULL << oc);
        dirty_oc_mask |= ocBit;
        delta_sq_mask |= chDeltaSq;
        if (chDeltaSq & 0xFFFFFFFFULL)
          halfDirtyOc[0] |= ocBit;
        if (chDeltaSq >> 32)
          halfDirtyOc[1] |= ocBit;
      }
    }
  } else {
    const bool rawGlobalsMatch = (std::memcmp(cur.global, st.oldGlobalV.data(),
                                              sizeof(float) * NET_GLOBALS) == 0);
    if (!rawGlobalsMatch) {
      compute_global_projs_simd(shared.globalB.data(), pw.globalWT.data(),
                                cur.global, sc.newGproj.data());
    }

    for (int oc = 0; oc < nf; ++oc) {
      const bool gChanged =
          !rawGlobalsMatch &&
          (std::abs(sc.newGproj[(size_t)oc] - st.oldGproj[(size_t)oc]) >
           kGlobalProjDeadband);
      if (!gChanged && dirty_quad_mask == 0) {
        continue;
      }
      const float gb =
          gChanged ? sc.newGproj[(size_t)oc] : st.oldGproj[(size_t)oc];
      if (gChanged) {
        st.oldGproj[(size_t)oc] = gb;
      }
      const uint64_t chDeltaSq = mixer_relu_dense_channel_f16_from_f32_simd(
          &st.mixerLinearAccum[(size_t)oc * 64], gb,
          &st.mixerReluCache[(size_t)oc * 64], &sc.deltaRelu[(size_t)oc * 64],
          gChanged ? uint8_t{0xFu} : dirty_quad_mask);
      if (chDeltaSq != 0ULL) {
        const uint64_t ocBit = (1ULL << oc);
        dirty_oc_mask |= ocBit;
        delta_sq_mask |= chDeltaSq;
        if (chDeltaSq & 0xFFFFFFFFULL)
          halfDirtyOc[0] |= ocBit;
        if (chDeltaSq >> 32)
          halfDirtyOc[1] |= ocBit;
      }
    }

    if (!rawGlobalsMatch) {
      std::memcpy(st.oldGlobalV.data(), cur.global, sizeof(float) * NET_GLOBALS);
    }
  }
  st.prevInput = cur;

  if (dirty_oc_mask == 0ULL || delta_sq_mask == 0ULL) {
    for (int i = 0; i < active_count; ++i) {
      const int e = active_experts[i];
      if (!st.exValid[(size_t)e])
        rebuild_compact_expert_f16_f32acc(shared, pw, st, sc, e);
    }
    return;
  }

  const int dirtySqCount = __builtin_popcountll(delta_sq_mask);
  const bool dense_dirty = (dirtySqCount >= kDenseDirtySqThreshold);
  int dirtySqIdx[32];
  if (!dense_dirty) {
    uint64_t work = delta_sq_mask;
    int idxCount = 0;
    while (work) {
      dirtySqIdx[idxCount++] = __builtin_ctzll(work);
      work &= (work - 1);
    }
  }

  std::array<uint8_t, NET_EXPERTS> newValid{};
  for (int i = 0; i < active_count; ++i) {
    const int e = active_experts[i];
    if (!st.exValid[(size_t)e]) {
      rebuild_compact_expert_f16_f32acc(shared, pw, st, sc, e);
      newValid[(size_t)e] = 1;
      continue;
    }
    const auto &ex = pw.experts[(size_t)e];
    int nzCount = 0;
    if (dense_dirty) {
      nzCount = expert_bottleneck_half_f16_to_f32_simd(
          sc.deltaRelu.data(), halfDirtyOc, ex.wConvT.data(),
          st.exPreAccum[(size_t)e].data(), st.exPropRelu[(size_t)e].data(),
          sc.nzIdx.data(), sc.nzVal.data(), shared.ebo);
    } else {
      nzCount = expert_bottleneck_flat_inc_sparse_f16_to_f32_simd(
          sc.deltaRelu.data(), dirty_oc_mask, dirtySqIdx, dirtySqCount,
          ex.wConvT.data(), st.exPreAccum[(size_t)e].data(),
          st.exPropRelu[(size_t)e].data(), sc.nzIdx.data(), sc.nzVal.data(),
          shared.ebo);
    }
    if (nzCount > 0) {
      expert_hidden_accum_from_nz_fhm_simd(
          ex.wHT.data(), sc.nzIdx.data(), sc.nzVal.data(), nzCount,
          NET_EXPERT_HIDDEN, st.hiddenAcc[(size_t)e].data());
    }
    newValid[(size_t)e] = 1;
  }
  st.exValid = newValid;
}

static inline void run_expert_head_f16_fhm_simd(
    const float *HOT_RESTRICT hacc, const float16_t *HOT_RESTRICT wH2T,
    const float *HOT_RESTRICT bH2, const float *HOT_RESTRICT wWdl,
    const float *HOT_RESTRICT bWdl, int eh, float out_wdl[3]) {
  uint8_t nzIdx[kMaxExpertHidden];
  alignas(16) float16_t nzVal[kMaxExpertHidden];
  int nzCount = 0;
  const float32x4_t vzero = vdupq_n_f32(0.0f);
  const uint32x4_t kMask4 = {1u, 2u, 4u, 8u};
  for (int h = 0; h < eh; h += 4) {
    const float32x4_t v = vld1q_f32(&hacc[h]);
    uint32_t m = vaddvq_u32(vandq_u32(vcgtq_f32(v, vzero), kMask4));
    if (m) {
      alignas(16) float buf[4];
      vst1q_f32(buf, v);
      while (m) {
        const int lane = __builtin_ctz(m);
        m &= (m - 1u);
        nzIdx[nzCount] = static_cast<uint8_t>(h + lane);
        nzVal[nzCount] = static_cast<float16_t>(buf[lane]);
        ++nzCount;
      }
    }
  }

  float32x4_t a0 = vld1q_f32(&bH2[0]);
  float32x4_t a1 = vld1q_f32(&bH2[4]);
  float32x4_t a2 = vld1q_f32(&bH2[8]);
  float32x4_t a3 = vld1q_f32(&bH2[12]);
  float32x4_t a4 = vld1q_f32(&bH2[16]);
  float32x4_t a5 = vld1q_f32(&bH2[20]);
  float32x4_t a6 = vld1q_f32(&bH2[24]);
  float32x4_t a7 = vld1q_f32(&bH2[28]);
  float32x4_t a8 = vld1q_f32(&bH2[32]);
  float32x4_t a9 = vld1q_f32(&bH2[36]);
  float32x4_t a10 = vld1q_f32(&bH2[40]);
  float32x4_t a11 = vld1q_f32(&bH2[44]);
  float32x4_t a12 = vld1q_f32(&bH2[48]);
  float32x4_t a13 = vld1q_f32(&bH2[52]);
  float32x4_t a14 = vld1q_f32(&bH2[56]);
  float32x4_t a15 = vld1q_f32(&bH2[60]);

  auto accum_row = [&](const float16_t *wp, float16x4_t vd, auto laneTag) {
    constexpr int lane = decltype(laneTag)::value;
    const float16x8_t v0 = vld1q_f16(wp + 0);
    const float16x8_t v1 = vld1q_f16(wp + 8);
    const float16x8_t v2 = vld1q_f16(wp + 16);
    const float16x8_t v3 = vld1q_f16(wp + 24);
    const float16x8_t v4 = vld1q_f16(wp + 32);
    const float16x8_t v5 = vld1q_f16(wp + 40);
    const float16x8_t v6 = vld1q_f16(wp + 48);
    const float16x8_t v7 = vld1q_f16(wp + 56);
    a0 = vfmlalq_lane_low_f16(a0, v0, vd, lane);
    a1 = vfmlalq_lane_high_f16(a1, v0, vd, lane);
    a2 = vfmlalq_lane_low_f16(a2, v1, vd, lane);
    a3 = vfmlalq_lane_high_f16(a3, v1, vd, lane);
    a4 = vfmlalq_lane_low_f16(a4, v2, vd, lane);
    a5 = vfmlalq_lane_high_f16(a5, v2, vd, lane);
    a6 = vfmlalq_lane_low_f16(a6, v3, vd, lane);
    a7 = vfmlalq_lane_high_f16(a7, v3, vd, lane);
    a8 = vfmlalq_lane_low_f16(a8, v4, vd, lane);
    a9 = vfmlalq_lane_high_f16(a9, v4, vd, lane);
    a10 = vfmlalq_lane_low_f16(a10, v5, vd, lane);
    a11 = vfmlalq_lane_high_f16(a11, v5, vd, lane);
    a12 = vfmlalq_lane_low_f16(a12, v6, vd, lane);
    a13 = vfmlalq_lane_high_f16(a13, v6, vd, lane);
    a14 = vfmlalq_lane_low_f16(a14, v7, vd, lane);
    a15 = vfmlalq_lane_high_f16(a15, v7, vd, lane);
  };

  int k = 0;
  for (; k + 4 <= nzCount; k += 4) {
    if (k + 8 < nzCount) {
      __builtin_prefetch(&wH2T[(size_t)nzIdx[k + 4] * 64]);
      __builtin_prefetch(&wH2T[(size_t)nzIdx[k + 5] * 64]);
      __builtin_prefetch(&wH2T[(size_t)nzIdx[k + 6] * 64]);
      __builtin_prefetch(&wH2T[(size_t)nzIdx[k + 7] * 64]);
    }
    const float16x4_t vd = vld1_f16(&nzVal[k]);
    accum_row(&wH2T[(size_t)nzIdx[k + 0] * 64], vd,
              std::integral_constant<int, 0>{});
    accum_row(&wH2T[(size_t)nzIdx[k + 1] * 64], vd,
              std::integral_constant<int, 1>{});
    accum_row(&wH2T[(size_t)nzIdx[k + 2] * 64], vd,
              std::integral_constant<int, 2>{});
    accum_row(&wH2T[(size_t)nzIdx[k + 3] * 64], vd,
              std::integral_constant<int, 3>{});
  }
  for (; k < nzCount; ++k) {
    const float16x4_t vd = vdup_n_f16(nzVal[k]);
    accum_row(&wH2T[(size_t)nzIdx[k] * 64], vd,
              std::integral_constant<int, 0>{});
  }

  const float *w0 = &wWdl[0];
  const float *w1 = &wWdl[64];
  const float *w2 = &wWdl[128];
  float32x4_t o0 = vzero, o1 = vzero, o2 = vzero;
  auto acc_wdl = [&](float32x4_t reg, int idx) {
    const float32x4_t hv = vmaxq_f32(vzero, reg);
    o0 = vfmaq_f32(o0, hv, vld1q_f32(&w0[idx]));
    o1 = vfmaq_f32(o1, hv, vld1q_f32(&w1[idx]));
    o2 = vfmaq_f32(o2, hv, vld1q_f32(&w2[idx]));
  };
  acc_wdl(a0, 0);
  acc_wdl(a1, 4);
  acc_wdl(a2, 8);
  acc_wdl(a3, 12);
  acc_wdl(a4, 16);
  acc_wdl(a5, 20);
  acc_wdl(a6, 24);
  acc_wdl(a7, 28);
  acc_wdl(a8, 32);
  acc_wdl(a9, 36);
  acc_wdl(a10, 40);
  acc_wdl(a11, 44);
  acc_wdl(a12, 48);
  acc_wdl(a13, 52);
  acc_wdl(a14, 56);
  acc_wdl(a15, 60);

  float wdl_logits[3] = {
      bWdl[0] + vaddvq_f32(o0),
      bWdl[1] + vaddvq_f32(o1),
      bWdl[2] + vaddvq_f32(o2),
  };
  const float mx =
      std::max(wdl_logits[0], std::max(wdl_logits[1], wdl_logits[2]));
  float s = 0.0f;
  float wdl_prob[3];
  for (int o = 0; o < 3; ++o) {
    wdl_prob[o] = std::exp(wdl_logits[o] - mx);
    s += wdl_prob[o];
  }
  if (std::isfinite(s) && s > 1e-20f) {
    const float inv = 1.0f / s;
    for (float &p : wdl_prob)
      p *= inv;
    out_wdl[0] = wdl_prob[0];
    out_wdl[1] = wdl_prob[1];
    out_wdl[2] = wdl_prob[2];
  } else {
    out_wdl[0] = 0.25f;
    out_wdl[1] = 0.50f;
    out_wdl[2] = 0.25f;
  }
}

static inline void
run_active_expert_f16_f32acc(const SharedMoEWeights &shared,
                             const PackedWeightsF16 &pw,
                             const MoECompactStateF16F32Acc &st, int e,
                             float out_wdl[3],
                             const float *curGlobal = nullptr) {
  const auto &ex = shared.experts[(size_t)e];
  const float *hIn = st.hiddenAcc[(size_t)e].data();
  alignas(64) float hWithGlobal[NET_EXPERT_HIDDEN];
  if (shared.globalInjectMode == GlobalInjectMode::ExpertHidden) {
    add_expert_global_proj_simd(hIn, pw.exWGlobalT[(size_t)e].data(),
                                curGlobal, hWithGlobal);
    hIn = hWithGlobal;
  }
  if (ex.eh2 == 64) {
    run_expert_head_f16_fhm_simd(
        hIn, pw.experts[(size_t)e].wH2T.data(),
        ex.bH2.data(), ex.wWdl.data(), ex.bWdl.data(), NET_EXPERT_HIDDEN,
        out_wdl);
  } else {
    run_expert_head_simd(hIn, ex.wWdl.data(),
                         ex.bWdl.data(), NET_EXPERT_HIDDEN, out_wdl,
                         ex.wH2.data(), ex.bH2.data(), ex.eh2);
  }
}

static inline void
run_top2_experts_f16_f32acc(const SharedMoEWeights &shared,
                            const PackedWeightsF16 &pw,
                            const MoECompactStateF16F32Acc &st, int e0, int e1,
                            float w0, float w1, float out_wdl[3],
                            const float *curGlobal = nullptr) {
  float wdl0[3], wdl1[3];
  run_active_expert_f16_f32acc(shared, pw, st, e0, wdl0, curGlobal);
  run_active_expert_f16_f32acc(shared, pw, st, e1, wdl1, curGlobal);
  for (int o = 0; o < 3; ++o)
    out_wdl[o] = w0 * wdl0[o] + w1 * wdl1[o];
}
#endif // IO_CHESS_HAS_NEON_FP16

/**
 * @struct MoEDoubleAccumulator
 * @brief Thread-local state for incremental, lightning-fast neural network
 * inference.
 *
 * The double accumulator pattern avoids running the full neural network on
 * every position. Instead, it maintains a base state (`base_` variables)
 * corresponding to the parent position. When a move is played, it identifies
 * which feature branches changed (e.g. only a Knight moved) and calculates the
 * difference (`dirty_branches`). It then propagates only these differences
 * through the mixer and into the active expert networks.
 *
 * The `update_incremental()` function achieves <1 μs latency by leveraging this
 * delta propagation.
 */
struct MoEDoubleAccumulator {
  int branchConvLayers = 3;
  int nThreads = 1;
  int minParallelDirtyHeads = 4;
  int minParallelActiveExperts = 3;
  int denseDirtySqThreshold = 16;
  ExpertPoolMode expertPoolMode = ExpertPoolMode::Pool2x2Avg;
  bool routeSlowGlobals = false;
  static constexpr int bd = NET_BRANCH_DIM;
  static constexpr int nf = NET_MIXER_OUT;
  static constexpr int nBypass = NET_BYPASS;
  static constexpr int nGlobals = NET_GLOBALS;
  static constexpr int nExperts = NET_EXPERTS;
  static constexpr int eh = NET_EXPERT_HIDDEN;
  int branchMid = NET_BRANCH_DIM;
  int ebo = NET_EXPERT_BOTTLENECK;
  int eh2 = 0;
  GlobalInjectMode globalInjectMode = GlobalInjectMode::Mixer;

  const SharedMoEWeights *weights = nullptr;
  std::shared_ptr<SharedMoEWeights> ownedWeights{};

  std::unique_ptr<PersistentThreadPool> threadPool;

  // Persistent caches for incremental path.
  alignas(64) std::array<float, (size_t)12 * kMaxBranchDim * 64> branchCache{};
  alignas(64) std::array<float, (size_t)kMaxMixerOut * 64> mixerLinearAccum{};
  alignas(64) std::array<float, (size_t)kMaxMixerOut * 64> mixerReluCache{};

  alignas(64) std::array<std::array<float, (size_t)kMaxExpertBottleneck * 64>,
                         kMaxExperts> exPreAccum{};
  alignas(64) std::array<std::array<float, (size_t)kMaxExpertBottleneck * 64>,
                         kMaxExperts> exReluCache{};
  std::array<uint8_t, kMaxExperts> exValid{};
  alignas(64)
      std::array<std::array<float, kMaxExpertHidden>, kMaxExperts> hiddenAcc{};
  alignas(64) std::array<std::array<float, kMaxExpertBottleneck>,
                         kMaxExperts> exGapCache{};
  alignas(64) std::array<
      std::array<float, (size_t)kMaxExpertBottleneck * kPool2x2Regions>,
      kMaxExperts> exPool16Cache{};
  alignas(64) std::array<float, kMaxGlobals> oldGlobalV{};
  alignas(64) std::array<float, kMaxMixerOut> oldGproj{};

  // Scratch buffers (fixed-size, no heap allocations).
  alignas(64) std::array<float, (size_t)kMaxBranchMid * 64> scratchT0{};
  alignas(64) std::array<float, (size_t)kMaxBranchMid * 64> scratchT1{};
  alignas(64) std::array<float, (size_t)kMaxBranchDim * 64> scratchNewBranch{};
  alignas(64) std::array<std::array<float, (size_t)kMaxBranchMid * 64>,
                         12> scratchParallelBranch0{};
  alignas(64) std::array<std::array<float, (size_t)kMaxBranchMid * 64>,
                         12> scratchParallelBranch1{};
  alignas(64)
      std::array<float, (size_t)12 * kMaxBranchDim * 64> scratchDirtyBranches{};
  alignas(
      64) std::array<float, (size_t)kMaxBranchDim * 64> scratchBranchDelta{};
  alignas(64) std::array<float, (size_t)kMaxBypass * 64> scratchBypassDelta{};
  alignas(64) std::array<float, kMaxMixerOut> scratchGproj{};
  alignas(64) std::array<float, (size_t)kMaxMixerOut * 64> scratchDeltaRelu{};
  alignas(64)
      std::array<float, (size_t)kMaxExpertBottleneck * 64> scratchFlatDelta{};
  alignas(64) std::array<std::array<float, (size_t)kMaxExpertBottleneck * 64>,
                         kMaxExperts> scratchParallelExpertDelta{};
  alignas(64) std::array<float, kMaxExpertHidden> scratchHidden{};

  struct PhaseProfile {
    double fullBranchForwardUs = 0.0;
    double fullMixerAccumUs = 0.0;
    double fullMixerReluUs = 0.0;
    double fullExpertCacheUs = 0.0;

    double incBranchDeltaUs = 0.0;
    double incBypassDeltaUs = 0.0;
    double incGlobalReluUs = 0.0;
    double incExpertBottleneckUs = 0.0;
    double incHiddenDeltaUs = 0.0;
    double incExpertCacheRebuildUs = 0.0;
  };

  PhaseProfile profile{};

  bool initialized = false;

  const SharedMoEWeights &shared_weights() const {
    if (!weights)
      throw std::runtime_error("MoE weights pointer is null");
    return *weights;
  }

  SharedMoEWeights &mutable_owned_weights() {
    if (!ownedWeights)
      ownedWeights = std::make_shared<SharedMoEWeights>();
    weights = ownedWeights.get();
    return *ownedWeights;
  }

  void reset_runtime_state() {
    std::fill(branchCache.begin(), branchCache.end(), 0.0f);
    std::fill(mixerLinearAccum.begin(), mixerLinearAccum.end(), 0.0f);
    std::fill(mixerReluCache.begin(), mixerReluCache.end(), 0.0f);
    for (auto &v : exPreAccum)
      std::fill(v.begin(), v.end(), 0.0f);
    for (auto &v : exReluCache)
      std::fill(v.begin(), v.end(), 0.0f);
    std::fill(exValid.begin(), exValid.end(), 0);
    for (auto &v : hiddenAcc)
      std::fill(v.begin(), v.end(), 0.0f);
    for (auto &v : exGapCache)
      std::fill(v.begin(), v.end(), 0.0f);
    for (auto &v : exPool16Cache)
      std::fill(v.begin(), v.end(), 0.0f);

    std::fill(scratchT0.begin(), scratchT0.end(), 0.0f);
    std::fill(scratchT1.begin(), scratchT1.end(), 0.0f);
    std::fill(scratchNewBranch.begin(), scratchNewBranch.end(), 0.0f);
    std::fill(scratchDirtyBranches.begin(), scratchDirtyBranches.end(), 0.0f);
    std::fill(scratchBranchDelta.begin(), scratchBranchDelta.end(), 0.0f);
    std::fill(scratchBypassDelta.begin(), scratchBypassDelta.end(), 0.0f);
    std::fill(scratchGproj.begin(), scratchGproj.end(), 0.0f);
    std::fill(scratchDeltaRelu.begin(), scratchDeltaRelu.end(), 0.0f);
    std::fill(scratchFlatDelta.begin(), scratchFlatDelta.end(), 0.0f);
    std::fill(scratchHidden.begin(), scratchHidden.end(), 0.0f);
    std::fill(oldGlobalV.begin(), oldGlobalV.end(), 0.0f);
    std::fill(oldGproj.begin(), oldGproj.end(), 0.0f);

    if (nThreads > 1)
      threadPool = std::make_unique<PersistentThreadPool>(nThreads - 1);
    else
      threadPool.reset();

    initialized = false;
  }

  void copy_weights_from(const MoEDoubleAccumulator &src) {
    branchConvLayers = src.branchConvLayers;
    branchMid = src.branchMid;
    ebo = src.ebo;
    eh2 = src.eh2;
    nThreads = src.nThreads;
    minParallelDirtyHeads = src.minParallelDirtyHeads;
    minParallelActiveExperts = src.minParallelActiveExperts;
    denseDirtySqThreshold = src.denseDirtySqThreshold;
    expertPoolMode = src.expertPoolMode;
    routeSlowGlobals = src.routeSlowGlobals;

    ownedWeights = src.ownedWeights;
    weights = src.weights;

    reset_runtime_state();
  }

  void reset_profile() { profile = PhaseProfile{}; }

  template <typename Fn>
  void parallel_for_indices(int n, int min_parallel_n, Fn &&fn) {
    if (n <= 0)
      return;
    if (!threadPool || nThreads <= 1 || n < min_parallel_n) {
      for (int i = 0; i < n; ++i)
        fn(i);
      return;
    }
    threadPool->parallel_for(n, std::function<void(int)>(std::forward<Fn>(fn)));
  }

  template <typename Fn> void parallel_for_indices(int n, Fn &&fn) {
    parallel_for_indices(n, 2, std::forward<Fn>(fn));
  }

  long long total_weights() const {
    const auto &w = shared_weights();
    long long total = 0;
    auto add_vec = [&](const auto &v) { total += (long long)v.size(); };

    for (const auto &br : w.branches) {
      add_vec(br.l0.w);
      add_vec(br.l0.b);
      add_vec(br.l1.w);
      add_vec(br.l1.b);
      add_vec(br.l2.w);
      add_vec(br.l2.b);
    }

    add_vec(w.mixerWBr);
    add_vec(w.mixerWBp);
    add_vec(w.mixerB);
    add_vec(w.globalW);
    add_vec(w.globalB);
    add_vec(w.gateW);
    add_vec(w.gateB);

    for (const auto &ex : w.experts) {
      add_vec(ex.wConv);
      add_vec(ex.bConv);
      if (expertPoolMode == ExpertPoolMode::Gap)
        add_vec(ex.wHG);
      else if (expertPoolMode == ExpertPoolMode::Flat)
        add_vec(ex.wHT);
      else
        add_vec(ex.wH16);
      add_vec(ex.bH);
      add_vec(ex.wWdl);
      add_vec(ex.bWdl);
    }

    return total;
  }

  long long single_expert_weights() const {
    const auto &w = shared_weights();
    if (w.experts.empty())
      return 0;

    long long total = 0;
    const Expert &ex = w.experts.front();
    auto add_vec = [&](const auto &v) { total += (long long)v.size(); };

    add_vec(ex.wConv);
    add_vec(ex.bConv);
    if (expertPoolMode == ExpertPoolMode::Gap)
      add_vec(ex.wHG);
    else if (expertPoolMode == ExpertPoolMode::Flat)
      add_vec(ex.wHT);
    else
      add_vec(ex.wH16);
    add_vec(ex.bH);
    add_vec(ex.wWdl);
    add_vec(ex.bWdl);

    return total;
  }

  long long experts_total_weights() const {
    const auto &w = shared_weights();
    long long total = 0;
    auto add_vec = [&](const auto &v) { total += (long long)v.size(); };

    for (const auto &ex : w.experts) {
      add_vec(ex.wConv);
      add_vec(ex.bConv);
      if (expertPoolMode == ExpertPoolMode::Gap)
        add_vec(ex.wHG);
      else if (expertPoolMode == ExpertPoolMode::Flat)
        add_vec(ex.wHT);
      else
        add_vec(ex.wH16);
      add_vec(ex.bH);
      add_vec(ex.wWdl);
      add_vec(ex.bWdl);
    }

    return total;
  }

  long long backbone_weights() const {
    return total_weights() - experts_total_weights();
  }

  long long runtime_topk_weights(int topk) const {
    const int k = std::clamp(topk, 0, nExperts);
    return backbone_weights() + (long long)k * single_expert_weights();
  }

  static void validate_fixed_architecture(const BenchConfig &cfg) {
    const bool validMid = (cfg.branchMid == 16 || cfg.branchMid == 32);
    const bool validEbo = (cfg.expertBottleneck >= 8 &&
                           cfg.expertBottleneck <= kMaxExpertBottleneck &&
                           (cfg.expertBottleneck % 8) == 0);
    const bool validEh2 = (cfg.expertHidden2 == 0 ||
                           (cfg.expertHidden2 >= 8 &&
                            cfg.expertHidden2 <= kMaxExpertHidden2 &&
                            (cfg.expertHidden2 % 8) == 0));
    if (!validMid || cfg.branchDim != bd || cfg.mixerOut != nf ||
        cfg.nBypass != nBypass || cfg.nGlobals != nGlobals ||
        cfg.nExperts != nExperts || !validEbo || cfg.expertHidden != eh ||
        !validEh2) {
      throw std::runtime_error(
          "Weights dimensions do not match supported native architecture");
    }
  }

  void init(const SharedMoEWeights *shared, const BenchConfig &cfg) {
    validate_fixed_architecture(cfg);

    if (!shared)
      throw std::runtime_error("Null shared MoE weights");

    branchConvLayers = cfg.branchConvLayers;
    branchMid = cfg.branchMid;
    ebo = cfg.expertBottleneck;
    eh2 = cfg.expertHidden2;
    nThreads = std::max(1, cfg.nThreads);
    minParallelDirtyHeads = std::max(1, cfg.minParallelDirtyHeads);
    minParallelActiveExperts = std::max(2, cfg.minParallelActiveExperts);
    denseDirtySqThreshold = std::clamp(cfg.denseDirtySqThreshold, 1, 64);
    expertPoolMode = cfg.expertPoolMode;
    routeSlowGlobals = cfg.routeSlowGlobals;

    const bool keep_owned = ownedWeights && (shared == ownedWeights.get());
    if (!keep_owned)
      ownedWeights.reset();
    weights = shared;
    reset_runtime_state();
  }

  void init(const BenchConfig &cfg) {
    auto &w = mutable_owned_weights();
    w.init_architecture(cfg.branchConvLayers, cfg.branchMid,
                        cfg.expertBottleneck, cfg.expertHidden2);
    init(&w, cfg);
  }

  void fill_random(unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.05f);

    auto &w = mutable_owned_weights();
    w.init_architecture(branchConvLayers, branchMid, ebo, eh2);

    auto fill = [&](auto &v) {
      for (float &x : v)
        x = nd(rng);
    };

    for (auto &br : w.branches) {
      fill(br.l0.w);
      fill(br.l0.b);
      if (branchConvLayers >= 2) {
        fill(br.l1.w);
        fill(br.l1.b);
      }
      if (branchConvLayers >= 3) {
        fill(br.l2.w);
        fill(br.l2.b);
      }
    }

    fill(w.mixerWBr);
    fill(w.mixerWBp);
    fill(w.mixerB);
    fill(w.globalW);
    fill(w.globalB);
    fill(w.gateW);
    fill(w.gateB);

    for (auto &ex : w.experts) {
      fill(ex.wConv);
      fill(ex.bConv);
      if (expertPoolMode == ExpertPoolMode::Gap) {
        ex.wHG.resize((size_t)eh * ebo);
        ex.wHGT.resize((size_t)ebo * eh);
        fill(ex.wHG);
        for (int h = 0; h < eh; ++h) {
          for (int f = 0; f < ebo; ++f) {
            ex.wHGT[(size_t)f * eh + h] = ex.wHG[(size_t)h * ebo + f];
          }
        }
      } else if (expertPoolMode == ExpertPoolMode::Flat) {
        ex.wH.resize((size_t)eh * (ebo * 64));
        fill(ex.wH);
        for (int h = 0; h < eh; ++h) {
          for (int f = 0; f < ebo * 64; ++f) {
            ex.wHT[(size_t)f * eh + h] = ex.wH[(size_t)h * (ebo * 64) + f];
          }
        }
      } else {
        ex.wH16.resize((size_t)eh * (ebo * kPool2x2Regions));
        ex.wH16T.resize((size_t)(ebo * kPool2x2Regions) * eh);
        fill(ex.wH16);
        for (int h = 0; h < eh; ++h) {
          for (int f = 0; f < ebo * kPool2x2Regions; ++f) {
            ex.wH16T[(size_t)f * eh + h] =
                ex.wH16[(size_t)h * (ebo * kPool2x2Regions) + f];
          }
        }
      }
      fill(ex.bH);
      fill(ex.wWdl);
      fill(ex.bWdl);
    }
  }

  void branch_forward_bd16_fast(const Branch &br,
                                const float *HOT_RESTRICT in_planes,
                                float *HOT_RESTRICT out,
                                float *HOT_RESTRICT mid_plane,
                                float *HOT_RESTRICT l1_accum) {
    const int mid = br.l0.oc;
#if defined(__ARM_NEON)
    conv3x3_relu_bd16_neon(in_planes, br.l0.w.data(), br.l0.b.data(), mid_plane,
                           br.l0.ic, ~0u, mid);
    depthwise_conv3x3_relu_neon(mid_plane, br.l1.w.data(), br.l1.b.data(),
                                l1_accum, mid);
    conv1x1_bd16_relu_neon(l1_accum, br.l2.w.data(), br.l2.b.data(), out, mid);
#elif defined(__AVX2__)
    conv3x3_relu_bd16_avx2(in_planes, br.l0.w.data(), br.l0.b.data(), mid_plane,
                           br.l0.ic, ~0u, mid);
    depthwise_conv3x3_relu_avx2(mid_plane, br.l1.w.data(), br.l1.b.data(),
                                l1_accum, mid);
    conv1x1_bd16_relu_avx2(l1_accum, br.l2.w.data(), br.l2.b.data(), out, mid);
#else
    conv3x3_relu_bd16_dispatch(in_planes, br.l0.w.data(), br.l0.b.data(),
                               mid_plane, br.l0.ic, mid);
    depthwise_conv3x3_relu(mid_plane, br.l1.w.data(), br.l1.b.data(), l1_accum,
                           mid);
    conv1x1_relu(l1_accum, br.l2.w.data(), br.l2.b.data(), out, mid, 16);
#endif
  }

  void branch_forward_with_scratch(int b, const float *in_planes, float *out,
                                   float *scratch0, float *scratch1) {
    const auto &br = shared_weights().branches[(size_t)b];

    if (branchConvLayers == 1) {
      if (bd == 16)
        conv3x3_relu_bd16_dispatch(in_planes, br.l0.w.data(), br.l0.b.data(),
                                   out, br.l0.ic);
      else
        conv3x3_relu(in_planes, br.l0.w.data(), br.l0.b.data(), out, br.l0.ic,
                     bd);
      return;
    }

    if (branchConvLayers == 2) {
      if (bd == 16) {
        conv3x3_relu_bd16_dispatch(in_planes, br.l0.w.data(), br.l0.b.data(),
                                   scratch0, br.l0.ic);
        conv3x3_relu(scratch0, br.l1.w.data(), br.l1.b.data(), out, 16, 16);
      } else {
        conv3x3_relu(in_planes, br.l0.w.data(), br.l0.b.data(), scratch0,
                     br.l0.ic, bd);
        conv3x3_relu(scratch0, br.l1.w.data(), br.l1.b.data(), out, bd, bd);
      }
      return;
    }

    if (bd == 16) {
      branch_forward_bd16_fast(br, in_planes, out, scratch0, scratch1);
      return;
    }
    conv3x3_relu(in_planes, br.l0.w.data(), br.l0.b.data(), scratch0, br.l0.ic,
                 bd);
    depthwise_conv3x3_relu(scratch0, br.l1.w.data(), br.l1.b.data(), scratch1,
                           bd);
    conv1x1_relu(scratch1, br.l2.w.data(), br.l2.b.data(), out, bd, bd);
  }

  void branch_forward(int b, const float *in_planes, float *out) {
    branch_forward_with_scratch(b, in_planes, out, scratchT0.data(),
                                scratchT1.data());
  }

  void rebuild_hidden_acc_from_flat(int e) {
    auto &hacc = hiddenAcc[(size_t)e];
    const auto &ex = shared_weights().experts[(size_t)e];
    const auto &flat = exReluCache[(size_t)e];
    const int flat_sz = ebo * 64;

    for (int out = 0; out < eh; ++out)
      hacc[(size_t)out] = ex.bH[(size_t)out];

    for (int i = 0; i < flat_sz; ++i) {
      const float fv = flat[(size_t)i];
      if (std::abs(fv) < 1e-7f)
        continue;
      const float *wt = &ex.wHT[(size_t)i * eh];
      for (int out = 0; out < eh; ++out)
        hacc[(size_t)out] += fv * wt[out];
    }
  }

  void rebuild_hidden_acc_from_gap(int e) {
    auto &hacc = hiddenAcc[(size_t)e];
    auto &gap = exGapCache[(size_t)e];
    const auto &ex = shared_weights().experts[(size_t)e];
    const auto &flat = exReluCache[(size_t)e];
    constexpr float inv64 = 1.0f / 64.0f;

    for (int bo = 0; bo < ebo; ++bo) {
      float s = 0.0f;
      const float *rbo = &flat[(size_t)bo * 64];
      FORCE_VECTORIZE
      for (int sq = 0; sq < 64; ++sq)
        s += rbo[sq];
      gap[(size_t)bo] = s * inv64;
    }

    for (int out = 0; out < eh; ++out)
      hacc[(size_t)out] = ex.bH[(size_t)out];

    for (int bo = 0; bo < ebo; ++bo) {
      const float gv = gap[(size_t)bo];
      if (std::abs(gv) < 1e-7f)
        continue;
      const float *wt = &ex.wHGT[(size_t)bo * eh];
      for (int out = 0; out < eh; ++out)
        hacc[(size_t)out] += gv * wt[out];
    }
  }

  void rebuild_hidden_acc_from_pool2x2(int e, bool max_pool) {
    auto &hacc = hiddenAcc[(size_t)e];
    auto &pool = exPool16Cache[(size_t)e];
    const auto &ex = shared_weights().experts[(size_t)e];
    const auto &flat = exReluCache[(size_t)e];

    for (int bo = 0; bo < ebo; ++bo) {
      const float *rbo = &flat[(size_t)bo * 64];
      for (int region = 0; region < kPool2x2Regions; ++region) {
        int r0 = 0, c0 = 0;
        pool2x2_region_base(region, r0, c0);
        const int sq0 = r0 * 8 + c0;
        const int sq1 = sq0 + 1;
        const int sq2 = sq0 + 8;
        const int sq3 = sq2 + 1;

        float pv;
        if (max_pool) {
          pv = std::max(std::max(rbo[sq0], rbo[sq1]),
                        std::max(rbo[sq2], rbo[sq3]));
        } else {
          pv = 0.25f * (rbo[sq0] + rbo[sq1] + rbo[sq2] + rbo[sq3]);
        }
        pool[(size_t)bo * kPool2x2Regions + region] = pv;
      }
    }

    for (int out = 0; out < eh; ++out)
      hacc[(size_t)out] = ex.bH[(size_t)out];

    const int pool_sz = ebo * kPool2x2Regions;
    for (int i = 0; i < pool_sz; ++i) {
      const float pv = pool[(size_t)i];
      if (std::abs(pv) < 1e-7f)
        continue;
      const float *wt = &ex.wH16T[(size_t)i * eh];
      for (int out = 0; out < eh; ++out)
        hacc[(size_t)out] += pv * wt[out];
    }
  }

  inline float global_proj_at(int oc, const float *g) const {
    const auto &shared = shared_weights();
    float s = shared.globalB[(size_t)oc];
    const float *w = &shared.globalW[(size_t)oc * nGlobals];
    for (int i = 0; i < nGlobals; ++i)
      s += w[i] * g[i];
    return s;
  }

  void top2_experts(const float *global, int &e0, int &e1, float &w0,
                    float &w1) const {
    if (nExperts <= 1) {
      e0 = 0;
      e1 = 0;
      w0 = 1.0f;
      w1 = 0.0f;
      return;
    }

    e0 = -1;
    e1 = -1;
    float s0 = std::numeric_limits<float>::lowest();
    float s1 = std::numeric_limits<float>::lowest();
    const auto &shared = shared_weights();

    for (int e = 0; e < nExperts; ++e) {
      float s = shared.gateB[(size_t)e];
      const float *w = &shared.gateW[(size_t)e * nGlobals];
      if (routeSlowGlobals) {
        const int slow_n = std::min(nGlobals, 15);
        for (int i = 0; i < slow_n; ++i)
          s += w[i] * global[i];
      } else {
        for (int i = 0; i < nGlobals; ++i)
          s += w[i] * global[i];
      }

      if (e0 < 0 || s > s0) {
        s1 = s0;
        e1 = e0;
        s0 = s;
        e0 = e;
      } else if (e1 < 0 || s > s1) {
        s1 = s;
        e1 = e;
      }
    }

    if (e0 < 0)
      e0 = 0;
    if (e1 < 0 || e1 == e0)
      e1 = (e0 == 0) ? 1 : 0;

    const float m = std::max(s0, s1);
    const float p0 = std::exp(s0 - m);
    const float p1 = std::exp(s1 - m);
    const float z = p0 + p1;
    if (z > 1e-20f) {
      w0 = p0 / z;
      w1 = p1 / z;
    } else {
      w0 = 0.5f;
      w1 = 0.5f;
    }
  }

  void rebuild_expert_cache_from_mixer(int e) {
    auto &pre = exPreAccum[(size_t)e];
    auto &rel = exReluCache[(size_t)e];
    const auto &ex = shared_weights().experts[(size_t)e];
    for (int bo = 0; bo < ebo; ++bo) {
      float *pbo = &pre[(size_t)bo * 64];

      const float b = ex.bConv[(size_t)bo];
      for (int sq = 0; sq < 64; ++sq)
        pbo[sq] = b;

      const float *w = &ex.wConv[(size_t)bo * nf];
      for (int oc = 0; oc < nf; ++oc) {
        const float wc = w[oc];
        const float *in_plane = &mixerReluCache[(size_t)oc * 64];
        FORCE_VECTORIZE
        for (int sq = 0; sq < 64; ++sq)
          pbo[sq] += in_plane[sq] * wc;
      }

      float *rbo = &rel[(size_t)bo * 64];
      for (int sq = 0; sq < 64; ++sq)
        rbo[sq] = std::max(0.0f, pbo[sq]);
    }
    if (expertPoolMode == ExpertPoolMode::Gap)
      rebuild_hidden_acc_from_gap(e);
    else if (expertPoolMode == ExpertPoolMode::Flat)
      rebuild_hidden_acc_from_flat(e);
    else
      rebuild_hidden_acc_from_pool2x2(e, expertPoolMode ==
                                             ExpertPoolMode::Pool2x2Max);
    exValid[(size_t)e] = 1;
  }

  /**
   * @brief Performs a full forward pass of the model, discarding all cache.
   *
   * This is used for the very first evaluation of a game (where there is no
   * previous state to incrementally update from), or when the position changes
   * so drastically (e.g. >6 dirty branches) that an incremental update would be
   * slower than a full pass.
   *
   * @param inp The full spatial features of the current position.
   * @param active_experts Array containing the indices of the experts chosen by
   * the router.
   * @param active_count The number of active experts (usually 2).
   */
  void full_rebuild_accumulators(const FactorizedInput &inp,
                                 const int *active_experts, int active_count) {
    const auto &shared = shared_weights();
    const float *w_mixer_br = shared.mixerWBr.data();
    const float *w_mixer_bp = shared.mixerWBp.data();
    auto tBranch0 = profile_now();
    // 1) Recompute and cache all branch outputs.
    parallel_for_indices(12, 2, [&](int b) {
      const float *pin = &inp.branches[b][0][0];
      float *bout = &branchCache[(size_t)b * bd * 64];
      branch_forward_with_scratch(b, pin, bout,
                                  scratchParallelBranch0[(size_t)b].data(),
                                  scratchParallelBranch1[(size_t)b].data());
    });
    auto tBranch1 = profile_now();
    profile.fullBranchForwardUs += profile_us(tBranch0, tBranch1);

    // 2) Rebuild mixer linear accumulator from branches + bypass + bias.
    auto tMix0 = profile_now();
    // Bias initialize.
    for (int oc = 0; oc < nf; ++oc) {
      float *macc = &mixerLinearAccum[(size_t)oc * 64];
      const float bias = shared.mixerB[(size_t)oc];
      for (int sq = 0; sq < 64; ++sq)
        macc[sq] = bias;
    }

    // Branch+bypass accumulation using oc tiles to improve cache locality.
    const int ocTiles = (nf + kMixerOcTile - 1) / kMixerOcTile;
    parallel_for_indices(ocTiles, 2, [&](int tile) {
      const int oc0 = tile * kMixerOcTile;
      const int ocl = std::min(kMixerOcTile, nf - oc0);
      float *macc[kMixerOcTile];
      for (int t = 0; t < ocl; ++t)
        macc[t] = &mixerLinearAccum[(size_t)(oc0 + t) * 64];

      for (int b = 0; b < 12; ++b) {
        const float *bo = &branchCache[(size_t)b * bd * 64];
        for (int c = 0; c < bd; ++c) {
          const float *in_plane = &bo[(size_t)c * 64];
          for (int t = 0; t < ocl; ++t) {
            const float wc = w_mixer_br[((size_t)b * nf + (oc0 + t)) * bd + c];
            simd_add_scaled(macc[t], in_plane, wc, 64);
          }
        }
      }

      for (int bp = 0; bp < nBypass; ++bp) {
        const float *in_plane = &inp.bypass[bp][0];
        for (int t = 0; t < ocl; ++t) {
          const float wc = w_mixer_bp[(size_t)bp * nf + (oc0 + t)];
          simd_add_scaled(macc[t], in_plane, wc, 64);
        }
      }
    });
    auto tMix1 = profile_now();
    profile.fullMixerAccumUs += profile_us(tMix0, tMix1);

    // 3) Build post-ReLU mixer cache.
    auto tRelu0 = profile_now();
    const bool globalsInHead =
        (shared.globalInjectMode == GlobalInjectMode::ExpertHidden);
    for (int oc = 0; oc < nf; ++oc) {
      const float g = globalsInHead ? 0.0f : global_proj_at(oc, inp.global);
      if (!globalsInHead)
        oldGproj[(size_t)oc] = g;
      for (int sq = 0; sq < 64; ++sq) {
        const float v = mixerLinearAccum[(size_t)oc * 64 + sq] + g;
        mixerReluCache[(size_t)oc * 64 + sq] = std::max(0.0f, v);
      }
    }
    auto tRelu1 = profile_now();
    profile.fullMixerReluUs += profile_us(tRelu0, tRelu1);

    // 4) Build only active expert bottleneck caches (Top-2 routing).
    auto tEx0 = profile_now();
    std::fill(exValid.begin(), exValid.end(), 0);
    if (active_count == 2 && active_experts[0] != active_experts[1]) {
      parallel_for_indices(2, 2, [&](int i) {
        rebuild_expert_cache_from_mixer(active_experts[i]);
      });
    } else {
      for (int i = 0; i < active_count; ++i)
        rebuild_expert_cache_from_mixer(active_experts[i]);
    }
    auto tEx1 = profile_now();
    profile.fullExpertCacheUs += profile_us(tEx0, tEx1);

    if (!globalsInHead)
      std::memcpy(oldGlobalV.data(), inp.global, sizeof(float) * nGlobals);

    initialized = true;
  }

  /**
   * @brief Performs an incremental network update by computing and applying
   * only the differences.
   *
   * This is the heart of the engine's speed. By passing a list of
   * `dirty_branches`, this function skips computing convolutions for pieces
   * that haven't moved. It calculates the delta for the branches that did
   * change, propagates that delta through the mixer layer, and updates the
   * bottlenecks of the active experts.
   *
   * @param cur The features for the new position.
   * @param prev The features for the old (parent) position.
   * @param dirty_branches Array of branch indices that changed.
   * @param dirty_count Number of branches that changed.
   * @param active_experts Array containing the indices of the currently active
   * experts.
   * @param active_count Number of active experts.
   */
  void update_incremental(const FactorizedInput &cur,
                          const FactorizedInput &prev,
                          const int *dirty_branches, int dirty_count,
                          const int *active_experts, int active_count) {
    const auto &shared = shared_weights();
    const float *w_mixer_br = shared.mixerWBr.data();
    const float *w_mixer_bp = shared.mixerWBp.data();
    if (!initialized) {
      full_rebuild_accumulators(cur, active_experts, active_count);
      return;
    }

    uint64_t dirty_sq_mask = 0ULL;

    // A) Branch deltas -> mixer linear accumulator.
    auto tA0 = profile_now();
    parallel_for_indices(dirty_count, minParallelDirtyHeads, [&](int i) {
      const int b = dirty_branches[i];
      const float *pin = &cur.branches[b][0][0];
      float *new_cache = &scratchDirtyBranches[(size_t)i * (size_t)bd * 64];
      branch_forward_with_scratch(b, pin, new_cache,
                                  scratchParallelBranch0[(size_t)i].data(),
                                  scratchParallelBranch1[(size_t)i].data());
    });

    for (int i = 0; i < dirty_count; ++i) {
      const int b = dirty_branches[i];
      const float *new_branch =
          &scratchDirtyBranches[(size_t)i * (size_t)bd * 64];

      float *old_cache = &branchCache[(size_t)b * bd * 64];
      for (int c = 0; c < bd; ++c) {
        const float *old_plane = &old_cache[(size_t)c * 64];
        const float *new_plane = &new_branch[(size_t)c * 64];
        float *delta_plane = &scratchBranchDelta[(size_t)c * 64];

        FORCE_VECTORIZE
        for (int sq = 0; sq < 64; ++sq)
          delta_plane[sq] = new_plane[sq] - old_plane[sq];

        for (int sq = 0; sq < 64; ++sq) {
          if (std::abs(delta_plane[sq]) > 1e-9f)
            dirty_sq_mask |= (1ULL << sq);
        }
      }

      // Accumulate branch deltas across all 64 squares with SIMD-friendly
      // loops.
      constexpr int kTileOC = 8;
      const int ocTiles = (nf + kTileOC - 1) / kTileOC;
      for (int tile = 0; tile < ocTiles; ++tile) {
        const int oc0 = tile * kTileOC;
        const int ocl = std::min(kTileOC, nf - oc0);
        for (int c = 0; c < bd; ++c) {
          const float *ds = &scratchBranchDelta[(size_t)c * 64];
          for (int t = 0; t < ocl; ++t) {
            const float w = w_mixer_br[((size_t)b * nf + (oc0 + t)) * bd + c];
            float *macc = &mixerLinearAccum[(size_t)(oc0 + t) * 64];
            simd_add_scaled(macc, ds, w, 64);
          }
        }
      }

      std::memcpy(old_cache, new_branch, (size_t)bd * 64 * sizeof(float));
    }
    auto tA1 = profile_now();
    profile.incBranchDeltaUs += profile_us(tA0, tA1);

    // B) Bypass deltas -> mixer linear accumulator.
    auto tB0 = profile_now();
    std::array<uint8_t, kMaxBypass> bypass_dirty{};
    for (int bp = 0; bp < nBypass; ++bp) {
      bool has_delta = false;
      for (int sq = 0; sq < 64; ++sq) {
        const float delta = cur.bypass[bp][sq] - prev.bypass[bp][sq];
        scratchBypassDelta[(size_t)bp * 64 + sq] = delta;
        if (std::abs(delta) > 1e-9f) {
          has_delta = true;
          dirty_sq_mask |= (1ULL << sq);
        }
      }
      bypass_dirty[(size_t)bp] = has_delta ? 1u : 0u;
    }

    // Accumulate only dirty bypass planes across all 64 squares.
    {
      constexpr int kTileOC = 8;
      const int ocTiles = (nf + kTileOC - 1) / kTileOC;
      for (int tile = 0; tile < ocTiles; ++tile) {
        const int oc0 = tile * kTileOC;
        const int ocl = std::min(kTileOC, nf - oc0);
        for (int bp = 0; bp < nBypass; ++bp) {
          if (!bypass_dirty[(size_t)bp])
            continue;
          const float *ds = &scratchBypassDelta[(size_t)bp * 64];
          for (int t = 0; t < ocl; ++t) {
            const float w = w_mixer_bp[(size_t)bp * nf + (oc0 + t)];
            float *macc = &mixerLinearAccum[(size_t)(oc0 + t) * 64];
            simd_add_scaled(macc, ds, w, 64);
          }
        }
      }
    }
    auto tB1 = profile_now();
    profile.incBypassDeltaUs += profile_us(tB0, tB1);

    // C) Per-channel global projection delta check + vectorized dense ReLU.
    const bool globalsInHead =
        (shared.globalInjectMode == GlobalInjectMode::ExpertHidden);
    auto tCD0 = profile_now();
    const bool rawGlobalsMatch =
        globalsInHead || (std::memcmp(cur.global, oldGlobalV.data(),
                                      sizeof(float) * nGlobals) == 0);
    if (!globalsInHead) {
      if (rawGlobalsMatch) {
        std::memcpy(scratchGproj.data(), oldGproj.data(), sizeof(float) * nf);
      } else {
        for (int oc = 0; oc < nf; ++oc)
          scratchGproj[(size_t)oc] = global_proj_at(oc, cur.global);
      }
    }
    auto tCD1 = profile_now();
    profile.incGlobalReluUs += profile_us(tCD0, tCD1);
    if (!globalsInHead)
      std::memcpy(oldGlobalV.data(), cur.global, sizeof(float) * nGlobals);

    std::array<uint64_t, kMaxMixerOut> chanMasks{};
    std::array<uint8_t, kMaxMixerOut> chanGlobalChanged{};
    bool allDense = true;
    for (int oc = 0; oc < nf; ++oc) {
      const bool chGlobalChanged =
          !globalsInHead && !rawGlobalsMatch &&
          (std::abs(scratchGproj[(size_t)oc] - oldGproj[(size_t)oc]) > 1e-8f);
      chanGlobalChanged[(size_t)oc] = chGlobalChanged ? 1u : 0u;
      const uint64_t cm = chGlobalChanged ? ~0ULL : dirty_sq_mask;
      chanMasks[(size_t)oc] = cm;
      if (cm != ~0ULL)
        allDense = false;
    }

    if (!allDense) {
      std::memset(scratchDeltaRelu.data(), 0, sizeof(float) * nf * 64);
    }

    // D) Compute post-ReLU deltas (SIMD dense loop when chan_mask == ~0ULL).
    bool any_mixer_delta = false;
    uint64_t delta_sq_mask = 0ULL;
    for (int oc = 0; oc < nf; ++oc) {
      const float gb = globalsInHead
                           ? 0.0f
                           : (chanGlobalChanged[(size_t)oc]
                                  ? scratchGproj[(size_t)oc]
                                  : oldGproj[(size_t)oc]);
      uint64_t mask = chanMasks[(size_t)oc];
      if (mask == 0ULL)
        continue;
      if (mask == ~0ULL) {
        if (chanGlobalChanged[(size_t)oc])
          oldGproj[(size_t)oc] = gb;
        const uint64_t chDeltaSq =
            mixer_relu_dense_channel_simd(&mixerLinearAccum[(size_t)oc * 64],
                                          gb, &mixerReluCache[(size_t)oc * 64],
                                          &scratchDeltaRelu[(size_t)oc * 64]);
        if (chDeltaSq != 0ULL) {
          any_mixer_delta = true;
          delta_sq_mask |= chDeltaSq;
        }
        continue;
      }
      while (mask) {
        const int sq = __builtin_ctzll(mask);
        mask &= (mask - 1);

        const size_t idx = (size_t)oc * 64 + sq;
        const float oldv = mixerReluCache[idx];
        const float newv = std::max(0.0f, mixerLinearAccum[idx] + gb);
        const float d = newv - oldv;
        scratchDeltaRelu[idx] = d;
        mixerReluCache[idx] = newv;
        if (d != 0.0f) {
          any_mixer_delta = true;
          delta_sq_mask |= (1ULL << sq);
        }
      }
    }

    int dirty_sq_idx[64];
    int dirty_sq_count = 0;
    int dirty_region_idx[kPool2x2Regions];
    int dirty_region_count = 0;
    uint32_t region_mask = 0;
    uint64_t work = delta_sq_mask;
    while (work) {
      const int sq = __builtin_ctzll(work);
      work &= (work - 1);
      dirty_sq_idx[dirty_sq_count++] = sq;
      region_mask |= (1u << pool2x2_region_from_sq(sq));
    }
    const bool dense_dirty = dirty_sq_count >= denseDirtySqThreshold;

    while (region_mask) {
      const int region = __builtin_ctz(region_mask);
      region_mask &= (region_mask - 1);
      dirty_region_idx[dirty_region_count++] = region;
    }

    // D) Expert bottleneck deltas: update only active Top-2 expert caches.
    if (!any_mixer_delta) {
      std::array<double, kMaxExperts> reb_us{};
      parallel_for_indices(active_count, minParallelActiveExperts, [&](int i) {
        const int e = active_experts[i];
        if (!exValid[(size_t)e]) {
          const auto tReb0 = profile_now();
          rebuild_expert_cache_from_mixer(e);
          const auto tReb1 = profile_now();
          reb_us[(size_t)i] = profile_us(tReb0, tReb1);
        }
      });
      for (int i = 0; i < active_count; ++i)
        profile.incExpertCacheRebuildUs += reb_us[(size_t)i];
      return;
    }

    std::array<uint8_t, kMaxExperts> new_valid{};
    std::array<int, kMaxExperts> processed_e{};
    std::array<double, kMaxExperts> reb_us{};
    std::array<double, kMaxExperts> bott_us{};
    std::array<double, kMaxExperts> hidden_us{};

    parallel_for_indices(active_count, minParallelActiveExperts, [&](int i) {
      const int e = active_experts[i];
      processed_e[(size_t)i] = e;

      if (!exValid[(size_t)e]) {
        const auto tReb0 = profile_now();
        rebuild_expert_cache_from_mixer(e);
        const auto tReb1 = profile_now();
        reb_us[(size_t)i] = profile_us(tReb0, tReb1);
        return;
      }

      auto &pre = exPreAccum[(size_t)e];
      auto &rel = exReluCache[(size_t)e];
      auto &hacc = hiddenAcc[(size_t)e];
      auto &gap = exGapCache[(size_t)e];
      auto &pool16 = exPool16Cache[(size_t)e];
      const auto &ex = shared.experts[(size_t)e];
      const int flat_sz = ebo * 64;
      float *localFlatDelta = scratchParallelExpertDelta[(size_t)e].data();
      std::array<float, kMaxExpertBottleneck> localGapDelta{};
      std::array<float, (size_t)kMaxExpertBottleneck * kPool2x2Regions>
          localPoolDelta{};
      if (expertPoolMode == ExpertPoolMode::Flat)
        std::fill(localFlatDelta, localFlatDelta + flat_sz, 0.0f);

      const auto tBott0 = profile_now();
      if (expertPoolMode == ExpertPoolMode::Gap) {
        constexpr float inv64 = 1.0f / 64.0f;
        for (int bo = 0; bo < ebo; ++bo) {
          float *pbo = &pre[(size_t)bo * 64];
          if (dense_dirty) {
            const float *w = &ex.wConv[(size_t)bo * nf];
            for (int ic = 0; ic < nf; ++ic) {
              const float wc = w[ic];
              const float *dr = &scratchDeltaRelu[(size_t)ic * 64];
              FORCE_VECTORIZE
              for (int sq = 0; sq < 64; ++sq)
                pbo[sq] += dr[sq] * wc;
            }
          } else {
            const float *w = &ex.wConv[(size_t)bo * nf];
            for (int k = 0; k < dirty_sq_count; ++k) {
              const int sq = dirty_sq_idx[k];
              float delta = 0.0f;
              for (int ic = 0; ic < nf; ++ic)
                delta += scratchDeltaRelu[(size_t)ic * 64 + sq] * w[ic];
              pbo[sq] += delta;
            }
          }

          float *rbo = &rel[(size_t)bo * 64];
          const float *pbo_ro = &pre[(size_t)bo * 64];
          float ch_sum_delta = 0.0f;
          if (dense_dirty) {
            for (int sq = 0; sq < 64; ++sq) {
              const float old_flat = rbo[sq];
              const float new_flat = std::max(0.0f, pbo_ro[sq]);
              rbo[sq] = new_flat;
              ch_sum_delta += (new_flat - old_flat);
            }
          } else {
            for (int k = 0; k < dirty_sq_count; ++k) {
              const int sq = dirty_sq_idx[k];
              const float old_flat = rbo[sq];
              const float new_flat = std::max(0.0f, pbo_ro[sq]);
              rbo[sq] = new_flat;
              ch_sum_delta += (new_flat - old_flat);
            }
          }
          const float gd = ch_sum_delta * inv64;
          localGapDelta[(size_t)bo] = gd;
          gap[(size_t)bo] += gd;
        }
      } else if (expertPoolMode == ExpertPoolMode::Flat) {
        for (int bo = 0; bo < ebo; ++bo) {
          float *pbo = &pre[(size_t)bo * 64];
          if (dense_dirty) {
            const float *w = &ex.wConv[(size_t)bo * nf];
            for (int ic = 0; ic < nf; ++ic) {
              const float wc = w[ic];
              const float *dr = &scratchDeltaRelu[(size_t)ic * 64];
              FORCE_VECTORIZE
              for (int sq = 0; sq < 64; ++sq)
                pbo[sq] += dr[sq] * wc;
            }
          } else {
            const float *w = &ex.wConv[(size_t)bo * nf];
            for (int k = 0; k < dirty_sq_count; ++k) {
              const int sq = dirty_sq_idx[k];
              float delta = 0.0f;
              for (int ic = 0; ic < nf; ++ic)
                delta += scratchDeltaRelu[(size_t)ic * 64 + sq] * w[ic];
              pbo[sq] += delta;
            }
          }

          float *rbo = &rel[(size_t)bo * 64];
          const float *pbo_ro = &pre[(size_t)bo * 64];
          if (dense_dirty) {
            for (int sq = 0; sq < 64; ++sq) {
              const float old_flat = rbo[sq];
              const float new_flat = std::max(0.0f, pbo_ro[sq]);
              rbo[sq] = new_flat;
              localFlatDelta[(size_t)bo * 64 + sq] = new_flat - old_flat;
            }
          } else {
            for (int k = 0; k < dirty_sq_count; ++k) {
              const int sq = dirty_sq_idx[k];
              const float old_flat = rbo[sq];
              const float new_flat = std::max(0.0f, pbo_ro[sq]);
              rbo[sq] = new_flat;
              localFlatDelta[(size_t)bo * 64 + sq] = new_flat - old_flat;
            }
          }
        }
      } else if (expertPoolMode == ExpertPoolMode::Pool2x2Avg) {
        constexpr float inv4 = 0.25f;
        for (int bo = 0; bo < ebo; ++bo) {
          float *pbo = &pre[(size_t)bo * 64];
          if (dense_dirty) {
            const float *w = &ex.wConv[(size_t)bo * nf];
            for (int ic = 0; ic < nf; ++ic) {
              const float wc = w[ic];
              const float *dr = &scratchDeltaRelu[(size_t)ic * 64];
              FORCE_VECTORIZE
              for (int sq = 0; sq < 64; ++sq)
                pbo[sq] += dr[sq] * wc;
            }
          } else {
            const float *w = &ex.wConv[(size_t)bo * nf];
            for (int k = 0; k < dirty_sq_count; ++k) {
              const int sq = dirty_sq_idx[k];
              float delta = 0.0f;
              for (int ic = 0; ic < nf; ++ic)
                delta += scratchDeltaRelu[(size_t)ic * 64 + sq] * w[ic];
              pbo[sq] += delta;
            }
          }

          float *rbo = &rel[(size_t)bo * 64];
          const float *pbo_ro = &pre[(size_t)bo * 64];
          if (dense_dirty) {
            for (int sq = 0; sq < 64; ++sq) {
              const float old_flat = rbo[sq];
              const float new_flat = std::max(0.0f, pbo_ro[sq]);
              rbo[sq] = new_flat;
              const int region = pool2x2_region_from_sq(sq);
              localPoolDelta[(size_t)bo * kPool2x2Regions + region] +=
                  (new_flat - old_flat) * inv4;
            }
          } else {
            for (int k = 0; k < dirty_sq_count; ++k) {
              const int sq = dirty_sq_idx[k];
              const float old_flat = rbo[sq];
              const float new_flat = std::max(0.0f, pbo_ro[sq]);
              rbo[sq] = new_flat;
              const int region = pool2x2_region_from_sq(sq);
              localPoolDelta[(size_t)bo * kPool2x2Regions + region] +=
                  (new_flat - old_flat) * inv4;
            }
          }

          const int regions_to_loop =
              dense_dirty ? kPool2x2Regions : dirty_region_count;
          for (int rk = 0; rk < regions_to_loop; ++rk) {
            const int region = dense_dirty ? rk : dirty_region_idx[rk];
            const size_t pidx = (size_t)bo * kPool2x2Regions + region;
            pool16[pidx] += localPoolDelta[pidx];
          }
        }
      } else {
        for (int bo = 0; bo < ebo; ++bo) {
          float *pbo = &pre[(size_t)bo * 64];
          float *rbo = &rel[(size_t)bo * 64];
          if (dense_dirty) {
            const float *w = &ex.wConv[(size_t)bo * nf];
            for (int ic = 0; ic < nf; ++ic) {
              const float wc = w[ic];
              const float *dr = &scratchDeltaRelu[(size_t)ic * 64];
              FORCE_VECTORIZE
              for (int sq = 0; sq < 64; ++sq)
                pbo[sq] += dr[sq] * wc;
            }
          } else {
            const float *w = &ex.wConv[(size_t)bo * nf];
            for (int k = 0; k < dirty_sq_count; ++k) {
              const int sq = dirty_sq_idx[k];
              float delta = 0.0f;
              for (int ic = 0; ic < nf; ++ic)
                delta += scratchDeltaRelu[(size_t)ic * 64 + sq] * w[ic];
              pbo[sq] += delta;
            }
          }

          if (dense_dirty) {
            for (int sq = 0; sq < 64; ++sq)
              rbo[sq] = std::max(0.0f, pbo[sq]);
          } else {
            for (int k = 0; k < dirty_sq_count; ++k) {
              const int sq = dirty_sq_idx[k];
              rbo[sq] = std::max(0.0f, pbo[sq]);
            }
          }

          const int regions_to_loop =
              dense_dirty ? kPool2x2Regions : dirty_region_count;
          for (int rk = 0; rk < regions_to_loop; ++rk) {
            const int region = dense_dirty ? rk : dirty_region_idx[rk];
            int r0 = 0, c0 = 0;
            pool2x2_region_base(region, r0, c0);
            const int sq0 = r0 * 8 + c0;
            const int sq1 = sq0 + 1;
            const int sq2 = sq0 + 8;
            const int sq3 = sq2 + 1;
            const float new_pool = std::max(std::max(rbo[sq0], rbo[sq1]),
                                            std::max(rbo[sq2], rbo[sq3]));
            const size_t pidx = (size_t)bo * kPool2x2Regions + region;
            const float old_pool = pool16[pidx];
            pool16[pidx] = new_pool;
            localPoolDelta[pidx] = new_pool - old_pool;
          }
        }
      }
      const auto tBott1 = profile_now();
      bott_us[(size_t)i] = profile_us(tBott0, tBott1);

      const auto tHidden0 = profile_now();
      if (expertPoolMode == ExpertPoolMode::Gap) {
        for (int bo = 0; bo < ebo; ++bo) {
          const float delta = localGapDelta[(size_t)bo];
          if (std::abs(delta) < 1e-9f)
            continue;
          const float *wt = &ex.wHGT[(size_t)bo * eh];
          for (int out = 0; out < eh; ++out)
            hacc[(size_t)out] += delta * wt[out];
        }
      } else if (expertPoolMode == ExpertPoolMode::Flat) {
        if (dense_dirty) {
          for (int fi = 0; fi < flat_sz; ++fi) {
            const float delta = localFlatDelta[(size_t)fi];
            if (std::abs(delta) < 1e-7f)
              continue;
            const float *wt = &ex.wHT[(size_t)fi * eh];
            FORCE_VECTORIZE
            for (int out = 0; out < eh; ++out)
              hacc[(size_t)out] += delta * wt[out];
          }
        } else {
          for (int bo = 0; bo < ebo; ++bo) {
            for (int k = 0; k < dirty_sq_count; ++k) {
              const int sq = dirty_sq_idx[k];
              const int fi = bo * 64 + sq;
              const float delta = localFlatDelta[(size_t)fi];
              if (std::abs(delta) < 1e-7f)
                continue;
              const float *wt = &ex.wHT[(size_t)fi * eh];
              for (int out = 0; out < eh; ++out)
                hacc[(size_t)out] += delta * wt[out];
            }
          }
        }
      } else if (expertPoolMode == ExpertPoolMode::Pool2x2Avg) {
        const int regions_to_loop =
            dense_dirty ? kPool2x2Regions : dirty_region_count;
        for (int bo = 0; bo < ebo; ++bo) {
          for (int rk = 0; rk < regions_to_loop; ++rk) {
            const int region = dense_dirty ? rk : dirty_region_idx[rk];
            const int pidx = bo * kPool2x2Regions + region;
            const float delta = localPoolDelta[(size_t)pidx];
            if (std::abs(delta) < 1e-9f)
              continue;
            const float *wt = &ex.wH16T[(size_t)pidx * eh];
            FORCE_VECTORIZE
            for (int out = 0; out < eh; ++out)
              hacc[(size_t)out] += delta * wt[out];
          }
        }
      } else {
        const int regions_to_loop =
            dense_dirty ? kPool2x2Regions : dirty_region_count;
        for (int bo = 0; bo < ebo; ++bo) {
          for (int rk = 0; rk < regions_to_loop; ++rk) {
            const int region = dense_dirty ? rk : dirty_region_idx[rk];
            const int pidx = bo * kPool2x2Regions + region;
            const float delta = localPoolDelta[(size_t)pidx];
            if (std::abs(delta) < 1e-9f)
              continue;
            const float *wt = &ex.wH16T[(size_t)pidx * eh];
            FORCE_VECTORIZE
            for (int out = 0; out < eh; ++out)
              hacc[(size_t)out] += delta * wt[out];
          }
        }
      }
      const auto tHidden1 = profile_now();
      hidden_us[(size_t)i] = profile_us(tHidden0, tHidden1);
    });

    for (int i = 0; i < active_count; ++i) {
      profile.incExpertCacheRebuildUs += reb_us[(size_t)i];
      profile.incExpertBottleneckUs += bott_us[(size_t)i];
      profile.incHiddenDeltaUs += hidden_us[(size_t)i];
      new_valid[(size_t)processed_e[(size_t)i]] = 1;
    }
    exValid = new_valid;
  }

  /**
   * @brief Computes the final hidden layer and WDL output for a single expert.
   *
   * Takes the accumulated bottleneck state for the given expert, passes it
   * through the expert's hidden layer (with ReLU), and multiplies by the final
   * Win/Draw/Loss weights.
   *
   * @param e The index of the expert to run.
   * @param out_wdl A 3-element float array where the un-normalized WDL logits
   * will be stored.
   */
  void run_active_expert(int e, float out_wdl[3],
                         const float *curGlobal = nullptr) {
    const auto &shared = shared_weights();
    const auto &ex = shared.experts[(size_t)e];
    const float *hIn = hiddenAcc[(size_t)e].data();
    alignas(64) float hWithGlobal[NET_EXPERT_HIDDEN];
    if (shared.globalInjectMode == GlobalInjectMode::ExpertHidden) {
      for (int h = 0; h < eh; ++h) {
        float s = hIn[h];
        const float *w = &ex.wGlobal[(size_t)h * nGlobals];
        for (int i = 0; i < nGlobals; ++i)
          s += w[i] * curGlobal[i];
        hWithGlobal[h] = s;
      }
      hIn = hWithGlobal;
    }
    run_expert_head_simd(hIn, ex.wWdl.data(),
                         ex.bWdl.data(), eh, out_wdl, ex.wH2.data(),
                         ex.bH2.data(), ex.eh2);
  }

  /**
   * @brief Combines the output of the top 2 routed experts based on their
   * routing weights.
   *
   * Evaluates both experts independently and takes a weighted average of their
   * Win/Draw/Loss logits using the probabilities assigned by the Router gate.
   *
   * @param e0 Index of the best expert.
   * @param e1 Index of the second-best expert.
   * @param w0 Routing weight (probability) for the best expert.
   * @param w1 Routing weight (probability) for the second-best expert.
   * @param out_wdl Array to store the combined WDL logits.
   */
  void run_top2_experts(int e0, int e1, float w0, float w1, float out_wdl[3],
                        const float *curGlobal = nullptr) {
    float wdl0[3] = {0.0f, 0.0f, 0.0f};
    float wdl1[3] = {0.0f, 0.0f, 0.0f};
    run_active_expert(e0, wdl0, curGlobal);
    run_active_expert(e1, wdl1, curGlobal);
    for (int o = 0; o < 3; ++o)
      out_wdl[o] = w0 * wdl0[o] + w1 * wdl1[o];
  }
};
