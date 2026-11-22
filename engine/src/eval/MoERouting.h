#pragma once

/**
 * @file MoERouting.h
 * @brief Mixture of Experts (MoE) routing logic.
 *
 * Provides utility functions to select the top active experts for
 * the neural network based on the input features.
 */

#include <ExpertRouter.hpp>

#include <algorithm>

namespace MoERouting {

/**
 * @brief Smoothly tapers and collapses the top 2 experts into a single expert
 * when the primary expert reaches dominantExpertCutoff.
 *
 * Maps top1Weight in [0.5, dominantExpertCutoff] linearly onto [0.5, 1.0] so
 * there is zero evaluation discontinuity at dominantExpertCutoff, while still
 * executing only 1 expert whenever raw top1Weight >= dominantExpertCutoff.
 *
 * @param top1Weight Weight of the highest ranked expert (modified in place).
 * @param top2Weight Weight of the second highest ranked expert (modified in place).
 * @param dominantExpertCutoff Threshold weight at/above which the second expert is dropped.
 * @return Number of active experts (1 or 2).
 */
inline int collapse_top2_if_dominant(
    float &top1Weight, float &top2Weight,
    float dominantExpertCutoff = 0.8f) {
  if (dominantExpertCutoff <= 0.5f || top1Weight >= dominantExpertCutoff) {
    top1Weight = 1.0f;
    top2Weight = 0.0f;
    return 1;
  }
  if (dominantExpertCutoff < 1.0f && top1Weight > 0.5f) {
    const float scale = 0.5f / (dominantExpertCutoff - 0.5f);
    top1Weight = std::clamp(0.5f + (top1Weight - 0.5f) * scale, 0.5f, 1.0f);
    top2Weight = 1.0f - top1Weight;
  }
  return 2;
}

/**
 * @brief Identifies the top 2 base experts for a given factorized input.
 * 
 * @param inp The factorized input features.
 * @param e0 Output index of the primary expert.
 * @param e1 Output index of the secondary expert.
 * @param w0 Output normalized weight for the primary expert.
 * @param w1 Output normalized weight for the secondary expert.
 */
inline void route_top2_base_experts(const FactorizedInput &inp, int &e0,
                                    int &e1, float &w0, float &w1) {
  ExpertRouter::ExpertWeights weights{};
  ExpertRouter::compute_weights(inp, 0.0f, weights);

  e0 = 0;
  e1 = 1;
  float s0 = weights.weights[0];
  float s1 = weights.weights[1];
  if (s1 > s0) {
    std::swap(e0, e1);
    std::swap(s0, s1);
  }

  for (int e = 2; e < ExpertRouter::NUM_BASE; ++e) {
    const float s = weights.weights[e];
    if (s > s0) {
      s1 = s0;
      e1 = e0;
      s0 = s;
      e0 = e;
    } else if (s > s1) {
      s1 = s;
      e1 = e;
    }
  }

  const float z = s0 + s1;
  if (z > 1e-20f) {
    w0 = s0 / z;
    w1 = s1 / z;
  } else {
    w0 = 0.5f;
    w1 = 0.5f;
  }
}

/**
 * @brief Bitboard-native overload identifying top 2 experts from CompactFactorizedInput.
 */
inline void route_top2_base_experts(const CompactFactorizedInput &inp, int &e0,
                                    int &e1, float &w0, float &w1) {
  using FE = FactorizedFeatureExtractor;

  auto sigmoid_f = [](float x) {
    const float clamped = std::clamp(x, -80.0f, 80.0f);
    return 1.0f / (1.0f + std::exp(-clamped));
  };

  const float phase = inp.global[FE::PHASE];
  const float endgame_factor =
      sigmoid_f((phase - ExpertRouter::PHASE_ENDGAME_THRESHOLD) * 8.0f);
  const float middlegame_factor = 1.0f - endgame_factor;

  const uint64_t us_attacks =
      inp.branchBits[FE::US_PAWN][FE::ATTACKS] |
      inp.branchBits[FE::US_KNIGHT][FE::ATTACKS] |
      inp.branchBits[FE::US_BISHOP][FE::ATTACKS] |
      inp.branchBits[FE::US_ROOK][FE::ATTACKS] |
      inp.branchBits[FE::US_QUEEN][FE::ATTACKS] |
      inp.branchBits[FE::US_KING][FE::ATTACKS];

  const uint64_t them_attacks =
      inp.branchBits[FE::THEM_PAWN][FE::ATTACKS] |
      inp.branchBits[FE::THEM_KNIGHT][FE::ATTACKS] |
      inp.branchBits[FE::THEM_BISHOP][FE::ATTACKS] |
      inp.branchBits[FE::THEM_ROOK][FE::ATTACKS] |
      inp.branchBits[FE::THEM_QUEEN][FE::ATTACKS] |
      inp.branchBits[FE::THEM_KING][FE::ATTACKS];

  float cct = 0.0f;
  if ((them_attacks & inp.branchBits[FE::US_KING][FE::PRESENCE]) != 0ULL)
    cct += ExpertRouter::CCT_WEIGHT_CHECK;
  if ((us_attacks & inp.branchBits[FE::THEM_KING][FE::PRESENCE]) != 0ULL)
    cct += ExpertRouter::CCT_WEIGHT_CHECK;

  if ((us_attacks & inp.branchBits[FE::THEM_PAWN][FE::PRESENCE]) != 0ULL)
    cct += ExpertRouter::PIECE_VALUE_PAWN;
  if ((us_attacks & inp.branchBits[FE::THEM_KNIGHT][FE::PRESENCE]) != 0ULL)
    cct += ExpertRouter::PIECE_VALUE_KNIGHT;
  if ((us_attacks & inp.branchBits[FE::THEM_BISHOP][FE::PRESENCE]) != 0ULL)
    cct += ExpertRouter::PIECE_VALUE_BISHOP;
  const bool them_rook_threatened =
      (us_attacks & inp.branchBits[FE::THEM_ROOK][FE::PRESENCE]) != 0ULL;
  const bool them_queen_threatened =
      (us_attacks & inp.branchBits[FE::THEM_QUEEN][FE::PRESENCE]) != 0ULL;
  if (them_rook_threatened)
    cct += ExpertRouter::PIECE_VALUE_ROOK;
  if (them_queen_threatened)
    cct += ExpertRouter::PIECE_VALUE_QUEEN;

  if ((them_attacks & inp.branchBits[FE::US_PAWN][FE::PRESENCE]) != 0ULL)
    cct += ExpertRouter::PIECE_VALUE_PAWN;
  if ((them_attacks & inp.branchBits[FE::US_KNIGHT][FE::PRESENCE]) != 0ULL)
    cct += ExpertRouter::PIECE_VALUE_KNIGHT;
  if ((them_attacks & inp.branchBits[FE::US_BISHOP][FE::PRESENCE]) != 0ULL)
    cct += ExpertRouter::PIECE_VALUE_BISHOP;
  const bool us_rook_threatened =
      (them_attacks & inp.branchBits[FE::US_ROOK][FE::PRESENCE]) != 0ULL;
  const bool us_queen_threatened =
      (them_attacks & inp.branchBits[FE::US_QUEEN][FE::PRESENCE]) != 0ULL;
  if (us_rook_threatened)
    cct += ExpertRouter::PIECE_VALUE_ROOK;
  if (us_queen_threatened)
    cct += ExpertRouter::PIECE_VALUE_QUEEN;

  if (us_rook_threatened || us_queen_threatened)
    cct += ExpertRouter::CCT_WEIGHT_MAJOR_THREAT;
  if (them_rook_threatened || them_queen_threatened)
    cct += ExpertRouter::CCT_WEIGHT_MAJOR_THREAT;

  const float tactical_strength = sigmoid_f(
      (cct - ExpertRouter::CCT_STRATEGIC_THRESHOLD) /
          (ExpertRouter::CCT_TACTICAL_THRESHOLD -
           ExpertRouter::CCT_STRATEGIC_THRESHOLD) *
          4.0f -
      2.0f);

  const float major_mat =
      (inp.global[FE::US_MAT_ROOK] + inp.global[FE::THEM_MAT_ROOK]) * 2.0f *
          ExpertRouter::PIECE_VALUE_ROOK +
      (inp.global[FE::US_MAT_QUEEN] + inp.global[FE::THEM_MAT_QUEEN]) * 1.0f *
          ExpertRouter::PIECE_VALUE_QUEEN;
  const float minor_mat =
      (inp.global[FE::US_MAT_KNIGHT] + inp.global[FE::THEM_MAT_KNIGHT]) * 2.0f *
          ExpertRouter::PIECE_VALUE_KNIGHT +
      (inp.global[FE::US_MAT_BISHOP] + inp.global[FE::THEM_MAT_BISHOP]) * 2.0f *
          ExpertRouter::PIECE_VALUE_BISHOP;
  const float mat_total = major_mat + minor_mat;
  const float major_ratio = (mat_total < 1e-6f) ? 0.5f : (major_mat / mat_total);

  float raw_base[ExpertRouter::NUM_BASE];
  raw_base[ExpertRouter::TACTICAL] =
      std::max(middlegame_factor * tactical_strength * ExpertRouter::SCORE_MAX,
               ExpertRouter::SCORE_MIN);
  raw_base[ExpertRouter::STRATEGIC] =
      std::max(middlegame_factor * (1.0f - tactical_strength) *
                   ExpertRouter::SCORE_MAX,
               ExpertRouter::SCORE_MIN);
  raw_base[ExpertRouter::MAJOR_END] =
      std::max(endgame_factor * major_ratio * ExpertRouter::SCORE_MAX,
               ExpertRouter::SCORE_MIN);
  raw_base[ExpertRouter::MINOR_END] =
      std::max(endgame_factor * (1.0f - major_ratio) * ExpertRouter::SCORE_MAX,
               ExpertRouter::SCORE_MIN);

  e0 = 0;
  e1 = 1;
  float r0 = raw_base[0];
  float r1 = raw_base[1];
  if (r1 > r0) {
    std::swap(e0, e1);
    std::swap(r0, r1);
  }

  for (int e = 2; e < ExpertRouter::NUM_BASE; ++e) {
    const float r = raw_base[e];
    if (r > r0) {
      r1 = r0;
      e1 = e0;
      r0 = r;
      e0 = e;
    } else if (r > r1) {
      r1 = r;
      e1 = e;
    }
  }

  // Collapse directly when r0 - r1 >= ln(4), avoiding std::exp completely.
  const float diff = r1 - r0;
  if (diff <= -1.38629436f) {
    w0 = 1.0f;
    w1 = 0.0f;
  } else {
    w0 = 1.0f / (1.0f + std::exp(diff));
    w1 = 1.0f - w0;
  }
}

} // namespace MoERouting
