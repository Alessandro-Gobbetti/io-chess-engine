/**
 * @file WDLNormalizer.hpp
 * @brief Conversion from raw evaluation strings to WDL (Win/Draw/Loss) probabilities.
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <string_view>

/**
 * WDL (Win/Draw/Loss) output structure.
 * Used as training labels for the MoE model.
 */
struct WDLOutput {
  float win;  // Probability of winning (0.0 - 1.0)
  float draw; // Probability of draw (0.0 - 1.0)
  float loss; // Probability of losing (0.0 - 1.0)
};

/**
 * WDLNormalizer - Converts eval strings to WDL probabilities.
 *
 * Uses:
 *   - Sigmoid with SCALE=272 (Lichess constant) for centipawn → win probability
 *   - Side-to-Move perspective (positive = we are winning)
 */
class WDLNormalizer {
public:
  // Lichess constant: 1 / 0.00368208 = 271.58
  // Tuned on millions of real games
  static constexpr float SCALE = 1.0f / 0.00368208f;

  // Large CP value for mate scores (for router)
  static constexpr float MATE_CP = 15000.0f;

  /**
   * Parse eval string into WDL (Side-to-Move perspective).
   *
   * CSV evals are from White's perspective. This function converts to the
   * current player's perspective first, then computes smooth, symmetric WDL
   * probabilities whose expected score W + 0.5*D equals sigmoid(cp_stm / SCALE)
   * so WDLConverter::convert() is its exact mathematical inverse.
   *
   * @param eval_str         Raw eval string: "35", "-400", "#5", "#-3"
   * @param is_white_to_move True if White is the side to move
   * @return WDLOutput with probabilities summing to 1.0 (from STM perspective)
   */
  static WDLOutput convert(std::string_view eval_str, bool is_white_to_move) {
    if (eval_str.find('#') != std::string_view::npos) {
      return handle_mate(eval_str, is_white_to_move);
    }

    float cp_white = 0.0f;
    if (!parse_float(eval_str, cp_white)) {
      // Fallback to equal position (0 cp => s = 0.5 => {0.25, 0.50, 0.25})
      return {0.25f, 0.50f, 0.25f};
    }

    const float cp_stm = is_white_to_move ? cp_white : -cp_white;
    return handle_centipawns(cp_stm);
  }

  /**
   * Extract raw centipawns for ExpertRouter (Killer/Survivor thresholds).
   * Returns value from Side-to-Move perspective: positive = STM is winning.
   *
   * @param eval_str         Raw eval string
   * @param is_white_to_move True if White is to move
   * @return Centipawn value (positive = side to move is winning)
   */
  static float to_centipawns(std::string_view eval_str,
                             bool is_white_to_move) {
    if (eval_str.find('#') != std::string_view::npos) {
      int moves = 0;
      if (!parse_mate_int(eval_str, moves)) {
        return 0.0f;
      }
      // Mate in 0 means side to move has already been checkmated.
      if (moves == 0) {
        return -MATE_CP;
      }
      const float mag = std::max(0.0f, MATE_CP - std::abs(moves) * 10.0f);
      const float cp_white = (moves > 0) ? mag : -mag;
      return is_white_to_move ? cp_white : -cp_white;
    }

    float cp_white = 0.0f;
    if (!parse_float(eval_str, cp_white)) {
      return 0.0f;
    }
    return is_white_to_move ? cp_white : -cp_white;
  }

private:
  static bool parse_float(std::string_view sv, float &out) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t'))
      sv.remove_prefix(1);
    if (sv.empty())
      return false;
    char buf[64];
    const size_t n = std::min(sv.size(), sizeof(buf) - 1);
    std::copy_n(sv.data(), n, buf);
    buf[n] = '\0';
    char *endptr = nullptr;
    out = std::strtof(buf, &endptr);
    return endptr != buf;
  }

  static bool parse_mate_int(std::string_view sv, int &out) {
    char buf[64];
    size_t idx = 0;
    for (char c : sv) {
      if (c != '#' && c != ' ' && c != '\t' && c != '\r') {
        if (idx + 1 < sizeof(buf))
          buf[idx++] = c;
      }
    }
    if (idx == 0)
      return false;
    buf[idx] = '\0';
    char *endptr = nullptr;
    out = static_cast<int>(std::strtol(buf, &endptr, 10));
    return endptr != buf;
  }
  /**
   * Convert Side-to-Move centipawn score to smooth, symmetric WDL probabilities.
   *
   * Expected score: s = 1 / (1 + exp(-cp_stm / SCALE))
   * Independent half-point (Davidson/binomial) decomposition:
   *   W = s^2,  D = 2*s*(1 - s),  L = (1 - s)^2
   *
   * Properties:
   *   - Smooth (C^inf) across cp = 0: at 0 cp, W=0.25, D=0.50, L=0.25
   *   - Symmetric: negating cp swaps W <-> L identically (no White/Black bias)
   *   - Exact inverse with WDLConverter: W + 0.5*D = s^2 + s*(1-s) = s
   */
  static WDLOutput handle_centipawns(float cp_stm) {
    const float x = std::clamp(cp_stm / SCALE, -80.0f, 80.0f);
    const float s = 1.0f / (1.0f + std::exp(-x));

    const float w = s * s;
    const float d = 2.0f * s * (1.0f - s);
    const float l = (1.0f - s) * (1.0f - s);
    const float sum = w + d + l;

    return {w / sum, d / sum, l / sum};
  }

  /**
   * Convert CSV mate score (White's perspective) to Side-to-Move WDL.
   * "#5" = White mates in 5, "#-3" = Black mates in 3, "#0" = STM checkmated.
   */
  static WDLOutput handle_mate(std::string_view s, bool is_white_to_move) {
    int moves = 0;
    if (!parse_mate_int(s, moves)) {
      return {0.25f, 0.50f, 0.25f};
    }

    if (moves == 0) {
      return {0.0f, 0.0f, 1.0f};
    }

    const bool white_wins = (moves > 0);
    const bool stm_wins = (white_wins == is_white_to_move);
    if (stm_wins) {
      return {1.0f, 0.0f, 0.0f};
    }
    return {0.0f, 0.0f, 1.0f};
  }
};
