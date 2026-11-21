#pragma once

/**
 * @file WDLConverter.hpp
 * @brief Converts neural network WDL outputs to centipawns.
 *
 * IMPORTANT: This is the exact inverse of WDLNormalizer::handle_centipawns().
 *
 * Training (WDLNormalizer.hpp):
 *   s = sigmoid(cp_stm / SCALE)
 *   w = s^2,  d = 2*s*(1 - s),  l = (1 - s)^2
 *
 * Inverse derivation (this file, neutral aggression = 0):
 *   expected_score = w + 0.5 * d = s^2 + s*(1 - s) = s
 *   cp_stm = SCALE * ln(s / (1 - s))
 *
 * Features:
 *   - Exact round-trip inversion of WDLNormalizer
 *   - Aggression parameter for playstyle tuning (-1.0 to +1.0)
 */

#include <algorithm>
#include <cmath>

/**
 * @class WDLConverter
 * @brief Handles conversion between Win-Draw-Loss probabilities and centipawn scores.
 */
class WDLConverter {
public:
  /**
   * @struct WDL
   * @brief Holds Win, Draw, and Loss probabilities.
   */
  struct WDL {
    float win, draw, loss;
  };

  // Score ranges
  static constexpr int MAX_CP = 15000;

  // Lichess constant: 1 / 0.00368208 (exact, from WDLNormalizer.hpp)
  static constexpr float WDL_SCALE = 1.0f / 0.00368208f;

  // Aggression parameter: -1.0 = defensive, 0 = neutral, +1.0 = aggressive
  float aggression = 0.0f;

  /**
   * Convert WDL to centipawn evaluation.
   *
   * @param win       Win probability [0, 1]
   * @param draw      Draw probability [0, 1]
   * @param loss      Loss probability [0, 1]
   * @return Centipawn score (positive = STM is winning)
   */
  int convert(float win, float draw, float loss, float aggressionSign = 1.0f) const {
    return convertWDL(win, draw, loss, aggressionSign);
  }

private:
  /**
   * Convert WDL to centipawns - exact inverse of WDLNormalizer.
   *
   * For W = s^2, D = 2*s*(1-s), L = (1-s)^2 and aggression = 0:
   *   win_adj = W + 0.5 * D = s
   *   loss_adj = L + 0.5 * D = 1 - s
   *   win_ratio = win_adj / (win_adj + loss_adj) = s
   *   cp = lround(SCALE * ln(win_ratio / (1 - win_ratio)))
   *
   * Aggression adjusts draw credit from the root side's perspective
   * (aggressionSign = +1 when STM == root, -1 when STM != root) before
   * computing the expected-score ratio.
   */
  int convertWDL(float win, float draw, float loss,
                 float aggressionSign = 1.0f) const {
    // Aggression adjusts how draws affect win/loss perception from the root
    // player's perspective so scores do not oscillate between odd/even plies.
    float draw_to_win = 0.5f - (aggression * aggressionSign) * 0.3f;
    draw_to_win = std::clamp(draw_to_win, 0.0f, 1.0f);

    // Adjust win/loss with draw allocation
    float win_adj = win + draw * draw_to_win;
    float loss_adj = loss + draw * (1.0f - draw_to_win);

    // Extract expected score s in (0, 1)
    float total = win_adj + loss_adj;
    if (total < 1e-6f) {
      return 0; // Draw-only position
    }
    float win_ratio = win_adj / total;

    // Clamp to avoid log(0) or log(inf)
    win_ratio = std::clamp(win_ratio, 1e-6f, 1.0f - 1e-6f);

    // Inverse sigmoid: cp = SCALE * ln(win_ratio / (1 - win_ratio))
    int cp = static_cast<int>(
        std::lround(WDL_SCALE * std::log(win_ratio / (1.0f - win_ratio))));

    // Clamp to non-mate range
    return std::clamp(cp, -MAX_CP, MAX_CP);
  }
};
