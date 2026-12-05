/**
 * @file TimeManager.cpp
 * @brief Adaptive time management logic.
 *
 * Calculates optimal and hard time limits for a search based on the chosen time control,
 * game phase, and remaining time. Includes logic to stop early if the score drops or if a forced mate is found.
 * @ingroup engine
 */
#include "TimeManager.h"
#include "../uci/UCI.h" // For SearchParams
#include <algorithm>
#include <cmath>

using chess::Color;

// =============================================================================
// Time Control Detection
// =============================================================================

TimeManager::TimeControl TimeManager::detectTimeControl(int64_t baseTimeMs,
                                                        int64_t incrementMs) const {
  // Correspondence: > 1 hour base with no/tiny increment
  if (baseTimeMs > 3600000 && incrementMs < 5000) {
    return TimeControl::CORRESPONDENCE;
  }

  // Consider effective time per move with increment (64-bit prevents overflow)
  // For a 40-move game: effectiveTime = base + 40 * increment
  int64_t effectiveTime = baseTimeMs + 40 * incrementMs;

  // Bullet: < 2 minutes effective
  if (effectiveTime < 120000) {
    return TimeControl::BULLET;
  }
  // Blitz: < 5 minutes effective
  if (effectiveTime < 300000) {
    return TimeControl::BLITZ;
  }
  // Rapid: < 15 minutes effective
  if (effectiveTime < 900000) {
    return TimeControl::RAPID;
  }
  // Classical: >= 15 minutes
  return TimeControl::CLASSICAL;
}

// =============================================================================
// Multiplier Functions
// =============================================================================

float TimeManager::getPhaseMultiplier(float phase) const {
  // phase: 0.0 = opening, 1.0 = endgame
  // Continuous piecewise-linear curve with no cliff across boundaries
  const float p = std::clamp(phase, 0.0f, 1.0f);
  if (p < 0.15f) {
    return config_.openingMultiplier;
  }
  if (p < 0.45f) {
    const float t = (p - 0.15f) / 0.30f;
    return config_.openingMultiplier +
           (config_.middlegameMultiplier - config_.openingMultiplier) * t;
  }
  const float t = (p - 0.45f) / 0.55f;
  return config_.middlegameMultiplier +
         (config_.endgameMultiplier - config_.middlegameMultiplier) * t;
}

float TimeManager::getEvalMultiplier(float evalCp) const {
  float absEval = std::abs(evalCp);

  // Dead equal: most critical - tiny margins matter
  if (absEval < 30.0f) {
    return config_.criticalMultiplier;
  }

  // Slight edge either way: still important decisions
  if (absEval < 100.0f) {
    return config_.edgeMultiplier;
  }

  // Crushing or crushed: reduce slightly, but still verify tactics
  if (absEval > 750.0f) {
    return 0.70f;
  }

  // Clearly winning: convert safely without rushing into blunders
  if (evalCp > 300.0f) {
    return config_.winningMultiplier; // 0.85
  }

  // Clearly losing: find swindle resources
  if (evalCp < -300.0f) {
    return config_.losingMultiplier; // 0.90
  }

  // Middle ground (100-200cp either way): normal thinking
  return 1.0f;
}

float TimeManager::getControlMultiplier(TimeControl control) const {
  switch (control) {
  case TimeControl::BULLET:
    return config_.bulletMultiplier;
  case TimeControl::BLITZ:
    return config_.blitzMultiplier;
  case TimeControl::RAPID:
    return config_.rapidMultiplier;
  case TimeControl::CLASSICAL:
    return config_.classicalMultiplier;
  case TimeControl::CORRESPONDENCE:
    return 1.0f; // Capped separately
  }
  return 1.0f;
}

int TimeManager::estimateMovesRemaining(int moveNumber, float phase,
                                        int movestogo) const {
  // If movestogo is specified, use it with a small buffer
  if (movestogo > 0) {
    return movestogo + (movestogo > 4 ? 2 : 1);
  }

  // Estimate based on phase and move number
  // Average game is ~40 moves, but can vary

  // Opening (phase < 0.2): assume 35-40 moves left
  // Middlegame (0.2-0.6): assume 25-35 moves left
  // Endgame (> 0.6): assume 15-25 moves left

  int baseEstimate;
  if (phase < 0.2f) {
    baseEstimate = 28;
  } else if (phase < 0.6f) {
    baseEstimate = 24;
  } else {
    baseEstimate = 18;
  }

  // Adjust by actual move number (don't double-count)
  int remaining = std::max(14, baseEstimate - moveNumber / 4);

  return remaining;
}

// =============================================================================
// Main Calculation
// =============================================================================

TimeManager::TimeAllocation TimeManager::calculate(const SearchParams &params,
                                                   Color side, float phase,
                                                   float evalCp,
                                                   int moveNumber) const {
  TimeAllocation result{};

  // =============================================
  // Handle special cases
  // =============================================

  // Pondering or infinite: no time limit
  if (params.ponder || params.infinite) {
    result.softLimit = 0;
    result.hardLimit = 0;
    result.emergencyHardLimit = 0;
    result.optimalTime = 0;
    result.panicTime = 0;
    result.control = TimeControl::CLASSICAL;
    return result;
  }

  // Fixed move time
  if (params.movetime > 0) {
    int64_t overhead = std::min(static_cast<int64_t>(config_.moveOverheadMs),
                                static_cast<int64_t>(params.movetime / 5));
    int64_t available = std::max(static_cast<int64_t>(config_.minTimeMs),
                                 params.movetime - overhead);
    result.softLimit = available;
    result.hardLimit = available;
    result.emergencyHardLimit = result.hardLimit;
    result.optimalTime = available;
    result.panicTime = available / 4;
    result.control = TimeControl::RAPID;
    result.isFixedMoveTime = true;
    return result;
  }

  // =============================================
  // Get our time and increment
  // =============================================
  int64_t myTime = (side == Color::WHITE) ? params.wtime : params.btime;
  int64_t myInc = (side == Color::WHITE) ? params.winc : params.binc;
  const int64_t oppTime = (side == Color::WHITE) ? params.btime : params.wtime;

  // No time control (depth/nodes/unclocked search)
  if (!params.hasTime && myInc <= 0) {
    result.softLimit = 0;
    result.hardLimit = 0;
    result.emergencyHardLimit = 0;
    result.optimalTime = 0;
    result.panicTime = 0;
    result.control = TimeControl::CLASSICAL;
    return result;
  }

  // Clock explicitly at <= 0ms: emergency instant move
  if (params.hasTime && myTime <= 0) {
    result.softLimit = 1;
    result.hardLimit = 1;
    result.emergencyHardLimit = 1;
    result.optimalTime = 1;
    result.panicTime = 1;
    result.control = TimeControl::BULLET;
    return result;
  }

  // Increment-only (no clock specified)
  if (myTime <= 0) {
    myTime = myInc;
  }

  // Detect time control
  result.control = detectTimeControl(myTime, myInc);

  // =============================================
  // Correspondence game handling
  // =============================================
  if (result.control == TimeControl::CORRESPONDENCE) {
    // Cap at reasonable time
    constexpr int64_t MAX_CORR_TIME = 60000; // 60 seconds
    result.softLimit = MAX_CORR_TIME / 2;
    result.hardLimit = MAX_CORR_TIME;
    result.emergencyHardLimit = result.hardLimit;
    result.optimalTime = MAX_CORR_TIME * 2 / 3;
    result.panicTime = MAX_CORR_TIME / 4;
    return result;
  }

  // =============================================
  // Calculate available time (never exceed remaining clock minus overhead)
  // =============================================
  int64_t availableTime = std::max<int64_t>(1, myTime - config_.moveOverheadMs);

  // =============================================
  // Estimate moves remaining
  // =============================================
  int movesRemaining =
      estimateMovesRemaining(moveNumber, phase, params.movestogo);

  // =============================================
  // Base time allocation
  // =============================================
  int64_t baseTime = availableTime / movesRemaining;

  // =============================================
  // Increment contribution
  // =============================================
  float incUsage = config_.incrementUsage;

  if (result.control == TimeControl::CLASSICAL) {
    incUsage *= 1.1f;
  }

  if (moveNumber > 40) {
    incUsage = std::min(0.95f, incUsage * 1.10f);
  }

  int64_t incBonus = static_cast<int64_t>(myInc * incUsage);

  // =============================================
  // Apply multipliers
  // =============================================
  float phaseMultiplier = getPhaseMultiplier(phase);
  float evalMultiplier = getEvalMultiplier(evalCp);
  float controlMultiplier =
      (params.movestogo > 0) ? 1.0f : getControlMultiplier(result.control);

  float totalMultiplier = phaseMultiplier * evalMultiplier * controlMultiplier;
  if (params.movestogo > 0 && params.movestogo <= 3) {
    totalMultiplier = std::clamp(totalMultiplier, 0.90f, 1.50f);
  } else {
    totalMultiplier = std::clamp(totalMultiplier, 0.3f, 2.5f);
  }

  // =============================================
  // Calculate optimal time
  // =============================================
  const float openDamp =
      (params.movestogo > 0 || moveNumber <= 0)
          ? 1.0f
          : std::clamp(
                0.45f + 0.55f * (1.0f - std::exp(-0.08f * static_cast<float>(moveNumber))),
                0.45f, 1.0f);

  float behindFactor = 1.0f;
  if (params.hasTime && myTime > 0 && oppTime > 0 && myTime < oppTime) {
    const float ratio = static_cast<float>(myTime) / static_cast<float>(oppTime);
    const float deficit = 0.95f - ratio;
    if (deficit > 0.0f) {
      behindFactor = std::clamp(1.0f - 0.8f * deficit, 0.55f, 1.0f);
    }
  }

  const int64_t undampedOpt =
      static_cast<int64_t>((baseTime + incBonus) * totalMultiplier);
  const int64_t behindDampedOpt =
      static_cast<int64_t>(undampedOpt * behindFactor);
  result.optimalTime =
      static_cast<int64_t>(undampedOpt * openDamp * behindFactor);

  // =============================================
  // Calculate limits
  // =============================================
  int64_t maxTime = availableTime;
  if (params.movestogo > 0) {
    maxTime = std::max<int64_t>(1, (availableTime * 80) / 100);
  } else if (myInc > 0) {
    maxTime = std::min<int64_t>(
        (availableTime * 60) / 100,
        (availableTime * 25) / 100 + static_cast<int64_t>(myInc * 0.90f));
  } else {
    maxTime = (availableTime * 20) / 100;
  }

  result.optimalTime = std::min(result.optimalTime, maxTime);

  // Soft limit: equals optimalTime (Node TM handles easy-move scaling)
  result.softLimit = result.optimalTime;

  // Hard limit: 3x soft (or behind-damped optimal) capped at maxTime
  result.hardLimit =
      std::min(std::max(result.softLimit, behindDampedOpt) * 3, maxTime);
  result.hardLimit = std::max(result.hardLimit, result.softLimit);

  // Panic threshold
  result.panicTime = config_.panicThresholdMs;

  // =============================================
  // Low time adjustments
  // =============================================
  int lowTimeThreshold = (myInc == 0 && result.control == TimeControl::BULLET)
                             ? 20000
                             : 10000;

  if (myTime < lowTimeThreshold) {
    float timeFactor =
        static_cast<float>(myTime) / static_cast<float>(lowTimeThreshold);
    float scale = 0.5f + 0.5f * timeFactor;
    result.softLimit = static_cast<int64_t>(result.softLimit * scale);
    result.hardLimit = static_cast<int64_t>(result.hardLimit * scale);
    result.optimalTime = static_cast<int64_t>(result.optimalTime * scale);

    if (myInc > 0 && availableTime > myInc) {
      const int64_t incFloor = std::min<int64_t>(
          availableTime / 2, static_cast<int64_t>(myInc * 0.75f));
      result.softLimit = std::max(result.softLimit, incFloor);
      const int64_t incHard = std::min<int64_t>(
          (availableTime * 70) / 100,
          std::max((result.softLimit * 3) / 2, myInc));
      result.hardLimit = std::max(result.hardLimit, incHard);
      result.optimalTime = std::max(result.optimalTime, result.softLimit);
    }
  }

  // Panic mode: < 3 seconds
  if (myTime < config_.panicThresholdMs) {
    const int64_t panicCap = (availableTime * 70) / 100;
    const int64_t panicSoft = std::min(
        panicCap, availableTime / 20 + (myInc > 0 ? (myInc * 6) / 10 : 0));
    const int64_t panicHard = std::min(
        panicCap, availableTime / 8 + (myInc > 0 ? (myInc * 8) / 10 : 0));
    result.softLimit = std::min(result.softLimit, panicSoft);
    result.hardLimit = std::min(result.hardLimit, panicHard);
  }

  // Ultra panic: < 1 second (strictly tightening, never increasing)
  if (myTime < config_.ultraPanicMs) {
    const int64_t ultraCap = (availableTime * 60) / 100;
    const int64_t ultraSoft = std::min(
        ultraCap,
        std::max<int64_t>(
            1, availableTime / 25 + (myInc > 0 ? (myInc * 4) / 10 : 0)));
    const int64_t ultraHard = std::min(
        ultraCap,
        std::max<int64_t>(
            1, availableTime / 12 + (myInc > 0 ? (myInc * 6) / 10 : 0)));
    result.softLimit = std::min(result.softLimit, ultraSoft);
    result.hardLimit = std::min(result.hardLimit, ultraHard);
  }

  // Enforce safe bounds: never exceed availableTime
  const int64_t safeMin = std::min<int64_t>(config_.minTimeMs, availableTime);
  result.softLimit = std::clamp(result.softLimit, safeMin, availableTime);
  result.hardLimit = std::clamp(std::max(result.hardLimit, result.softLimit),
                                safeMin, availableTime);
  result.optimalTime = std::clamp(
      std::max(result.optimalTime, result.softLimit), safeMin, availableTime);

  if (myTime < config_.panicThresholdMs) {
    // Never extend past hardLimit in panic/ultra-panic mode.
    result.emergencyHardLimit = result.hardLimit;
  } else {
    const int64_t failLowCap =
        std::max(result.hardLimit, std::min(maxTime, (result.hardLimit * 3) / 2));
    result.emergencyHardLimit =
        std::clamp(failLowCap, result.hardLimit, availableTime);
  }

  return result;
}

// =============================================================================
// Extension Factor (for instability)
// =============================================================================

float TimeManager::getExtensionFactor(int bestMoveChanges,
                                      int scoreDrops) const {
  float extension = 1.0f;

  // Extend for best move changes
  if (bestMoveChanges >= config_.instabilityThreshold) {
    // Logarithmic extension to avoid runaway
    float instability =
        static_cast<float>(bestMoveChanges - config_.instabilityThreshold + 1);
    extension += 0.15f * std::log2(instability + 1.0f);
  }

  // Extend for score drops (position getting worse)
  if (scoreDrops >= 1) {
    extension += 0.15f * std::min(scoreDrops, 5);
  }

  // Cap extension
  return std::min(extension, config_.maxInstabilityExtension);
}

// =============================================================================
// Should Stop
// =============================================================================

bool TimeManager::shouldStop(int64_t elapsed, int depth, int bestMoveChanges,
                             int scoreDrops,
                             const TimeAllocation &allocation) const {
  // No time limit
  if (allocation.softLimit <= 0) {
    return false;
  }

  // Always stop at hard limit
  if (elapsed >= allocation.hardLimit) {
    return true;
  }

  // Need minimum depth
  if (depth < 4) {
    return false;
  }

  // Get extension factor
  float extension = getExtensionFactor(bestMoveChanges, scoreDrops);
  int64_t adjustedSoftLimit =
      static_cast<int64_t>(allocation.softLimit * extension);

  // Stop if past adjusted soft limit
  if (elapsed >= adjustedSoftLimit) {
    return true;
  }

  return false;
}
