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

namespace {
inline int64_t clampMs(int64_t ms) {
  return std::clamp<int64_t>(ms, 0LL, 1LL << 50);
}
} // namespace

// =============================================================================
// Time Control Detection
// =============================================================================

TimeManager::TimeControl TimeManager::detectTimeControl(int64_t baseTimeMs,
                                                        int64_t incrementMs) const {
  baseTimeMs = clampMs(baseTimeMs);
  incrementMs = clampMs(incrementMs);
  // Correspondence: > 24 hours base with no/tiny increment (avoids triggering
  // on >60m Classical time controls)
  if (baseTimeMs > 86400000LL && incrementMs < 5000) {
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

float TimeManager::computeLongGameFactor(int64_t myTime, int64_t myInc,
                                          int64_t initialTimeMs) {
  const int64_t gameBaseMs = std::max(clampMs(myTime), clampMs(initialTimeMs));
  const int64_t effectiveGameMs = gameBaseMs + 40 * clampMs(myInc);
  return std::clamp(
      static_cast<float>(effectiveGameMs - 165000LL) /
          static_cast<float>(480000LL - 165000LL),
      0.0f, 1.0f);
}

float TimeManager::getPhaseMultiplier(float phase, float longGameFactor) const {
  // phase: 0.0 = opening, 1.0 = endgame
  // Blend from aggressive middlegame/bullet curve (longGameFactor=0) to
  // endgame-preserving Rapid/Classical curve (longGameFactor=1).
  const float openMult = 1.00f - 0.05f * longGameFactor;
  const float midMult = 1.15f;
  const float endMult = 0.80f + 0.15f * longGameFactor;
  const float p = std::clamp(phase, 0.0f, 1.0f);
  if (p < 0.15f) {
    return openMult;
  }
  if (p < 0.45f) {
    const float t = (p - 0.15f) / 0.30f;
    return openMult + (midMult - openMult) * t;
  }
  const float t = (p - 0.45f) / 0.55f;
  return midMult + (endMult - midMult) * t;
}

float TimeManager::getEvalMultiplier(float evalCp, float longGameFactor) const {
  const float absEval = std::abs(evalCp);
  const float decidedMult =
      (evalCp >= 0.0f) ? config_.winningMultiplier : config_.losingMultiplier;
  const float critMult = 1.50f - 0.25f * longGameFactor;
  const float edgeMult = 1.20f - 0.10f * longGameFactor;

  if (absEval <= 50.0f) {
    const float t = absEval / 50.0f;
    return critMult + (edgeMult - critMult) * t;
  }
  if (absEval <= 200.0f) {
    const float t = (absEval - 50.0f) / 150.0f;
    return edgeMult + (1.00f - edgeMult) * t;
  }
  if (absEval <= 500.0f) {
    const float t = (absEval - 200.0f) / 300.0f;
    return 1.00f + (decidedMult - 1.00f) * t;
  }
  if (absEval < 900.0f) {
    const float t = (absEval - 500.0f) / 400.0f;
    return decidedMult + (0.70f - decidedMult) * t;
  }
  return 0.70f;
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
                                        int movestogo, bool hasInc,
                                        float longGameFactor) const {
  // If movestogo is specified, use it directly when 1, else with a small buffer
  if (movestogo > 0) {
    return (movestogo == 1) ? 1 : (movestogo + (movestogo > 4 ? 2 : 1));
  }

  // Bullet endpoint: aggressive middlegame/early curve (28/24/18 - move/4, floor 14).
  const float baseBullet =
      (phase < 0.2f) ? 28.0f : ((phase < 0.6f) ? 24.0f : 18.0f);
  const float bulletRem =
      std::max(14.0f, baseBullet - static_cast<float>(moveNumber) * 0.25f);

  // Rapid/Classical endpoint: steady pacing reserving clock for long endgames.
  const int clampedMove = std::clamp(moveNumber, 1, 40);
  const float rapidRem =
      !hasInc
          ? std::max(20.0f, 34.0f - 0.35f * static_cast<float>(clampedMove))
          : std::max(18.0f, 36.0f - 0.45f * static_cast<float>(clampedMove));

  return std::max(
      14, static_cast<int>(
              std::lround(bulletRem + (rapidRem - bulletRem) * longGameFactor)));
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
  if (params.hasMovetime || params.movetime > 0) {
    const int64_t mt = std::max<int64_t>(1, clampMs(params.movetime));
    const int64_t available =
        std::max<int64_t>(1, mt - std::max<int64_t>(0, config_.moveOverheadMs));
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
  int64_t myInc = clampMs((side == Color::WHITE) ? params.winc : params.binc);
  const int64_t oppTime =
      clampMs((side == Color::WHITE) ? params.btime : params.wtime);
  const int64_t initialTimeMs = clampMs(params.initialTimeMs);
  const bool hasMyTime =
      (side == Color::WHITE) ? params.hasWTime : params.hasBTime;
  const bool hasOppTime =
      (side == Color::WHITE) ? params.hasBTime : params.hasWTime;

  // No time control for our side (depth/nodes/unclocked search)
  if (!hasMyTime && myInc <= 0) {
    result.softLimit = 0;
    result.hardLimit = 0;
    result.emergencyHardLimit = 0;
    result.optimalTime = 0;
    result.panicTime = 0;
    result.control = TimeControl::CLASSICAL;
    return result;
  }

  // Clock explicitly at <= 0ms: emergency instant move
  if (hasMyTime && myTime <= 0) {
    result.softLimit = 1;
    result.hardLimit = 1;
    result.emergencyHardLimit = 1;
    result.optimalTime = 1;
    result.panicTime = 1;
    result.control = TimeControl::BULLET;
    return result;
  }

  myTime = clampMs(myTime);

  // Increment-only (no clock specified)
  if (myTime <= 0) {
    myTime = myInc;
  }

  // Detect time control from game's true effective clock when known
  const int64_t gameBaseMs = std::max(myTime, initialTimeMs);
  result.control = detectTimeControl(gameBaseMs, myInc);
  const float longGameFactor =
      computeLongGameFactor(myTime, myInc, initialTimeMs);
  result.longGameFactor = longGameFactor;

  // =============================================
  // Correspondence game handling
  // =============================================
  constexpr int64_t MAX_CORR_TIME = 60000; // 60 seconds
  if (result.control == TimeControl::CORRESPONDENCE && myTime > 600000LL) {
    // Cap at reasonable time while strictly respecting remaining clock;
    // when low on time (<= 10 min), fall through to normal pacing/panic.
    const int64_t availableTime =
        std::max<int64_t>(1, myTime - config_.moveOverheadMs);
    result.hardLimit = std::min(MAX_CORR_TIME, availableTime);
    result.softLimit = std::min(MAX_CORR_TIME / 2, result.hardLimit);
    result.emergencyHardLimit = result.hardLimit;
    result.optimalTime = std::min(MAX_CORR_TIME * 2 / 3, result.softLimit);
    result.panicTime = std::min(MAX_CORR_TIME / 4, result.softLimit);
    return result;
  }

  // =============================================
  // Calculate available time (never exceed remaining clock minus overhead)
  // =============================================
  int64_t availableTime = std::max<int64_t>(1, myTime - config_.moveOverheadMs);

  // =============================================
  // Estimate moves remaining
  // =============================================
  int movesRemaining = estimateMovesRemaining(moveNumber, phase, params.movestogo,
                                              myInc > 0, longGameFactor);

  // =============================================
  // Base time allocation (multi-move overhead + TC-scaled sudden-death reserve)
  // =============================================
  const int64_t netOverheadPerMove =
      std::max<int64_t>(0, static_cast<int64_t>(config_.moveOverheadMs) - myInc);
  const int64_t futureOverhead =
      (params.movestogo == 1)
          ? 0
          : std::min<int64_t>((availableTime * 20) / 100,
                              netOverheadPerMove *
                                  std::min(15, std::max(0, movesRemaining - 1)));
  const int64_t maxReserve = std::max<int64_t>(
      400, static_cast<int64_t>(std::lround(1200.0f * longGameFactor)));
  const int64_t sdReserve = (myInc == 0 && params.movestogo <= 0)
                                ? std::min<int64_t>(maxReserve, availableTime / 12)
                                : 0;
  const int64_t pacedTime =
      std::max<int64_t>(1, availableTime - futureOverhead - sdReserve);
  int64_t baseTime = pacedTime / movesRemaining;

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
  // Apply multipliers (to baseTime only, never inflating incBonus)
  // =============================================
  float phaseMultiplier = getPhaseMultiplier(phase, longGameFactor);
  float evalMultiplier = getEvalMultiplier(evalCp, longGameFactor);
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
  const float openBase = 0.45f;
  const float openRate = 0.08f - 0.01f * longGameFactor;
  const float openDamp =
      (params.movestogo > 0 || moveNumber <= 0)
          ? 1.0f
          : std::clamp(
                openBase + (1.0f - openBase) *
                               (1.0f - std::exp(-openRate * static_cast<float>(moveNumber))),
                openBase, 1.0f);
  const float incOpenDamp =
      (params.movestogo > 0) ? 1.0f : std::min(1.0f, openDamp + 0.20f);

  float behindFactor = 1.0f;
  if (hasMyTime && hasOppTime && myTime > 0 && oppTime > 0 &&
      myTime < oppTime && (myInc == 0 || myTime < 60000 + 20 * myInc)) {
    const float ratio = static_cast<float>(myTime) / static_cast<float>(oppTime);
    const float deficit = 0.92f - ratio;
    if (deficit > 0.0f) {
      behindFactor = std::clamp(1.0f - 0.55f * deficit, 0.75f, 1.0f);
    }
  }

  int64_t undampedOpt =
      static_cast<int64_t>(static_cast<float>(baseTime) * totalMultiplier) +
      incBonus;
  int64_t rawOpt = static_cast<int64_t>(
      (static_cast<float>(baseTime) * totalMultiplier * openDamp +
       static_cast<float>(incBonus) * incOpenDamp) *
      behindFactor);
  if (params.ponderEnabled && params.movestogo <= 0 &&
      myTime > config_.panicThresholdMs) {
    undampedOpt = (undampedOpt * 5) / 4;
    rawOpt = (rawOpt * 5) / 4;
  }
  const int64_t behindDampedOpt =
      static_cast<int64_t>(static_cast<float>(undampedOpt) * behindFactor);
  result.optimalTime = rawOpt;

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

  // Enforce safe bounds: never exceed availableTime and preserve soft <= optimal <= hard
  const int64_t safeMin =
      (myTime < config_.ultraPanicMs)
          ? 1LL
          : std::min<int64_t>(config_.minTimeMs, availableTime);
  if (result.control == TimeControl::CORRESPONDENCE) {
    result.softLimit = std::min(result.softLimit, MAX_CORR_TIME / 2);
    result.hardLimit = std::min(result.hardLimit, MAX_CORR_TIME);
  }
  result.softLimit = std::clamp(result.softLimit, safeMin, availableTime);
  result.hardLimit = std::clamp(std::max(result.hardLimit, result.softLimit),
                                safeMin, availableTime);
  result.optimalTime =
      std::clamp(result.optimalTime, result.softLimit, result.hardLimit);

  if (myTime < config_.panicThresholdMs) {
    // Never extend past hardLimit in panic/ultra-panic mode.
    result.emergencyHardLimit = result.hardLimit;
  } else {
    const int64_t failLowCap =
        std::max(result.hardLimit, std::min(maxTime, (result.hardLimit * 3) / 2));
    result.emergencyHardLimit =
        std::clamp(failLowCap, result.hardLimit, availableTime);
    if (result.control == TimeControl::CORRESPONDENCE) {
      result.emergencyHardLimit =
          std::min(result.emergencyHardLimit, MAX_CORR_TIME);
    }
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
