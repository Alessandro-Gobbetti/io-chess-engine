#pragma once

/**
 * @file TablebaseFallback.h
 * @brief Integration of Syzygy tablebases at the root search node.
 */

#include "ISearch.h"
#include "../eval/IEvaluator.h"
#include <optional>
#include <memory>
#include <vector>

namespace TablebaseFallback {

/**
 * @brief Probes the tablebase at the root node.
 * 
 * If a tablebase move is selected immediately (WIN, DRAW, CURSED_WIN, or
 * BLESSED_LOSS), optionally calls infoCallback, sets shared->stop to true,
 * and returns the chosen move. For LOSS (where maximum resistance search is
 * preferred), returns std::nullopt. Clears filterMoves (if non-null) on entry.
 */
std::optional<Move> probeRoot(Board& root, IEvaluator& evalCtx,
                              std::shared_ptr<SearchSharedData>& shared,
                              const InfoCallback& infoCallback,
                              std::vector<Move>* filterMoves = nullptr);

} // namespace TablebaseFallback
