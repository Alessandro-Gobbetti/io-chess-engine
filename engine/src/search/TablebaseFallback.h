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
 * If a unique/clear tablebase move is found, optionally calls infoCallback,
 * sets shared->stop to true, and returns the best move. When search should pick
 * among a constrained set of optimal-WDL root moves (e.g. DRAW / BLESSED_LOSS),
 * populates filterMoves (if non-null) and returns std::nullopt.
 */
std::optional<Move> probeRoot(Board& root, IEvaluator& evalCtx,
                              std::shared_ptr<SearchSharedData>& shared,
                              const InfoCallback& infoCallback,
                              std::vector<Move>* filterMoves = nullptr);

} // namespace TablebaseFallback
