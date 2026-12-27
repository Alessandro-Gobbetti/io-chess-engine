/**
 * @file TablebaseFallback.cpp
 * @brief Tablebase integration fallback logic.
 *
 * Provides a fallback mechanism to probe Syzygy tablebases at the root 
 * or during search to perfectly evaluate endgame positions.
 * @ingroup engine
 */
#include "TablebaseFallback.h"
#include "../tablebases/Tablebase.h"
#include "../uci/UCI.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

namespace TablebaseFallback {

std::optional<Move> probeRoot(Board& root, IEvaluator& evalCtx,
                              std::shared_ptr<SearchSharedData>& shared,
                              const InfoCallback& infoCallback,
                              std::vector<Move>* filterMoves) {
  if (filterMoves) {
    filterMoves->clear();
  }
  if (!Tablebase::available(root)) {
    return std::nullopt;
  }

  std::vector<Tablebase::RootMoveResult> allRootMoves;
  auto tbResult = Tablebase::probeRoot(root, &allRootMoves);
  if (tbResult) {
    if (shared) {
      shared->tbHits.fetch_add(1, std::memory_order_relaxed);
    }

    Move tbMove = std::get<0>(*tbResult);
    Tablebase::WDL wdl = std::get<1>(*tbResult);
    int dtz = std::get<2>(*tbResult);

    // If position is a TB WIN or CURSED_WIN (e.g. halfMoveClock == 100), prefer
    // an immediate mate-in-1 if available.
    if (wdl == Tablebase::WDL::WIN || wdl == Tablebase::WDL::CURSED_WIN) {
      Movelist legalMoves;
      MoveGen::generateLegalMoves(legalMoves, root);
      for (const Move &m : legalMoves) {
        Board testBoard = root;
        testBoard.makeMove(m);
        if (testBoard.inCheck()) {
          Movelist oppMoves;
          MoveGen::generateLegalMoves(oppMoves, testBoard);
          if (oppMoves.empty()) {
            if (infoCallback) {
              std::vector<Move> pv = {m};
              infoCallback(0, SearchConstants::MATE_SCORE - 1, 0, 0, pv, 0);
            }
            if (shared) {
              shared->stop = true;
            }
            return m;
          }
        }
      }
    }

    // In LOSS / BLESSED_LOSS positions, claim an immediate 3-fold or 50-move
    // draw first if a legal move reaches one without being checkmate.
    if (wdl == Tablebase::WDL::LOSS || wdl == Tablebase::WDL::BLESSED_LOSS) {
      Movelist legalMoves;
      MoveGen::generateLegalMoves(legalMoves, root);
      for (const Move &m : legalMoves) {
        Board testBoard = root;
        testBoard.makeMove(m);
        bool notCheckmate = true;
        if (testBoard.inCheck()) {
          Movelist oppMoves;
          MoveGen::generateLegalMoves(oppMoves, testBoard);
          notCheckmate = !oppMoves.empty();
        }
        if (notCheckmate &&
            (testBoard.isRepetition(2) || testBoard.halfMoveClock() >= 100)) {
          if (infoCallback) {
            std::vector<Move> pv = {m};
            infoCallback(0, SearchConstants::DRAW_SCORE, 0, 0, pv, 0);
          }
          if (shared) {
            shared->stop = true;
          }
          return m;
        }
      }

      if (wdl == Tablebase::WDL::LOSS) {
        if (shared) {
          shared->disableTablebase.store(true, std::memory_order_relaxed);
        }
        {
          std::lock_guard<std::mutex> lk(uciStdoutMutex());
          std::cout << "info string TB: root LOSS, searching for maximum resistance"
                    << std::endl;
        }
        return std::nullopt;
      }

      const int rule50 = static_cast<int>(root.halfMoveClock());
      bool foundBlessed = false;
      Move bestBlessedMove = tbMove;
      int bestBlessedDtz = dtz;
      bool bestBlessedImmediateDraw = false;
      bool bestBlessedPreferNonZeroing = false;
      int bestBlessedEffectiveDtz = -1;
      bool bestBlessedRepeats = false;
      float bestBlessedScore = -1e9f;

      for (const auto &cand : allRootMoves) {
        if (cand.wdl != Tablebase::WDL::BLESSED_LOSS) {
          continue;
        }
        Board testBoard = root;
        testBoard.makeMove(cand.move);
        const bool immediateDraw =
            (testBoard.isGameOver().second == chess::GameResult::DRAW);
        const bool repeats = testBoard.isRepetition(1);
        const Piece movingPiece = root.at(cand.move.from());
        const bool isZeroing = (movingPiece.type() == PieceType::PAWN) ||
                               (cand.move.typeOf() == Move::PROMOTION) ||
                               root.isCapture(cand.move);
        const int effectiveDtz = isZeroing ? cand.dtz : (cand.dtz + rule50);
        const bool preferNonZeroing = (rule50 > 0 && !isZeroing);
        const float score = -evalCtx.evaluate(testBoard);

        bool better = !foundBlessed;
        if (!better) {
          if (immediateDraw != bestBlessedImmediateDraw) {
            better = immediateDraw;
          } else if (preferNonZeroing != bestBlessedPreferNonZeroing) {
            better = preferNonZeroing;
          } else if (effectiveDtz != bestBlessedEffectiveDtz) {
            better = (effectiveDtz > bestBlessedEffectiveDtz);
          } else if (repeats != bestBlessedRepeats) {
            better = repeats;
          } else {
            better = (score > bestBlessedScore);
          }
        }

        if (better) {
          foundBlessed = true;
          bestBlessedMove = cand.move;
          bestBlessedDtz = cand.dtz;
          bestBlessedImmediateDraw = immediateDraw;
          bestBlessedPreferNonZeroing = preferNonZeroing;
          bestBlessedEffectiveDtz = effectiveDtz;
          bestBlessedRepeats = repeats;
          bestBlessedScore = score;
        }
      }

      if (foundBlessed) {
        tbMove = bestBlessedMove;
        dtz = bestBlessedDtz;
      }
    }

    // In DRAW positions, select directly from optimal-WDL TB candidates using
    // 1-ply tie-breaking (claim immediate draw when defending/equal; keep play
    // alive without repeating when pressing).
    if (wdl == Tablebase::WDL::DRAW) {
      const float rootEval = evalCtx.evaluate(root);
      const bool pressing = (rootEval > 50.0f);

      bool foundDraw = false;
      Move bestDrawMove = tbMove;
      int bestDrawTier = -1;
      float bestDrawRank = -1e9f;

      for (const auto &cand : allRootMoves) {
        if (cand.wdl != Tablebase::WDL::DRAW) {
          continue;
        }
        Board testBoard = root;
        testBoard.makeMove(cand.move);
        const bool immediateDraw =
            (testBoard.isGameOver().second == chess::GameResult::DRAW);
        const bool repeats = testBoard.isRepetition(1);
        const float score = -evalCtx.evaluate(testBoard);

        int tier = 0;
        float rank = score;
        if (!pressing) {
          tier = immediateDraw ? 1 : 0;
          rank = score + (repeats ? 50.0f : 0.0f);
        } else {
          if (!immediateDraw && !repeats) {
            tier = 2;
          } else if (!immediateDraw && repeats) {
            tier = 1;
          } else {
            tier = 0;
          }
        }

        if (!foundDraw || tier > bestDrawTier ||
            (tier == bestDrawTier && rank > bestDrawRank)) {
          foundDraw = true;
          bestDrawMove = cand.move;
          bestDrawTier = tier;
          bestDrawRank = rank;
        }
      }

      if (foundDraw) {
        tbMove = bestDrawMove;
        dtz = 0;
      }
    }

    // In CURSED_WIN positions, select directly from optimal-WDL TB candidates,
    // avoiding immediate draws/repetitions when possible and minimizing DTZ.
    if (wdl == Tablebase::WDL::CURSED_WIN) {
      bool foundCursed = false;
      Move bestCursedMove = tbMove;
      int bestCursedDtz = dtz;
      int bestCursedTier = -1;
      float bestCursedScore = -1e9f;

      for (const auto &cand : allRootMoves) {
        if (cand.wdl != Tablebase::WDL::CURSED_WIN) {
          continue;
        }
        Board testBoard = root;
        testBoard.makeMove(cand.move);
        const bool immediateDraw =
            (testBoard.isGameOver().second == chess::GameResult::DRAW);
        const bool repeats = testBoard.isRepetition(1);
        const float score = -evalCtx.evaluate(testBoard);

        int tier = 0;
        if (!immediateDraw && !repeats) {
          tier = 2;
        } else if (!immediateDraw && repeats) {
          tier = 1;
        }

        bool better = !foundCursed;
        if (!better) {
          if (tier != bestCursedTier) {
            better = (tier > bestCursedTier);
          } else if (cand.dtz != bestCursedDtz) {
            better = (cand.dtz < bestCursedDtz);
          } else {
            better = (score > bestCursedScore);
          }
        }

        if (better) {
          foundCursed = true;
          bestCursedMove = cand.move;
          bestCursedDtz = cand.dtz;
          bestCursedTier = tier;
          bestCursedScore = score;
        }
      }

      if (foundCursed) {
        tbMove = bestCursedMove;
        dtz = bestCursedDtz;
      }
    }

    // Note: DTZ does not distinguish mate speed.
    // For promotion moves, prefer Queen promotion whenever it is TB-winning
    // (avoiding noisy underpromotions when NN WDL saturates), and only fall
    // back to NN eval across winning underpromotions if Queen does not win.
    if (wdl == Tablebase::WDL::WIN && tbMove.typeOf() == Move::PROMOTION) {
      std::vector<std::pair<Move, int>> winningPromos; // (move, eval)
      Move queenWinMove = Move(0);

      const PieceType promoTypes[] = {PieceType::QUEEN, PieceType::ROOK,
                                      PieceType::BISHOP, PieceType::KNIGHT};

      for (PieceType pt : promoTypes) {
        Move promo =
            Move::make<Move::PROMOTION>(tbMove.from(), tbMove.to(), pt);

        Board testBoard = root;
        testBoard.makeMove(promo);
        if (testBoard.inCheck()) {
          Movelist oppMoves;
          MoveGen::generateLegalMoves(oppMoves, testBoard);
          if (oppMoves.empty()) {
            winningPromos.push_back({promo, SearchConstants::MATE_SCORE});
            if (pt == PieceType::QUEEN && queenWinMove == Move(0)) {
              queenWinMove = promo;
            }
            continue;
          }
        }

        // Check if this promotion is winning in TB
        auto promoWdl = Tablebase::probeWDL(testBoard);

        // If winning (opponent's view = LOSS), add to candidates
        if (promoWdl && *promoWdl == Tablebase::WDL::LOSS) {
          if (pt == PieceType::QUEEN && queenWinMove == Move(0)) {
            queenWinMove = promo;
          }
          // Evaluate with NN as tie-breaker if Queen does not win
          int eval = static_cast<int>(std::lround(-evalCtx.evaluate(testBoard)));
          winningPromos.push_back({promo, eval});
        }
      }

      if (!winningPromos.empty()) {
        Move chosenPromo = tbMove;
        auto mateIt = std::find_if(
            winningPromos.begin(), winningPromos.end(),
            [](const auto &p) { return p.second == SearchConstants::MATE_SCORE; });
        if (mateIt != winningPromos.end()) {
          chosenPromo = mateIt->first;
        } else if (queenWinMove != Move(0)) {
          chosenPromo = queenWinMove;
        } else {
          auto best = std::max_element(
              winningPromos.begin(), winningPromos.end(),
              [](const auto &a, const auto &b) { return a.second < b.second; });
          chosenPromo = best->first;
        }

        if (chosenPromo != tbMove) {
          {
            std::lock_guard<std::mutex> lk(uciStdoutMutex());
            std::cout << "info string TB: picked "
                      << chess::uci::moveToUci(chosenPromo)
                      << " over TB promotion suggestion" << std::endl;
          }
          tbMove = chosenPromo;
          for (const auto &cand : allRootMoves) {
            if (cand.move == tbMove) {
              dtz = cand.dtz;
              break;
            }
          }
        }
      }
    }

    // Found TB move - check for repetition in winning lines
    bool cxRepetition = false;
    {
      Board testBoard = root;
      testBoard.makeMove(tbMove);
      // Strict 2-fold repetition check for safety in winning lines
      if (testBoard.isRepetition(1)) {
        cxRepetition = true;
      }
    }

    bool acceptTbMove = true;
    if (cxRepetition) {
      if (wdl == Tablebase::WDL::WIN) {
        bool foundAlternative = false;
        Tablebase::RootMoveResult bestAlt{};
        for (const auto &cand : allRootMoves) {
          if (cand.move == tbMove)
            continue;
          if (cand.wdl != Tablebase::WDL::WIN)
            continue;

          Board testBoard = root;
          testBoard.makeMove(cand.move);
          if (testBoard.isRepetition(1))
            continue;

          if (!foundAlternative || cand.dtz < bestAlt.dtz) {
            bestAlt = cand;
            foundAlternative = true;
          }
        }

        if (foundAlternative) {
          {
            std::lock_guard<std::mutex> lk(uciStdoutMutex());
            std::cout << "info string TB: Root move "
                      << chess::uci::moveToUci(tbMove)
                      << " repeats; using non-repeating TB move "
                      << chess::uci::moveToUci(bestAlt.move) << std::endl;
          }
          tbMove = bestAlt.move;
          wdl = bestAlt.wdl;
          dtz = bestAlt.dtz;
        } else {
          {
            std::lock_guard<std::mutex> lk(uciStdoutMutex());
            std::cout << "info string TB: Root move "
                      << chess::uci::moveToUci(tbMove)
                      << " leads to repetition. Rejecting to search."
                      << std::endl;
          }
          if (filterMoves) {
            filterMoves->clear();
            for (const auto &cand : allRootMoves) {
              if (cand.wdl == Tablebase::WDL::WIN) {
                filterMoves->push_back(cand.move);
              }
            }
          }
          acceptTbMove = false;
        }
      }
    }

    if (acceptTbMove) {
      {
        std::lock_guard<std::mutex> lk(uciStdoutMutex());
        std::cout << "info string TB: hit at root, WDL="
                  << static_cast<int>(wdl) << " DTZ=" << dtz << std::endl;
      }

      if (infoCallback) {
        std::vector<Move> pv = {tbMove};
        // Use WDL + clamped DTZ for score (must remain strictly above TB_WIN_IN_MAX)
        constexpr int maxDtzOffset =
            SearchConstants::TB_WIN_SCORE - SearchConstants::TB_WIN_IN_MAX - 1;
        int tbScore;
        if (wdl == Tablebase::WDL::WIN) {
          tbScore =
              SearchConstants::TB_WIN_SCORE - std::min(dtz, maxDtzOffset);
        } else if (wdl == Tablebase::WDL::LOSS) {
          tbScore =
              -SearchConstants::TB_WIN_SCORE + std::min(dtz, maxDtzOffset);
        } else if (wdl == Tablebase::WDL::CURSED_WIN) {
          tbScore = 1;
        } else if (wdl == Tablebase::WDL::BLESSED_LOSS) {
          tbScore = -1;
        } else {
          tbScore = SearchConstants::DRAW_SCORE;
        }
        infoCallback(0, tbScore, 0, 0, pv, 0);
      }

      // Stop other threads immediately
      if (shared) shared->stop = true;
      return tbMove;
    }
  } else if (root.halfMoveClock() == 0) {
    // WDL-only fallback: only when DTZ probe failed AND halfMoveClock == 0
    // AND position is a WIN.
    auto wdl = Tablebase::probeWDL(root);
    if (wdl && *wdl == Tablebase::WDL::WIN) {
      Movelist moves;
      MoveGen::generateLegalMoves(moves, root);

      // Prefer immediate mate-in-1 if available.
      for (const Move &m : moves) {
        Board testBoard = root;
        testBoard.makeMove(m);
        if (testBoard.inCheck()) {
          Movelist oppMoves;
          MoveGen::generateLegalMoves(oppMoves, testBoard);
          if (oppMoves.empty()) {
            if (shared) {
              shared->tbHits.fetch_add(1, std::memory_order_relaxed);
              shared->stop = true;
            }
            if (infoCallback) {
              std::vector<Move> pv = {m};
              infoCallback(0, SearchConstants::MATE_SCORE - 1, 0, 0, pv, 0);
            }
            return m;
          }
        }
      }

      Move bestZeroingMove = Move(0);
      int bestZeroingTier = -1;
      int bestZeroingEval = -SearchConstants::INFINITE;
      std::vector<Move> winningMoves;

      bool missingZeroingChildProbe = false;

      for (const Move &move : moves) {
        Board testBoard = root;
        testBoard.makeMove(move);

        auto childWdl = Tablebase::probeWDL(testBoard);

        const Piece movingPiece = root.at(move.from());
        const bool isPawnMove = (movingPiece.type() == PieceType::PAWN) ||
                                (move.typeOf() == Move::PROMOTION);
        const bool isCapture = root.isCapture(move);
        const bool isZeroingMove = isPawnMove || isCapture;

        if (!childWdl) {
          if (isZeroingMove) {
            missingZeroingChildProbe = true;
          }
          continue;
        }

        if (*childWdl == Tablebase::WDL::LOSS) {
          winningMoves.push_back(move);

          if (isZeroingMove && !testBoard.isRepetition(1)) {
            const bool isUnderpromo =
                (move.typeOf() == Move::PROMOTION &&
                 move.promotionType() != PieceType::QUEEN);
            const int tier = isUnderpromo ? 0 : 1;
            const int eval =
                static_cast<int>(std::lround(-evalCtx.evaluate(testBoard)));
            if (bestZeroingMove == Move(0) || tier > bestZeroingTier ||
                (tier == bestZeroingTier && eval > bestZeroingEval)) {
              bestZeroingTier = tier;
              bestZeroingEval = eval;
              bestZeroingMove = move;
            }
          }
        }
      }

      if (missingZeroingChildProbe) {
        if (shared) {
          shared->disableTablebase.store(true, std::memory_order_relaxed);
        }
        {
          std::lock_guard<std::mutex> lk(uciStdoutMutex());
          std::cout
              << "info string TB: WDL fallback incomplete (missing child probe for zeroing move); disabling TB for this search"
              << std::endl;
        }
      } else if (bestZeroingMove != Move(0)) {
        Piece piece = root.at(bestZeroingMove.from());
        if (piece == Piece::NONE || piece.color() != root.sideToMove()) {
          std::lock_guard<std::mutex> lk(uciStdoutMutex());
          std::cout
              << "info string CRITICAL: TB Fallback selected illegal move "
              << chess::uci::moveToUci(bestZeroingMove)
              << " (Piece: " << (int)piece.type()
              << ", Color: " << (int)piece.color() << ")"
              << ". Falling back to search." << std::endl;
        } else {
          if (shared) {
            shared->tbHits.fetch_add(1, std::memory_order_relaxed);
          }
          {
            std::lock_guard<std::mutex> lk(uciStdoutMutex());
            std::cout << "info string TB: WDL fallback found "
                      << chess::uci::moveToUci(bestZeroingMove) << " (zeroing)"
                      << std::endl;
          }

          int tbScore = Tablebase::wdlToScore(*wdl, 0);
          if (infoCallback) {
            std::vector<Move> pv = {bestZeroingMove};
            infoCallback(0, tbScore, 0, 0, pv, 0);
          }

          if (shared)
            shared->stop = true;
          return bestZeroingMove;
        }
      } else if (filterMoves && !winningMoves.empty()) {
        // Without DTZ tables, do not commit blindly to a non-zeroing move via
        // 1-ply NN eval (a child with DTZ=100 becomes a 50-move draw once
        // halfMoveClock increments to 1). Filter root moves to TB wins and let
        // search make progress safely.
        *filterMoves = std::move(winningMoves);
      }
    }
  }

  return std::nullopt;
}

} // namespace TablebaseFallback
