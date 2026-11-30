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
#include <iostream>
#include <vector>
#include <algorithm>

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

    // If position is a TB WIN, prefer an immediate mate-in-1 if available.
    if (wdl == Tablebase::WDL::WIN) {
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
        std::cout << "info string TB: root LOSS, searching for maximum resistance"
                  << std::endl;
        return std::nullopt;
      }

      if (filterMoves) {
        for (const auto &cand : allRootMoves) {
          if (cand.wdl == Tablebase::WDL::BLESSED_LOSS) {
            filterMoves->push_back(cand.move);
          }
        }
        if (filterMoves->size() > 1) {
          std::cout << "info string TB: BLESSED_LOSS with " << filterMoves->size()
                    << " optimal moves; filtering search" << std::endl;
          return std::nullopt;
        }
        filterMoves->clear();
      }
    }

    // In DRAW / CURSED_WIN positions with multiple optimal-WDL moves, let
    // search choose among the optimal-WDL subset rather than blindly taking
    // the first TB move.
    if ((wdl == Tablebase::WDL::DRAW || wdl == Tablebase::WDL::CURSED_WIN) &&
        filterMoves) {
      for (const auto &cand : allRootMoves) {
        if (cand.wdl == wdl) {
          filterMoves->push_back(cand.move);
        }
      }
      if (filterMoves->size() > 1) {
        std::cout << "info string TB: "
                  << (wdl == Tablebase::WDL::DRAW ? "DRAW" : "CURSED_WIN")
                  << " with " << filterMoves->size()
                  << " optimal moves; filtering search" << std::endl;
        return std::nullopt;
      }
      filterMoves->clear();
    }

    // Note: DTZ does not distinguish mate speed.
    // For promotion moves, check all 4 promotion types, keep winning ones,
    // then use NN eval to pick the best (fastest mate).
    if (wdl == Tablebase::WDL::WIN && tbMove.typeOf() == Move::PROMOTION) {
      std::vector<std::pair<Move, int>> winningPromos; // (move, eval)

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
            continue;
          }
        }

        // Check if this promotion is winning in TB
        auto promoWdl = Tablebase::probeWDL(testBoard);

        // If winning (opponent's view = LOSS), add to candidates
        if (promoWdl && *promoWdl == Tablebase::WDL::LOSS) {
          // Evaluate with NN to find best
          int eval = evalCtx.evaluate(testBoard);
          // Negate since it's opponent's turn after our move
          winningPromos.push_back({promo, -eval});
        }
      }

      // Pick promotion with best eval (highest = fastest mate typically)
      if (!winningPromos.empty()) {
        auto best = std::max_element(
            winningPromos.begin(), winningPromos.end(),
            [](const auto &a, const auto &b) { return a.second < b.second; });

        if (best->first != tbMove) {
          std::cout << "info string TB: eval picked "
                    << chess::uci::moveToUci(best->first) << " (eval "
                    << best->second << ") over TB suggestion" << std::endl;
        }
        tbMove = best->first;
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
      if (wdl == Tablebase::WDL::WIN || wdl == Tablebase::WDL::CURSED_WIN) {
        bool foundAlternative = false;
        Tablebase::RootMoveResult bestAlt{};
        for (const auto &cand : allRootMoves) {
          if (cand.move == tbMove)
            continue;
          bool wdlOk = (cand.wdl == Tablebase::WDL::WIN) ||
                       (wdl == Tablebase::WDL::CURSED_WIN &&
                        cand.wdl == Tablebase::WDL::CURSED_WIN);
          if (!wdlOk)
            continue;

          Board testBoard = root;
          testBoard.makeMove(cand.move);
          if (testBoard.isRepetition(1))
            continue;

          if (!foundAlternative ||
              static_cast<int>(cand.wdl) > static_cast<int>(bestAlt.wdl) ||
              (cand.wdl == bestAlt.wdl && cand.dtz < bestAlt.dtz)) {
            bestAlt = cand;
            foundAlternative = true;
          }
        }

        if (foundAlternative) {
          std::cout << "info string TB: Root move "
                    << chess::uci::moveToUci(tbMove)
                    << " repeats; using non-repeating TB move "
                    << chess::uci::moveToUci(bestAlt.move) << std::endl;
          tbMove = bestAlt.move;
          wdl = bestAlt.wdl;
          dtz = bestAlt.dtz;
        } else {
          std::cout << "info string TB: Root move "
                    << chess::uci::moveToUci(tbMove)
                    << " leads to repetition. Rejecting to search."
                    << std::endl;
          acceptTbMove = false;
        }
      }
    }

    if (acceptTbMove) {
      std::cout << "info string TB: hit at root, WDL="
                << static_cast<int>(wdl) << " DTZ=" << dtz << std::endl;

      if (infoCallback) {
        std::vector<Move> pv = {tbMove};
        // Use WDL + clamped DTZ for score (must remain strictly above TB_WIN_IN_MAX)
        constexpr int maxDtzOffset =
            SearchConstants::TB_WIN_SCORE - SearchConstants::TB_WIN_IN_MAX - 1;
        int tbScore;
        if (wdl == Tablebase::WDL::WIN) {
          tbScore =
              SearchConstants::TB_WIN_SCORE - std::min(dtz * 2, maxDtzOffset);
        } else if (wdl == Tablebase::WDL::LOSS) {
          tbScore =
              -SearchConstants::TB_WIN_SCORE + std::min(dtz * 2, maxDtzOffset);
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

      Move bestTbMove = Move(0);
      int bestEval = -SearchConstants::INFINITE;

      Move bestZeroingMove = Move(0);
      int bestZeroingEval = -SearchConstants::INFINITE;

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

        if (*childWdl == Tablebase::WDL::LOSS && !testBoard.isRepetition(1)) {
          const int eval = -evalCtx.evaluate(testBoard);

          if (isZeroingMove) {
            if (eval > bestZeroingEval) {
              bestZeroingEval = eval;
              bestZeroingMove = move;
            }
          }

          if (eval > bestEval) {
            bestEval = eval;
            bestTbMove = move;
          }
        }
      }

      if (missingZeroingChildProbe) {
        if (shared) {
          shared->disableTablebase.store(true, std::memory_order_relaxed);
        }
        std::cout
            << "info string TB: WDL fallback incomplete (missing child probe for zeroing move); disabling TB for this search"
            << std::endl;
      } else {
        const Move chosenTbMove = (bestZeroingMove != Move(0))
                                      ? bestZeroingMove
                                      : bestTbMove;

        if (chosenTbMove != Move(0)) {
          Piece piece = root.at(chosenTbMove.from());
          if (piece == Piece::NONE || piece.color() != root.sideToMove()) {
            std::cout
                << "info string CRITICAL: TB Fallback selected illegal move "
                << chess::uci::moveToUci(chosenTbMove)
                << " (Piece: " << (int)piece.type()
                << ", Color: " << (int)piece.color() << ")"
                << ". Falling back to search." << std::endl;
          } else {
            if (shared) {
              shared->tbHits.fetch_add(1, std::memory_order_relaxed);
            }
            std::cout << "info string TB: WDL fallback found "
                      << chess::uci::moveToUci(chosenTbMove)
                      << ((bestZeroingMove != Move(0)) ? " (zeroing)" : "")
                      << std::endl;

            int tbScore = Tablebase::wdlToScore(*wdl, 0);
            if (infoCallback) {
              std::vector<Move> pv = {chosenTbMove};
              infoCallback(0, tbScore, 0, 0, pv, 0);
            }

            if (shared) shared->stop = true;
            return chosenTbMove;
          }
        }
      }
    }
  }

  return std::nullopt;
}

} // namespace TablebaseFallback
