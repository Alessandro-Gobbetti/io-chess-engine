/**
 * @file MovePicker.cpp
 * @brief Move generation, scoring, and selection logic for search.
 *
 * Implements staged move generation (Hash move, Captures, Killers, Quiet moves)
 * and scoring heuristics like MVV-LVA and History heuristics to optimize alpha-beta pruning.
 * @ingroup engine
 */
#include "MovePicker.h"
#include "Negamax.h"
#include "SearchHeuristics.h"
#include "../tablebases/Tablebase.h"
#include <algorithm>
#include <cmath>
#include <cstring>

using namespace SearchConstants;
using namespace MoveOrderConstants;

static constexpr int MVV_LVA_VALUES[7] = {
    100,   // PAWN
    320,   // KNIGHT
    330,   // BISHOP
    500,   // ROOK
    900,   // QUEEN
    20000, // KING
    0      // NONE
};

int MovePicker::scoreMove(const Move &move, const Board &board,
                          const Negamax *search, bool isCapture) {
  if (isCapture) {
    // Promotion bonus: prioritize queen promotions and capture-promotions
    int promoBonus = 0;
    if (move.typeOf() == Move::PROMOTION) {
      PieceType pt = move.promotionType();
      if (pt == PieceType::QUEEN) {
        promoBonus = 4096;
      } else if (pt == PieceType::ROOK) {
        promoBonus = 2048;
      } else if (pt == PieceType::BISHOP || pt == PieceType::KNIGHT) {
        promoBonus = 1024;
      }
    }

    // MVV-LVA for captures (using piece values instead of enum indices)
    Piece attacker = board.at(move.from());
    int toSq = move.to().index();
    int capturedType = 6; // NONE
    if (move.typeOf() == Move::ENPASSANT) {
      capturedType = static_cast<int>(PieceType::PAWN);
    } else {
      Piece captured = board.at(move.to());
      if (captured != Piece::NONE) {
        capturedType = static_cast<int>(captured.type());
      }
    }
    int attackerType = static_cast<int>(attacker.type());
    int attackerPiece = static_cast<int>(attacker);

    int capHistory = 0;
    if (capturedType < 7 && attackerPiece < 12) {
      capHistory = (*captureHist_)[attackerPiece][toSq][capturedType];
    }

    return CAPTURE_BASE + promoBonus + (MVV_LVA_VALUES[capturedType] * 4) +
           (capHistory / 64) - (MVV_LVA_VALUES[attackerType] / 16);
  } else {
    // Quiet moves: threat-conditioned history score + continuation history
    int fromSq = move.from().index();
    int toSq = move.to().index();
    int stm = static_cast<int>(board.sideToMove());
    int fromThreat = (enemyPawnThreats_ & (1ULL << fromSq)) ? 1 : 0;
    int toThreat = (enemyPawnThreats_ & (1ULL << toSq)) ? 1 : 0;
    int baseScore = (*history_)[stm][fromThreat][toThreat][fromSq][toSq];
    int piece = static_cast<int>(board.at(move.from()));

    if (ply_ >= 1) {
      Move prev1 = search->prevMove_[ply_ - 1];
      if (prev1 != Move(0) && search->prevPiece_[ply_ - 1] != Piece::NONE) {
        int pPiece1 = static_cast<int>(search->prevPiece_[ply_ - 1]);
        int pTo1 = prev1.to().index();
        baseScore += search->h_->contHist_[pPiece1][pTo1][piece][toSq];
      }
    }
    if (ply_ >= 2) {
      Move prev2 = search->prevMove_[ply_ - 2];
      if (prev2 != Move(0) && search->prevPiece_[ply_ - 2] != Piece::NONE) {
        int pPiece2 = static_cast<int>(search->prevPiece_[ply_ - 2]);
        int pTo2 = prev2.to().index();
        baseScore += search->h_->contHist_[pPiece2][pTo2][piece][toSq];
      }
    }
    if (ply_ >= 4) {
      Move prev4 = search->prevMove_[ply_ - 4];
      if (prev4 != Move(0) && search->prevPiece_[ply_ - 4] != Piece::NONE) {
        int pPiece4 = static_cast<int>(search->prevPiece_[ply_ - 4]);
        int pTo4 = prev4.to().index();
        baseScore += search->h_->contHist_[pPiece4][pTo4][piece][toSq];
      }
    }

    return baseScore;
  }
}

Move MovePicker::nextMove(const Board &board, const Negamax *search,
                          bool inCheck) {
  (void)inCheck;

  // Phase 0: Return TT move (already validated by caller against allMoves_)
  if (phase_ == 0) {
    phase_ = 2;
    hasLastQuietScore_ = false;
    if (ttMove_ != Move(0)) {
      return ttMove_;
    }
  }

  // Phase 2: Good Captures & Queen Promotions (subject to SEE check)
  if (phase_ == 2) {
    if (!capturesGenerated_) {
      generateAndScoreCaptures(board, search);
    }

    // Select captures in order, deferring bad ones using SEE
    while (nextCapture_ < captureCount_) {
      Move move = selectBestMove(captures_, captureScores_, nextCapture_,
                                 captureCount_);

      if (move == ttMove_)
        continue;

      if (search->seeGe(board, move, 0)) {
        hasLastQuietScore_ = false;
        return move;
      } else {
        badCaptures_[badCaptureCount_++] = move;
      }
    }
    phase_ = 3;
  }

  // Phase 3: Killer moves (quiet moves that recently caused cutoffs)
  if (phase_ == 3) {
    if (!killersGenerated_) {
      generateAndScoreKillers(board, search);
    }
    while (nextKiller_ < killerCount_) {
      Move move = killerMoves_[nextKiller_++];
      if (move != ttMove_) {
        hasLastQuietScore_ = false;
        return move;
      }
    }
    phase_ = 4;
  }

  // Phase 4: Countermove (discovered during single pass in Phase 2)
  if (phase_ == 4 && !countermoveReturned_) {
    countermoveReturned_ = true;
    if (foundCountermove_) {
      hasLastQuietScore_ = false;
      return countermove_;
    }
  }

  // Phase 5: Quiets
  if (phase_ == 4 || phase_ == 5) {
    phase_ = 5;
    if (!quietsGenerated_) {
      generateAndScoreQuiets(board, search);
    }
    while (nextQuiet_ < quietCount_) {
      const int idx = nextQuiet_;
      Move move =
          selectBestMove(quiets_, quietScores_, nextQuiet_, quietCount_);
      hasLastQuietScore_ = true;
      lastQuietScore_ = quietScores_[idx];
      return move;
    }
    phase_ = 6;
  }

  // Phase 6: Bad Captures (Deferred from Phase 2)
  if (phase_ == 6) {
    while (nextBadCapture_ < badCaptureCount_) {
      Move move = badCaptures_[nextBadCapture_++];
      if (move != ttMove_) {
        hasLastQuietScore_ = false;
        return move;
      }
    }
  }

  hasLastQuietScore_ = false;
  return Move(0);
}

void MovePicker::generateAndScoreCaptures(const Board &board,
                                          const Negamax *search) {
  // Single pass over allMoves_: classify queen promotions + captures, killers,
  // countermove, and remaining quiets without rescanning allMoves_ later.
  if (capturesGenerated_ && killersGenerated_)
    return;

  if (!allMovesGenerated_) {
    MoveGen::generateLegalMoves(allMoves_, board);
    allMovesGenerated_ = true;
  }

  Move k1 = (*killers_)[ply_][0];
  Move k2 = (*killers_)[ply_][1];
  bool foundK1 = false;
  bool foundK2 = false;
  foundCountermove_ = false;

  for (const auto &move : allMoves_) {
    if (move == ttMove_)
      continue;

    bool isQueenPromo = (move.typeOf() == Move::PROMOTION &&
                         move.promotionType() == PieceType::QUEEN);
    bool isCap = search->isCapture(board, move);
    if (isCap || isQueenPromo) {
      if (captureCount_ < MAX_MOVES) {
        captureScores_[captureCount_] = scoreMove(move, board, search, true);
        captures_[captureCount_] = move;
        captureCount_++;
      }
      continue;
    }

    if (move == k1) {
      foundK1 = true;
      continue;
    }
    if (move == k2) {
      foundK2 = true;
      continue;
    }
    if (countermove_ != Move(0) && move == countermove_) {
      foundCountermove_ = true;
      continue;
    }

    if (quietCount_ < MAX_MOVES) {
      quiets_[quietCount_++] = move;
    }
  }

  if (foundK1) {
    killerMoves_[killerCount_++] = k1;
  }
  if (foundK2 && k2 != k1) {
    killerMoves_[killerCount_++] = k2;
  }

  capturesGenerated_ = true;
  killersGenerated_ = true;
  quietsGenerated_ = false;
}

void MovePicker::generateAndScoreKillers(const Board &board,
                                         const Negamax *search) {
  if (killersGenerated_)
    return;
  // Fallback: classify everything now
  generateAndScoreCaptures(board, search);
}

void MovePicker::generateAndScoreQuiets(const Board &board,
                                        const Negamax *search) {
  if (quietsGenerated_)
    return;
  if (!capturesGenerated_) {
    generateAndScoreCaptures(board, search);
  }

  const int stm = static_cast<int>(board.sideToMove());
  const auto &stmHist = (*history_)[stm];
  using ContSlice = std::array<std::array<int16_t, 64>, 12>;
  const ContSlice *ch1 = nullptr;
  const ContSlice *ch2 = nullptr;
  const ContSlice *ch4 = nullptr;

  if (ply_ >= 1 && search->prevMove_[ply_ - 1] != Move(0) &&
      search->prevPiece_[ply_ - 1] != Piece::NONE) {
    ch1 = &search->h_->contHist_[static_cast<int>(search->prevPiece_[ply_ - 1])]
                                [search->prevMove_[ply_ - 1].to().index()];
  }
  if (ply_ >= 2 && search->prevMove_[ply_ - 2] != Move(0) &&
      search->prevPiece_[ply_ - 2] != Piece::NONE) {
    ch2 = &search->h_->contHist_[static_cast<int>(search->prevPiece_[ply_ - 2])]
                                [search->prevMove_[ply_ - 2].to().index()];
  }
  if (ply_ >= 4 && search->prevMove_[ply_ - 4] != Move(0) &&
      search->prevPiece_[ply_ - 4] != Piece::NONE) {
    ch4 = &search->h_->contHist_[static_cast<int>(search->prevPiece_[ply_ - 4])]
                                [search->prevMove_[ply_ - 4].to().index()];
  }

  for (int i = 0; i < quietCount_; ++i) {
    const Move m = quiets_[i];
    const int fromSq = m.from().index();
    const int toSq = m.to().index();
    const int fromThreat = (enemyPawnThreats_ & (1ULL << fromSq)) ? 1 : 0;
    const int toThreat = (enemyPawnThreats_ & (1ULL << toSq)) ? 1 : 0;
    const int piece = static_cast<int>(board.at(m.from()));
    int s = stmHist[fromThreat][toThreat][fromSq][toSq];
    if (ch1)
      s += (*ch1)[piece][toSq];
    if (ch2)
      s += (*ch2)[piece][toSq];
    if (ch4)
      s += (*ch4)[piece][toSq];
    quietScores_[i] = s;
  }

  quietsGenerated_ = true;
}

// Template for fixed-size array selection
template <size_t N>
Move MovePicker::selectBestMove(std::array<Move, N> &list,
                                std::array<int, N> &scores, int &nextIdx,
                                int count) {
  if (nextIdx >= count)
    return Move(0);

  // Find best starting from nextIdx
  int bestIdx = nextIdx;
  for (int i = nextIdx + 1; i < count; ++i) {
    if (scores[i] > scores[bestIdx]) {
      bestIdx = i;
    }
  }

  // Swap and return
  std::swap(list[nextIdx], list[bestIdx]);
  std::swap(scores[nextIdx], scores[bestIdx]);
  return list[nextIdx++];
}
