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
    420,   // KNIGHT
    420,   // BISHOP
    640,   // ROOK
    1200,  // QUEEN
    20000, // KING
    0      // NONE
};

static constexpr int LVA_VALUES[7] = {
    100,  // PAWN
    420,  // KNIGHT
    420,  // BISHOP
    640,  // ROOK
    1200, // QUEEN
    1200, // KING
    0     // NONE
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
           (capHistory / 8) - (LVA_VALUES[attackerType] / 16);
  } else {
    // Quiet moves: threat-conditioned history score + continuation history
    int fromSq = move.from().index();
    int toSq = move.to().index();
    int stm = static_cast<int>(board.sideToMove());
    int fromThreat = (enemyPawnThreats_ & (1ULL << fromSq)) ? 1 : 0;
    int toThreat = (enemyPawnThreats_ & (1ULL << toSq)) ? 1 : 0;
    int baseScore = (*history_)[stm][fromThreat][toThreat][fromSq][toSq];
    Piece movingPiece = board.at(move.from());
    int piece = static_cast<int>(movingPiece);
    int pt = static_cast<int>(movingPiece.type());

    if (pt < 6) {
      baseScore += search->h_->pawnHist_[stm][pawnKey_ & 511][pt][toSq];
    }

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
    if (ply_ >= 3) {
      Move prev3 = search->prevMove_[ply_ - 3];
      if (prev3 != Move(0) && search->prevPiece_[ply_ - 3] != Piece::NONE) {
        int pPiece3 = static_cast<int>(search->prevPiece_[ply_ - 3]);
        int pTo3 = prev3.to().index();
        baseScore += search->h_->contHist_[pPiece3][pTo3][piece][toSq];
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
    if (ply_ >= 6) {
      Move prev6 = search->prevMove_[ply_ - 6];
      if (prev6 != Move(0) && search->prevPiece_[ply_ - 6] != Piece::NONE) {
        int pPiece6 = static_cast<int>(search->prevPiece_[ply_ - 6]);
        int pTo6 = prev6.to().index();
        baseScore += search->h_->contHist_[pPiece6][pTo6][piece][toSq];
      }
    }

    return baseScore;
  }
}

Move MovePicker::nextMove(const Board &board, const Negamax *search,
                          bool inCheck) {
  // Phase 0: Return TT move (already validated by caller)
  if (phase_ == 0) {
    phase_ = 2;
    hasLastQuietScore_ = false;
    if (ttMove_ != Move(0)) {
      return ttMove_;
    }
  }

  // Phase 2: Good Captures & Promotions (subject to SEE check)
  if (phase_ == 2) {
    if (!capturesGenerated_) {
      generateAndScoreCaptures(board, search, inCheck);
    }

    // Select captures in order, deferring bad ones using SEE
    while (nextCapture_ < captureCount_) {
      Move move = selectBestMove(captures_, captureScores_, nextCapture_,
                                 captureCount_);

      if (move == ttMove_)
        continue;

      int seeThreshold = 0;
      if (captureHist_ && move.typeOf() != Move::PROMOTION) {
        const Piece movingPiece = board.at(move.from());
        const int attacker = static_cast<int>(movingPiece);
        const int capType =
            (move.typeOf() == Move::ENPASSANT)
                ? static_cast<int>(PieceType::PAWN)
                : (board.at(move.to()) == Piece::NONE
                       ? static_cast<int>(PieceType::NONE)
                       : static_cast<int>(board.at(move.to()).type()));
        if (attacker < 12 && capType < 7) {
          const int capHist =
              (*captureHist_)[attacker][move.to().index()][capType];
          // Negative capture history reorders among captures without demoting
          // equal or winning exchanges (SEE >= 0) into badCaptures_.
          seeThreshold = std::clamp(-capHist / 18, -250, 0);
        }
      }

      if (search->seeGe(board, move, seeThreshold)) {
        hasLastQuietScore_ = false;
        return move;
      } else {
        badCaptures_[badCaptureCount_++] = move;
      }
    }
    phase_ = skipQuiets_ ? 6 : 3;
  }

  // Phase 3: Killer moves (quiet moves that recently caused cutoffs)
  if (phase_ == 3) {
    if (skipQuiets_) {
      phase_ = 6;
    } else {
      if (!killersGenerated_) {
        generateAndScoreKillers(board, search, inCheck);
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
  }

  // Phase 4: Countermove
  if (phase_ == 4 && !countermoveReturned_) {
    countermoveReturned_ = true;
    if (!skipQuiets_ && foundCountermove_) {
      hasLastQuietScore_ = false;
      return countermove_;
    }
  }

  // Phase 5: Quiets
  if (phase_ == 4 || phase_ == 5) {
    if (skipQuiets_) {
      phase_ = 6;
    } else {
      phase_ = 5;
      if (!quietsGenerated_) {
        generateAndScoreQuiets(board, search);
      }
      while (nextQuiet_ < quietCount_) {
        if (skipQuiets_) {
          phase_ = 6;
          break;
        }
        const int idx = nextQuiet_;
        Move move = selectBestQuiet(quiets_, quietScores_, quietHistScores_,
                                    nextQuiet_, quietCount_);
        hasLastQuietScore_ = true;
        lastQuietScore_ = quietHistScores_[idx];
        return move;
      }
      phase_ = 6;
    }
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
                                          const Negamax *search, bool inCheck) {
  if (capturesGenerated_)
    return;

  if (!allMovesGenerated_) {
    const chess::Bitboard promoPawns =
        board.pieces(PieceType::PAWN, board.sideToMove()) &
        chess::Rank::rank(chess::Rank::RANK_7, board.sideToMove()).bb();
    if (!promoPawns.empty()) {
      MoveGen::generateLegalMoves(allMoves_, board);
      allMovesGenerated_ = true;
    } else {
      Movelist capList;
      MoveGen::generateCaptures(capList, board);
      for (const auto &move : capList) {
        if (move == ttMove_)
          continue;
        if (captureCount_ < MAX_MOVES) {
          captureScores_[captureCount_] =
              scoreMove(move, board, search, true);
          captures_[captureCount_] = move;
          captureCount_++;
        }
      }
      capturesGenerated_ = true;
      killersGenerated_ = false;
      quietsGenerated_ = false;
      return;
    }
  }

  (void)inCheck;
  Move k1 = (*killers_)[ply_][0];
  Move k2 = (*killers_)[ply_][1];
  bool foundK1 = false;
  bool foundK2 = false;
  foundCountermove_ = false;

  for (const auto &move : allMoves_) {
    if (move == ttMove_)
      continue;

    bool isPromo = (move.typeOf() == Move::PROMOTION);
    bool isCap = search->isCapture(board, move);
    if (isCap || isPromo) {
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
                                         const Negamax *search, bool inCheck) {
  if (killersGenerated_)
    return;

  if (allMovesGenerated_) {
    killersGenerated_ = true;
    return;
  }

  auto isQuietLegal = [&](Move m) {
    return m != Move(0) && m != ttMove_ && !search->isCapture(board, m) &&
           m.typeOf() != Move::PROMOTION &&
           Negamax::isLegalMove(board, m, inCheck);
  };

  Move k1 = (*killers_)[ply_][0];
  Move k2 = (*killers_)[ply_][1];
  if (isQuietLegal(k1)) {
    killerMoves_[killerCount_++] = k1;
    stagedK1_ = k1;
  }
  if (k2 != k1 && isQuietLegal(k2)) {
    killerMoves_[killerCount_++] = k2;
    stagedK2_ = k2;
  }
  if (countermove_ != stagedK1_ && countermove_ != stagedK2_ &&
      isQuietLegal(countermove_)) {
    foundCountermove_ = true;
    stagedCounter_ = countermove_;
  }

  killersGenerated_ = true;
}

void MovePicker::generateAndScoreQuiets(const Board &board,
                                        const Negamax *search) {
  if (quietsGenerated_)
    return;
  if (!capturesGenerated_) {
    generateAndScoreCaptures(board, search, board.inCheck());
  }

  if (!allMovesGenerated_) {
    Movelist quietList;
    chess::movegen::legalmoves<chess::movegen::MoveGenType::QUIET>(quietList,
                                                                   board);
    for (const auto &move : quietList) {
      if (move == ttMove_ || move == stagedK1_ || move == stagedK2_ ||
          move == stagedCounter_ || move.typeOf() == Move::PROMOTION) {
        continue;
      }
      if (quietCount_ < MAX_MOVES) {
        quiets_[quietCount_++] = move;
      }
    }
  }

  if (enemyAttacksPtr_ && hasEnemyAttacksPtr_) {
    if (!*hasEnemyAttacksPtr_) {
      *enemyAttacksPtr_ = Negamax::computeEnemyAttacks(
          board, board.sideToMove(), enemyPawnAttacksPtr_);
      *hasEnemyAttacksPtr_ = true;
    }
    enemyPawnThreats_ = *enemyAttacksPtr_;
  }
  const uint64_t enemyPawnAtt =
      enemyPawnAttacksPtr_
          ? *enemyPawnAttacksPtr_
          : Negamax::computeEnemyPawnAttacks(board, board.sideToMove());
  auto *checkInfo = static_cast<Negamax::CheckInfo *>(checkInfoPtr_);
  if (checkInfo && !checkInfo->initialized) {
    checkInfo->init(board);
  }
  if (pawnKeyPtr_ && hasPawnKeyPtr_) {
    if (!*hasPawnKeyPtr_) {
      *pawnKeyPtr_ = static_cast<uint16_t>(search->getPawnKey(board) & 16383ULL);
      *hasPawnKeyPtr_ = true;
    }
    pawnKey_ = *pawnKeyPtr_;
  }

  const int stm = static_cast<int>(board.sideToMove());
  const auto &stmHist = (*history_)[stm];
  const auto &stmPawnHist = search->h_->pawnHist_[stm][pawnKey_ & 511];
  using ContSlice = std::array<std::array<int16_t, 64>, 12>;
  const ContSlice *ch1 = nullptr;
  const ContSlice *ch2 = nullptr;
  const ContSlice *ch3 = nullptr;
  const ContSlice *ch4 = nullptr;
  const ContSlice *ch6 = nullptr;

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
  if (ply_ >= 3 && search->prevMove_[ply_ - 3] != Move(0) &&
      search->prevPiece_[ply_ - 3] != Piece::NONE) {
    ch3 = &search->h_->contHist_[static_cast<int>(search->prevPiece_[ply_ - 3])]
                                [search->prevMove_[ply_ - 3].to().index()];
  }
  if (ply_ >= 4 && search->prevMove_[ply_ - 4] != Move(0) &&
      search->prevPiece_[ply_ - 4] != Piece::NONE) {
    ch4 = &search->h_->contHist_[static_cast<int>(search->prevPiece_[ply_ - 4])]
                                [search->prevMove_[ply_ - 4].to().index()];
  }
  if (ply_ >= 6 && search->prevMove_[ply_ - 6] != Move(0) &&
      search->prevPiece_[ply_ - 6] != Piece::NONE) {
    ch6 = &search->h_->contHist_[static_cast<int>(search->prevPiece_[ply_ - 6])]
                                [search->prevMove_[ply_ - 6].to().index()];
  }

  for (int i = 0; i < quietCount_; ++i) {
    const Move m = quiets_[i];
    const int fromSq = m.from().index();
    const int toSq = m.to().index();
    const int fromThreat = (enemyPawnThreats_ & (1ULL << fromSq)) ? 1 : 0;
    const int toThreat = (enemyPawnThreats_ & (1ULL << toSq)) ? 1 : 0;
    const Piece movingPiece = board.at(m.from());
    const int piece = static_cast<int>(movingPiece);
    const int pt = static_cast<int>(movingPiece.type());
    int s = stmHist[fromThreat][toThreat][fromSq][toSq];
    if (pt < 6)
      s += stmPawnHist[pt][toSq];
    if (ch1)
      s += (*ch1)[piece][toSq];
    if (ch2)
      s += (*ch2)[piece][toSq];
    if (ch3)
      s += (*ch3)[piece][toSq];
    if (ch4)
      s += (*ch4)[piece][toSq];
    if (ch6)
      s += (*ch6)[piece][toSq];
    quietHistScores_[i] = s;

    int tacticalBonus = 0;
    if (pt >= static_cast<int>(PieceType::KNIGHT) &&
        pt <= static_cast<int>(PieceType::QUEEN)) {
      if (fromThreat != 0 && toThreat == 0) {
        if (pt == static_cast<int>(PieceType::QUEEN)) {
          tacticalBonus += 10000;
        } else if (pt == static_cast<int>(PieceType::ROOK)) {
          tacticalBonus += 6000;
        } else {
          tacticalBonus += 3500;
        }
      }
      if ((enemyPawnAtt & (1ULL << toSq)) != 0ULL) {
        tacticalBonus -= 4000;
      }
    }
    const bool moveChecks =
        checkInfo ? checkInfo->givesCheck(board, m)
                  : (board.givesCheck(m) != chess::CheckType::NO_CHECK);
    if (moveChecks && (toThreat == 0 || search->seeGe(board, m, -80))) {
      tacticalBonus += 12000;
    }

    quietScores_[i] = s + tacticalBonus;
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

template <size_t N>
Move MovePicker::selectBestQuiet(std::array<Move, N> &list,
                                 std::array<int, N> &scores,
                                 std::array<int, N> &histScores, int &nextIdx,
                                 int count) {
  if (nextIdx >= count)
    return Move(0);

  int bestIdx = nextIdx;
  for (int i = nextIdx + 1; i < count; ++i) {
    if (scores[i] > scores[bestIdx]) {
      bestIdx = i;
    }
  }

  std::swap(list[nextIdx], list[bestIdx]);
  std::swap(scores[nextIdx], scores[bestIdx]);
  std::swap(histScores[nextIdx], histScores[bestIdx]);
  return list[nextIdx++];
}
