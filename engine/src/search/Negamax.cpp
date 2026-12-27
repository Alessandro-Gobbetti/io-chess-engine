/**
 * @file Negamax.cpp
 * @brief Core implementation of the Alpha-Beta (Negamax) search algorithm.
 *
 * This file contains the implementation of the main chess tree search
 * algorithm. It includes iterative deepening, principal variation search,
 * aspiration windows, and lazy SMP for multithreading. It also integrates
 * evaluation and transposition tables.
 */
#include "Negamax.h"
#include "../book/polyglot_keys.hpp"
#include "../tablebases/Tablebase.h"
#include "TablebaseFallback.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <mutex>

using namespace SearchConstants;
using namespace MoveOrderConstants;

// Piece values for SEE (in centipawns)
static constexpr int SEE_PIECE_VALUES[7] = {
    100,   // PAWN
    420,   // KNIGHT
    420,   // BISHOP
    640,   // ROOK
    1200,  // QUEEN
    20000, // KING
    0      // NONE
};

namespace {
uint64_t pieceSquareHash[12][64];
std::once_flag hashesOnceFlag;
void initPieceSquareHashes() {
  std::call_once(hashesOnceFlag, []() {
    uint64_t seed = 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < 12; i++) {
      for (int sq = 0; sq < 64; sq++) {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        pieceSquareHash[i][sq] = seed * 2685821657736338717ULL;
      }
    }
  });
}

static constexpr int LMR_SCALE = 1024;
int LMRTable[SearchConstants::MAX_PLY + 1][256];
std::once_flag lmrOnceFlag;
void initLMR() {
  std::call_once(lmrOnceFlag, []() {
    for (int i = 0; i <= SearchConstants::MAX_PLY; i++) {
      for (int n = 0; n < 256; n++) {
        if (i > 0 && n > 0) {
          double base = 0.4 + std::log(static_cast<double>(i)) *
                                  std::log(static_cast<double>(n)) / 2.0;
          LMRTable[i][n] = static_cast<int>(std::lround(base * LMR_SCALE));
        } else {
          LMRTable[i][n] = 0;
        }
      }
    }
  });
}

constexpr int kCuckooTableSize = 8192;
constexpr int kCuckooTableMask = kCuckooTableSize - 1;
uint64_t cuckooKeys[kCuckooTableSize]{};
uint32_t cuckooMoves[kCuckooTableSize]{};
Bitboard cuckooBetween[64][64]{};
std::once_flag cuckooOnceFlag;

inline int cuckooH1(uint64_t key) {
  return static_cast<int>(key & kCuckooTableMask);
}

inline int cuckooH2(uint64_t key) {
  return static_cast<int>((key >> 16) & kCuckooTableMask);
}

void initCuckoo() {
  std::call_once(cuckooOnceFlag, []() {
    constexpr int kMapHashPiece[12] = {1, 3, 5, 7, 9, 11, 0, 2, 4, 6, 8, 10};
    const uint64_t sideKey = Polyglot::Random64[780];
    const PieceType pts[5] = {PieceType::KNIGHT, PieceType::BISHOP,
                              PieceType::ROOK, PieceType::QUEEN,
                              PieceType::KING};
    const Color colors[2] = {Color::WHITE, Color::BLACK};

    for (int s1 = 0; s1 < 64; ++s1) {
      const Square sq1(s1);
      for (int s2 = s1 + 1; s2 < 64; ++s2) {
        const Square sq2(s2);
        Bitboard bMask(0ULL);
        if (!(chess::attacks::bishop(sq1, Bitboard(0ULL)) &
              Bitboard::fromSquare(sq2))
                 .empty()) {
          bMask = chess::attacks::bishop(sq1, Bitboard::fromSquare(sq2)) &
                  chess::attacks::bishop(sq2, Bitboard::fromSquare(sq1));
        } else if (!(chess::attacks::rook(sq1, Bitboard(0ULL)) &
                     Bitboard::fromSquare(sq2))
                        .empty()) {
          bMask = chess::attacks::rook(sq1, Bitboard::fromSquare(sq2)) &
                  chess::attacks::rook(sq2, Bitboard::fromSquare(sq1));
        }
        cuckooBetween[s1][s2] = bMask;
        cuckooBetween[s2][s1] = bMask;
      }
    }

    for (Color c : colors) {
      for (PieceType pt : pts) {
        const int pieceIdx = static_cast<int>(Piece(pt, c).internal());
        const int polyPieceOffset = 64 * kMapHashPiece[pieceIdx];
        for (int s1 = 0; s1 < 64; ++s1) {
          Bitboard att;
          const Square sq1(s1);
          if (pt == PieceType::KNIGHT)
            att = chess::attacks::knight(sq1);
          else if (pt == PieceType::BISHOP)
            att = chess::attacks::bishop(sq1, Bitboard(0ULL));
          else if (pt == PieceType::ROOK)
            att = chess::attacks::rook(sq1, Bitboard(0ULL));
          else if (pt == PieceType::QUEEN)
            att = chess::attacks::queen(sq1, Bitboard(0ULL));
          else
            att = chess::attacks::king(sq1);

          const uint64_t maskAbove =
              (s1 < 63) ? ~((1ULL << (s1 + 1)) - 1ULL) : 0ULL;
          Bitboard targets = Bitboard(att.getBits() & maskAbove);
          while (targets) {
            const int s2 = static_cast<int>(targets.pop());
            uint64_t key = Polyglot::Random64[polyPieceOffset + s1] ^
                           Polyglot::Random64[polyPieceOffset + s2] ^ sideKey;
            uint32_t mv = static_cast<uint32_t>(s1 | (s2 << 8));
            int idx = cuckooH1(key);
            for (int iter = 0; iter <= kCuckooTableSize; ++iter) {
              std::swap(cuckooKeys[idx], key);
              std::swap(cuckooMoves[idx], mv);
              if (mv == 0)
                break;
              idx = (idx == cuckooH1(key)) ? cuckooH2(key) : cuckooH1(key);
            }
          }
        }
      }
    }
  });
}

} // namespace

uint64_t Negamax::computeEnemyPawnAttacks(const Board &board, Color us) {
  const Color enemy = (us == Color::WHITE) ? Color::BLACK : Color::WHITE;
  const uint64_t pawns = board.pieces(PieceType::PAWN, enemy).getBits();
  constexpr uint64_t kNotFileA = ~0x0101010101010101ULL;
  constexpr uint64_t kNotFileH = ~0x8080808080808080ULL;
  if (us == Color::WHITE) {
    // Enemy is Black: attacks down-left (>> 9) and down-right (>> 7)
    return ((pawns >> 9) & kNotFileH) | ((pawns >> 7) & kNotFileA);
  } else {
    // Enemy is White: attacks up-right (<< 9) and up-left (<< 7)
    return ((pawns << 9) & kNotFileA) | ((pawns << 7) & kNotFileH);
  }
}

void Negamax::CheckInfo::init(const Board &board) {
  const Color us = board.sideToMove();
  const Color enemy = ~us;
  const Square enemyKing = board.kingSq(enemy);
  checkSq[0] = chess::attacks::pawn(enemy, enemyKing);
  checkSq[1] = chess::attacks::knight(enemyKing);
  const Bitboard occ = board.occ();
  checkSq[2] = chess::attacks::bishop(enemyKing, occ);
  checkSq[3] = chess::attacks::rook(enemyKing, occ);
  checkSq[4] = checkSq[2] | checkSq[3];
  checkSq[5] = Bitboard(0ULL);

  Bitboard dc{0ULL};
  const Bitboard ourPieces = board.us(us);
  const Bitboard enemyPieces = board.us(enemy);
  Bitboard potentialSnipers = ((chess::attacks::bishop(enemyKing, enemyPieces) &
                                (board.pieces(PieceType::BISHOP, us) |
                                 board.pieces(PieceType::QUEEN, us))) |
                               (chess::attacks::rook(enemyKing, enemyPieces) &
                                (board.pieces(PieceType::ROOK, us) |
                                 board.pieces(PieceType::QUEEN, us))));
  while (potentialSnipers) {
    const Square sniperSq = potentialSnipers.pop();
    const Bitboard blockers =
        cuckooBetween[enemyKing.index()][sniperSq.index()] & ourPieces;
    if (blockers.count() == 1) {
      dc |= blockers;
    }
  }
  discoveredCheckers = dc;
  initialized = true;
}

bool Negamax::CheckInfo::givesCheck(const Board &board, Move m) const {
  if (m.typeOf() != Move::NORMAL) {
    return board.givesCheck(m) != chess::CheckType::NO_CHECK;
  }
  const Square from = m.from();
  const Square to = m.to();
  const int pt = static_cast<int>(board.at(from).type());
  if (pt < 6 && !(checkSq[pt] & Bitboard::fromSquare(to)).empty()) {
    return true;
  }
  if ((discoveredCheckers & Bitboard::fromSquare(from)).empty()) {
    return false;
  }
  return board.givesCheck(m) != chess::CheckType::NO_CHECK;
}

uint64_t Negamax::computeEnemyAttacks(const Board &board, Color us,
                                      uint64_t *enemyPawnAttacksOut) {
  const Color enemy = ~us;
  const Bitboard occ = board.occ();
  const uint64_t pawnAtt = Negamax::computeEnemyPawnAttacks(board, us);
  if (enemyPawnAttacksOut) {
    *enemyPawnAttacksOut = pawnAtt;
  }
  uint64_t att = pawnAtt;

  Bitboard knights = board.pieces(PieceType::KNIGHT, enemy);
  while (knights) {
    att |= chess::attacks::knight(knights.pop()).getBits();
  }

  Bitboard diag = board.pieces(PieceType::BISHOP, enemy) |
                  board.pieces(PieceType::QUEEN, enemy);
  while (diag) {
    att |= chess::attacks::bishop(diag.pop(), occ).getBits();
  }

  Bitboard ortho = board.pieces(PieceType::ROOK, enemy) |
                   board.pieces(PieceType::QUEEN, enemy);
  while (ortho) {
    att |= chess::attacks::rook(ortho.pop(), occ).getBits();
  }

  Bitboard kings = board.pieces(PieceType::KING, enemy);
  if (kings) {
    att |= chess::attacks::king(kings.lsb()).getBits();
  }
  return att;
}

bool Negamax::isLegalMove(const Board &board, Move move, bool inCheck) {
  if (move.move() == Move::NO_MOVE)
    return false;
  const Square from = move.from();
  const Square to = move.to();
  if (from == to)
    return false;

  const Piece piece = board.at(from);
  const Color stm = board.sideToMove();
  if (piece == Piece::NONE || piece.color() != stm)
    return false;

  const PieceType pt = piece.type();
  if (move.typeOf() != Move::NORMAL || inCheck || pt == PieceType::KING) {
    int pgt = chess::PieceGenType::PAWN;
    if (pt == PieceType::KNIGHT)
      pgt = chess::PieceGenType::KNIGHT;
    else if (pt == PieceType::BISHOP)
      pgt = chess::PieceGenType::BISHOP;
    else if (pt == PieceType::ROOK)
      pgt = chess::PieceGenType::ROOK;
    else if (pt == PieceType::QUEEN)
      pgt = chess::PieceGenType::QUEEN;
    else if (pt == PieceType::KING)
      pgt = chess::PieceGenType::KING;

    Movelist tmp;
    chess::movegen::legalmoves<chess::movegen::MoveGenType::ALL>(tmp, board,
                                                                 pgt);
    for (const auto &m : tmp) {
      if (m == move)
        return true;
    }
    return false;
  }

  // Normal non-king move in non-check position: require clean promotion bits
  if ((move.move() & (3 << 12)) != 0)
    return false;

  const Piece captured = board.at(to);
  if (captured != Piece::NONE &&
      (captured.color() == stm || captured.type() == PieceType::KING))
    return false;

  const Bitboard occ = board.occ();
  const Bitboard toBB = Bitboard::fromSquare(to);

  if (pt == PieceType::PAWN) {
    if (to.rank() == chess::Rank::RANK_1 || to.rank() == chess::Rank::RANK_8)
      return false;
    if (captured != Piece::NONE) {
      if ((chess::attacks::pawn(stm, from) & toBB).empty())
        return false;
    } else {
      const int diff = to.index() - from.index();
      if (stm == Color::WHITE) {
        const bool singlePush = (diff == 8);
        const bool doublePush =
            (diff == 16 && from.rank() == chess::Rank::RANK_2 &&
             board.at(Square(from.index() + 8)) == Piece::NONE);
        if (!singlePush && !doublePush)
          return false;
      } else {
        const bool singlePush = (diff == -8);
        const bool doublePush =
            (diff == -16 && from.rank() == chess::Rank::RANK_7 &&
             board.at(Square(from.index() - 8)) == Piece::NONE);
        if (!singlePush && !doublePush)
          return false;
      }
    }
  } else if (pt == PieceType::KNIGHT) {
    if ((chess::attacks::knight(from) & toBB).empty())
      return false;
  } else if (pt == PieceType::BISHOP) {
    if ((chess::attacks::bishop(from, occ) & toBB).empty())
      return false;
  } else if (pt == PieceType::ROOK) {
    if ((chess::attacks::rook(from, occ) & toBB).empty())
      return false;
  } else if (pt == PieceType::QUEEN) {
    if ((chess::attacks::queen(from, occ) & toBB).empty())
      return false;
  } else {
    return false;
  }

  // Pin legality: moving from->to cannot expose kingSq to an enemy slider ray
  const Square kingSq = board.kingSq(stm);
  const Bitboard occAfter = (occ ^ Bitboard::fromSquare(from)) | toBB;
  const Bitboard notTo = ~toBB;
  const Color enemy = ~stm;
  const Bitboard diagSliders = (board.pieces(PieceType::BISHOP, enemy) |
                                board.pieces(PieceType::QUEEN, enemy)) &
                               notTo;
  if (!(chess::attacks::bishop(kingSq, occAfter) & diagSliders).empty())
    return false;
  const Bitboard orthoSliders = (board.pieces(PieceType::ROOK, enemy) |
                                 board.pieces(PieceType::QUEEN, enemy)) &
                                notTo;
  if (!(chess::attacks::rook(kingSq, occAfter) & orthoSliders).empty())
    return false;

  return true;
}

// Helper: Normalize mate/TB scores for transposition table storage
// Converts from ply-relative to root-relative
static int value_to_tt(int value, int ply) {
  if (value >= SearchConstants::MATE_IN_MAX)
    return value + ply;
  if (value <= -SearchConstants::MATE_IN_MAX)
    return value - ply;
  // Handle Tablebase Scores (similar to mate)
  if (value >= SearchConstants::TB_WIN_IN_MAX)
    return value + ply;
  if (value <= -SearchConstants::TB_WIN_IN_MAX)
    return value - ply;
  return value;
}

// Helper: Denormalize mate/TB scores when retrieving from transposition table
// Converts from root-relative back to ply-relative
static int value_from_tt(int value, int ply) {
  if (value >= SearchConstants::MATE_IN_MAX)
    return value - ply;
  if (value <= -SearchConstants::MATE_IN_MAX)
    return value + ply;
  // Handle Tablebase Scores (similar to mate)
  if (value >= SearchConstants::TB_WIN_IN_MAX)
    return value - ply;
  if (value <= -SearchConstants::TB_WIN_IN_MAX)
    return value + ply;
  return value;
}

Negamax::Negamax(IEvaluator &eval, TranspositionTable &table,
                 std::shared_ptr<SearchSharedData> shared, bool isMainThread,
                 int threadId)
    : evalCtx_(eval), tt_(table), shared_(shared), isMainThread_(isMainThread),
      threadId_(threadId) {
  initPieceSquareHashes();
  initLMR();
  initCuckoo();
  resetHeuristics();
}

void Negamax::resetHeuristics() {
  h_ = std::make_unique<SearchHeuristics>();
  lastEvalCp_.store(0.0f, std::memory_order_relaxed);
  hasLastEvalCp_.store(false, std::memory_order_relaxed);
  prevMoveEvalCp_ = 0.0f;
  hasPrevMoveEval_ = false;
  lastIterDurationMs_ = 0;
  prepared_ = false;
  clearState();
}

void Negamax::clearState() {
  for (auto &row : h_->killers_) {
    row[0] = Move(0);
    row[1] = Move(0);
  }

  h_->failHighCount_.fill(0);

  prevMove_.fill(Move(0)); // Clear previous move tracking
  prevPiece_.fill(Piece::NONE);
  prevReduction_.fill(0);
  searchKeys_.fill(0);
  cachedCorrPosHash_.fill(0);

  for (auto &row : h_->pvTable_) {
    row.fill(Move(0));
  }
  pvLength_.fill(0);

  for (auto &row : h_->countermove_) {
    row.fill(Move(0));
  }

  // Age butterfly history gently across moves; keep continuation, capture, and
  // correction histories persistent within the game (cleared on ucinewgame).
  for (auto &side : h_->history_) {
    for (auto &ft : side) {
      for (auto &tt : ft) {
        for (auto &row : tt) {
          for (auto &v : row)
            v = static_cast<int16_t>((v * 3) / 4);
        }
      }
    }
  }

  evalHistory_.fill(SearchConstants::INVALID_EVAL);

  // Reset time management state
  lastBestMove_ = Move(0);
  lastScore_ = 0;
  bestMoveChanges_ = 0;
  stableBestMoveIters_ = 0;
  scoreDrops_ = 0;
  lastIterDurationMs_ = 0;
  rootFailLow_ = false;
  clearRootResult();
  nmpMinPly_ = 0;
  nmpVerifPly_ = -1;
  lastNullPly_ = -1;
  rootNodeCounts_.fill(0);
  searchNodes_ = 0;
  threadTotalNodes_ = 0;
  localNodes_ = 0;
  localTbHits_ = 0;
  localTtHits_ = 0;
  localSelDepth_ = 0;
}

void Negamax::flushLocalSearchStats() {
  if (!shared_)
    return;

  if (localNodes_ > 0) {
    shared_->totalNodes.fetch_add(localNodes_, std::memory_order_relaxed);
    localNodes_ = 0;
  }

  if (localTbHits_ > 0) {
    shared_->tbHits.fetch_add(localTbHits_, std::memory_order_relaxed);
    localTbHits_ = 0;
  }

  if (localTtHits_ > 0) {
    shared_->ttHits.fetch_add(localTtHits_, std::memory_order_relaxed);
    localTtHits_ = 0;
  }

  int observedSelDepth = shared_->selDepth.load(std::memory_order_relaxed);
  while (localSelDepth_ > observedSelDepth &&
         !shared_->selDepth.compare_exchange_weak(
             observedSelDepth, localSelDepth_, std::memory_order_relaxed,
             std::memory_order_relaxed)) {
  }
}

bool Negamax::prepareSearch(Board &root, const SearchParams &params,
                            Move &immediateMove) {
  immediateMove = Move(Move::NO_MOVE);
  if (!isMainThread_) {
    return false;
  }

  rootNodeCounts_.fill(0);
  searchNodes_ = 0;
  searchMoves_ = params.searchMoves;
  excludedRootMoves_.clear();
  rootMoveHint_ = Move(Move::NO_MOVE);
  evalCtx_.setRootColor(root.sideToMove());

  shared_->totalNodes.store(0, std::memory_order_relaxed);
  shared_->selDepth.store(0, std::memory_order_relaxed);
  shared_->tbHits.store(0, std::memory_order_relaxed);
  shared_->ttHits.store(0, std::memory_order_relaxed);
  shared_->maxNodes.store(params.nodes, std::memory_order_relaxed);
  maxNodesLimit_ = params.nodes;
  nodeFlushInterval_ =
      (params.nodes > 0 && params.nodes < 100000) ? 64 : NODE_FLUSH_INTERVAL;
  shared_->targetDepth.store(params.depth, std::memory_order_relaxed);
  shared_->mainThreadDepth.store(0, std::memory_order_relaxed);
  shared_->mainThreadScore.store(0, std::memory_order_relaxed);
  shared_->mainStableIters.store(0, std::memory_order_relaxed);
  shared_->mainRootFailLow.store(false, std::memory_order_relaxed);
  shared_->helperBestMoveChanges.store(0, std::memory_order_relaxed);
  prevMoveEvalCp_ = lastEvalCp_.load(std::memory_order_relaxed);
  hasPrevMoveEval_ = hasLastEvalCp_.load(std::memory_order_relaxed);
  localNodes_ = 0;
  threadTotalNodes_ = 0;

  // Calculate Time Limits using TimeManager (lightweight bitboard phase)
  const float mat = root.pieces(PieceType::QUEEN).count() * 4.0f +
                    root.pieces(PieceType::ROOK).count() * 2.0f +
                    root.pieces(PieceType::BISHOP).count() * 1.0f +
                    root.pieces(PieceType::KNIGHT).count() * 1.0f +
                    root.pieces(PieceType::PAWN).count() * 0.2f;
  const float phase = 1.0f - std::clamp(mat / 27.2f, 0.0f, 1.0f);
  int moveNum = root.fullMoveNumber();
  timeManager_.setMoveOverheadMs(shared_->moveOverheadMs);

  if (params.ponder) {
    // Do NOT overwrite softLimit/hardLimit with 0 during ponder: if ponderhit
    // arrives concurrently, handlePonderHit() updates them and clears isPonder.
    int64_t expectedStart = 0;
    const int64_t nowNs =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count();
    shared_->startTimeNs.compare_exchange_strong(expectedStart, nowNs,
                                                 std::memory_order_acq_rel);
    int64_t expectedSearchStart = 0;
    shared_->searchStartTimeNs.compare_exchange_strong(
        expectedSearchStart, nowNs, std::memory_order_acq_rel);
    if (!shared_->isPonder.load(std::memory_order_acquire)) {
      timeAlloc_.softLimit = shared_->softLimit.load(std::memory_order_acquire);
      timeAlloc_.hardLimit = shared_->hardLimit.load(std::memory_order_acquire);
      timeAlloc_.emergencyHardLimit =
          shared_->emergencyHardLimit.load(std::memory_order_acquire);
      timeAlloc_.isFixedMoveTime =
          shared_->isFixedMoveTime.load(std::memory_order_acquire);
      timeAlloc_.optimalTime = timeAlloc_.softLimit;
      const int64_t pMyTime =
          (root.sideToMove() == Color::WHITE) ? params.wtime : params.btime;
      const int64_t pMyInc =
          (root.sideToMove() == Color::WHITE) ? params.winc : params.binc;
      timeAlloc_.longGameFactor = TimeManager::computeLongGameFactor(
          pMyTime, pMyInc, params.initialTimeMs);
      {
        std::lock_guard<std::mutex> lk(uciStdoutMutex());
        std::cout << "info string time (ponderhit active) soft="
                  << timeAlloc_.softLimit << "ms hard=" << timeAlloc_.hardLimit
                  << "ms optimal=" << timeAlloc_.optimalTime << "ms"
                  << " phase=" << phase << std::endl;
      }
    } else {
      timeAlloc_ = timeManager_.calculate(params, root.sideToMove(), phase,
                                          prevMoveEvalCp_, moveNum);
      {
        std::lock_guard<std::mutex> lk(uciStdoutMutex());
        std::cout << "info string time soft=0ms hard=0ms optimal=0ms"
                  << " phase=" << phase << std::endl;
      }
    }
  } else {
    const int64_t startTimeNs =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count();
    shared_->startTimeNs.store(startTimeNs, std::memory_order_release);
    shared_->searchStartTimeNs.store(startTimeNs, std::memory_order_release);
    timeAlloc_ = timeManager_.calculate(params, root.sideToMove(), phase,
                                        prevMoveEvalCp_, moveNum);
    syncTimeToShared();

    {
      std::lock_guard<std::mutex> lk(uciStdoutMutex());
      std::cout << "info string time soft=" << timeAlloc_.softLimit
                << "ms hard=" << timeAlloc_.hardLimit
                << "ms optimal=" << timeAlloc_.optimalTime << "ms"
                << " phase=" << phase << std::endl;
    }
  }

  // Start new search (age TT entries)
  // IMPORTANT: Always increment age, even for ponder searches!
  tt_.newSearch();

  // CHECKMATE/STALEMATE CHECK AT ROOT
  // If the root position has no legal moves, we must return immediately.
  // Otherwise the search loop will run with 0 moves, returning -INFINITE
  // score.
  Movelist rootMoves;
  MoveGen::generateLegalMoves(rootMoves, root);

  if (rootMoves.empty()) {
    int score = root.inCheck() ? -SearchConstants::MATE_SCORE
                               : SearchConstants::DRAW_SCORE;

    if (infoCallback_) {
      infoCallback_(0, score, 0, 0, {}, 0);
    }

    shared_->stop.store(true, std::memory_order_relaxed);
    immediateMove = Move(0);
    prepared_ = false;
    return true;
  }

  // Forced single legal move in timed play: cap time sharply after quick
  // verification
  const bool hasMyTime =
      (root.sideToMove() == Color::WHITE) ? params.hasWTime : params.hasBTime;
  const int64_t myTime =
      (root.sideToMove() == Color::WHITE) ? params.wtime : params.btime;
  if (rootMoves.size() == 1 && !params.infinite &&
      !shared_->isPonder.load(std::memory_order_acquire) && !params.hasDepth &&
      params.nodes == 0 && params.movetime == 0 && !params.hasMovetime &&
      params.multiPV <= 1 && hasMyTime && myTime > 0 &&
      timeAlloc_.softLimit > 0 && timeAlloc_.hardLimit > 0) {
    timeAlloc_.softLimit = std::min<int64_t>(timeAlloc_.softLimit, 50);
    timeAlloc_.hardLimit = std::min<int64_t>(timeAlloc_.hardLimit, 150);
    timeAlloc_.emergencyHardLimit = timeAlloc_.hardLimit;
    syncTimeToShared();
  }

  // Clear local heuristics/state once before root TB / search.
  clearState();

  // --- Tablebase Probe (Main Thread Only, Skip During Infinite / searchmoves)
  // --- Safe during ponder: immediate TB moves are buffered in
  // ponderResultMove_ until ponderhit/stop, and optimal-WDL move filters
  // propagate to helpers.
  if (!params.infinite && !params.hasDepth && params.nodes == 0 &&
      params.mate == 0 && params.multiPV <= 1 && params.searchMoves.empty()) {
    std::vector<Move> tbFilterMoves;
    auto tbMoveOpt = TablebaseFallback::probeRoot(
        root, evalCtx_, shared_, infoCallback_, &tbFilterMoves);
    if (tbMoveOpt.has_value()) {
      immediateMove = *tbMoveOpt;
      prepared_ = false;
      return true;
    }
    if (!tbFilterMoves.empty()) {
      searchMoves_ = std::move(tbFilterMoves);
    }
  }

  prepared_ = true;
  return false;
}

Move Negamax::startSearch(Board &root, const SearchParams &params) {
  const bool alreadyPrepared = isMainThread_ && prepared_;
  prepared_ = false;

  if (!alreadyPrepared) {
    rootNodeCounts_.fill(0);
    searchNodes_ = 0;
    searchMoves_ = params.searchMoves;
    excludedRootMoves_.clear();
    rootMoveHint_ = Move(Move::NO_MOVE);
    evalCtx_.setRootColor(root.sideToMove());

    if (isMainThread_) {
      Move immediateMove = Move(Move::NO_MOVE);
      if (prepareSearch(root, params, immediateMove)) {
        prepared_ = false;
        return immediateMove;
      }
      prepared_ = false;
    } else {
      clearState();
      maxNodesLimit_ = params.nodes;
      nodeFlushInterval_ =
          (params.nodes > 0 && params.nodes < 100000) ? 64 : NODE_FLUSH_INTERVAL;
    }
  }

  Move bestMove = Move(Move::NO_MOVE);
  int bestScore = -INFINITE;
  int reachedDepth = 0;

  // Aspiration window parameters
  constexpr int ASPIRATION_WINDOW = 25;
  constexpr int HELPER_ASPIRATION_WINDOW = 50; // Wider for helpers
  int alpha = -INFINITE;
  int beta = INFINITE;

  // Iterative Deepening
  int maxDepth = params.depth;

  // SMP Strategy: Helpers search same depths as main but with aspiration
  // guidance
  // - Main thread: Full iterative deepening with aspiration windows
  // - Helper threads: Full depths but use main thread's score for windows
  //   This allows helpers to contribute meaningful TT entries at all depths
  //   while benefiting from main thread's search results
  int helperMaxDepth = maxDepth;
  if (!isMainThread_ && threadId_ > 0) {
    // Helpers search full depth now (no artificial limit)
    // They use main thread's score for aspiration and stop when main finishes
    helperMaxDepth = maxDepth;
  }

  uint64_t startHash = root.hash();
  chess::Color startStm = root.sideToMove();

  if (params.multiPV <= 1) {
    for (int depth = 1; depth <= (isMainThread_ ? maxDepth : helperMaxDepth);
         ++depth) {

      // VERIFICATION: Check board state at start of iteration
      if (root.hash() != startHash || root.sideToMove() != startStm) {
        std::lock_guard<std::mutex> lk(uciStdoutMutex());
        std::cout << "info string CRITICAL: Board state corrupted after depth "
                  << (depth - 1) << "! StartHash: " << std::hex << startHash
                  << " Now: " << root.hash() << " StartStm: " << (int)startStm
                  << " Now: " << (int)root.sideToMove() << std::dec
                  << std::endl;
        // Force recovery if possible, but search is likely compromised
      }
      currentIter_ = depth; // Ensure Singular Extensions activate correctly
      const int64_t iterStartMs = searchElapsedMs();

      // Clear tree at start of each iteration (keeps only final depth data)
      if (isMainThread_ && shared_->exportTree) {
        shared_->vizTree.clear();
      }

      // =========================================================================
      // LAZY SMP FIX #3: Helper threads stop when main finishes target depth
      // =========================================================================
      if (!isMainThread_) {
        int mainDepth =
            shared_->mainThreadDepth.load(std::memory_order_acquire);
        int targetDepth = shared_->targetDepth.load(std::memory_order_relaxed);

        // Stop if main thread has completed target depth
        if (mainDepth >= targetDepth && targetDepth > 0) {
          break;
        }

        // Also check stop flag
        if (shared_->stop.load(std::memory_order_relaxed)) {
          break;
        }

        // Staggered depth skipping for Lazy SMP diversity: jump ahead by 1 ply
        // on staggered iterations without drifting >2 plies ahead of mainDepth
        // or wiping root PV move ordering.
        if (threadId_ > 0 && depth >= 5 && depth < helperMaxDepth &&
            mainDepth >= depth - 1 && ((depth + threadId_) % 4) == 0) {
          continue;
        }
      }

      // =========================================================================
      // LAZY SMP FIX #2: Dynamic Aspiration windows for main & helper threads
      // =========================================================================
      int delta = 25;
      if (isMainThread_ && depth >= 4 && std::abs(bestScore) < TB_WIN_IN_MAX) {
        delta = std::clamp(12 + (bestScore * bestScore) / 14000, 12, 400);
        alpha = std::max(bestScore - delta, -INFINITE);
        beta = std::min(bestScore + delta, INFINITE);
      } else if (!isMainThread_ && depth >= 3) {
        // Helper thread: acquire depth BEFORE reading score
        int mainDepth =
            shared_->mainThreadDepth.load(std::memory_order_acquire);
        int mainScore =
            shared_->mainThreadScore.load(std::memory_order_relaxed);

        // Use main thread's score if within +-2 depths (prevent inverted alpha
        // > beta)
        if (mainDepth >= depth - 2 && mainDepth <= depth + 2 && mainDepth > 0 &&
            std::abs(mainScore) < TB_WIN_IN_MAX) {
          delta = std::clamp(16 + (mainScore * mainScore) / 14000 +
                                 std::abs(depth - mainDepth) * 18,
                             16, 450);
          alpha = std::max(mainScore - delta, -INFINITE);
          beta = std::min(mainScore + delta, INFINITE);
        } else {
          // Main thread too far behind or ahead - use full window
          alpha = -INFINITE;
          beta = INFINITE;
        }
      } else {
        alpha = -INFINITE;
        beta = INFINITE;
      }

      int score;
      int failCount = 0;
      int aspDepth = depth;
      rootFailLow_ = false;
      if (isMainThread_) {
        shared_->mainRootFailLow.store(false, std::memory_order_relaxed);
      }

      // Aspiration window search with re-search on fail
      while (true) {
        score = alphaBeta(root, aspDepth, alpha, beta, 0, true, 0, false);

        if (shared_->stop.load(std::memory_order_relaxed))
          break;

        // Fail low - narrow beta toward midpoint and widen alpha
        if (score <= alpha) {
          aspDepth = depth;
          if (isMainThread_) {
            rootFailLow_ = true;
            shared_->mainRootFailLow.store(true, std::memory_order_relaxed);
          }
          // Prevent infinite loop: if already at minimum, accept the score
          if (alpha <= -INFINITE + 1)
            break;
          beta = (alpha + beta) / 2;
          alpha = std::max(std::min(score, alpha) - delta, -INFINITE);
          delta += delta / 2 + 5;
          ++failCount;
        }
        // Fail high - save the proven fail-high move and widen beta
        else if (score >= beta) {
          if (pvLength_[0] > 0 && h_->pvTable_[0][0] != Move(0)) {
            const Move fhMove = h_->pvTable_[0][0];
            rootMoveHint_ = fhMove;
            if (aspDepth >= reachedDepth) {
              bestMove = fhMove;
            }
            if (isMainThread_) {
              rootFailLow_ = false;
              shared_->mainRootFailLow.store(false, std::memory_order_relaxed);
            }
          }
          // Prevent infinite loop: if already at maximum, accept the score
          if (beta >= INFINITE - 1)
            break;
          if (depth >= 5) {
            aspDepth = std::max(1, depth - 1);
          }
          beta = std::min(std::max(score, beta) + delta, INFINITE);
          delta += delta / 2 + 5;
          ++failCount;
        }
        // Score within window
        else {
          break;
        }

        // Fallback to full window after too many failures or overly wide bounds
        if (failCount >= 4 || delta > 2000) {
          alpha = -INFINITE;
          beta = INFINITE;
          aspDepth = depth;
        }
      }
      rootFailLow_ = false;
      if (isMainThread_) {
        shared_->mainRootFailLow.store(false, std::memory_order_relaxed);
      }

      // Check for stop signal
      if (shared_->stop.load(std::memory_order_relaxed))
        break;

      // Update best move from PV
      if (pvLength_[0] > 0) {
        Move newBestMove = h_->pvTable_[0][0];
        updateRootStability(depth, newBestMove, score);
        bestMove = newBestMove;
        bestScore = score;
        rootMoveHint_ = newBestMove;

        if (newBestMove != Move(0)) {
          completedResult_.bestMove = newBestMove;
          completedResult_.score = score;
          completedResult_.completedDepth = depth;
          completedResult_.pv.assign(h_->pvTable_[0].begin(),
                                     h_->pvTable_[0].begin() + pvLength_[0]);
        }

        // =========================================================================
        // LAZY SMP: Main thread publishes score and depth (release) for helpers
        // =========================================================================
        if (isMainThread_) {
          shared_->mainThreadScore.store(bestScore, std::memory_order_relaxed);
          shared_->mainStableIters.store(stableBestMoveIters_,
                                         std::memory_order_relaxed);
          shared_->mainThreadDepth.store(depth, std::memory_order_release);
        }
      }

      // Only Main Thread reports info and checks soft time limits
      if (isMainThread_) {
        // Flush local counters before reporting (for accurate display)
        flushLocalSearchStats();

        reachedDepth = depth;
        lastIterDurationMs_ =
            std::max<int64_t>(0, searchElapsedMs() - iterStartMs);
        const bool isTimedGameSearch =
            !params.infinite && !params.hasDepth && params.nodes == 0 &&
            !shared_->isPonder.load(std::memory_order_acquire);
        if (isTimedGameSearch && std::abs(bestScore) < TB_WIN_IN_MAX) {
          lastEvalCp_.store(static_cast<float>(bestScore),
                            std::memory_order_relaxed);
          hasLastEvalCp_.store(true, std::memory_order_relaxed);
        }

        if (infoCallback_) {
          std::vector<Move> pv(h_->pvTable_[0].begin(),
                               h_->pvTable_[0].begin() + pvLength_[0]);
          int64_t elapsed = searchElapsedMs();
          uint64_t totalNodes =
              shared_->totalNodes.load(std::memory_order_relaxed);
          uint64_t nps = elapsed > 0 ? (totalNodes * 1000ULL) /
                                           static_cast<uint64_t>(elapsed)
                                     : 0ULL;
          infoCallback_(depth, bestScore, totalNodes, nps, pv, 0);
        }

        uint64_t nodeLimit = shared_->maxNodes.load(std::memory_order_relaxed);
        if (nodeLimit > 0 &&
            shared_->totalNodes.load(std::memory_order_relaxed) >= nodeLimit) {
          break;
        }

        // Dynamic time management decision
        // SAFETY: Never stop before minimum depth to avoid tactical blunders
        // Depth 3 is fast and catches most 1-move blunders like hanging pieces
        constexpr int MIN_SEARCH_DEPTH = 4;
        if (depth >= MIN_SEARCH_DEPTH &&
            shouldStopIteration(depth, bestScore, bestMove)) {
          break;
        }

        // Early exit on forced mate or tablebase win ONLY when not running an
        // explicit go infinite / ponder / fixed-depth / fixed-nodes query.
        if (!params.infinite &&
            !shared_->isPonder.load(std::memory_order_acquire)) {
          if (params.mate > 0) {
            if (bestScore > MATE_IN_MAX) {
              int movesToMate = (MATE_SCORE - bestScore + 1) / 2;
              if (movesToMate <= params.mate) {
                break;
              }
            }
          } else if (!params.hasDepth && params.nodes == 0) {
            if (bestScore > MATE_IN_MAX) {
              int matePlies = MATE_SCORE - bestScore;
              if (depth >= std::max(MIN_SEARCH_DEPTH, matePlies)) {
                break;
              }
            }
            if (bestScore >= TB_WIN_IN_MAX && bestScore <= MATE_IN_MAX &&
                depth >= MIN_SEARCH_DEPTH) {
              break;
            }
          }
        }
      }
    }
  } else {
    Movelist eligibleRootMoves;
    MoveGen::generateLegalMoves(eligibleRootMoves, root);
    if (!searchMoves_.empty()) {
      Movelist filteredMoves;
      for (const Move &m : eligibleRootMoves) {
        for (const Move &sm : searchMoves_) {
          if (m == sm) {
            filteredMoves.add(m);
            break;
          }
        }
      }
      eligibleRootMoves = filteredMoves;
    }

    const int multiPVCount =
        std::clamp(params.multiPV, 1,
                   std::max(1, static_cast<int>(eligibleRootMoves.size())));

    struct RootPVLine {
      Move move = Move(Move::NO_MOVE);
      int score = -INFINITE;
      int depth = 0;
      std::vector<Move> pv;
    };
    std::vector<RootPVLine> pvLines(multiPVCount);
    std::vector<RootPVLine> prevPvLines;

    for (int depth = 1; depth <= (isMainThread_ ? maxDepth : helperMaxDepth);
         ++depth) {
      if (root.hash() != startHash || root.sideToMove() != startStm) {
        std::lock_guard<std::mutex> lk(uciStdoutMutex());
        std::cout << "info string CRITICAL: Board state corrupted after depth "
                  << (depth - 1) << "! StartHash: " << std::hex << startHash
                  << " Now: " << root.hash() << " StartStm: " << (int)startStm
                  << " Now: " << (int)root.sideToMove() << std::dec
                  << std::endl;
      }
      currentIter_ = depth;
      const int64_t iterStartMs = searchElapsedMs();

      if (isMainThread_ && shared_->exportTree) {
        shared_->vizTree.clear();
      }

      if (!isMainThread_) {
        int mainDepth =
            shared_->mainThreadDepth.load(std::memory_order_acquire);
        int targetDepth = shared_->targetDepth.load(std::memory_order_relaxed);
        if (mainDepth >= targetDepth && targetDepth > 0) {
          break;
        }
        if (shared_->stop.load(std::memory_order_relaxed)) {
          break;
        }
      }

      excludedRootMoves_.clear();
      int completedPVs = 0;

      for (int pvIdx = 0; pvIdx < multiPVCount; ++pvIdx) {
        const RootPVLine *prevEntry = nullptr;
        for (const auto &entry : prevPvLines) {
          if (entry.move == Move(Move::NO_MOVE))
            continue;
          bool alreadyExcluded = false;
          for (const Move &ex : excludedRootMoves_) {
            if (entry.move == ex) {
              alreadyExcluded = true;
              break;
            }
          }
          if (!alreadyExcluded) {
            prevEntry = &entry;
            break;
          }
        }

        rootMoveHint_ = prevEntry ? prevEntry->move : Move(Move::NO_MOVE);

        if (depth >= 4 && prevEntry &&
            std::abs(prevEntry->score) < TB_WIN_IN_MAX) {
          const int win =
              isMainThread_ ? ASPIRATION_WINDOW : HELPER_ASPIRATION_WINDOW;
          alpha = prevEntry->score - win;
          beta = prevEntry->score + win;
        } else {
          alpha = -INFINITE;
          beta = INFINITE;
        }

        int score = -INFINITE;
        int failCount = 0;
        while (true) {
          score = alphaBeta(root, depth, alpha, beta, 0, true, 0, false);

          if (shared_->stop.load(std::memory_order_relaxed))
            break;

          if (pvLength_[0] > 0 && h_->pvTable_[0][0] != Move(0)) {
            rootMoveHint_ = h_->pvTable_[0][0];
          }

          if (score <= alpha) {
            if (alpha <= -INFINITE + 1)
              break;
            beta = (alpha + beta) / 2;
            alpha =
                std::max(alpha - (ASPIRATION_WINDOW << ++failCount), -INFINITE);
          } else if (score >= beta) {
            if (beta >= INFINITE - 1)
              break;
            beta =
                std::min(beta + (ASPIRATION_WINDOW << ++failCount), INFINITE);
          } else {
            break;
          }

          if (failCount >= 3) {
            alpha = -INFINITE;
            beta = INFINITE;
          }
        }

        if (shared_->stop.load(std::memory_order_relaxed))
          break;

        if (pvLength_[0] == 0 || h_->pvTable_[0][0] == Move(0))
          break;

        pvLines[pvIdx].move = h_->pvTable_[0][0];
        pvLines[pvIdx].score = score;
        pvLines[pvIdx].depth = depth;
        pvLines[pvIdx].pv.assign(h_->pvTable_[0].begin(),
                                 h_->pvTable_[0].begin() + pvLength_[0]);
        excludedRootMoves_.push_back(pvLines[pvIdx].move);
        completedPVs = pvIdx + 1;

        std::stable_sort(pvLines.begin(), pvLines.begin() + completedPVs,
                         [](const RootPVLine &a, const RootPVLine &b) {
                           if (a.depth != b.depth)
                             return a.depth > b.depth;
                           return a.score > b.score;
                         });

        bestMove = pvLines[0].move;
        bestScore = pvLines[0].score;
        if (isMainThread_) {
          shared_->mainThreadScore.store(bestScore, std::memory_order_relaxed);
        }
      }

      excludedRootMoves_.clear();
      rootMoveHint_ = Move(Move::NO_MOVE);

      if (completedPVs == multiPVCount) {
        updateRootStability(depth, pvLines[0].move, pvLines[0].score);
        prevPvLines = pvLines;
      }

      if (shared_->stop.load(std::memory_order_relaxed))
        break;

      if (isMainThread_ && completedPVs > 0) {
        shared_->mainThreadScore.store(bestScore, std::memory_order_relaxed);
        shared_->mainThreadDepth.store(depth, std::memory_order_release);
        flushLocalSearchStats();

        reachedDepth = depth;
        lastIterDurationMs_ =
            std::max<int64_t>(0, searchElapsedMs() - iterStartMs);
        const bool isTimedGameSearch =
            !params.infinite && !params.hasDepth && params.nodes == 0 &&
            !shared_->isPonder.load(std::memory_order_acquire);
        if (isTimedGameSearch && std::abs(bestScore) < TB_WIN_IN_MAX) {
          lastEvalCp_.store(static_cast<float>(bestScore),
                            std::memory_order_relaxed);
          hasLastEvalCp_.store(true, std::memory_order_relaxed);
        }

        if (infoCallback_) {
          const int64_t elapsed = searchElapsedMs();
          const uint64_t totalNodes =
              shared_->totalNodes.load(std::memory_order_relaxed);
          const uint64_t nps = elapsed > 0 ? (totalNodes * 1000ULL) /
                                                 static_cast<uint64_t>(elapsed)
                                           : 0ULL;
          for (int i = 0; i < completedPVs; ++i) {
            infoCallback_(depth, pvLines[i].score, totalNodes, nps,
                          pvLines[i].pv, i + 1);
          }
        }

        uint64_t nodeLimit = shared_->maxNodes.load(std::memory_order_relaxed);
        if (nodeLimit > 0 &&
            shared_->totalNodes.load(std::memory_order_relaxed) >= nodeLimit) {
          break;
        }

        constexpr int MIN_SEARCH_DEPTH = 4;
        if (depth >= MIN_SEARCH_DEPTH &&
            shouldStopIteration(depth, bestScore, bestMove)) {
          break;
        }

        if (!params.infinite &&
            !shared_->isPonder.load(std::memory_order_acquire)) {
          if (params.mate > 0) {
            if (bestScore > MATE_IN_MAX) {
              int movesToMate = (MATE_SCORE - bestScore + 1) / 2;
              if (movesToMate <= params.mate) {
                break;
              }
            }
          } else if (!params.hasDepth && params.nodes == 0) {
            const int worstPvScore = pvLines[completedPVs - 1].score;
            if (worstPvScore > MATE_IN_MAX) {
              int matePlies = MATE_SCORE - worstPvScore;
              if (depth >= std::max(MIN_SEARCH_DEPTH, matePlies)) {
                break;
              }
            }
            if (worstPvScore >= TB_WIN_IN_MAX && worstPvScore <= MATE_IN_MAX &&
                depth >= MIN_SEARCH_DEPTH) {
              break;
            }
          }
        }
      }
    }
  }

  flushLocalSearchStats();

  // Capture whether search was already stopped/interrupted before we force
  // global stop for cleanup below.
  const bool stopWasRequested =
      shared_ && shared_->stop.load(std::memory_order_relaxed);

  if (isMainThread_) {
    // Ensure everyone stops
    shared_->stop = true;
  }
  // Safety Fallback: Ensure we never return an illegal/null move
  if (isMainThread_ &&
      (bestMove == Move(Move::NO_MOVE) || bestMove == Move(Move::NULL_MOVE))) {
    {
      std::lock_guard<std::mutex> lk(uciStdoutMutex());
      std::cout << "info string WARNING: Search ended without finalized move "
                << "(depth=" << reachedDepth
                << ", stop=" << (stopWasRequested ? 1 : 0)
                << "). Attempting fallback." << std::endl;
    }

    // 1. Try TT
    bestMove = tt_.probeMove(root.hash());

    // 2. Filter legal moves by searchMoves_ if specified
    Movelist legalMoves;
    MoveGen::generateLegalMoves(legalMoves, root);
    if (!searchMoves_.empty()) {
      Movelist filteredMoves;
      for (const Move &m : legalMoves) {
        for (const Move &sm : searchMoves_) {
          if (m == sm) {
            filteredMoves.add(m);
            break;
          }
        }
      }
      if (!filteredMoves.empty()) {
        legalMoves = filteredMoves;
      }
    }

    bool isLegal = false;
    if (bestMove != Move(Move::NO_MOVE)) {
      for (const auto &m : legalMoves) {
        if (m == bestMove) {
          isLegal = true;
          break;
        }
      }
    }

    if (!isLegal) {
      if (legalMoves.size() > 0) {
        bestMove = legalMoves[0];
        std::lock_guard<std::mutex> lk(uciStdoutMutex());
        std::cout << "info string WARNING: Using fallback legal move "
                  << chess::uci::moveToUci(bestMove, root.chess960())
                  << std::endl;
      } else {
        // Stalemate/Checkmate but search didn't catch it? Should be handled
        // upstream. If we are here, it's bad.
        std::lock_guard<std::mutex> lk(uciStdoutMutex());
        std::cout << "info string FATAL: No legal moves available in fallback."
                  << std::endl;
      }
    }
  }

  return bestMove;
}

uint64_t Negamax::getPawnKey(const Board &board) const {
  uint64_t key = 0;
  chess::Bitboard pawns = board.pieces(chess::PieceType::PAWN);
  while (pawns) {
    chess::Square sq = pawns.pop();
    key ^=
        pieceSquareHash[static_cast<int>(board.at(sq).internal())][sq.index()];
  }
  return key;
}

uint64_t Negamax::getNonPawnKey(const Board &board, chess::Color c) const {
  uint64_t key = 0;
  chess::Bitboard np = board.us(c) & ~(board.pieces(chess::PieceType::PAWN) |
                                       board.pieces(chess::PieceType::KING));
  while (np) {
    chess::Square sq = np.pop();
    key ^=
        pieceSquareHash[static_cast<int>(board.at(sq).internal())][sq.index()];
  }
  return key;
}

uint64_t Negamax::getMajorKey(const Board &board) const {
  uint64_t key = 0;
  chess::Bitboard maj = board.pieces(chess::PieceType::KING) |
                        board.pieces(chess::PieceType::QUEEN) |
                        board.pieces(chess::PieceType::ROOK);
  while (maj) {
    chess::Square sq = maj.pop();
    key ^=
        pieceSquareHash[static_cast<int>(board.at(sq).internal())][sq.index()];
  }
  return key;
}

uint64_t Negamax::getMinorKey(const Board &board) const {
  uint64_t key = 0;
  chess::Bitboard minB = board.pieces(chess::PieceType::KING) |
                         board.pieces(chess::PieceType::BISHOP) |
                         board.pieces(chess::PieceType::KNIGHT);
  while (minB) {
    chess::Square sq = minB.pop();
    key ^=
        pieceSquareHash[static_cast<int>(board.at(sq).internal())][sq.index()];
  }
  return key;
}

void Negamax::getCorrKeys(const Board &board, int ply, uint16_t &pKey,
                          uint16_t &npKeyW, uint16_t &npKeyB, uint16_t &majKey,
                          uint16_t &minKey) const {
  const uint64_t posHash = board.hash();
  if (ply >= 0 && ply < SearchConstants::MAX_PLY) {
    if (cachedCorrPosHash_[ply] == posHash && posHash != 0) {
      pKey = cachedPawnKey_[ply];
      npKeyW = cachedNonPawnKey_[ply][0];
      npKeyB = cachedNonPawnKey_[ply][1];
      majKey = cachedMajorKey_[ply];
      minKey = cachedMinorKey_[ply];
      return;
    }
  }

  pKey = static_cast<uint16_t>(getPawnKey(board) & 16383ULL);
  npKeyW = static_cast<uint16_t>(getNonPawnKey(board, chess::Color::WHITE) &
                                 16383ULL);
  npKeyB = static_cast<uint16_t>(getNonPawnKey(board, chess::Color::BLACK) &
                                 16383ULL);
  majKey = static_cast<uint16_t>(getMajorKey(board) & 16383ULL);
  minKey = static_cast<uint16_t>(getMinorKey(board) & 16383ULL);

  if (ply >= 0 && ply < SearchConstants::MAX_PLY) {
    cachedCorrPosHash_[ply] = posHash;
    cachedPawnKey_[ply] = pKey;
    cachedNonPawnKey_[ply][0] = npKeyW;
    cachedNonPawnKey_[ply][1] = npKeyB;
    cachedMajorKey_[ply] = majKey;
    cachedMinorKey_[ply] = minKey;
  }
}

bool Negamax::prepareChildCorrKeysNull(const Board &boardBefore,
                                       int ply) const {
  if (ply < 0 || ply + 1 >= SearchConstants::MAX_PLY)
    return false;
  const uint64_t parentHash = boardBefore.hash();
  if (parentHash == 0 || cachedCorrPosHash_[ply] != parentHash)
    return false;
  cachedPawnKey_[ply + 1] = cachedPawnKey_[ply];
  cachedNonPawnKey_[ply + 1][0] = cachedNonPawnKey_[ply][0];
  cachedNonPawnKey_[ply + 1][1] = cachedNonPawnKey_[ply][1];
  cachedMajorKey_[ply + 1] = cachedMajorKey_[ply];
  cachedMinorKey_[ply + 1] = cachedMinorKey_[ply];
  return true;
}

bool Negamax::prepareChildCorrKeys(const Board &boardBefore, Move move,
                                   int ply) const {
  if (ply < 0 || ply + 1 >= SearchConstants::MAX_PLY)
    return false;
  const uint64_t parentHash = boardBefore.hash();
  if (parentHash == 0 || cachedCorrPosHash_[ply] != parentHash)
    return false;

  uint16_t pKey = cachedPawnKey_[ply];
  uint16_t npW = cachedNonPawnKey_[ply][0];
  uint16_t npB = cachedNonPawnKey_[ply][1];
  uint16_t majKey = cachedMajorKey_[ply];
  uint16_t minKey = cachedMinorKey_[ply];

  auto toggle = [&](Piece p, Square sq) {
    if (p == Piece::NONE)
      return;
    const uint16_t delta = static_cast<uint16_t>(
        pieceSquareHash[static_cast<int>(p.internal())][sq.index()] & 16383ULL);
    const PieceType pt = p.type();
    if (pt == PieceType::PAWN) {
      pKey ^= delta;
    } else if (pt == PieceType::KING) {
      majKey ^= delta;
      minKey ^= delta;
    } else {
      if (p.color() == Color::WHITE) {
        npW ^= delta;
      } else {
        npB ^= delta;
      }
      if (pt == PieceType::QUEEN || pt == PieceType::ROOK) {
        majKey ^= delta;
      } else if (pt == PieceType::BISHOP || pt == PieceType::KNIGHT) {
        minKey ^= delta;
      }
    }
  };

  const Square from = move.from();
  const Square to = move.to();
  const uint16_t mtype = move.typeOf();

  if (mtype == Move::CASTLING) {
    const Color stm = boardBefore.sideToMove();
    const bool kingSide = to > from;
    const Piece king = boardBefore.at(from);
    const Piece rook = boardBefore.at(to);
    const Square kingTo = Square::castling_king_square(kingSide, stm);
    const Square rookTo = Square::castling_rook_square(kingSide, stm);
    toggle(king, from);
    toggle(king, kingTo);
    toggle(rook, to);
    toggle(rook, rookTo);
  } else if (mtype == Move::PROMOTION) {
    const Piece moving = boardBefore.at(from);
    const Piece captured = boardBefore.at(to);
    const Piece promoPiece(move.promotionType(), boardBefore.sideToMove());
    toggle(moving, from);
    toggle(captured, to);
    toggle(promoPiece, to);
  } else if (mtype == Move::ENPASSANT) {
    const Piece moving = boardBefore.at(from);
    const Square epCapSq(to.file(), from.rank());
    const Piece epCaptured = boardBefore.at(epCapSq);
    toggle(moving, from);
    toggle(moving, to);
    toggle(epCaptured, epCapSq);
  } else {
    const Piece moving = boardBefore.at(from);
    const Piece captured = boardBefore.at(to);
    toggle(moving, from);
    toggle(captured, to);
    toggle(moving, to);
  }

  cachedPawnKey_[ply + 1] = pKey;
  cachedNonPawnKey_[ply + 1][0] = npW;
  cachedNonPawnKey_[ply + 1][1] = npB;
  cachedMajorKey_[ply + 1] = majKey;
  cachedMinorKey_[ply + 1] = minKey;
  return true;
}

int Negamax::applyCorrHist(int rawEval, const Board &board, int ply,
                           int *outCorrVal) const {
  const int hfm = std::min(100, static_cast<int>(board.halfMoveClock()));
  int eval = rawEval * (200 - hfm) / 200;
  if (!shared_->config.enableCorrHist) {
    if (outCorrVal)
      *outCorrVal = 0;
    return std::clamp(eval, -(SearchConstants::TB_WIN_IN_MAX - 1),
                      SearchConstants::TB_WIN_IN_MAX - 1);
  }

  int pc = static_cast<int>(board.sideToMove());
  uint16_t pKey = 0, npKeyW = 0, npKeyB = 0, majKey = 0, minKey = 0;
  getCorrKeys(board, ply, pKey, npKeyW, npKeyB, majKey, minKey);

  constexpr int kPrimaryWeight = 2;
  constexpr int kSecondaryWeight = 1;

  int weightedCorr = kPrimaryWeight * (h_->pawnCorrHist_[pc][pKey] +
                                       h_->nonPawnCorrHist_[pc][0][npKeyW] +
                                       h_->nonPawnCorrHist_[pc][1][npKeyB]) +
                     kSecondaryWeight * (h_->majorCorrHist_[pc][majKey] +
                                         h_->minorCorrHist_[pc][minKey]);

  if (ply >= 2 && prevMove_[ply - 1] != Move(0) &&
      prevMove_[ply - 2] != Move(0) && prevPiece_[ply - 1] != Piece::NONE &&
      prevPiece_[ply - 2] != Piece::NONE) {
    int pPiece2 = static_cast<int>(prevPiece_[ply - 2]);
    int pTo2 = prevMove_[ply - 2].to().index();
    int pPiece1 = static_cast<int>(prevPiece_[ply - 1]);
    int pTo1 = prevMove_[ply - 1].to().index();
    weightedCorr +=
        kPrimaryWeight * h_->contCorrHist_[pPiece2][pTo2][pPiece1][pTo1];
  }
  if (ply >= 3 && prevMove_[ply - 1] != Move(0) &&
      prevMove_[ply - 3] != Move(0) && prevPiece_[ply - 1] != Piece::NONE &&
      prevPiece_[ply - 3] != Piece::NONE) {
    int pPiece3 = static_cast<int>(prevPiece_[ply - 3]);
    int pTo3 = prevMove_[ply - 3].to().index();
    int pPiece1 = static_cast<int>(prevPiece_[ply - 1]);
    int pTo1 = prevMove_[ply - 1].to().index();
    weightedCorr +=
        kPrimaryWeight * h_->contCorrHist_[pPiece3][pTo3][pPiece1][pTo1];
  }
  if (ply >= 1 && prevMove_[ply - 1] != Move(0) && searchKeys_[ply] != 0 &&
      searchKeys_[ply - 1] != 0) {
    const uint16_t transKey = static_cast<uint16_t>(
        (searchKeys_[ply] ^ searchKeys_[ply - 1]) & 16383ULL);
    weightedCorr += kSecondaryWeight * h_->transCorrHist_[pc][transKey];
  }

  // Default corrWeight=10 and entry cap ±1024 => ±20 cp per primary table,
  // ±10 cp per secondary table (±130 cp max across all 8 tables).
  const int cpCorr = (shared_->config.corrWeight * weightedCorr) / 1024;
  if (outCorrVal)
    *outCorrVal = cpCorr;

  return std::clamp(eval + cpCorr, -(SearchConstants::TB_WIN_IN_MAX - 1),
                    SearchConstants::TB_WIN_IN_MAX - 1);
}

int Negamax::alphaBeta(Board &board, int depth, int alpha, int beta, int ply,
                       bool allowNull, int extensions, bool prevWasCapture,
                       bool cutnode, Move excludedMove) {
  if (ply > localSelDepth_) {
    localSelDepth_ = ply;
  }

  // Initialize PV length before any early return so parent PV copy never reads
  // stale entries from a previous branch.
  if (ply < MAX_PLY) {
    pvLength_[ply] = ply;
  }

  // Safety check: prevent stack overflow from excessive recursion
  if (ply >= MAX_PLY - 1) {
    if (ply > 0 && isDraw(board, ply)) {
      return drawValue(board);
    }
    const uint64_t posKey = board.hash();
    if (ply < MAX_PLY) {
      searchKeys_[ply] = posKey;
    }
    int16_t cachedScore = 0;
    int rawEval = 0;
    if (tt_.probeEval(posKey, cachedScore)) {
      rawEval = cachedScore;
    } else {
      rawEval = evalCtx_.evaluate(board, ply);
      tt_.storeEval(posKey, static_cast<int16_t>(rawEval));
    }
    return applyCorrHist(rawEval, board, ply);
  }

  // Check for stop
  if (shouldStop()) {
    return 0;
  }

  // Check for draw & mate distance pruning
  if (ply > 0) {
    if (isDraw(board, ply)) {
      return drawValue(board);
    }

    alpha = std::max(alpha, -mateScore(ply));
    beta = std::min(beta, mateScore(ply + 1));
    if (alpha >= beta) {
      return alpha;
    }
  }

  // Leaf node: quiescence search
  if (depth <= 0) {
    return quiescence(board, alpha, beta, ply);
  }

  // Thread-local node counting with periodic flush for accurate time management
  localNodes_++;
  threadTotalNodes_++;

  if (localNodes_ >= nodeFlushInterval_) {
    flushLocalSearchStats();
  }

  bool inCheck = board.inCheck();
  bool pvNode = (beta - alpha) > 1;
  bool singularSearch = (excludedMove != Move(0));
  uint64_t posKey = board.hash();
  searchKeys_[ply] = posKey;

  // Upcoming repetition cycle detection before TT & static evaluation (non-PV
  // only so raising alpha never truncates a PV or disagrees with draw jitter).
  if (!pvNode && ply >= 4 && !singularSearch && board.halfMoveClock() >= 3) {
    const int drawVal = drawValue(board);
    if (alpha < drawVal && hasUpcomingRepetition(board, ply, inCheck)) {
      alpha = drawVal;
      if (alpha >= beta) {
        return alpha;
      }
    }
  }

  // Lockless TT Probe transposition table
  Move ttMove = Move(0);
  int ttScore = SearchConstants::INVALID_EVAL;
  int ttDepth = -1;
  Bound foundBound = Bound::NONE;
  // posKey already defined above

  // Force ttHit to false during singular extension search or MultiPV excluded
  // root search; otherwise probe search entries + eval slot in one lookup.
  const bool skipSearchTt =
      singularSearch || (ply == 0 && !excludedRootMoves_.empty());
  bool ttHit = false;
  int16_t cachedScore = 0;
  bool ttEvalHit = false;
  bool foundTtPv = false;
  if (!skipSearchTt) {
    ttHit =
        tt_.probeWithEval(posKey, depth, ttScore, ttMove, ttDepth, foundBound,
                          !inCheck, cachedScore, ttEvalHit, &foundTtPv);
    if (ttHit) {
      ++localTtHits_;
    }
  }

  const bool ttPv = pvNode || foundTtPv;

  if (foundBound != Bound::NONE && ttScore != SearchConstants::INVALID_EVAL) {
    ttScore = value_from_tt(ttScore, ply);
  }

  if (ply == 0 && rootMoveHint_ != Move(0)) {
    ttMove = rootMoveHint_;
  }

  bool allowTtCutoff = (board.halfMoveClock() < 90);
  if (allowTtCutoff && foundBound != Bound::NONE &&
      ttScore != SearchConstants::INVALID_EVAL &&
      std::abs(ttScore) >= TB_WIN_IN_MAX) {
    const int absScore = std::abs(ttScore);
    if (absScore >= MATE_IN_MAX) {
      if (board.halfMoveClock() > 0) {
        const int distToMate = std::max(0, MATE_SCORE - absScore - ply);
        if (board.halfMoveClock() + distToMate >= 100) {
          allowTtCutoff = false;
        }
      }
    } else {
      if (shared_ &&
          shared_->disableTablebase.load(std::memory_order_relaxed)) {
        allowTtCutoff = false;
      } else if (board.halfMoveClock() > 0) {
        const int distToTb =
            std::max(0, SearchConstants::TB_WIN_SCORE - absScore - ply);
        if (distToTb == 0 || board.halfMoveClock() + distToTb >= 100) {
          allowTtCutoff = false;
        }
      }
    }
  }

  if (ttHit && !pvNode && ply != nmpVerifPly_ && allowTtCutoff &&
      ttScore != SearchConstants::INVALID_EVAL) {
    if (foundBound == Bound::EXACT ||
        (foundBound == Bound::UPPER && ttScore <= alpha) ||
        (foundBound == Bound::LOWER && ttScore >= beta)) {
      if (ttScore >= beta && depth >= 4) {
        if (ttMove != Move(0) && !isCapture(board, ttMove) &&
            ttMove.typeOf() != Move::PROMOTION &&
            isLegalMove(board, ttMove, inCheck)) {
          const int ttBonus = std::min(150 * depth, 800);
          const uint64_t ea = computeEnemyAttacks(board, board.sideToMove());
          const uint16_t pk =
              (!inCheck && cachedCorrPosHash_[ply] == posKey && posKey != 0)
                  ? cachedPawnKey_[ply]
                  : static_cast<uint16_t>(getPawnKey(board) & 16383ULL);
          updateHistory(board, ttMove, ttBonus, ply, ea, pk);
        }
        if (!prevWasCapture && ply >= 2 && prevMove_[ply - 1] != Move(0) &&
            prevMove_[ply - 2] != Move(0) &&
            prevPiece_[ply - 1] != Piece::NONE &&
            prevPiece_[ply - 2] != Piece::NONE) {
          const int pPiece2 = static_cast<int>(prevPiece_[ply - 2]);
          const int pPiece1 = static_cast<int>(prevPiece_[ply - 1]);
          if (pPiece2 < 12 && pPiece1 < 12) {
            const int malus = -std::min(155 * depth, 385);
            int16_t &entry =
                h_->contHist_[pPiece2][prevMove_[ply - 2].to().index()][pPiece1]
                             [prevMove_[ply - 1].to().index()];
            const int v = entry;
            entry = static_cast<int16_t>(std::clamp(
                v + malus - v * std::abs(malus) / 16384, -16384, 16384));
          }
        }
      }
      return ttScore;
    }
  }

  // Probe tablebase after TT cutoff so TT hits resolve immediately without
  // extra TB checks. Gated by SyzygyProbeDepth (default 1). Use lockless,
  // thread-safe probeWDL only (never tb_probe_root inside interior nodes).
  int minTbScore = -INFINITE;
  int maxValue = INFINITE;
  int minTbDepth = (shared_ != nullptr) ? shared_->syzygyProbeDepth : 1;
  if (ply > 0 && !singularSearch && depth >= minTbDepth &&
      Tablebase::available(board) &&
      !(shared_ && shared_->disableTablebase.load(std::memory_order_relaxed))) {
    auto wdl = Tablebase::probeWDL(board);
    if (wdl && (board.halfMoveClock() == 0 || (*wdl != Tablebase::WDL::WIN &&
                                               *wdl != Tablebase::WDL::LOSS))) {
      ++localTbHits_;
      int tbScore = Tablebase::wdlToScore(*wdl, ply);
      Bound tbBound = (*wdl == Tablebase::WDL::WIN)    ? Bound::LOWER
                      : (*wdl == Tablebase::WDL::LOSS) ? Bound::UPPER
                                                       : Bound::EXACT;

      if (tbBound == Bound::EXACT ||
          (tbBound == Bound::LOWER && tbScore >= beta) ||
          (tbBound == Bound::UPPER && tbScore <= alpha)) {
        tt_.store(posKey, std::min(MAX_PLY - 1, depth + 6),
                  value_to_tt(tbScore, ply), tbBound, Move(0),
                  SearchConstants::INVALID_EVAL, ttPv);
        return tbScore;
      }

      if (pvNode) {
        if (tbBound == Bound::LOWER) {
          minTbScore = tbScore;
          alpha = std::max(alpha, tbScore);
        } else if (tbBound == Bound::UPPER) {
          maxValue = tbScore;
        }

        if (alpha >= beta) {
          tt_.store(posKey, std::min(MAX_PLY - 1, depth + 6),
                    value_to_tt(tbScore, ply), tbBound, Move(0),
                    SearchConstants::INVALID_EVAL, ttPv);
          return tbScore;
        }
      }
    }
  }

  // Static evaluation - skip NN evaluation & eval-cache probe when in check
  // (Razoring, RFP, NMP, ProbCut, Futility, and CorrHist are all gated on
  // !inCheck)
  int staticEval = SearchConstants::INVALID_EVAL;
  int eval = SearchConstants::INVALID_EVAL;
  int rawEval =
      SearchConstants::INVALID_EVAL; // Uncorrected eval for TT storage
  bool evalComputed = false;
  int corrVal = 0;

  if (!inCheck) {
    if (!ttEvalHit && skipSearchTt) {
      ttEvalHit = tt_.probeEval(posKey, cachedScore);
    }
    if (ttEvalHit) {
      rawEval = cachedScore;
      staticEval = applyCorrHist(rawEval, board, ply, &corrVal);
    } else {
      rawEval = evalCtx_.evaluate(board, ply);
      staticEval = applyCorrHist(rawEval, board, ply, &corrVal);
      evalComputed = true;
      // Store RAW eval in TT (not corrected!) so future visits can re-correct
      tt_.storeEval(posKey, static_cast<int16_t>(rawEval));
    }

    evalHistory_[ply] = staticEval;
    eval = staticEval;

    // Update prior quiet move's continuation history from 1-ply static eval
    // swing
    if (ply >= 2 && !singularSearch && !prevWasCapture &&
        prevMove_[ply - 1] != Move(0) && prevMove_[ply - 2] != Move(0) &&
        prevPiece_[ply - 1] != Piece::NONE &&
        prevPiece_[ply - 2] != Piece::NONE &&
        prevMove_[ply - 1].typeOf() != Move::PROMOTION &&
        evalHistory_[ply - 1] != SearchConstants::INVALID_EVAL) {
      const int pPiece2 = static_cast<int>(prevPiece_[ply - 2]);
      const int pPiece1 = static_cast<int>(prevPiece_[ply - 1]);
      if (pPiece2 < 12 && pPiece1 < 12) {
        const int evalGain = -(staticEval + evalHistory_[ply - 1]);
        if (std::abs(evalGain) >= 10) {
          const int priorBonus = std::clamp(evalGain * 4, -400, 400);
          int16_t &entry =
              h_->contHist_[pPiece2][prevMove_[ply - 2].to().index()][pPiece1]
                           [prevMove_[ply - 1].to().index()];
          const int v = entry;
          entry = static_cast<int16_t>(
              std::clamp(v + priorBonus - v * std::abs(priorBonus) / 16384,
                         -16384, 16384));
        }
      }
    }

    // Refine search eval using a valid TT bound while preserving staticEval
    // unpolluted for evalHistory_ and CorrHist updates.
    if (foundBound != Bound::NONE && !skipSearchTt &&
        ttScore != SearchConstants::INVALID_EVAL &&
        std::abs(ttScore) < TB_WIN_IN_MAX) {
      if (foundBound == Bound::EXACT ||
          (foundBound == Bound::LOWER && ttScore > eval) ||
          (foundBound == Bound::UPPER && ttScore < eval)) {
        eval = ttScore;
      }
    }
  } else {
    evalHistory_[ply] = SearchConstants::INVALID_EVAL;
  }

  // --------------------------------------------------------------

  // Hindsight extensions and reductions based on parent LMR reduction and eval
  // swing
  if (ply > 0 && !inCheck && !singularSearch &&
      staticEval != SearchConstants::INVALID_EVAL &&
      prevReduction_[ply - 1] >= 2 &&
      evalHistory_[ply - 1] != SearchConstants::INVALID_EVAL) {
    const int oppWorsening = staticEval + evalHistory_[ply - 1];
    if (depth >= 3 && oppWorsening <= -5) {
      depth++;
    } else if (!pvNode && depth >= 2 && oppWorsening >= 55) {
      depth--;
    }
  }

  // Razoring: at low depths, if eval is way below alpha, drop to qsearch
  if (!pvNode && !inCheck && !singularSearch && ply != nmpVerifPly_ &&
      minTbScore == -INFINITE && maxValue == INFINITE && alpha < 2000 &&
      depth <= 4) {
    const int razorMargin = (depth == 1)   ? shared_->config.razorMarginD1
                            : (depth == 2) ? shared_->config.razorMarginD2
                            : (depth == 3)
                                ? shared_->config.razorMarginD3
                                : (shared_->config.razorMarginD3 + 160);
    if (eval + razorMargin < alpha) {
      int razorScore = quiescence(board, alpha, beta, ply);
      if (shared_->stop.load(std::memory_order_relaxed))
        return 0;
      if (razorScore <= alpha) {
        return razorScore;
      }
    }
  }

  // Reverse Futility Pruning
  // Compute improving: compare unrefined staticEval against 2 or 4 plies ago
  bool improving = false;
  bool worsening = false;
  if (!inCheck && ply >= 2 && staticEval != SearchConstants::INVALID_EVAL) {
    int pastEval = evalHistory_[ply - 2];
    if (pastEval == SearchConstants::INVALID_EVAL && ply >= 4) {
      pastEval = evalHistory_[ply - 4];
    }
    if (pastEval != SearchConstants::INVALID_EVAL) {
      improving = staticEval > pastEval;
      worsening = staticEval < pastEval;
    }
  }

  const int rfpMargin =
      (shared_->config.reverseFutilityMargin - 15 * improving) * depth +
      5 * depth * depth - (cutnode && depth >= 2 ? 15 : 0) +
      std::abs(corrVal) / 4;
  if (!ttPv && !inCheck && !singularSearch && ply != nmpVerifPly_ &&
      depth <= 9 && eval - rfpMargin >= beta &&
      std::abs(beta) < TB_WIN_IN_MAX && std::abs(eval) < TB_WIN_IN_MAX) {
    return (eval + beta) / 2;
  }

  // Null Move Pruning
  if (!singularSearch && allowNull && ply >= nmpMinPly_ && !inCheck &&
      !pvNode && depth >= 3 && std::abs(beta) < TB_WIN_IN_MAX && eval >= beta &&
      board.hasNonPawnMaterial(board.sideToMove())) {
    const chess::Color stm = board.sideToMove();
    const int stmNonPawnPieces =
        (board.us(stm) &
         ~(board.pieces(PieceType::PAWN) | board.pieces(PieceType::KING)))
            .count();

    const bool childCorrReady = prepareChildCorrKeysNull(board, ply);
    board.makeNullMove();
    tt_.prefetch(board.hash());
    if (childCorrReady)
      cachedCorrPosHash_[ply + 1] = board.hash();
    prevMove_[ply] = Move(0);
    prevPiece_[ply] = Piece::NONE;
    prevReduction_[ply] = 0;

    // Dynamic reduction
    int R = shared_->config.nullMoveR + depth / 3 +
            std::min(3, (eval - beta) / 120);

    const int savedLastNullPly = lastNullPly_;
    lastNullPly_ = ply;
    int nullScore = -alphaBeta(board, depth - 1 - R, -beta, -beta + 1, ply + 1,
                               false, extensions, false, !cutnode);
    lastNullPly_ = savedLastNullPly;
    board.unmakeNullMove();

    if (shared_->stop.load(std::memory_order_relaxed))
      return 0;

    if (nullScore >= beta) {
      if (nullScore >= TB_WIN_IN_MAX)
        nullScore = beta;
      if (depth < 12 && (depth < 7 || stmNonPawnPieces > 2)) {
        return nullScore;
      }

      // Zugzwang verification search at high depth or in low-piece endgames
      const int verifDepth = std::max(1, depth - 1 - R);
      const auto savedKillers = h_->killers_[ply];
      const int savedChildFailHigh = (ply + 1 < SearchConstants::MAX_PLY)
                                         ? h_->failHighCount_[ply + 1]
                                         : 0;
      const int savedParentReduction = (ply > 0) ? prevReduction_[ply - 1] : 0;
      if (ply > 0) {
        prevReduction_[ply - 1] = 0;
      }
      const int savedNmpMinPly = nmpMinPly_;
      const int savedNmpVerifPly = nmpVerifPly_;
      nmpMinPly_ = ply + std::max(1, (3 * std::max(1, depth - R)) / 4);
      nmpVerifPly_ = ply;

      int verifScore = alphaBeta(board, verifDepth, beta - 1, beta, ply, false,
                                 extensions, prevWasCapture, false);

      nmpMinPly_ = savedNmpMinPly;
      nmpVerifPly_ = savedNmpVerifPly;
      if (ply > 0) {
        prevReduction_[ply - 1] = savedParentReduction;
      }
      h_->killers_[ply] = savedKillers;
      if (ply + 1 < SearchConstants::MAX_PLY) {
        h_->failHighCount_[ply + 1] = savedChildFailHigh;
      }

      if (shared_->stop.load(std::memory_order_relaxed))
        return 0;
      if (verifScore >= beta) {
        return nullScore;
      }
    }
  }

  // Treat static eval already >= beta as improving for move-loop pruning/LMR
  if (!inCheck && staticEval != SearchConstants::INVALID_EVAL &&
      staticEval >= beta) {
    improving = true;
    worsening = false;
  }

  // Internal Iterative Reduction (applied after NMP so null search uses full
  // depth)
  if (ply > 0 && (pvNode || cutnode) && ttMove == Move(0) && depth >= 4 &&
      !singularSearch && !inCheck) {
    depth--;
  }

  // ProbCut
  // If we are doing well, and a capture/queen-promotion beats a high beta
  // margin on a shallow search, we can safely assume the full search will also
  // fail high and prune the node.
  if (!pvNode && ply > 0 && !singularSearch && ply != nmpVerifPly_ &&
      !inCheck && depth >= 5 && std::abs(beta) < TB_WIN_IN_MAX - 200) {
    int pBeta = beta + 150 - 25 * improving; // ProbCut Margin
    bool doProbCut = true;

    // If TT indicates score cannot reach pBeta, skip ProbCut
    if (foundBound != Bound::NONE && foundBound != Bound::LOWER &&
        ttDepth >= depth - 3 && ttScore < pBeta) {
      doProbCut = false;
    }

    if (doProbCut) {
      Movelist probcutMoves;
      MoveGen::generateCaptures(probcutMoves, board);

      // Include quiet Queen promotions as strong tactical ProbCut candidates
      Color us = board.sideToMove();
      Bitboard promoRank = (us == Color::WHITE)
                               ? Bitboard(0x00FF000000000000ULL)
                               : Bitboard(0x000000000000FF00ULL);
      if (!(board.pieces(PieceType::PAWN, us) & promoRank).empty()) {
        Movelist promoMoves;
        chess::movegen::legalmoves<chess::movegen::MoveGenType::QUIET>(
            promoMoves, board, chess::PieceGenType::PAWN);
        for (const auto &pm : promoMoves) {
          if (pm.typeOf() == Move::PROMOTION &&
              pm.promotionType() == PieceType::QUEEN) {
            probcutMoves.add(pm);
          }
        }
      }

      int threshold = std::max(1, pBeta - eval);

      for (Move &m : probcutMoves) {
        if (ttMove != Move(0) && m == ttMove) {
          m.setScore(25000);
          continue;
        }
        int mScore = 0;
        const Piece attacker = board.at(m.from());
        const int attackerType = static_cast<int>(attacker.type());
        const int attackerPiece = static_cast<int>(attacker);
        const int attackerPenalty =
            std::min(SEE_PIECE_VALUES[attackerType], 1000) / 16;
        int capType = 6;
        if (m.typeOf() == Move::ENPASSANT) {
          capType = static_cast<int>(PieceType::PAWN);
          mScore = SEE_PIECE_VALUES[capType] * 4 - attackerPenalty;
        } else {
          Piece cap = board.at(m.to());
          if (cap != Piece::NONE) {
            capType = static_cast<int>(cap.type());
            mScore = SEE_PIECE_VALUES[capType] * 4 - attackerPenalty;
          }
        }
        if (capType < 7 && attackerPiece < 12) {
          mScore +=
              h_->captureHist_[attackerPiece][m.to().index()][capType] / 8;
        }
        if (m.typeOf() == Move::PROMOTION) {
          PieceType pt = m.promotionType();
          if (pt == PieceType::QUEEN)
            mScore += 4000;
          else if (pt == PieceType::ROOK)
            mScore += 2000;
          else
            mScore += 1000;
        }
        m.setScore(static_cast<int16_t>(std::clamp(mScore, -30000, 30000)));
      }
      const int pcCount = static_cast<int>(probcutMoves.size());
      for (int i = 0; i < pcCount; ++i) {
        int bestIdx = i;
        for (int j = i + 1; j < pcCount; ++j) {
          if (probcutMoves[j].score() > probcutMoves[bestIdx].score())
            bestIdx = j;
        }
        if (bestIdx != i) {
          std::swap(probcutMoves[i], probcutMoves[bestIdx]);
        }
        const Move move = probcutMoves[i];
        if (seeGe(board, move, threshold)) {
          Piece movingPieceCopy = board.at(move.from());
          const bool childCorrReady = prepareChildCorrKeys(board, move, ply);
          board.makeMove(move);
          tt_.prefetch(board.hash());
          if (childCorrReady)
            cachedCorrPosHash_[ply + 1] = board.hash();
          prevMove_[ply] = move;
          prevPiece_[ply] = movingPieceCopy;
          prevReduction_[ply] = 0;

          int pcScore = -quiescence(board, -pBeta, -pBeta + 1, ply + 1);
          if (shared_->stop.load(std::memory_order_relaxed)) {
            board.unmakeMove(move);
            return 0;
          }
          if (pcScore >= pBeta) {
            pcScore = -alphaBeta(board, depth - 4, -pBeta, -pBeta + 1, ply + 1,
                                 true, extensions, true, !cutnode);
          }

          board.unmakeMove(move);

          if (shared_->stop.load(std::memory_order_relaxed))
            return 0;

          if (pcScore >= pBeta) {
            const bool isDecisive = std::abs(pcScore) >= TB_WIN_IN_MAX;
            const int probCutScore =
                isDecisive ? pcScore : std::max(beta, pcScore - (pBeta - beta));
            int staticEvalToStore =
                evalComputed
                    ? rawEval
                    : (ttEvalHit ? cachedScore : SearchConstants::INVALID_EVAL);
            tt_.store(posKey, depth - 3, value_to_tt(probCutScore, ply),
                      Bound::LOWER, move, staticEvalToStore, ttPv);
            return probCutScore;
          }
        }
      }
    }
  }

  // --------------------------------------------------------------
  // Move Generation and Ordering
  // --------------------------------------------------------------

  // Validate TT move cleanly first so interior TT-move cutoffs avoid full
  // legal move generation until MovePicker actually needs Phase 2+ moves.
  Movelist moves;
  bool movesGenerated = false;
  if (ply > 0 && ttMove != Move(0) && !singularSearch) {
    if (!isLegalMove(board, ttMove, inCheck)) {
      ttMove = Move(0);
    }
  }

  if (ply == 0) {
    MoveGen::generateLegalMoves(moves, board);
    movesGenerated = true;

    // Filter root moves if searchMoves or MultiPV exclusions are active.
    if (ply == 0) {
      if (!searchMoves_.empty()) {
        Movelist filteredMoves;
        for (const Move &m : moves) {
          for (const Move &sm : searchMoves_) {
            if (m == sm) {
              filteredMoves.add(m);
              break;
            }
          }
        }
        moves = filteredMoves;
      }
      if (!excludedRootMoves_.empty()) {
        Movelist filteredMoves;
        for (const Move &m : moves) {
          bool excluded = false;
          for (const Move &ex : excludedRootMoves_) {
            if (m == ex) {
              excluded = true;
              break;
            }
          }
          if (!excluded) {
            filteredMoves.add(m);
          }
        }
        moves = filteredMoves;
      }
    }

    // Checkmate or stalemate
    if (moves.size() == 0) {
      return inCheck ? -mateScore(ply) : evalCtx_.drawScore(board);
    }

    if (ttMove != Move(0)) {
      bool isValid = false;
      for (const auto &m : moves) {
        if (m == ttMove) {
          isValid = true;
          break;
        }
      }
      if (!isValid) {
        ttMove = Move(0); // Discard invalid/filtered TT move
      }
    }
  }

  const bool ttCapture = (ttMove != Move(0) && isCapture(board, ttMove));
  const bool pvTtDepthFloor =
      pvNode && ttHit && ttMove != Move(0) && ttDepth >= 1 &&
      (ttDepth >= 7 || (ttScore != SearchConstants::INVALID_EVAL &&
                        std::abs(ttScore) >= TB_WIN_IN_MAX));
  const Move killer1 = h_->killers_[ply][0];
  const Move killer2 = h_->killers_[ply][1];

  // Clear fail-high counter and stale killers for direct children
  if (ply + 1 < SearchConstants::MAX_PLY) {
    h_->failHighCount_[ply + 1] = 0;
    h_->killers_[ply + 1][0] = Move(0);
    h_->killers_[ply + 1][1] = Move(0);
  }

  // Create move picker with thread ID for diversified move ordering
  // Look up countermove: the move that previously refuted opponent's last move
  Move countermove = Move(0);
  if (ply > 0) {
    Move prevMove = prevMove_[ply - 1];
    Piece prevP = prevPiece_[ply - 1];
    if (prevMove != Move(0) && prevP != Piece::NONE) {
      countermove =
          h_->countermove_[static_cast<int>(prevP)][prevMove.to().index()];
    }
  }
  uint64_t enemyAttacks = 0ULL;
  uint64_t enemyPawnAttacks = 0ULL;
  bool hasEnemyAttacks = false;
  auto getEnemyAttacks = [&]() -> uint64_t {
    if (!hasEnemyAttacks) {
      enemyAttacks = Negamax::computeEnemyAttacks(board, board.sideToMove(),
                                                  &enemyPawnAttacks);
      hasEnemyAttacks = true;
    }
    return enemyAttacks;
  };
  CheckInfo checkInfo{};
  auto getCheckInfo = [&]() -> const CheckInfo & {
    if (!checkInfo.initialized) {
      checkInfo.init(board);
    }
    return checkInfo;
  };

  uint16_t pKey = 0;
  bool hasPKey = false;
  if (!inCheck && cachedCorrPosHash_[ply] == posKey && posKey != 0) {
    pKey = cachedPawnKey_[ply];
    hasPKey = true;
  }
  auto getPawnKey14 = [&]() -> uint16_t {
    if (!hasPKey) {
      pKey = static_cast<uint16_t>(getPawnKey(board) & 16383ULL);
      hasPKey = true;
    }
    return pKey;
  };

  MovePicker picker(
      moves, ttMove, &h_->killers_, &h_->history_, &h_->captureHist_,
      h_->captures_[ply], h_->captureScores_[ply], h_->quiets_[ply],
      h_->quietScores_[ply], h_->quietHistScores_[ply], h_->badCaptures_[ply],
      ply, threadId_, countermove, &enemyAttacks, &enemyPawnAttacks,
      &hasEnemyAttacks, movesGenerated, &pKey, &hasPKey, &checkInfo);

  // Late Move Pruning threshold
  int lmpThreshold =
      (shared_->config.lmpBase + depth * depth) / (2 - improving);

  Move bestMove = Move(0);
  int bestScore = -SearchConstants::INFINITE;
  Bound ttFlag = Bound::UPPER;
  int movesSearched = 0;
  int moveCount = 0;
  std::array<Move, 64> &searchedQuiets = h_->searchedQuiets_[ply];
  int numSearchedQuiets = 0;
  std::array<Move, 64> &searchedCaptures = h_->searchedCaptures_[ply];
  int numSearchedCaptures = 0;

  // Use MovePicker instead of iterating all moves
  Move move;
  while ((move = picker.nextMove(board, this, inCheck)) != Move(0)) {

    // Poll stop periodically in the hot move loop to balance latency and NPS.
    if ((movesSearched & 7) == 0 &&
        shared_->stop.load(std::memory_order_relaxed))
      return 0;

    if (singularSearch && move == excludedMove)
      continue;

    moveCount++;

    uint64_t nodesBeforeMove = 0;
    if (ply == 0 || (isMainThread_ && shared_->exportTree &&
                     ply < shared_->exportTreeDepth)) {
      nodesBeforeMove = threadTotalNodes_;
    }

    // Check move properties BEFORE making move
    bool isCapt = isCapture(board, move);
    bool isPromotion = move.typeOf() == Move::PROMOTION;
    bool isQuiet = !isCapt && !isPromotion;
    Piece movingPiece = board.at(move.from());
    Piece capturedPieceBeforeMake = board.at(move.to());

    int historyScore = 0;
    bool hasHistoryScore = false;
    auto getLazyHistory = [&]() -> int {
      if (!hasHistoryScore) {
        historyScore =
            isQuiet ? (picker.hasLastQuietScore()
                           ? picker.lastQuietScore()
                           : getQuietHistory(board, move, movingPiece, ply,
                                             getEnemyAttacks(), getPawnKey14()))
                    : 0;
        hasHistoryScore = true;
      }
      return historyScore;
    };

    int capHistory = 0;
    bool hasCapHistory = false;
    auto getLazyCapHist = [&]() -> int {
      if (!hasCapHistory) {
        if (isCapt || isPromotion) {
          int attackerPiece = static_cast<int>(movingPiece);
          int toSq = move.to().index();
          int capType =
              (move.typeOf() == Move::ENPASSANT)
                  ? static_cast<int>(PieceType::PAWN)
                  : (capturedPieceBeforeMake == Piece::NONE
                         ? static_cast<int>(PieceType::NONE)
                         : static_cast<int>(capturedPieceBeforeMake.type()));
          if (attackerPiece < 12 && capType < 7) {
            capHistory = h_->captureHist_[attackerPiece][toSq][capType];
          }
        }
        hasCapHistory = true;
      }
      return capHistory;
    };

    int cachedGivesCheck = -1;
    auto moveGivesCheck = [&]() -> bool {
      if (cachedGivesCheck < 0) {
        cachedGivesCheck = getCheckInfo().givesCheck(board, move) ? 1 : 0;
      }
      return cachedGivesCheck != 0;
    };

    int lmr_depth = depth;
    if (!inCheck && isQuiet && !pvNode && bestScore > -TB_WIN_IN_MAX) {
      int estR = LMRTable[std::min(depth, SearchConstants::MAX_PLY)]
                         [std::min(moveCount, 255)];
      if (!ttPv)
        estR += 1024;
      if (cutnode)
        estR += 1024;
      if (!improving)
        estR += 512;
      if (worsening)
        estR += 512;
      lmr_depth = std::max(1, depth - (estR / 1024));

      // Late Move Pruning
      if (moveCount > lmpThreshold && !moveGivesCheck()) {
        if (isMainThread_ && shared_->exportTree &&
            ply < shared_->exportTreeDepth) {
          using PR = SearchSharedData::PruneReason;
          shared_->vizTree.push_back(
              {posKey, 0, chess::uci::moveToUci(move, board.chess960()),
               INVALID_EVAL, 0, depth, ply, movesSearched, 0, false, PR::LMP});
        }
        continue;
      }

      // Futility Pruning (scaled by per-move lmr_depth)
      if (lmr_depth <= 7 && std::abs(alpha) < TB_WIN_IN_MAX &&
          eval + 80 + (shared_->config.futilityMargin * lmr_depth) / 2 +
                  std::clamp(getLazyHistory() / 256, -50, 150) <
              alpha &&
          !moveGivesCheck()) {
        if (isMainThread_ && shared_->exportTree &&
            ply < shared_->exportTreeDepth) {
          using PR = SearchSharedData::PruneReason;
          shared_->vizTree.push_back(
              {posKey, 0, chess::uci::moveToUci(move, board.chess960()),
               INVALID_EVAL, 0, depth, ply, movesSearched, 0, false,
               PR::FUTILITY});
        }
        continue;
      }

      // History Pruning
      if (lmr_depth <= 5 && getLazyHistory() < -3000 * lmr_depth &&
          !moveGivesCheck()) {
        continue;
      }
    }

    // Capture Futility Pruning
    if (!inCheck && isCapt && !isPromotion && !pvNode && movesSearched > 0 &&
        move != ttMove && bestScore > -TB_WIN_IN_MAX &&
        std::abs(alpha) < TB_WIN_IN_MAX) {
      int capEstR = LMRTable[std::min(depth, SearchConstants::MAX_PLY)]
                            [std::min(moveCount, 255)];
      capEstR += !ttPv ? 1024 : 0;
      capEstR += cutnode ? 1024 : 0;
      capEstR -= (getLazyCapHist() * 1024) / 16384;
      int capLmrDepth = std::max(0, depth - (capEstR / 2048));
      if (capLmrDepth <= 4) {
        int capturedValue = 0;
        if (move.typeOf() == Move::ENPASSANT) {
          capturedValue = SEE_PIECE_VALUES[static_cast<int>(PieceType::PAWN)];
        } else if (capturedPieceBeforeMake != Piece::NONE) {
          capturedValue = SEE_PIECE_VALUES[static_cast<int>(
              capturedPieceBeforeMake.type())];
        }
        if (eval + capturedValue + 140 + 90 * capLmrDepth +
                    std::clamp(getLazyCapHist() / 256, -40, 150) <
                alpha &&
            !moveGivesCheck()) {
          if (isMainThread_ && shared_->exportTree &&
              ply < shared_->exportTreeDepth) {
            using PR = SearchSharedData::PruneReason;
            shared_->vizTree.push_back(
                {posKey, 0, chess::uci::moveToUci(move, board.chess960()),
                 INVALID_EVAL, 0, depth, ply, movesSearched, 0, false,
                 PR::FUTILITY});
          }
          continue;
        }
      }
    }

    // SEE Pruning (never prune legal check evasions or checking moves)
    if (!inCheck && !pvNode && depth <= 10 && movesSearched > 0 &&
        !isPromotion && (movingPiece.type() != PieceType::KING) &&
        bestScore > -TB_WIN_IN_MAX && std::abs(alpha) < TB_WIN_IN_MAX) {

      int margin =
          isCapt ? std::min(0, -25 * depth * depth - getLazyCapHist() / 32)
                 : (-65 * lmr_depth);

      if (!seeGe(board, move, margin) && !moveGivesCheck()) {
        if (isMainThread_ && shared_->exportTree &&
            ply < shared_->exportTreeDepth) {
          using PR = SearchSharedData::PruneReason;
          shared_->vizTree.push_back(
              {posKey, 0, chess::uci::moveToUci(move, board.chess960()),
               INVALID_EVAL, 0, depth, ply, movesSearched, 0, false, PR::SEE});
        }
        continue;
      }
    }

    int extension = 0;

    // Advanced Singular Extensions
    if (ply > 0 && (ply + 1) < SearchConstants::MAX_PLY - 1 &&
        ply < currentIter_ * 2 && !singularSearch && allowTtCutoff &&
        movesSearched == 0 && depth >= shared_->config.singularMinDepth &&
        extensions < 8 && move == ttMove && foundBound != Bound::NONE &&
        foundBound != Bound::UPPER &&
        std::abs(ttScore) < SearchConstants::TB_WIN_IN_MAX &&
        ttDepth >= depth - 3) {

      int ttScorePly = ttScore;
      int sMargin = std::max(1, (depth * shared_->config.singularMargin) / 25);
      int sBeta = std::max(ttScorePly - sMargin, -SearchConstants::MATE_SCORE +
                                                     SearchConstants::MAX_PLY);

      int savedEvalHist = evalHistory_[ply];
      Move savedPrevMove = prevMove_[ply];
      Piece savedPrevPiece = prevPiece_[ply];
      int savedPrevReduction = prevReduction_[ply];
      int savedPvLength = pvLength_[ply];
      std::array<Move, 2> savedKillers = h_->killers_[ply];
      int savedFailHighSelf = h_->failHighCount_[ply];
      int savedFailHighChild = h_->failHighCount_[ply + 1];
      prevReduction_[ply] = 0;

      int sScore = alphaBeta(board, (depth - 1) / 2, sBeta - 1, sBeta, ply,
                             false, extensions, prevWasCapture, cutnode, move);

      evalHistory_[ply] = savedEvalHist;
      prevMove_[ply] = savedPrevMove;
      prevPiece_[ply] = savedPrevPiece;
      prevReduction_[ply] = savedPrevReduction;
      pvLength_[ply] = savedPvLength;
      h_->killers_[ply] = savedKillers;
      h_->failHighCount_[ply] = savedFailHighSelf;
      h_->failHighCount_[ply + 1] = savedFailHighChild;

      if (shared_->stop.load(std::memory_order_relaxed))
        return 0;

      if (sScore < sBeta) {
        if (!pvNode && sScore + 25 < sBeta && extensions < 4) {
          extension = 2;
        } else {
          extension = 1;
        }
      } else if (!pvNode && sScore >= beta &&
                 std::abs(sScore) < TB_WIN_IN_MAX) {
        return sScore;
      } else if (!pvNode && sBeta >= beta) {
        return sBeta;
      } else if (!pvNode && !inCheck && ttScore >= beta) {
        extension = -2;
      } else if (!inCheck && cutnode) {
        extension = -1;
      }
    }
    if (inCheck && extension == 0 && extensions < 8 &&
        (pvNode || movesSearched == 0)) {
      // Check extension: extend evading check on PV nodes or the first evasion
      // move
      extension = 1;
    }

    // Reuse movingPiece already read before makeMove
    const Piece movingPieceCopy = movingPiece;
    const bool childCorrReady = prepareChildCorrKeys(board, move, ply);
    board.makeMove(move);
    tt_.prefetch(board.hash());
    if (childCorrReady)
      cachedCorrPosHash_[ply + 1] = board.hash();
    prevMove_[ply] = move; // Track move for child nodes (recapture/countermove)
    prevPiece_[ply] = movingPieceCopy; // Track piece for Continuation History

    // Track quiet moves and captures for history malus
    if (isQuiet) {
      if (numSearchedQuiets < 64) {
        searchedQuiets[numSearchedQuiets++] = move;
      }
    } else if (isCapt || isPromotion) {
      if (numSearchedCaptures < 64) {
        searchedCaptures[numSearchedCaptures++] = move;
      }
    }

    int score;
    bool givesCheck =
        (cachedGivesCheck >= 0) ? (cachedGivesCheck != 0) : board.inCheck();

    int newExtensions = extensions + std::max(0, extension);
    int newDepth = std::max(0, depth - 1 + extension);
    if (pvTtDepthFloor && move == ttMove && newDepth <= 0) {
      newDepth = 1;
    }
    int pvSearchDepth = newDepth;
    int childExtensions = newExtensions;

    // Late Move Reductions (fixed-point, 1024 = 1 ply)
    if (depth >= shared_->config.lmrThreshold &&
        moveCount > (1 + (ply == 0 ? 2 : 0)) &&
        !(isPromotion && move.promotionType() == PieceType::QUEEN) &&
        (!inCheck || (isQuiet && moveCount > 2))) {

      int movesIdx = std::min(moveCount, 255);
      int depthIdx = std::min(depth, SearchConstants::MAX_PLY);
      int r = LMRTable[depthIdx][movesIdx];

      r -= pvNode ? 1024 : 0;
      r += !ttPv ? 1024 : 0;
      r += ttCapture ? 1024 : 0;
      if (move == killer1 || move == killer2 || move == countermove) {
        r -= 1024;
      }
      r += !improving ? 512 : 0;
      r += worsening ? 512 : 0;
      r += cutnode ? 1024 : 0;
      if (cutnode && ttMove == Move(0)) {
        r += 1024;
      }
      if (ttPv && foundBound != Bound::NONE &&
          ttScore != SearchConstants::INVALID_EVAL && ttScore <= alpha) {
        r += 512;
      }
      if (!inCheck) {
        r -= std::min(1024, std::abs(corrVal) * 4);
      }

      if (ply + 1 < SearchConstants::MAX_PLY &&
          h_->failHighCount_[ply + 1] > 2) {
        r += 1024;
      }

      if (givesCheck) {
        r -= 1024;
      }

      if (!isCapt && !isPromotion) {
        r -= (getLazyHistory() * 1024) / 24576;
      } else {
        r -= (getLazyCapHist() * 1024) / 16384;
        r /= 2;
      }

      const int maxLmrDepth =
          std::max(1, newDepth + ((!cutnode && newExtensions < 8) ? 1 : 0));
      int d = std::clamp(newDepth - (r / 1024), 1, maxLmrDepth);
      if (d > newDepth) {
        pvSearchDepth = d;
        childExtensions = newExtensions + 1;
      }

      prevReduction_[ply] = std::max(0, newDepth - d);
      score = -alphaBeta(board, d, -alpha - 1, -alpha, ply + 1, true,
                         childExtensions, isCapt || isPromotion,
                         d < newDepth ? true : !cutnode);
      prevReduction_[ply] = 0;

      if (score > alpha && d < newDepth) {
        const bool doDeeper =
            (newExtensions < 8 && bestScore > -TB_WIN_IN_MAX &&
             score > bestScore + 25 + newDepth);
        const bool doShallower =
            !pvNode && !doDeeper && (score < bestScore + 6);
        int reSearchDepth =
            std::max(1, newDepth + (doDeeper ? 1 : 0) - (doShallower ? 1 : 0));
        pvSearchDepth = reSearchDepth;
        if (doDeeper) {
          childExtensions = newExtensions + 1;
        }
        if (reSearchDepth > d) {
          score = -alphaBeta(board, reSearchDepth, -alpha - 1, -alpha, ply + 1,
                             true, childExtensions, isCapt || isPromotion,
                             !cutnode);
          if (isQuiet && !shared_->stop.load(std::memory_order_relaxed) &&
              (score <= alpha || score >= beta)) {
            int postBonus = std::min(150 * reSearchDepth, 1500);
            if (score <= alpha)
              postBonus = -postBonus;
            updateContHistory(move, movingPieceCopy, postBonus, ply);
          }
        }
      }
    } else if (!pvNode || movesSearched > 0) {
      // Zero-window search for non-PV nodes or subsequent PV moves
      prevReduction_[ply] = 0;
      score = -alphaBeta(board, newDepth, -alpha - 1, -alpha, ply + 1, true,
                         newExtensions, isCapt || isPromotion, !cutnode);
    } else {
      score = alpha + 1;
    }

    if (pvNode && score > alpha) {
      prevReduction_[ply] = 0;
      score = -alphaBeta(board, pvSearchDepth, -beta, -alpha, ply + 1, true,
                         childExtensions, isCapt || isPromotion, false);
    }

    // --- Search Tree Export (Main Thread Only) ---
    if (isMainThread_ && shared_->exportTree) {
      bool inExportRange = (ply < shared_->exportTreeDepth);
      bool isPVMove = pvNode && (score > alpha);

      if (inExportRange || isPVMove) {
        int16_t childEval;
        int exportStaticEval = 0;

        if (tt_.probeEval(board.hash(), childEval)) {
          exportStaticEval = -static_cast<int>(childEval);
        } else {
          exportStaticEval = INVALID_EVAL;
        }

        using PR = SearchSharedData::PruneReason;
        shared_->vizTree.push_back(
            {posKey,       // Parent Hash
             board.hash(), // Child Hash (current board before unmake)
             chess::uci::moveToUci(move, board.chess960()),
             exportStaticEval, // Static eval of CHILD position (or sentinel)
             score,            // Search score (backed up)
             depth,            // Remaining depth
             ply,              // Ply from root
             movesSearched,    // Move order (0-indexed, before increment)
             threadTotalNodes_ - nodesBeforeMove, // subtreeNodes
             isPVMove,                            // Is this on PV?
             score >= beta ? PR::BETA_CUTOFF : PR::NONE});
      }
    }

    board.unmakeMove(move);

    if (ply == 0) {
      uint64_t nodesAfterMove = threadTotalNodes_;
      uint16_t moveIndex = (move.from().index() << 6) | move.to().index();
      rootNodeCounts_[moveIndex] += (nodesAfterMove - nodesBeforeMove);
      searchNodes_ += (nodesAfterMove - nodesBeforeMove);
    }

    movesSearched++;

    if (shared_->stop.load(std::memory_order_relaxed))
      return 0;

    if (isMainThread_ && ply == 0 && movesSearched == 1 && score <= alpha &&
        alpha > -SearchConstants::INFINITE + 1 && excludedRootMoves_.empty()) {
      rootFailLow_ = true;
      shared_->mainRootFailLow.store(true, std::memory_order_relaxed);
    }

    if (score > bestScore) {
      bestScore = score;

      if (score > alpha) {
        bestMove = move;
        alpha = score;
        ttFlag = Bound::EXACT;

        // Update PV (only needed on PV nodes)
        if (pvNode) {
          h_->pvTable_[ply][ply] = move;
          int childPVLength = pvLength_[ply + 1];
          int copyEnd = std::min(childPVLength, SearchConstants::MAX_PLY);
          for (int i = ply + 1; i < copyEnd; ++i) {
            h_->pvTable_[ply][i] = h_->pvTable_[ply + 1][i];
          }
          pvLength_[ply] = std::max(ply + 1, childPVLength);
        }

        if (score >= beta) {
          ttFlag = Bound::LOWER;

          // Record that the current ply caused a fail-high
          if (ply < SearchConstants::MAX_PLY) {
            h_->failHighCount_[ply]++;
          }

          int bonus = std::min(
              291 * std::max(1, depth - 1 + (score > beta + 40 ? 1 : 0)), 2476);

          // Update killers and history for quiet moves
          if (isQuiet) {
            updateKillers(move, ply);
            const uint64_t ea = getEnemyAttacks();
            const uint16_t pk = getPawnKey14();
            updateHistory(board, move, bonus, ply, ea, pk);

            // History Malus: penalize all other searched quiets
            for (int i = 0; i < numSearchedQuiets; i++) {
              if (searchedQuiets[i] != move) {
                int malus = -bonus * 10 / (10 + std::min(i, 20));
                updateHistory(board, searchedQuiets[i], malus, ply, ea, pk);
              }
            }

            // Update countermove table keyed by (prevPiece, prevTo)
            if (ply > 0) {
              Move prevMove = prevMove_[ply - 1];
              Piece prevP = prevPiece_[ply - 1];
              if (prevMove != Move(0) && prevP != Piece::NONE) {
                h_->countermove_[static_cast<int>(prevP)]
                                [prevMove.to().index()] = move;
              }
            }
          } else if (isCapt || isPromotion) {
            // Update Capture History bonus keyed by (attackerPiece, toSq,
            // capType)
            int attackerPiece = static_cast<int>(movingPiece);
            int toSq = move.to().index();
            int capType =
                (move.typeOf() == Move::ENPASSANT)
                    ? static_cast<int>(PieceType::PAWN)
                    : (capturedPieceBeforeMake == Piece::NONE
                           ? static_cast<int>(PieceType::NONE)
                           : static_cast<int>(capturedPieceBeforeMake.type()));
            if (attackerPiece < 12 && capType < 7) {
              int16_t &entry = h_->captureHist_[attackerPiece][toSq][capType];
              int v = entry;
              entry =
                  static_cast<int16_t>(v + bonus - v * std::abs(bonus) / 16384);
            }
          }

          // Capture History Malus: penalize previously searched
          // captures/promotions that failed to cause a beta cutoff
          for (int i = 0; i < numSearchedCaptures; i++) {
            if (searchedCaptures[i] != move) {
              const Move capMove = searchedCaptures[i];
              int cAttacker = static_cast<int>(board.at(capMove.from()));
              int cToSq = capMove.to().index();
              int cCapType =
                  (capMove.typeOf() == Move::ENPASSANT)
                      ? static_cast<int>(PieceType::PAWN)
                      : (board.at(capMove.to()) == Piece::NONE
                             ? static_cast<int>(PieceType::NONE)
                             : static_cast<int>(board.at(capMove.to()).type()));
              if (cAttacker < 12 && cCapType < 7) {
                int cMalus = -bonus * 10 / (10 + std::min(i, 20));
                int16_t &cEntry = h_->captureHist_[cAttacker][cToSq][cCapType];
                int cv = cEntry;
                cEntry = static_cast<int16_t>(cv + cMalus -
                                              cv * std::abs(cMalus) / 16384);
              }
            }
          }
          break;
        }
      }
    }
  }

  if (movesSearched == 0) {
    return singularSearch
               ? alpha
               : (inCheck ? -mateScore(ply) : evalCtx_.drawScore(board));
  }

  // Update histories at exact PV nodes where bestMove raised alpha without
  // failing high
  if (!singularSearch && ttFlag == Bound::EXACT && bestMove != Move(0) &&
      pvNode) {
    const int pvBonus = std::min(200 * std::max(1, depth - 1), 1600);
    const bool bestIsCapt = isCapture(board, bestMove);
    const bool bestIsPromo = bestMove.typeOf() == Move::PROMOTION;
    auto updateCapEntry = [&](Move cm, int b) {
      int attacker = static_cast<int>(board.at(cm.from()));
      int toSq = cm.to().index();
      int capType = (cm.typeOf() == Move::ENPASSANT)
                        ? static_cast<int>(PieceType::PAWN)
                        : (board.at(cm.to()) == Piece::NONE
                               ? static_cast<int>(PieceType::NONE)
                               : static_cast<int>(board.at(cm.to()).type()));
      if (attacker < 12 && capType < 7) {
        int16_t &entry = h_->captureHist_[attacker][toSq][capType];
        int v = entry;
        entry = static_cast<int16_t>(v + b - v * std::abs(b) / 16384);
      }
    };
    if (!bestIsCapt && !bestIsPromo) {
      updateKillers(bestMove, ply);
      const uint64_t ea = getEnemyAttacks();
      const uint16_t pk = getPawnKey14();
      updateHistory(board, bestMove, pvBonus, ply, ea, pk);
      for (int i = 0; i < numSearchedQuiets; i++) {
        if (searchedQuiets[i] != bestMove) {
          int malus = -pvBonus * 8 / (10 + std::min(i, 20));
          updateHistory(board, searchedQuiets[i], malus, ply, ea, pk);
        }
      }
      if (ply > 0 && prevMove_[ply - 1] != Move(0) &&
          prevPiece_[ply - 1] != Piece::NONE) {
        h_->countermove_[static_cast<int>(prevPiece_[ply - 1])]
                        [prevMove_[ply - 1].to().index()] = bestMove;
      }
    } else {
      updateCapEntry(bestMove, pvBonus);
    }
    for (int i = 0; i < numSearchedCaptures; i++) {
      if (searchedCaptures[i] != bestMove) {
        int cMalus = -pvBonus * 8 / (10 + std::min(i, 20));
        updateCapEntry(searchedCaptures[i], cMalus);
      }
    }
  }

  // Reward prior countermove continuation history when all responses failed low
  if (!singularSearch && !inCheck && ttFlag == Bound::UPPER &&
      !prevWasCapture && ply >= 2 && prevMove_[ply - 1] != Move(0) &&
      prevMove_[ply - 2] != Move(0) && prevPiece_[ply - 1] != Piece::NONE &&
      prevPiece_[ply - 2] != Piece::NONE) {
    const int pPiece2 = static_cast<int>(prevPiece_[ply - 2]);
    const int pPiece1 = static_cast<int>(prevPiece_[ply - 1]);
    if (pPiece2 < 12 && pPiece1 < 12) {
      const int bonus = std::min(150 * depth, 1000);
      int16_t &entry = h_->contHist_[pPiece2][prevMove_[ply - 2].to().index()]
                                    [pPiece1][prevMove_[ply - 1].to().index()];
      const int v = entry;
      entry = static_cast<int16_t>(
          std::clamp(v + bonus - v * std::abs(bonus) / 16384, -16384, 16384));
    }
  }

  // Clamp backed-up score to proven TB bounds when applicable
  if (maxValue < INFINITE && bestScore >= maxValue) {
    bestScore = maxValue;
    ttFlag = Bound::UPPER;
  } else if (minTbScore > -INFINITE && bestScore <= minTbScore) {
    bestScore = minTbScore;
    if (ttFlag == Bound::UPPER) {
      ttFlag = Bound::LOWER;
    }
  }

  // Dampen non-decisive fail-high scores at interior nodes before updating
  // corrHist_ or TT
  if (ply > 0 && !singularSearch && bestScore >= beta &&
      std::abs(bestScore) < SearchConstants::TB_WIN_IN_MAX &&
      std::abs(beta) < SearchConstants::TB_WIN_IN_MAX && maxValue == INFINITE) {
    bestScore = (bestScore * depth + beta) / (depth + 1);
  }

  // --- Eval Correction History Update ---
  if (!singularSearch && (ply > 0 || excludedRootMoves_.empty()) &&
      staticEval != SearchConstants::INVALID_EVAL &&
      std::abs(staticEval) < SearchConstants::TB_WIN_IN_MAX &&
      shared_->config.enableCorrHist && !inCheck &&
      (bestMove == Move(0) ||
       (!isCapture(board, bestMove) && bestMove.typeOf() != Move::PROMOTION)) &&
      !(ttFlag == Bound::LOWER && bestScore <= staticEval) &&
      !(ttFlag == Bound::UPPER && bestScore >= staticEval)) {

    if (bestScore > -SearchConstants::TB_WIN_IN_MAX &&
        bestScore < SearchConstants::TB_WIN_IN_MAX) {

      int bonus = std::clamp((bestScore - staticEval) * std::min(depth, 16) / 2,
                             -256, 256);

      int pc = static_cast<int>(board.sideToMove());
      uint16_t npKeyW = 0, npKeyB = 0, majKey = 0, minKey = 0;
      getCorrKeys(board, ply, pKey, npKeyW, npKeyB, majKey, minKey);
      hasPKey = true;

      auto update_corr = [](int16_t &entry, int b) {
        entry = static_cast<int16_t>(entry + b - entry * std::abs(b) / 1024);
      };
      update_corr(h_->pawnCorrHist_[pc][pKey], bonus);
      update_corr(h_->nonPawnCorrHist_[pc][0][npKeyW], bonus);
      update_corr(h_->nonPawnCorrHist_[pc][1][npKeyB], bonus);
      update_corr(h_->majorCorrHist_[pc][majKey], bonus);
      update_corr(h_->minorCorrHist_[pc][minKey], bonus);

      if (ply >= 2 && prevMove_[ply - 1] != Move(0) &&
          prevMove_[ply - 2] != Move(0) && prevPiece_[ply - 1] != Piece::NONE &&
          prevPiece_[ply - 2] != Piece::NONE) {
        int pPiece2 = static_cast<int>(prevPiece_[ply - 2]);
        int pTo2 = prevMove_[ply - 2].to().index();
        int pPiece1 = static_cast<int>(prevPiece_[ply - 1]);
        int pTo1 = prevMove_[ply - 1].to().index();
        update_corr(h_->contCorrHist_[pPiece2][pTo2][pPiece1][pTo1], bonus);
      }
      if (ply >= 3 && prevMove_[ply - 1] != Move(0) &&
          prevMove_[ply - 3] != Move(0) && prevPiece_[ply - 1] != Piece::NONE &&
          prevPiece_[ply - 3] != Piece::NONE) {
        int pPiece3 = static_cast<int>(prevPiece_[ply - 3]);
        int pTo3 = prevMove_[ply - 3].to().index();
        int pPiece1 = static_cast<int>(prevPiece_[ply - 1]);
        int pTo1 = prevMove_[ply - 1].to().index();
        update_corr(h_->contCorrHist_[pPiece3][pTo3][pPiece1][pTo1], bonus);
      }
      if (ply >= 1 && prevMove_[ply - 1] != Move(0) && searchKeys_[ply] != 0 &&
          searchKeys_[ply - 1] != 0) {
        const uint16_t transKey = static_cast<uint16_t>(
            (searchKeys_[ply] ^ searchKeys_[ply - 1]) & 16383ULL);
        update_corr(h_->transCorrHist_[pc][transKey], bonus);
      }
    }
  }

  // Determine the raw eval to store in the TT
  int staticEvalToStore = SearchConstants::INVALID_EVAL;
  if (evalComputed) {
    staticEvalToStore = rawEval; // TT still gets the raw eval!
  } else if (ttEvalHit) {
    staticEvalToStore = cachedScore;
  }

  if (!singularSearch && (ply > 0 || excludedRootMoves_.empty())) {
    tt_.store(posKey, depth, value_to_tt(bestScore, ply), ttFlag, bestMove,
              staticEvalToStore, ttPv);
  }

  return bestScore;
}

int Negamax::quiescence(Board &board, int alpha, int beta, int ply,
                        int qsDepth) {
  if (ply > localSelDepth_) {
    localSelDepth_ = ply;
  }

  // Time check in quiescence
  if ((localNodes_ & 255) == 0) {
    if (shouldStop())
      return 0;
  }

  if (ply > 0 && isDraw(board, ply)) {
    return drawValue(board);
  }

  localNodes_++;
  threadTotalNodes_++;

  if (localNodes_ >= nodeFlushInterval_) {
    flushLocalSearchStats();
  }

  bool inCheck = board.inCheck();
  uint64_t posKey = board.hash();
  if (ply < MAX_PLY) {
    searchKeys_[ply] = posKey;
  }

  // Depth limit to prevent infinite recursion (relative to qsearch entry).
  // When inCheck, still check for checkmate before returning static eval.
  constexpr int MAX_QSEARCH_DEPTH = 32;
  if (ply >= MAX_PLY - 1 || (!inCheck && qsDepth >= MAX_QSEARCH_DEPTH)) {
    int16_t cachedScore;
    int rawEval;

    if (tt_.probeEval(posKey, cachedScore)) {
      rawEval = cachedScore;
    } else {
      rawEval = evalCtx_.evaluate(board, ply);
      tt_.storeEval(posKey, static_cast<int16_t>(rawEval));
    }

    return applyCorrHist(rawEval, board, ply);
  }

  // Full TT probe with bound checking + static eval lookup
  Move ttMove = Move(0);
  int ttScore = SearchConstants::INVALID_EVAL;
  int ttDepth = -1;
  Bound foundBound = Bound::NONE;
  int16_t cachedScore = 0;
  bool ttEvalHit = false;
  bool foundTtPv = false;
  bool ttHit =
      tt_.probeWithEval(posKey, 0, ttScore, ttMove, ttDepth, foundBound,
                        !inCheck, cachedScore, ttEvalHit, &foundTtPv);
  if (ttHit) {
    ++localTtHits_;
  }

  const bool pvNode = (beta - alpha) > 1;
  const bool ttPv = pvNode || foundTtPv;
  int rawEval = SearchConstants::INVALID_EVAL;

  bool allowTtCutoff = (board.halfMoveClock() < 90);
  if (ttHit && foundBound != Bound::NONE &&
      ttScore != SearchConstants::INVALID_EVAL) {
    ttScore = value_from_tt(ttScore, ply);
    if (allowTtCutoff && std::abs(ttScore) >= TB_WIN_IN_MAX) {
      const int absScore = std::abs(ttScore);
      if (absScore >= MATE_IN_MAX) {
        if (board.halfMoveClock() > 0) {
          const int distToMate = std::max(0, MATE_SCORE - absScore - ply);
          if (board.halfMoveClock() + distToMate >= 100) {
            allowTtCutoff = false;
          }
        }
      } else {
        if (shared_ &&
            shared_->disableTablebase.load(std::memory_order_relaxed)) {
          allowTtCutoff = false;
        } else if (board.halfMoveClock() > 0) {
          const int distToTb =
              std::max(0, SearchConstants::TB_WIN_SCORE - absScore - ply);
          if (distToTb == 0 || board.halfMoveClock() + distToTb >= 100) {
            allowTtCutoff = false;
          }
        }
      }
    }
    // TT cutoff with bound checking (skip on PV nodes)
    if (!pvNode && allowTtCutoff &&
        ((foundBound == Bound::EXACT) ||
         (foundBound == Bound::LOWER && ttScore >= beta) ||
         (foundBound == Bound::UPPER && ttScore <= alpha))) {
      return ttScore;
    }
  }

  int bestScore = -SearchConstants::INFINITE;
  Move bestMove = Move(0);
  bool raisedAlpha = false;
  bool refinedFromTtLower = false;

  int staticEval = SearchConstants::INVALID_EVAL;

  if (!inCheck) {
    // Reuse cached raw eval from combined TT probe if found
    if (ttEvalHit) {
      rawEval = cachedScore;
    } else {
      rawEval = evalCtx_.evaluate(board, ply);
      tt_.storeEval(posKey, static_cast<int16_t>(rawEval));
    }

    // Apply correction history
    staticEval = applyCorrHist(rawEval, board, ply);

    bestScore = staticEval;

    // Refine stand-pat using non-decisive TT bounds when halfmove-safe
    if (ttHit && allowTtCutoff && foundBound != Bound::NONE &&
        ttScore != SearchConstants::INVALID_EVAL &&
        std::abs(ttScore) < TB_WIN_IN_MAX) {
      if (foundBound == Bound::EXACT ||
          (foundBound == Bound::LOWER && ttScore > staticEval) ||
          (foundBound == Bound::UPPER && ttScore < staticEval)) {
        bestScore = ttScore;
        refinedFromTtLower =
            (foundBound == Bound::LOWER && ttScore > staticEval);
      }
    }

    if (bestScore >= beta) {
      if (std::abs(bestScore) < SearchConstants::TB_WIN_IN_MAX &&
          std::abs(beta) < SearchConstants::TB_WIN_IN_MAX) {
        bestScore = (bestScore + beta) / 2;
      }
      return bestScore;
    }
    if (bestScore > alpha) {
      alpha = bestScore;
    }
  }

  // Fast path: try validated capture/promotion TT move before full capture
  // generation
  CheckInfo qsCheckInfo{};
  auto getQsCheckInfo = [&]() -> const CheckInfo & {
    if (!qsCheckInfo.initialized) {
      qsCheckInfo.init(board);
    }
    return qsCheckInfo;
  };
  bool ttMoveHandled = false;
  int movesPlayed = 0;
  if (!inCheck && ttMove != Move(0) &&
      (board.isCapture(ttMove) || ttMove.typeOf() == Move::PROMOTION) &&
      isLegalMove(board, ttMove, false)) {
    ttMoveHandled = true;
    int ttGivesCheckCache = -1;
    auto ttMoveGivesCheck = [&]() -> bool {
      if (ttGivesCheckCache < 0) {
        ttGivesCheckCache =
            getQsCheckInfo().givesCheck(board, ttMove) ? 1 : 0;
      }
      return ttGivesCheckCache == 1;
    };
    const bool isQueenPromo = ttMove.typeOf() == Move::PROMOTION &&
                              ttMove.promotionType() == PieceType::QUEEN;

    bool pruned = false;
    if (staticEval != SearchConstants::INVALID_EVAL && alpha < TB_WIN_IN_MAX &&
        ttMove.typeOf() != Move::PROMOTION) {
      Piece captured = board.at(ttMove.to());
      int captureValue = 0;
      if (captured != Piece::NONE) {
        captureValue = SEE_PIECE_VALUES[static_cast<int>(captured.type())];
      } else if (ttMove.typeOf() == Move::ENPASSANT) {
        captureValue = SEE_PIECE_VALUES[0];
      }
      const int deltaVal =
          staticEval + captureValue + shared_->config.deltaMargin;
      if (deltaVal < alpha && !ttMoveGivesCheck()) {
        bestScore = std::max(bestScore, deltaVal);
        pruned = true;
      }
    }
    if (!pruned && !isQueenPromo && !seeGe(board, ttMove, 0) &&
        !(qsDepth == 0 && ttMoveGivesCheck())) {
      pruned = true;
    }

    if (!pruned) {
      movesPlayed++;

      Piece movingPiece = board.at(ttMove.from());
      const bool childCorrReady = prepareChildCorrKeys(board, ttMove, ply);
      board.makeMove(ttMove);
      tt_.prefetch(board.hash());
      if (childCorrReady)
        cachedCorrPosHash_[ply + 1] = board.hash();
      prevMove_[ply] = ttMove;
      prevPiece_[ply] = movingPiece;

      int score = -quiescence(board, -beta, -alpha, ply + 1, qsDepth + 1);
      board.unmakeMove(ttMove);

      if (shared_->stop.load(std::memory_order_relaxed))
        return bestScore > -SearchConstants::INFINITE ? bestScore : 0;

      if (score > bestScore) {
        bestScore = score;
        if (score > alpha) {
          bestMove = ttMove;
          raisedAlpha = true;
          alpha = score;
        }
        if (score >= beta) {
          if (std::abs(bestScore) < SearchConstants::TB_WIN_IN_MAX &&
              std::abs(beta) < SearchConstants::TB_WIN_IN_MAX) {
            bestScore = (bestScore + beta) / 2;
          }
          tt_.store(posKey, 0, value_to_tt(bestScore, ply), Bound::LOWER,
                    bestMove, rawEval, ttPv);
          return bestScore;
        }
      }
    }
  }

  // Generate moves
  Movelist moves;
  if (inCheck) {
    MoveGen::generateLegalMoves(moves, board);
    if (moves.size() == 0) {
      return -mateScore(ply);
    }
    if (qsDepth >= MAX_QSEARCH_DEPTH) {
      int16_t qEvalScore;
      if (tt_.probeEval(posKey, qEvalScore)) {
        rawEval = qEvalScore;
      } else {
        rawEval = evalCtx_.evaluate(board, ply);
        tt_.storeEval(posKey, static_cast<int16_t>(rawEval));
      }
      return applyCorrHist(rawEval, board, ply);
    }
  } else {
    MoveGen::generateCaptures(moves, board);

    // Fast check for quiet pawn promotions: only search quiet promotions if
    // pawns are on promotion rank
    Color us = board.sideToMove();
    Bitboard promoRank = (us == Color::WHITE) ? Bitboard(0x00FF000000000000ULL)
                                              : Bitboard(0x000000000000FF00ULL);
    if (!(board.pieces(PieceType::PAWN, us) & promoRank).empty()) {
      Movelist promoMoves;
      chess::movegen::legalmoves<chess::movegen::MoveGenType::QUIET>(
          promoMoves, board, chess::PieceGenType::PAWN);
      for (const auto &m : promoMoves) {
        if (m.typeOf() == Move::PROMOTION) {
          moves.add(m);
        }
      }
    }
  }

  // TT move + MVV-LVA + captureHist + quiet evasion history + promotion scoring
  const int qsStm = static_cast<int>(board.sideToMove());
  for (auto &m : moves) {
    if (ttMove != Move(0) && m == ttMove) {
      m.setScore(25000);
      continue;
    }
    int score = 0;
    const Piece attacker = board.at(m.from());
    const int attackerType = static_cast<int>(attacker.type());
    const int attackerPiece = static_cast<int>(attacker);
    const int attackerPenalty =
        std::min(SEE_PIECE_VALUES[attackerType], 1000) / 16;
    int capturedType = 6; // NONE
    if (m.typeOf() == Move::ENPASSANT) {
      capturedType = static_cast<int>(PieceType::PAWN);
      score = SEE_PIECE_VALUES[capturedType] * 4 - attackerPenalty;
    } else {
      Piece captured = board.at(m.to());
      if (captured != Piece::NONE) {
        capturedType = static_cast<int>(captured.type());
        score = SEE_PIECE_VALUES[capturedType] * 4 - attackerPenalty;
      }
    }
    const bool isPromo = (m.typeOf() == Move::PROMOTION);
    if (capturedType < 6 || isPromo) {
      if (inCheck) {
        // Guarantee capture/promotion evasions sort strictly above quiet
        // evasions
        score += 12000;
      }
      if (attackerPiece < 12) {
        score +=
            h_->captureHist_[attackerPiece][m.to().index()][capturedType] / 8;
      }
      if (isPromo) {
        PieceType pt = m.promotionType();
        if (pt == PieceType::QUEEN)
          score += 4000;
        else if (pt == PieceType::KNIGHT)
          score += 1500;
        else if (pt == PieceType::ROOK)
          score += (inCheck ? 400 : 2000);
        else
          score += (inCheck ? 200 : 1000);
      }
    } else if (inCheck) {
      // Quiet check evasion: order with butterfly + recent continuation history
      const int fromThreat =
          (attackerType == static_cast<int>(PieceType::KING)) ? 1 : 0;
      int qScore =
          h_->history_[qsStm][fromThreat][0][m.from().index()][m.to().index()];
      if (attackerPiece < 12) {
        const int toSq = m.to().index();
        if (ply >= 1 && prevMove_[ply - 1] != Move(0) &&
            prevPiece_[ply - 1] != Piece::NONE) {
          qScore += h_->contHist_[static_cast<int>(prevPiece_[ply - 1])]
                                 [prevMove_[ply - 1].to().index()]
                                 [attackerPiece][toSq];
        }
        if (ply >= 2 && prevMove_[ply - 2] != Move(0) &&
            prevPiece_[ply - 2] != Piece::NONE) {
          qScore += h_->contHist_[static_cast<int>(prevPiece_[ply - 2])]
                                 [prevMove_[ply - 2].to().index()]
                                 [attackerPiece][toSq];
        }
      }
      score = std::clamp(qScore / 8, -9000, 9000);
    }
    m.setScore(static_cast<int16_t>(std::clamp(score, -30000, 30000)));
  }

  const int moveCount = static_cast<int>(moves.size());
  const int qsFutility = (staticEval != SearchConstants::INVALID_EVAL)
                             ? (staticEval + 125)
                             : -SearchConstants::INFINITE;

  for (int i = 0; i < moveCount; ++i) {
    int bestIdx = i;
    for (int j = i + 1; j < moveCount; ++j) {
      if (moves[j].score() > moves[bestIdx].score())
        bestIdx = j;
    }
    if (bestIdx != i) {
      std::swap(moves[i], moves[bestIdx]);
    }
    const Move move = moves[i];
    if (ttMoveHandled && move == ttMove) {
      continue;
    }

    // Skip non-captures when not in check
    if (!inCheck && !board.isCapture(move) &&
        move.typeOf() != Move::PROMOTION) {
      continue;
    }

    int givesCheckCache = -1;
    auto moveGivesCheck = [&]() -> bool {
      if (givesCheckCache < 0) {
        givesCheckCache = getQsCheckInfo().givesCheck(board, move) ? 1 : 0;
      }
      return givesCheckCache == 1;
    };
    const bool isQueenPromo = move.typeOf() == Move::PROMOTION &&
                              move.promotionType() == PieceType::QUEEN;

    // Trim losing non-checking quiet check evasions once a non-losing evasion
    // has been played
    if (inCheck && movesPlayed > 0 && bestScore > -TB_WIN_IN_MAX &&
        !board.isCapture(move) && move.typeOf() != Move::PROMOTION &&
        !seeGe(board, move, 0) && !moveGivesCheck()) {
      continue;
    }

    // Delta pruning (disabled for checks, promotions, and near TB/mate scores)
    if (!inCheck && staticEval != SearchConstants::INVALID_EVAL &&
        alpha < TB_WIN_IN_MAX && move.typeOf() != Move::PROMOTION) {
      Piece captured = board.at(move.to());
      int captureValue = 0;
      if (captured != Piece::NONE) {
        captureValue = SEE_PIECE_VALUES[static_cast<int>(captured.type())];
      } else if (move.typeOf() == Move::ENPASSANT) {
        captureValue = SEE_PIECE_VALUES[0]; // Pawn
      }
      const int deltaVal =
          staticEval + captureValue + shared_->config.deltaMargin;
      if (deltaVal < alpha && !moveGivesCheck()) {
        bestScore = std::max(bestScore, deltaVal);
        continue;
      }
    }

    // SEE filtering: skip losing captures in qsearch (keep checks at qsDepth ==
    // 0 and queen promotions)
    if (!inCheck && !isQueenPromo && !seeGe(board, move, 0) &&
        !(qsDepth == 0 && moveGivesCheck())) {
      continue;
    }

    // QSearch futility pruning: skip equal-exchange non-checking captures when
    // far below alpha
    if (!inCheck && bestScore > -TB_WIN_IN_MAX &&
        staticEval != SearchConstants::INVALID_EVAL && alpha < TB_WIN_IN_MAX &&
        !isQueenPromo && qsFutility <= alpha && !seeGe(board, move, 1) &&
        !moveGivesCheck()) {
      bestScore = std::max(bestScore, qsFutility);
      continue;
    }

    movesPlayed++;

    Piece movingPiece = board.at(move.from());
    const bool childCorrReady = prepareChildCorrKeys(board, move, ply);
    board.makeMove(move);
    tt_.prefetch(board.hash());
    if (childCorrReady)
      cachedCorrPosHash_[ply + 1] = board.hash();
    prevMove_[ply] = move;
    prevPiece_[ply] = movingPiece;

    int score = -quiescence(board, -beta, -alpha, ply + 1, qsDepth + 1);
    board.unmakeMove(move);

    if (shared_->stop.load(std::memory_order_relaxed))
      return bestScore > -SearchConstants::INFINITE ? bestScore : 0;

    if (score > bestScore) {
      bestScore = score;
      if (score > alpha) {
        bestMove = move;
        raisedAlpha = true;
        alpha = score;
      }
      if (score >= beta) {
        break;
      }
    }
  }

  // If in check and no legal moves were played, it's checkmate
  if (inCheck && movesPlayed == 0) {
    return -mateScore(ply);
  }

  if (bestScore >= beta &&
      std::abs(bestScore) < SearchConstants::TB_WIN_IN_MAX &&
      std::abs(beta) < SearchConstants::TB_WIN_IN_MAX) {
    bestScore = (bestScore + beta) / 2;
  }

  // Store TT entry unless an older-gen LOWER stand-pat would be inverted to
  // UPPER
  if (!(!raisedAlpha && refinedFromTtLower && bestScore < beta)) {
    Bound entryType = bestScore >= beta ? Bound::LOWER : Bound::UPPER;

    tt_.store(posKey, 0, value_to_tt(bestScore, ply), entryType, bestMove,
              rawEval, ttPv);
  }

  return bestScore;
}

void Negamax::updateKillers(Move move, int ply) {
  if (move != h_->killers_[ply][0]) {
    h_->killers_[ply][1] = h_->killers_[ply][0];
    h_->killers_[ply][0] = move;
  }
}

void Negamax::updateContHistory(Move move, Piece movingPiece, int bonus,
                                int ply) {
  const int piece = static_cast<int>(movingPiece);
  if (piece >= 12)
    return;

  const int toSq = move.to().index();
  int16_t *contEntries[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
  int contBonuses[5] = {bonus, bonus, bonus / 2, bonus / 2, bonus / 2};
  constexpr int contPlies[5] = {1, 2, 3, 4, 6};
  int totalCont = 0;

  for (int i = 0; i < 5; ++i) {
    const int back = contPlies[i];
    if (ply >= back) {
      const Move prev = prevMove_[ply - back];
      const Piece prevP = prevPiece_[ply - back];
      if (prev != Move(0) && prevP != Piece::NONE) {
        int16_t &entry = h_->contHist_[static_cast<int>(prevP)]
                                      [prev.to().index()][piece][toSq];
        contEntries[i] = &entry;
        totalCont += entry;
      }
    }
  }

  for (int i = 0; i < 5; ++i) {
    if (contEntries[i]) {
      const int b = contBonuses[i];
      int v = *contEntries[i];
      *contEntries[i] = static_cast<int16_t>(
          std::clamp(v + b - totalCont * std::abs(b) / 16384, -16384, 16384));
    }
  }
}

void Negamax::updateHistory(const Board &board, Move move, int bonus, int ply,
                            uint64_t enemyPawnThreats, uint16_t pawnKey) {
  int fromSq = move.from().index();
  int toSq = move.to().index();
  Piece movingPiece = board.at(move.from());
  int pt = static_cast<int>(movingPiece.type());
  int stm = static_cast<int>(board.sideToMove());
  int fromThreat = (enemyPawnThreats & (1ULL << fromSq)) ? 1 : 0;
  int toThreat = (enemyPawnThreats & (1ULL << toSq)) ? 1 : 0;

  auto update_hist = [](int16_t &e, int b) {
    int v = e;
    e = static_cast<int16_t>(
        std::clamp(v + b - v * std::abs(b) / 16384, -16384, 16384));
  };

  // Exponential gravity update
  update_hist(h_->history_[stm][fromThreat][toThreat][fromSq][toSq], bonus);

  if (pt < 6) {
    update_hist(h_->pawnHist_[stm][pawnKey & 511][pt][toSq], bonus);
  }

  updateContHistory(move, movingPiece, bonus, ply);
}

int Negamax::getQuietHistory(const Board &board, Move move, Piece movingPiece,
                             int ply, uint64_t enemyPawnThreats,
                             uint16_t pawnKey) const {
  const int fromSq = move.from().index();
  const int toSq = move.to().index();
  const int stm = static_cast<int>(board.sideToMove());
  const int fromThreat = (enemyPawnThreats & (1ULL << fromSq)) ? 1 : 0;
  const int toThreat = (enemyPawnThreats & (1ULL << toSq)) ? 1 : 0;
  const int piece = static_cast<int>(movingPiece);
  const int pt = static_cast<int>(movingPiece.type());

  int score = h_->history_[stm][fromThreat][toThreat][fromSq][toSq];
  if (pt < 6) {
    score += h_->pawnHist_[stm][pawnKey & 511][pt][toSq];
  }
  if (piece >= 12)
    return score;
  if (ply >= 1 && prevMove_[ply - 1] != Move(0) &&
      prevPiece_[ply - 1] != Piece::NONE) {
    score += h_->contHist_[static_cast<int>(prevPiece_[ply - 1])]
                          [prevMove_[ply - 1].to().index()][piece][toSq];
  }
  if (ply >= 2 && prevMove_[ply - 2] != Move(0) &&
      prevPiece_[ply - 2] != Piece::NONE) {
    score += h_->contHist_[static_cast<int>(prevPiece_[ply - 2])]
                          [prevMove_[ply - 2].to().index()][piece][toSq];
  }
  if (ply >= 3 && prevMove_[ply - 3] != Move(0) &&
      prevPiece_[ply - 3] != Piece::NONE) {
    score += h_->contHist_[static_cast<int>(prevPiece_[ply - 3])]
                          [prevMove_[ply - 3].to().index()][piece][toSq];
  }
  if (ply >= 4 && prevMove_[ply - 4] != Move(0) &&
      prevPiece_[ply - 4] != Piece::NONE) {
    score += h_->contHist_[static_cast<int>(prevPiece_[ply - 4])]
                          [prevMove_[ply - 4].to().index()][piece][toSq];
  }
  if (ply >= 6 && prevMove_[ply - 6] != Move(0) &&
      prevPiece_[ply - 6] != Piece::NONE) {
    score += h_->contHist_[static_cast<int>(prevPiece_[ply - 6])]
                          [prevMove_[ply - 6].to().index()][piece][toSq];
  }
  return score;
}

// Sync TimeManager allocation to shared state
void Negamax::syncTimeToShared() {
  if (shared_) {
    shared_->softLimit.store(timeAlloc_.softLimit, std::memory_order_release);
    shared_->hardLimit.store(timeAlloc_.hardLimit, std::memory_order_release);
    shared_->emergencyHardLimit.store(timeAlloc_.emergencyHardLimit,
                                      std::memory_order_release);
    shared_->isFixedMoveTime.store(timeAlloc_.isFixedMoveTime,
                                   std::memory_order_release);
    shared_->longGameFactor.store(timeAlloc_.longGameFactor,
                                  std::memory_order_release);
  }
}

void Negamax::updateRootStability(int depth, Move newBestMove, int newScore) {
  if (depth > 1 && lastBestMove_ != Move(0)) {
    if (newBestMove != lastBestMove_) {
      bestMoveChanges_ = std::min(bestMoveChanges_ + 2, 10);
      stableBestMoveIters_ = 0;
      if (!isMainThread_ && depth >= 5 && shared_) {
        shared_->helperBestMoveChanges.fetch_add(1, std::memory_order_relaxed);
      }
    } else {
      stableBestMoveIters_++;
      if (depth >= 5 && bestMoveChanges_ > 0) {
        bestMoveChanges_--;
      }
    }
  } else {
    stableBestMoveIters_ = 0;
  }

  if (depth > 1) {
    if (newScore < lastScore_ - 20) {
      scoreDrops_ =
          std::min(scoreDrops_ + 1 + (lastScore_ - newScore) / 50, 6);
    } else if (newScore >= lastScore_ - 10 && scoreDrops_ > 0) {
      scoreDrops_--;
    }
  }

  lastBestMove_ = newBestMove;
  lastScore_ = newScore;
}

int Negamax::drawValue(const Board &board) const {
  const int base = evalCtx_.drawScore(board);
  if (base == SearchConstants::DRAW_SCORE) {
    return -1 + static_cast<int>(threadTotalNodes_ & 2ULL);
  }
  return base;
}

bool Negamax::shouldStopIteration(int depth, int score, Move bestMove) const {
  // Create allocation from shared limits (supports dynamic ponderhit updates)
  TimeManager::TimeAllocation currentAlloc = timeAlloc_;
  currentAlloc.softLimit = shared_->softLimit.load(std::memory_order_acquire);
  currentAlloc.hardLimit = shared_->hardLimit.load(std::memory_order_acquire);
  currentAlloc.isFixedMoveTime =
      shared_->isFixedMoveTime.load(std::memory_order_acquire);
  currentAlloc.longGameFactor =
      shared_->longGameFactor.load(std::memory_order_acquire);

  if (shared_->isPonder.load(std::memory_order_acquire) ||
      (currentAlloc.softLimit <= 0 && currentAlloc.hardLimit <= 0)) {
    return false;
  }

  double crossDrop = 0.0;
  if (hasPrevMoveEval_ && std::abs(score) < TB_WIN_IN_MAX &&
      std::abs(prevMoveEvalCp_) < TB_WIN_IN_MAX) {
    crossDrop = static_cast<double>(prevMoveEvalCp_) - static_cast<double>(score);
  }

  // Scale soft limit by root best-move node fraction (depth >= 7), cross-move
  // fallingEval, and best-move stability. Instability/score-drop extensions are
  // applied once inside timeManager_.shouldStop() so they are not compounded twice.
  if (!currentAlloc.isFixedMoveTime && currentAlloc.softLimit > 0) {
    const int64_t origSoft = currentAlloc.softLimit;
    double factor = 1.0;

    if (depth >= 7 && searchNodes_ >= 4096 && bestMove != Move(0)) {
      const uint16_t moveIndex =
          (bestMove.from().index() << 6) | bestMove.to().index();
      const uint64_t bestMoveNodes = rootNodeCounts_[moveIndex];
      const double fract =
          static_cast<double>(bestMoveNodes) / static_cast<double>(searchNodes_);
      factor = std::clamp(1.45 - 1.05 * fract, 0.45, 1.45);
    }

    if (crossDrop > 15.0) {
      factor *= std::clamp(1.0 + crossDrop / 350.0, 1.0, 1.45);
    } else if (depth >= 7 && bestMoveChanges_ == 0 && scoreDrops_ == 0 &&
               crossDrop < -30.0) {
      factor *= std::clamp(1.0 + crossDrop / 600.0, 0.88, 1.0);
    }

    if (depth >= 8 && bestMoveChanges_ == 0 && scoreDrops_ == 0 &&
        crossDrop <= 15.0) {
      if (stableBestMoveIters_ >= 7) {
        factor *= (currentAlloc.longGameFactor >= 0.30f) ? 0.88 : 0.92;
      } else if (stableBestMoveIters_ >= 4) {
        factor *= (currentAlloc.longGameFactor >= 0.30f) ? 0.94 : 0.96;
      }
    }

    const int64_t scaledSoft = static_cast<int64_t>(origSoft * factor);
    const int64_t minSoft = std::max<int64_t>(1, (origSoft * 40) / 100);
    currentAlloc.softLimit =
        std::max(minSoft, std::min(scaledSoft, currentAlloc.hardLimit));
  }

  const int smpInstability =
      (shared_->numThreads > 1)
          ? std::min(3, shared_->helperBestMoveChanges.load(
                            std::memory_order_relaxed) /
                            std::max(1, shared_->numThreads - 1))
          : 0;
  const int effectiveChanges = bestMoveChanges_ + smpInstability;
  const int64_t elapsed = elapsedMs();

  if (timeManager_.shouldStop(elapsed, depth, effectiveChanges, scoreDrops_,
                              currentAlloc)) {
    return true;
  }

  // Next-iteration duration prediction: avoid starting a new iteration likely
  // to overrun hardLimit once stability and cross-move eval have settled.
  if (!currentAlloc.isFixedMoveTime && currentAlloc.softLimit > 0 &&
      currentAlloc.hardLimit > 0 && depth >= 7 && effectiveChanges == 0 &&
      scoreDrops_ == 0 && crossDrop <= 15.0 && lastIterDurationMs_ > 0 &&
      elapsed >= (currentAlloc.softLimit * 85) / 100 &&
      elapsed + lastIterDurationMs_ * 2 > currentAlloc.hardLimit) {
    return true;
  }

  return false;
}

bool Negamax::shouldStop() const {
  if (shared_->stop.load(std::memory_order_relaxed))
    return true;

  if (maxNodesLimit_ > 0 &&
      shared_->totalNodes.load(std::memory_order_relaxed) + localNodes_ >=
          maxNodesLimit_) {
    shared_->stop.store(true, std::memory_order_relaxed);
    return true;
  }

  // Helper threads only check stop and node limit flags
  if (!isMainThread_)
    return false;

  constexpr uint64_t kHardLimitCheckMask = 255; // every 256 nodes
  if ((localNodes_ & kHardLimitCheckMask) == 0 && currentIter_ > 1 &&
      !shared_->isPonder.load(std::memory_order_acquire)) {
    int64_t hardLimit = shared_->hardLimit.load(std::memory_order_acquire);
    if (hardLimit > 0) {
      int64_t effectiveHardLimit = hardLimit;
      if (rootFailLow_ &&
          !shared_->isFixedMoveTime.load(std::memory_order_acquire)) {
        int64_t emergencyLimit =
            shared_->emergencyHardLimit.load(std::memory_order_acquire);
        if (emergencyLimit > effectiveHardLimit) {
          effectiveHardLimit = emergencyLimit;
        }
      }
      int64_t elapsed = elapsedMs();
      if (elapsed >= effectiveHardLimit) {
        shared_->stop = true;
        return true;
      }
    }
  }
  return false;
}

int64_t Negamax::elapsedMs() const {
  const int64_t startNs = shared_->startTimeNs.load(std::memory_order_acquire);
  if (startNs <= 0)
    return 0;

  const int64_t nowNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();

  if (nowNs <= startNs)
    return 0;

  return (nowNs - startNs) / 1000000;
}

int64_t Negamax::searchElapsedMs() const {
  int64_t startNs = shared_->searchStartTimeNs.load(std::memory_order_acquire);
  if (startNs <= 0) {
    startNs = shared_->startTimeNs.load(std::memory_order_acquire);
  }
  if (startNs <= 0)
    return 0;

  const int64_t nowNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();

  if (nowNs <= startNs)
    return 0;

  return (nowNs - startNs) / 1000000;
}

bool Negamax::isCapture(const Board &board, Move move) const {
  return board.isCapture(move);
}

bool Negamax::isDraw(const Board &board, int ply) const {
  // 50-move rule (checkmate takes precedence over 50-move draw)
  if (board.halfMoveClock() >= 100) {
    if (!board.inCheck())
      return true;
    Movelist legal;
    MoveGen::generateLegalMoves(legal, board);
    return !legal.empty();
  }

  // Search repetition check: 2-fold strictly inside the current search tree,
  // or true 3-fold when matching positions at or before root (respecting
  // O(1) null-move barrier).
  const int hfm = static_cast<int>(board.halfMoveClock());
  if (hfm >= 4) {
    const bool hasNullBarrier = (lastNullPly_ >= 0 && lastNullPly_ < ply);
    int maxInTreeDist = std::min(ply - 1, hfm);
    if (hasNullBarrier) {
      maxInTreeDist = std::min(maxInTreeDist, ply - 1 - lastNullPly_);
    }

    const uint64_t key = board.hash();
    for (int dist = 2; dist <= maxInTreeDist; dist += 2) {
      if (searchKeys_[ply - dist] == key)
        return true;
    }

    if (!hasNullBarrier && board.isRepetition(2))
      return true;
  }

  // Insufficient material (K vs K, K+B vs K, K+N vs K, same-color bishops)
  if (board.isInsufficientMaterial())
    return true;

  return false;
}

bool Negamax::hasUpcomingRepetition(const Board &board, int ply,
                                    bool inCheck) const {
  if (ply < 4)
    return false;

  const int hfm = static_cast<int>(board.halfMoveClock());
  if (hfm < 3)
    return false;

  int maxDist = std::min(ply - 1, hfm);
  if (lastNullPly_ >= 0 && lastNullPly_ < ply) {
    maxDist = std::min(maxDist, ply - 1 - lastNullPly_);
  }
  if (maxDist < 3)
    return false;

  const uint64_t posKey = board.hash();
  const Bitboard occ = board.occ();
  const Color stm = board.sideToMove();

  for (int dist = 3; dist <= maxDist; dist += 2) {
    const uint64_t diff = posKey ^ searchKeys_[ply - dist];
    int slot = cuckooH1(diff);
    if (cuckooKeys[slot] != diff) {
      slot = cuckooH2(diff);
      if (cuckooKeys[slot] != diff)
        continue;
    }

    const uint32_t packed = cuckooMoves[slot];
    if (packed == 0)
      continue;

    const Square s1(static_cast<int>(packed & 0xFF));
    const Square s2(static_cast<int>((packed >> 8) & 0xFF));
    if (!(cuckooBetween[s1.index()][s2.index()] & occ).empty())
      continue;

    const Piece p1 = board.at(s1);
    const Piece p2 = board.at(s2);
    Square from = Square::NO_SQ;
    Square to = Square::NO_SQ;
    if (p1 != Piece::NONE && p2 == Piece::NONE && p1.color() == stm) {
      from = s1;
      to = s2;
    } else if (p2 != Piece::NONE && p1 == Piece::NONE && p2.color() == stm) {
      from = s2;
      to = s1;
    } else {
      continue;
    }

    if (board.at(from).type() == PieceType::PAWN)
      continue;

    if (isLegalMove(board, Move::make<Move::NORMAL>(from, to), inCheck))
      return true;
  }

  return false;
}

int Negamax::mateScore(int ply) const { return MATE_SCORE - ply; }

// Static Exchange Evaluation (SEE) - Swap Algorithm
int Negamax::see(const Board &board, Move move) const {
  if (move.typeOf() == Move::CASTLING) {
    return 0;
  }

  Square toSq = move.to();
  Square fromSq = move.from();

  int gain[32]{};
  Piece capturedPiece = board.at(toSq);

  // 1. Calculate the initial capture value
  if (move.typeOf() == Move::ENPASSANT) {
    gain[0] = SEE_PIECE_VALUES[0]; // Pawn Value
  } else {
    gain[0] = (capturedPiece != Piece::NONE)
                  ? SEE_PIECE_VALUES[static_cast<int>(capturedPiece.type())]
                  : 0;
  }

  // Include net promotion gain (promoted piece minus pawn)
  if (move.typeOf() == Move::PROMOTION) {
    gain[0] += SEE_PIECE_VALUES[static_cast<int>(move.promotionType())] -
               SEE_PIECE_VALUES[0];
  }

  Bitboard occupied = board.occ();
  occupied &= ~Bitboard::fromSquare(fromSq);
  occupied &= ~Bitboard::fromSquare(toSq);

  if (move.typeOf() == Move::ENPASSANT) {
    Square capturedPawnSq = Square(toSq.index() ^ 8);
    occupied ^= Bitboard::fromSquare(capturedPawnSq);
  }

  // Note: The piece standing on toSq for the NEXT capture is the
  // piece that just moved (the attacker), not the captured piece.
  PieceType pieceOnToSq;
  if (move.typeOf() == Move::PROMOTION) {
    pieceOnToSq = move.promotionType();
  } else {
    pieceOnToSq = board.at(fromSq).type();
  }

  Color us = board.sideToMove();
  Color sideToMove = (us == Color::WHITE) ? Color::BLACK : Color::WHITE;
  int depth = 0;

  while (depth < 31) {
    Bitboard attackingPawns =
        (chess::attacks::pawn(
             sideToMove == Color::WHITE ? Color::BLACK : Color::WHITE, toSq) &
         board.pieces(PieceType::PAWN, sideToMove) & occupied);
    Bitboard attackingKnights =
        (chess::attacks::knight(toSq) &
         board.pieces(PieceType::KNIGHT, sideToMove) & occupied);
    Bitboard attackingBishops =
        (chess::attacks::bishop(toSq, occupied) &
         board.pieces(PieceType::BISHOP, sideToMove) & occupied);
    Bitboard attackingRooks =
        (chess::attacks::rook(toSq, occupied) &
         board.pieces(PieceType::ROOK, sideToMove) & occupied);
    Bitboard attackingQueens =
        ((chess::attacks::bishop(toSq, occupied) |
          chess::attacks::rook(toSq, occupied)) &
         board.pieces(PieceType::QUEEN, sideToMove) & occupied);
    Bitboard attackingKing =
        (chess::attacks::king(toSq) &
         board.pieces(PieceType::KING, sideToMove) & occupied);

    Bitboard allAttackers = attackingPawns | attackingKnights |
                            attackingBishops | attackingRooks |
                            attackingQueens | attackingKing;

    if (allAttackers.empty())
      break;

    // If the previous capture on toSq was made by a King and the opponent still
    // has an attacker, that King capture was illegal (into check) -> undo it.
    if (pieceOnToSq == PieceType::KING) {
      if (depth > 0) {
        depth--;
      }
      break;
    }

    // Select least valuable attacker
    PieceType attackerType;
    Bitboard attacker;

    if (!attackingPawns.empty()) {
      attacker = Bitboard::fromSquare(attackingPawns.lsb());
      attackerType = PieceType::PAWN;
    } else if (!attackingKnights.empty()) {
      attacker = Bitboard::fromSquare(attackingKnights.lsb());
      attackerType = PieceType::KNIGHT;
    } else if (!attackingBishops.empty()) {
      attacker = Bitboard::fromSquare(attackingBishops.lsb());
      attackerType = PieceType::BISHOP;
    } else if (!attackingRooks.empty()) {
      attacker = Bitboard::fromSquare(attackingRooks.lsb());
      attackerType = PieceType::ROOK;
    } else if (!attackingQueens.empty()) {
      attacker = Bitboard::fromSquare(attackingQueens.lsb());
      attackerType = PieceType::QUEEN;
    } else {
      attacker = Bitboard::fromSquare(attackingKing.lsb());
      attackerType = PieceType::KING;
    }

    depth++;
    gain[depth] =
        SEE_PIECE_VALUES[static_cast<int>(pieceOnToSq)] - gain[depth - 1];

    occupied ^= attacker;
    sideToMove = (sideToMove == Color::WHITE) ? Color::BLACK : Color::WHITE;
    pieceOnToSq = attackerType;
  }

  while (depth > 0) {
    gain[depth - 1] = -std::max(-gain[depth - 1], gain[depth]);
    depth--;
  }
  return gain[0];
}

bool Negamax::seeGe(const Board &board, Move move, int threshold) const {
  if (move.typeOf() == Move::CASTLING) {
    return 0 >= threshold;
  }

  const Square toSq = move.to();
  const Square fromSq = move.from();

  int swap = 0;
  if (move.typeOf() == Move::ENPASSANT) {
    swap = SEE_PIECE_VALUES[0];
  } else {
    const Piece capturedPiece = board.at(toSq);
    swap = (capturedPiece != Piece::NONE)
               ? SEE_PIECE_VALUES[static_cast<int>(capturedPiece.type())]
               : 0;
  }

  if (move.typeOf() == Move::PROMOTION) {
    swap += SEE_PIECE_VALUES[static_cast<int>(move.promotionType())] -
            SEE_PIECE_VALUES[0];
  }

  swap -= threshold;
  if (swap < 0)
    return false;

  PieceType nextVictim = (move.typeOf() == Move::PROMOTION)
                             ? move.promotionType()
                             : board.at(fromSq).type();

  swap = SEE_PIECE_VALUES[static_cast<int>(nextVictim)] - swap;
  if (swap <= 0)
    return true;

  Bitboard occupied = board.occ();
  occupied &= ~Bitboard::fromSquare(fromSq);
  occupied &= ~Bitboard::fromSquare(toSq);
  if (move.typeOf() == Move::ENPASSANT) {
    const Square capturedPawnSq = Square(toSq.index() ^ 8);
    occupied ^= Bitboard::fromSquare(capturedPawnSq);
  }

  const Bitboard diagSliders =
      board.pieces(PieceType::BISHOP, PieceType::QUEEN) & occupied;
  const Bitboard orthSliders =
      board.pieces(PieceType::ROOK, PieceType::QUEEN) & occupied;

  Bitboard allAttackers =
      (chess::attacks::pawn(Color::BLACK, toSq) &
       board.pieces(PieceType::PAWN, Color::WHITE)) |
      (chess::attacks::pawn(Color::WHITE, toSq) &
       board.pieces(PieceType::PAWN, Color::BLACK)) |
      (chess::attacks::knight(toSq) & board.pieces(PieceType::KNIGHT)) |
      (chess::attacks::king(toSq) & board.pieces(PieceType::KING)) |
      (chess::attacks::bishop(toSq, occupied) & diagSliders) |
      (chess::attacks::rook(toSq, occupied) & orthSliders);

  const Color us = board.sideToMove();
  Color stm = (us == Color::WHITE) ? Color::BLACK : Color::WHITE;
  if ((allAttackers & occupied & board.us(stm)).empty())
    return true;

  const Bitboard initOccupied = occupied;
  Bitboard disallowedPinned[2] = {Bitboard(0ULL), Bitboard(0ULL)};
  Bitboard activePinners[2] = {Bitboard(0ULL), Bitboard(0ULL)};
  bool pinnersComputed[2] = {false, false};
  const Bitboard toBB = Bitboard::fromSquare(toSq);
  auto ensurePinners = [&](int ci) {
    if (pinnersComputed[ci])
      return;
    pinnersComputed[ci] = true;
    const Color c = (ci == 0) ? Color::WHITE : Color::BLACK;
    const Square ksq = board.kingSq(c);
    if (ksq == Square::underlying::NO_SQ)
      return;
    const Color opp = ~c;
    const Bitboard oppDiag = (board.pieces(PieceType::BISHOP, opp) |
                              board.pieces(PieceType::QUEEN, opp)) &
                             initOccupied;
    const Bitboard oppOrth = (board.pieces(PieceType::ROOK, opp) |
                              board.pieces(PieceType::QUEEN, opp)) &
                             initOccupied;
    Bitboard pinners = (chess::attacks::bishop(ksq, Bitboard(0ULL)) & oppDiag) |
                       (chess::attacks::rook(ksq, Bitboard(0ULL)) & oppOrth);
    while (pinners) {
      const Square pinnerSq = pinners.pop();
      const Bitboard rayBetween = cuckooBetween[ksq.index()][pinnerSq.index()];
      const Bitboard blockers = rayBetween & initOccupied;
      if (blockers.count() == 1 && !(blockers & board.us(c)).empty()) {
        if (((rayBetween | Bitboard::fromSquare(pinnerSq)) & toBB).empty()) {
          disallowedPinned[ci] |= blockers;
          activePinners[ci] |= Bitboard::fromSquare(pinnerSq);
        }
      }
    }
  };

  int res = 1;
  bool afterRecapture = false;
  int plyCount = 0;

  while (plyCount < 31) {
    allAttackers &= occupied;
    Bitboard stmAttackers = allAttackers & board.us(stm);
    if (stmAttackers.empty())
      break;
    const int stmIdx = static_cast<int>(stm);
    ensurePinners(stmIdx);
    if ((activePinners[stmIdx] & ~occupied).empty()) {
      stmAttackers &= ~disallowedPinned[stmIdx];
    }
    if (stmAttackers.empty())
      break;

    if (nextVictim == PieceType::KING) {
      if (afterRecapture)
        res ^= 1;
      break;
    }

    res ^= 1;
    afterRecapture = true;
    plyCount++;

    PieceType attackerType;
    Bitboard att;
    if (!(att = (stmAttackers & board.pieces(PieceType::PAWN, stm))).empty()) {
      attackerType = PieceType::PAWN;
    } else if (!(att = (stmAttackers & board.pieces(PieceType::KNIGHT, stm)))
                    .empty()) {
      attackerType = PieceType::KNIGHT;
    } else if (!(att = (stmAttackers & board.pieces(PieceType::BISHOP, stm)))
                    .empty()) {
      attackerType = PieceType::BISHOP;
    } else if (!(att = (stmAttackers & board.pieces(PieceType::ROOK, stm)))
                    .empty()) {
      attackerType = PieceType::ROOK;
    } else if (!(att = (stmAttackers & board.pieces(PieceType::QUEEN, stm)))
                    .empty()) {
      attackerType = PieceType::QUEEN;
    } else {
      attackerType = PieceType::KING;
      att = stmAttackers & board.pieces(PieceType::KING, stm);
    }

    occupied ^= Bitboard::fromSquare(att.lsb());

    if (attackerType == PieceType::PAWN || attackerType == PieceType::BISHOP ||
        attackerType == PieceType::QUEEN || attackerType == PieceType::KING) {
      allAttackers |= chess::attacks::bishop(toSq, occupied) & diagSliders;
    }
    if (attackerType == PieceType::ROOK || attackerType == PieceType::QUEEN ||
        attackerType == PieceType::KING) {
      allAttackers |= chess::attacks::rook(toSq, occupied) & orthSliders;
    }

    swap = SEE_PIECE_VALUES[static_cast<int>(attackerType)] - swap;
    if (swap < res)
      break;

    nextVictim = attackerType;
    stm = (stm == Color::WHITE) ? Color::BLACK : Color::WHITE;
  }

  return res != 0;
}

int Negamax::pieceValue(PieceType pt) const {
  return SEE_PIECE_VALUES[static_cast<int>(pt)];
}
