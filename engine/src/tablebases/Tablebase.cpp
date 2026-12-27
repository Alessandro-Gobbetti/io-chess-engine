/**
 * @file Tablebase.cpp
 * @brief Syzygy Endgame Tablebase probe interface.
 *
 * Wraps the Fathom library to probe Syzygy tablebases (WDL and DTZ) for perfect
 * play in endgames with a limited number of pieces.
 * @ingroup engine
 */
#include "Tablebase.h"
extern "C" {
#include "../../external/fathom/src/tbprobe.h"
}
#include <algorithm>
#include <atomic>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>

namespace Tablebase {

static std::atomic<bool> initialized_{false};
static std::atomic<int> maxPieces_{0};
static std::mutex tbRootMutex_;

bool init(const std::string &path) {
  std::lock_guard<std::mutex> lock(tbRootMutex_);
  initialized_.store(false, std::memory_order_release);
  maxPieces_.store(0, std::memory_order_release);

  if (path.empty() || path == "<empty>") {
    tb_free();
    std::cout << "info string TB: disabled (empty path)" << std::endl;
    return false;
  }

  // Initialize Fathom
  bool success = tb_init(path.c_str());

  if (success && TB_LARGEST > 0) {
    maxPieces_.store(static_cast<int>(TB_LARGEST), std::memory_order_relaxed);
    initialized_.store(true, std::memory_order_release);
    std::cout << "info string TB: initialized with "
              << maxPieces_.load(std::memory_order_relaxed)
              << " piece tables from " << path << std::endl;
    return true;
  } else {
    tb_free();
    std::cout << "info string TB: failed to initialize from " << path
              << std::endl;
    return false;
  }
}

void free() {
  std::lock_guard<std::mutex> lock(tbRootMutex_);
  if (initialized_.load(std::memory_order_acquire)) {
    initialized_.store(false, std::memory_order_release);
    maxPieces_.store(0, std::memory_order_release);
    tb_free();
    std::cout << "info string TB: freed tablebases" << std::endl;
  }
}

static Move fathomTbMoveToMove(TbMove tbMove, const Board &board) {
  unsigned from = TB_MOVE_FROM(tbMove);
  unsigned to = TB_MOVE_TO(tbMove);
  unsigned promotes = TB_MOVE_PROMOTES(tbMove);

  Square fromSq = Square(static_cast<Square::underlying>(from));
  Square toSq = Square(static_cast<Square::underlying>(to));

  if (promotes) {
    PieceType promoteTo;
    switch (promotes) {
    case TB_PROMOTES_QUEEN:
      promoteTo = PieceType::QUEEN;
      break;
    case TB_PROMOTES_ROOK:
      promoteTo = PieceType::ROOK;
      break;
    case TB_PROMOTES_BISHOP:
      promoteTo = PieceType::BISHOP;
      break;
    case TB_PROMOTES_KNIGHT:
      promoteTo = PieceType::KNIGHT;
      break;
    default:
      promoteTo = PieceType::QUEEN;
      break;
    }
    return Move::make<Move::PROMOTION>(fromSq, toSq, promoteTo);
  }

  Piece movingPiece = board.at(fromSq);
  if (movingPiece.type() == PieceType::PAWN &&
      board.enpassantSq() != Square::underlying::NO_SQ &&
      toSq == board.enpassantSq()) {
    return Move::make<Move::ENPASSANT>(fromSq, toSq);
  }

  return Move::make(fromSq, toSq);
}

bool available(const Board &board) {
  if (!initialized_.load(std::memory_order_acquire))
    return false;
  const int maxP = maxPieces_.load(std::memory_order_relaxed);
  if (maxP == 0)
    return false;

  if (!board.castlingRights().isEmpty())
    return false;

  int pieceCount = board.occ().count();
  if (pieceCount > maxP)
    return false;

  if (board.pieces(PieceType::KING, Color::WHITE).count() != 1 ||
      board.pieces(PieceType::KING, Color::BLACK).count() != 1) {
    return false;
  }

  const Color us = board.sideToMove();
  const Square enemyKing = board.kingSq(~us);
  if (enemyKing == Square::underlying::NO_SQ) {
    return false;
  }

  return true;
}

std::optional<WDL> probeWDL(const Board &board) {
  if (!available(board))
    return std::nullopt;

  // Get bitboards - Fathom expects combined bitboards for both colors
  uint64_t white = board.us(Color::WHITE).getBits();
  uint64_t black = board.us(Color::BLACK).getBits();

  // Combined piece bitboards (both colors)
  uint64_t kings = board.pieces(PieceType::KING).getBits();
  uint64_t queens = board.pieces(PieceType::QUEEN).getBits();
  uint64_t rooks = board.pieces(PieceType::ROOK).getBits();
  uint64_t bishops = board.pieces(PieceType::BISHOP).getBits();
  uint64_t knights = board.pieces(PieceType::KNIGHT).getBits();
  uint64_t pawns = board.pieces(PieceType::PAWN).getBits();

  // Fathom's tb_probe_wdl requires rule50=0 and castling=0
  // It returns the theoretical WDL value ignoring 50-move rule.
  unsigned rule50 = 0;
  unsigned castling = 0;
  unsigned ep = (board.enpassantSq() != Square::underlying::NO_SQ)
                    ? board.enpassantSq().index()
                    : 0;
  bool turn = (board.sideToMove() == Color::WHITE);

  unsigned result = tb_probe_wdl(white, black, kings, queens, rooks, bishops,
                                 knights, pawns, rule50, castling, ep, turn);

  if (result == TB_RESULT_FAILED) {
    return std::nullopt;
  }

  // Convert Fathom WDL to our enum
  switch (result) {
  case TB_WIN:
    return WDL::WIN;
  case TB_CURSED_WIN:
    return WDL::CURSED_WIN;
  case TB_DRAW:
    return WDL::DRAW;
  case TB_BLESSED_LOSS:
    return WDL::BLESSED_LOSS;
  case TB_LOSS:
    return WDL::LOSS;
  default:
    return std::nullopt;
  }
}

std::optional<std::tuple<Move, WDL, int>>
probeRoot(const Board &board, std::vector<RootMoveResult> *allMoves) {
  if (allMoves)
    allMoves->clear();

  if (!available(board))
    return std::nullopt;

  const Color us = board.sideToMove();
  if (board.isAttacked(board.kingSq(~us), us))
    return std::nullopt;
  if (!(board.pieces(PieceType::PAWN) &
        Bitboard(0xFF000000000000FFULL))
           .empty())
    return std::nullopt;

  // Fathom's root DTZ probing is not thread-safe
  std::lock_guard<std::mutex> lock(tbRootMutex_);

  // Get bitboards - Fathom expects combined bitboards for both colors
  uint64_t white = board.us(Color::WHITE).getBits();
  uint64_t black = board.us(Color::BLACK).getBits();

  // Combined piece bitboards (both colors)
  uint64_t kings = board.pieces(PieceType::KING).getBits();
  uint64_t queens = board.pieces(PieceType::QUEEN).getBits();
  uint64_t rooks = board.pieces(PieceType::ROOK).getBits();
  uint64_t bishops = board.pieces(PieceType::BISHOP).getBits();
  uint64_t knights = board.pieces(PieceType::KNIGHT).getBits();
  uint64_t pawns = board.pieces(PieceType::PAWN).getBits();

  // Clamp rule50 to avoid uint8_t wrap-around inside Fathom (tbprobe.c casts
  // rule50 to uint8_t).
  unsigned rule50 =
      std::min<unsigned>(static_cast<unsigned>(board.halfMoveClock()), 200u);
  unsigned ep = (board.enpassantSq() != Square::underlying::NO_SQ)
                    ? board.enpassantSq().index()
                    : 0;
  bool turn = (board.sideToMove() == Color::WHITE);

  // NOTE: Tablebase positions should NEVER have castling rights available.
  unsigned castling = 0;

  // Heap-allocate TbRootMoves (~100 KB) to keep thread stack usage small.
  auto rootMoves = std::make_unique<TbRootMoves>();
  rootMoves->size = 0;

  // hasRepeated=true, useRule50=true ranks wins strictly by 1000 - (dtz + cnt50),
  // separating certain wins (<=99, rank>=901) from borderline wins (==100, rank==900).
  int ok = tb_probe_root_dtz(white, black, kings, queens, rooks, bishops,
                             knights, pawns, rule50, castling, ep, turn,
                             /*hasRepeated=*/true, /*useRule50=*/true,
                             rootMoves.get());

  if (!ok || rootMoves->size == 0) {
    return std::nullopt;
  }

  const int cnt50 = static_cast<int>(rule50);
  int32_t bestRank = -100000;
  Move bestMove = Move(0);
  WDL bestWdl = WDL::DRAW;
  int bestDtz = 0;

  for (unsigned i = 0; i < rootMoves->size && i < TB_MAX_MOVES; ++i) {
    const TbRootMove &rm = rootMoves->moves[i];
    const int32_t r = rm.tbRank;
    WDL moveWdl;
    int moveDtz = 0;

    if (r >= 900) {
      moveWdl = WDL::WIN;
      moveDtz = std::max(1, (1000 - r) - cnt50);
    } else if (r > 0) {
      moveWdl = WDL::CURSED_WIN;
      moveDtz = std::max(1, (1000 - r) - cnt50);
    } else if (r == 0) {
      moveWdl = WDL::DRAW;
      moveDtz = 0;
    } else if (r > -900) {
      moveWdl = WDL::BLESSED_LOSS;
      moveDtz = std::max(1, (r + 1000) - cnt50);
    } else {
      moveWdl = WDL::LOSS;
      moveDtz = (r > -1000) ? std::max(1, (r + 1000) - cnt50)
                            : std::max(1, (100 - cnt50) / 2);
    }

    const Move m = fathomTbMoveToMove(rm.move, board);
    if (allMoves) {
      allMoves->push_back({m, moveWdl, moveDtz});
    }

    if (i == 0 || r > bestRank) {
      bestRank = r;
      bestMove = m;
      bestWdl = moveWdl;
      bestDtz = moveDtz;
    }
  }

  return std::make_tuple(bestMove, bestWdl, bestDtz);
}

int wdlToScore(WDL wdl, int mate_ply) {
  using namespace SearchConstants;

  // Use a score slightly below MATE_SCORE for TB wins
  // This distinguishes "Winning Endgame" from "Actual Checkmate"
  // Score range: [TB_WIN_IN_MAX+1 ... TB_WIN_SCORE] is reserved for real mates
  // TB Wins: TB_WIN_IN_MAX (30200)
  switch (wdl) {
  case WDL::WIN:
    // Return TB_WIN_SCORE - ply
    return TB_WIN_SCORE - mate_ply;
  case WDL::CURSED_WIN:
    return 1; // Slight advantage
  case WDL::DRAW:
    return DRAW_SCORE;
  case WDL::BLESSED_LOSS:
    return -1; // Slight disadvantage
  case WDL::LOSS:
    return -TB_WIN_SCORE + mate_ply;
  }
  return DRAW_SCORE;
}

int maxPieces() { return maxPieces_.load(std::memory_order_relaxed); }

bool isInitialized() { return initialized_.load(std::memory_order_acquire); }

} // namespace Tablebase
