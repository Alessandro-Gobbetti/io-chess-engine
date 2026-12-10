/**
 * @file polyglot_book.cpp
 * @brief Polyglot opening book reader.
 *
 * Provides functionality to open, parse, and query binary Polyglot (.bin) opening 
 * books to find pre-computed moves for the opening phase of the game.
 * @ingroup engine
 */
#include "polyglot_book.hpp"
#include "polyglot_keys.hpp"
#include <algorithm>
#include <bit>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

// Helper for endian swap
#if defined(_MSC_VER)
#include <stdlib.h>
#define bswap_64(x) _byteswap_uint64(x)
#define bswap_16(x) _byteswap_ushort(x)
#elif defined(__GNUC__) || defined(__clang__)
#define bswap_64(x) __builtin_bswap64(x)
#define bswap_16(x) __builtin_bswap16(x)
#else
// Generic fallback
uint64_t bswap_64(uint64_t val) {
  val = ((val << 8) & 0xFF00FF00FF00FF00ULL) |
        ((val >> 8) & 0x00FF00FF00FF00FFULL);
  val = ((val << 16) & 0xFFFF0000FFFF0000ULL) |
        ((val >> 16) & 0x0000FFFF0000FFFFULL);
  return (val << 32) | (val >> 32);
}
uint16_t bswap_16(uint16_t val) { return (val << 8) | (val >> 8); }
#endif

PolyglotBook::PolyglotBook(const std::string &book_path)
    : book_path_(book_path) {}

PolyglotBook::~PolyglotBook() {}

bool PolyglotBook::load() {
  entry_count_ = 0;
  if (stream_.is_open()) {
    stream_.close();
  }
  stream_.clear();
  stream_.open(book_path_, std::ios::binary | std::ios::ate);
  if (!stream_) {
    std::cout << "info string Could not open book file: " << book_path_
              << std::endl;
    return false;
  }

  std::streamsize size = stream_.tellg();
  if (size <= 0 ||
      (static_cast<uint64_t>(size) % sizeof(PolyglotEntry)) != 0) {
    std::cout << "info string Book file has invalid size." << std::endl;
    stream_.close();
    return false;
  }

  entry_count_ = static_cast<uint64_t>(size) / sizeof(PolyglotEntry);
  std::cout << "info string Loaded opening book with " << entry_count_
            << " entries (disk binary search)." << std::endl;
  return true;
}

uint64_t PolyglotBook::compute_polyglot_key(const chess::Board &board) const {
  uint64_t key = 0;
  using namespace chess;

  // Polyglot piece encoding: for each piece type, black first (offset 64*2*pt),
  // then white (offset 64*(2*pt+1))
  PieceType piece_types[] = {PieceType::PAWN,   PieceType::KNIGHT,
                             PieceType::BISHOP, PieceType::ROOK,
                             PieceType::QUEEN,  PieceType::KING};

  for (int pt = 0; pt < 6; ++pt) {
    PieceType p_type = piece_types[pt];

    // Black pieces: offset = 64 * (2 * pt)
    Bitboard b_pieces = board.pieces(p_type, Color::BLACK);
    while (b_pieces) {
      Square sq = b_pieces.pop();
      int offset = 64 * (2 * pt) + sq.index();
      key ^= Polyglot::Random64[offset];
    }

    // White pieces: offset = 64 * (2 * pt + 1)
    Bitboard w_pieces = board.pieces(p_type, Color::WHITE);
    while (w_pieces) {
      Square sq = w_pieces.pop();
      int offset = 64 * (2 * pt + 1) + sq.index();
      key ^= Polyglot::Random64[offset];
    }
  }

  const auto &cr = board.castlingRights();
  if (cr.has(Color::WHITE, Board::CastlingRights::Side::KING_SIDE))
    key ^= Polyglot::Random64[768];
  if (cr.has(Color::WHITE, Board::CastlingRights::Side::QUEEN_SIDE))
    key ^= Polyglot::Random64[768 + 1];
  if (cr.has(Color::BLACK, Board::CastlingRights::Side::KING_SIDE))
    key ^= Polyglot::Random64[768 + 2];
  if (cr.has(Color::BLACK, Board::CastlingRights::Side::QUEEN_SIDE))
    key ^= Polyglot::Random64[768 + 3];

  if (board.enpassantSq() != Square::NO_SQ) {
    Square ep_sq = board.enpassantSq();
    File ep_file = ep_sq.file();

    // Polyglot: include en-passant file only if the side to move has
    // at least one pawn that can capture on the ep square.
    Color us = board.sideToMove();
    Bitboard our_pawns = board.pieces(PieceType::PAWN, us);
    Bitboard attackers = attacks::pawn(~us, ep_sq) & our_pawns;

    if (attackers) {
      key ^= Polyglot::Random64[772 + static_cast<int>(ep_file)];
    }
  }

  // Turn: XOR if WHITE is to move
  if (board.sideToMove() == Color::WHITE) {
    key ^= Polyglot::Random64[780];
  }

  return key;
}

chess::Move PolyglotBook::polyglot_to_move(uint16_t poly_move,
                                           const chess::Board &board) const {
  using namespace chess;
  int to_file = (poly_move >> 0) & 7;
  int to_rank = (poly_move >> 3) & 7;
  int from_file = (poly_move >> 6) & 7;
  int from_rank = (poly_move >> 9) & 7;
  int prom_idx = (poly_move >> 12) & 7;

  Square from = Square(from_rank * 8 + from_file);
  Square to = Square(to_rank * 8 + to_file);

  PieceType prom = PieceType::NONE;
  if (prom_idx > 0) {
    switch (prom_idx) {
    case 1:
      prom = PieceType::KNIGHT;
      break;
    case 2:
      prom = PieceType::BISHOP;
      break;
    case 3:
      prom = PieceType::ROOK;
      break;
    case 4:
      prom = PieceType::QUEEN;
      break;
    default:
      return Move::NULL_MOVE;
    }
  }

  // The chess.hpp library is a bit picky about move creation.
  // We must find the exact legal move that matches.
  Movelist moves;
  movegen::legalmoves(moves, board);
  for (const Move &move : moves) {
    if (move.from() == from && move.to() == to) {
      if (move.typeOf() == Move::PROMOTION) {
        if (move.promotionType() == prom) {
          return move;
        }
      } else {
        if (prom == PieceType::NONE) {
          return move;
        }
      }
    }
  }

  return Move::NULL_MOVE;
}

chess::Move PolyglotBook::probe(const chess::Board &board,
                                const std::string &bookName) {
  if (entry_count_ == 0) {
    return chess::Move::NULL_MOVE;
  }

  if (!stream_.is_open()) {
    stream_.open(book_path_, std::ios::binary);
    if (!stream_) {
      return chess::Move::NULL_MOVE;
    }
  } else {
    stream_.clear();
  }

  uint64_t key = compute_polyglot_key(board);

  // Binary search [0, entry_count_) on disk for the first entry >= key
  uint64_t lo = 0;
  uint64_t hi = entry_count_;
  PolyglotEntry entry{};
  while (lo < hi) {
    const uint64_t mid = lo + (hi - lo) / 2;
    stream_.seekg(static_cast<std::streamoff>(mid * sizeof(PolyglotEntry)),
                  std::ios::beg);
    if (!stream_.read(reinterpret_cast<char *>(&entry), sizeof(PolyglotEntry))) {
      return chess::Move::NULL_MOVE;
    }
    if (bswap_64(entry.key) < key) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }

  if (lo >= entry_count_) {
    return chess::Move::NULL_MOVE;
  }

  stream_.seekg(static_cast<std::streamoff>(lo * sizeof(PolyglotEntry)),
                std::ios::beg);
  std::vector<PolyglotEntry> matches;
  for (uint64_t idx = lo; idx < entry_count_; ++idx) {
    if (!stream_.read(reinterpret_cast<char *>(&entry), sizeof(PolyglotEntry))) {
      break;
    }
    if (bswap_64(entry.key) != key) {
      break;
    }
    matches.push_back(entry);
  }

  if (matches.empty()) {
    return chess::Move::NULL_MOVE;
  }

  struct Candidate {
    chess::Move move;
    uint16_t weight;
  };

  std::vector<Candidate> candidates;
  candidates.reserve(matches.size());
  size_t invalidCount = 0;
  for (const auto &mEntry : matches) {
    const uint16_t w = bswap_16(mEntry.weight);
    if (w == 0) {
      continue;
    }
    const chess::Move move = polyglot_to_move(bswap_16(mEntry.move), board);
    if (move != chess::Move::NULL_MOVE) {
      candidates.push_back({move, w});
    } else {
      ++invalidCount;
    }
  }

  if (candidates.empty()) {
    if (invalidCount > 0) {
      std::cout << "info string " << bookName
                << " has only invalid entries for this position (" << invalidCount
                << "), falling back to search" << std::endl;
    }
    return chess::Move::NULL_MOVE;
  }

  // Print all book moves with weights
  std::cout << "info string " << bookName << " candidates:";
  for (const auto &candidate : candidates) {
    std::string uci_str = chess::uci::moveToUci(candidate.move);
    uint16_t weight = candidate.weight;
    std::cout << " " << uci_str << "(" << weight << ")";
  }
  if (invalidCount > 0) {
    std::cout << " [invalid:" << invalidCount << "]";
  }
  std::cout << std::endl;

  // Weighted random selection (weight == 0 entries already skipped above)
  uint64_t total_weight = 0;
  for (const auto &candidate : candidates) {
    total_weight += candidate.weight;
  }
  if (total_weight == 0) {
    return chess::Move::NULL_MOVE;
  }

  static thread_local std::mt19937 rng(std::random_device{}());

  std::uniform_int_distribution<uint64_t> dist(0, total_weight - 1);
  uint64_t pick = dist(rng);

  uint64_t current_sum = 0;
  for (const auto &candidate : candidates) {
    current_sum += candidate.weight;
    if (current_sum > pick) {
      chess::Move move = candidate.move;
      std::cout << "info string " << bookName
                << " selected: " << chess::uci::moveToUci(move) << std::endl;
      return move;
    }
  }

  // Numerical fallback (should be unreachable): pick the first legal move.
  return candidates.front().move;
}

chess::Move PolyglotBook::probeBest(const chess::Board &board) const {
  if (entry_count_ == 0) {
    return chess::Move::NULL_MOVE;
  }

  if (!stream_.is_open()) {
    stream_.open(book_path_, std::ios::binary);
    if (!stream_) {
      return chess::Move::NULL_MOVE;
    }
  } else {
    stream_.clear();
  }

  const uint64_t key = compute_polyglot_key(board);

  uint64_t lo = 0;
  uint64_t hi = entry_count_;
  PolyglotEntry entry{};
  while (lo < hi) {
    const uint64_t mid = lo + (hi - lo) / 2;
    stream_.seekg(static_cast<std::streamoff>(mid * sizeof(PolyglotEntry)),
                  std::ios::beg);
    if (!stream_.read(reinterpret_cast<char *>(&entry), sizeof(PolyglotEntry))) {
      return chess::Move::NULL_MOVE;
    }
    if (bswap_64(entry.key) < key) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }

  if (lo >= entry_count_) {
    return chess::Move::NULL_MOVE;
  }

  stream_.seekg(static_cast<std::streamoff>(lo * sizeof(PolyglotEntry)),
                std::ios::beg);
  chess::Move bestMove = chess::Move::NULL_MOVE;
  uint16_t bestWeight = 0;
  for (uint64_t idx = lo; idx < entry_count_; ++idx) {
    if (!stream_.read(reinterpret_cast<char *>(&entry), sizeof(PolyglotEntry))) {
      break;
    }
    if (bswap_64(entry.key) != key) {
      break;
    }
    const uint16_t w = bswap_16(entry.weight);
    if (w <= bestWeight) {
      continue;
    }
    const chess::Move move = polyglot_to_move(bswap_16(entry.move), board);
    if (move != chess::Move::NULL_MOVE) {
      bestWeight = w;
      bestMove = move;
    }
  }

  return bestMove;
}
