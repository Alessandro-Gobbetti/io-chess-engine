/**
 * @file sf_binpack_shim.cpp
 * @brief Zero-FEN Stockfish .binpack reader/writer using nnue-pytorch's
 *        canonical binpack::ChunkReader with instant BINP chunk-offset seeking.
 */

#include "sf_binpack_shim.h"

#include "binpack.h"
#include "chess.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline uint32_t read_le32(const unsigned char *p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
         (uint32_t(p[3]) << 24);
}

// Convert Stockfish chess::Position directly into Disservin's 24-byte PackedBoard.
// Bit ordering (a1=0, b1=1, ..., h8=63) matches identically between both libs.
inline void encode_sf_pos_to_packed_board(const chess::Position &pos,
                                          uint8_t packed[24]) {
  std::memset(packed, 0, 24);

  const uint64_t occ = pos.piecesBB().bits();
  packed[0] = static_cast<uint8_t>((occ >> 56) & 0xFFu);
  packed[1] = static_cast<uint8_t>((occ >> 48) & 0xFFu);
  packed[2] = static_cast<uint8_t>((occ >> 40) & 0xFFu);
  packed[3] = static_cast<uint8_t>((occ >> 32) & 0xFFu);
  packed[4] = static_cast<uint8_t>((occ >> 24) & 0xFFu);
  packed[5] = static_cast<uint8_t>((occ >> 16) & 0xFFu);
  packed[6] = static_cast<uint8_t>((occ >> 8) & 0xFFu);
  packed[7] = static_cast<uint8_t>(occ & 0xFFu);

  const bool black_stm = (pos.sideToMove() == chess::Color::Black);
  const auto cr = pos.castlingRights();
  const bool w_k = (cr & chess::CastlingRights::WhiteKingSide) != chess::CastlingRights::None;
  const bool w_q = (cr & chess::CastlingRights::WhiteQueenSide) != chess::CastlingRights::None;
  const bool b_k = (cr & chess::CastlingRights::BlackKingSide) != chess::CastlingRights::None;
  const bool b_q = (cr & chess::CastlingRights::BlackQueenSide) != chess::CastlingRights::None;
  const chess::Square ep = pos.epSquare();
  const int ep_idx = (ep != chess::Square::none()) ? chess::ordinal(ep) : -1;

  int offset = 16;
  uint64_t rem = occ;
  while (rem) {
    const int sq = __builtin_ctzll(rem);
    rem &= (rem - 1ULL);
    const chess::Piece pc = pos.pieceAt(chess::Square(sq));
    const chess::PieceType pt = pc.type();
    const chess::Color col = pc.color();

    uint8_t nibble = static_cast<uint8_t>(
        chess::ordinal(pt) + (col == chess::Color::Black ? 6 : 0));

    if (pt == chess::PieceType::Pawn && ep_idx >= 0 && (sq ^ 8) == ep_idx) {
      const bool valid_w = (col == chess::Color::White && (sq / 8) == 3);
      const bool valid_b = (col == chess::Color::Black && (sq / 8) == 4);
      if (valid_w || valid_b)
        nibble = 12;
    } else if (pt == chess::PieceType::Rook) {
      if (col == chess::Color::White && ((sq == 0 && w_q) || (sq == 7 && w_k)))
        nibble = 13;
      else if (col == chess::Color::Black && ((sq == 56 && b_q) || (sq == 63 && b_k)))
        nibble = 14;
    } else if (pt == chess::PieceType::King && col == chess::Color::Black && black_stm) {
      nibble = 15;
    }

    const int shift = (offset % 2 == 0) ? 4 : 0;
    packed[offset / 2] |= static_cast<uint8_t>(nibble << shift);
    ++offset;
  }
}

inline void fill_raw_entry(const binpack::TrainingDataEntry &e,
                           SfRawEntry &out) {
  encode_sf_pos_to_packed_board(e.pos, out.packed_board);
  out.move_from = static_cast<uint8_t>(chess::ordinal(e.move.from));
  out.move_to = static_cast<uint8_t>(chess::ordinal(e.move.to));
  out.move_promo = 0;

  const auto mt = e.move.type;
  if (mt == chess::MoveType::Promotion) {
    out.move_type = 1;
    out.move_promo = static_cast<uint8_t>(
        chess::ordinal(e.move.promotedPiece.type()) -
        chess::ordinal(chess::PieceType::Knight));
  } else if (mt == chess::MoveType::EnPassant) {
    out.move_type = 2;
  } else if (mt == chess::MoveType::Castle) {
    out.move_type = 3;
    // Keep king-captures-rook target (e1h1/e1a1/e8h8/e8a8) as expected by
    // Disservin chess::Move::make<Move::CASTLING>.
    const int from_sq = out.move_from;
    const int to_sq = out.move_to;
    if (from_sq == 4 && to_sq == 6) out.move_to = 7;
    else if (from_sq == 4 && to_sq == 2) out.move_to = 0;
    else if (from_sq == 60 && to_sq == 62) out.move_to = 63;
    else if (from_sq == 60 && to_sq == 58) out.move_to = 56;
  } else {
    out.move_type = 0;
  }

  out.is_in_check = e.isInCheck() ? 1 : 0;
  out.is_tactical = (e.isCapturingMove() || mt == chess::MoveType::EnPassant ||
                     mt == chess::MoveType::Promotion)
                        ? 1
                        : 0;
  out.score = e.score;
  out.result = static_cast<int8_t>(std::clamp<int>(e.result, -1, 1));
  out.pad = 0;
  out.ply = e.ply;
  out.rule50 = static_cast<uint16_t>(e.pos.rule50Counter());
}

struct SfBinpackReaderState {
  std::string path;
  std::ifstream in;
  uint32_t file_id = 0;
  uint32_t val_mod = 0;
  bool is_val_split = false;
  uint64_t chunk_file_offset = 0;
  std::vector<unsigned char> chunk;
  binpack::ChunkReader chunk_reader;
  bool chunk_active = false;

  SfBinpackReaderState(const std::string &p, uint64_t start_offset,
                       uint32_t fid, uint32_t vmod, bool is_val)
      : path(p), in(p, std::ios::binary), file_id(fid), val_mod(vmod),
        is_val_split(is_val) {
    if (!in.is_open())
      throw std::runtime_error("Cannot open Stockfish binpack: " + p);
    if (start_offset > 0) {
      in.seekg(static_cast<std::streamoff>(start_offset), std::ios::beg);
      if (!in.good())
        in.clear();
      else
        chunk_file_offset = start_offset;
    }
  }

  bool load_next_chunk() {
    for (;;) {
      const std::streampos pos = in.tellg();
      if (pos < 0)
        return false;
      const uint64_t cur_off = static_cast<uint64_t>(pos);
      unsigned char hdr[8];
      in.read(reinterpret_cast<char *>(hdr), 8);
      if (in.gcount() < 8)
        return false;
      if (hdr[0] != 'B' || hdr[1] != 'I' || hdr[2] != 'N' || hdr[3] != 'P')
        throw std::runtime_error("Invalid BINP chunk header in " + path);
      const uint32_t size = read_le32(hdr + 4);
      if (size == 0 || size > binpack::maxChunkSize)
        throw std::runtime_error("Invalid BINP chunk size in " + path);

      if (val_mod > 1) {
        // Hash absolute file byte offset so train/val split stays 100% invariant
        // after seeking to start_offset > 0 on crash-resume.
        const bool in_val =
            (splitmix64((uint64_t(file_id) << 32) ^ cur_off) % val_mod) == 0;
        if (in_val != is_val_split) {
          in.seekg(static_cast<std::streamoff>(size), std::ios::cur);
          continue;
        }
      }

      chunk.resize(size);
      in.read(reinterpret_cast<char *>(chunk.data()),
              static_cast<std::streamsize>(size));
      if (static_cast<uint32_t>(in.gcount()) != size)
        return false;
      chunk_file_offset = cur_off;
      chunk_reader = binpack::ChunkReader{};
      chunk_active = chunk_reader.hasNext(chunk);
      if (chunk_active)
        return true;
    }
  }

  bool next_entry(binpack::TrainingDataEntry &out) {
    while (!chunk_active || !chunk_reader.hasNext(chunk)) {
      if (!load_next_chunk())
        return false;
    }
    out = chunk_reader.nextRef(chunk);
    if (!chunk_reader.hasNext(chunk))
      chunk_active = false;
    return true;
  }
};

} // namespace

extern "C" {

void *sf_binpack_open(const char *path, uint64_t start_offset, uint32_t file_id,
                      uint32_t val_mod, int is_val_split) {
  try {
    return new SfBinpackReaderState(path, start_offset, file_id, val_mod,
                                    is_val_split != 0);
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "[sf_binpack] open failed: %s\n", ex.what());
    return nullptr;
  }
}

void sf_binpack_close(void *handle) {
  delete static_cast<SfBinpackReaderState *>(handle);
}

int sf_binpack_next(void *handle, SfRawEntry *out) {
  if (!handle || !out)
    return 0;
  binpack::TrainingDataEntry e;
  if (!static_cast<SfBinpackReaderState *>(handle)->next_entry(e))
    return 0;
  fill_raw_entry(e, *out);
  return 1;
}

int sf_binpack_debug_next_with_fen(void *handle, SfRawEntry *out, char *fen_buf,
                                   int fen_buf_size, char *uci_buf,
                                   int uci_buf_size) {
  if (!handle || !out)
    return 0;
  binpack::TrainingDataEntry e;
  if (!static_cast<SfBinpackReaderState *>(handle)->next_entry(e))
    return 0;
  fill_raw_entry(e, *out);
  if (fen_buf && fen_buf_size > 0) {
    const std::string fen = e.pos.fen();
    std::snprintf(fen_buf, static_cast<size_t>(fen_buf_size), "%s", fen.c_str());
  }
  if (uci_buf && uci_buf_size > 0) {
    const std::string uci = chess::uci::moveToUci(e.pos, e.move);
    std::snprintf(uci_buf, static_cast<size_t>(uci_buf_size), "%s", uci.c_str());
  }
  return 1;
}

uint64_t sf_binpack_current_offset(void *handle) {
  if (!handle)
    return 0;
  return static_cast<SfBinpackReaderState *>(handle)->chunk_file_offset;
}

int sf_binpack_write_test(const char *path, int num_games, int game_plies,
                          int is_searchtree, uint64_t seed) {
  try {
    std::mt19937_64 rng(seed);
    std::vector<unsigned char> chunk_buf;
    std::vector<binpack::TrainingDataEntry> all_entries;

    for (int g = 0; g < num_games; ++g) {
      chess::Position pos = chess::Position::fromFen(
          "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
      const int pre = static_cast<int>(rng() % 6);
      for (int p = 0; p < pre; ++p) {
        std::vector<chess::Move> ml;
        chess::movegen::forEachLegalMove(pos, [&](const chess::Move &m) { ml.push_back(m); });
        if (ml.empty())
          break;
        pos.doMove(ml[static_cast<std::size_t>(rng() % ml.size())]);
      }
      int16_t res = is_searchtree
                        ? int16_t(0)
                        : static_cast<int16_t>(static_cast<int>(rng() % 3) - 1);
      uint16_t ply = is_searchtree
                         ? static_cast<uint16_t>(9000 + (rng() % 50))
                         : static_cast<uint16_t>(pre + 1);
      for (int p = 0; p < std::max(1, game_plies); ++p) {
        std::vector<chess::Move> ml;
        chess::movegen::forEachLegalMove(pos, [&](const chess::Move &m) { ml.push_back(m); });
        if (ml.empty())
          break;
        const chess::Move mv = ml[static_cast<std::size_t>(rng() % ml.size())];
        binpack::TrainingDataEntry e{};
        e.pos = pos;
        e.move = mv;
        e.score = static_cast<int16_t>(static_cast<int>(rng() % 801) - 400);
        e.ply = ply;
        e.result = res;
        all_entries.push_back(e);
        pos.doMove(mv);
        if (!is_searchtree) {
          res = static_cast<int16_t>(-res);
          ++ply;
        }
      }
    }

    // Write small multi-chunk BINP file via official Stockfish CompressedTrainingDataEntryWriter
    // (one writer per batch of ~6 games so train/val split val_mod=2 gets multiple chunks).
    std::remove(path);
    const std::size_t entries_per_chunk = 80;
    std::size_t idx = 0;
    while (idx < all_entries.size()) {
      const std::size_t end = std::min(all_entries.size(), idx + entries_per_chunk);
      binpack::CompressedTrainingDataEntryWriter cw(path, std::ios::app);
      for (; idx < end; ++idx)
        cw.addTrainingDataEntry(all_entries[idx]);
    }
    return 0;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "[sf_binpack] write_test failed: %s\n", ex.what());
    return -1;
  }
}

} // extern "C"
