#pragma once

/**
 * @file binpack_reader.hpp
 * @brief Self-contained .binpack reader backed by the 5 vendored MIT headers in
 *        training/cpp_loader/vendor/binpack/ via sf_binpack_shim.{h,cpp}.
 *
 * Isolates the binpack library's `namespace chess` from Disservin's chess.hpp,
 * converts positions directly to 24-byte PackedBoard (zero FEN parsing), and
 * supports instant BINP chunk-byte-offset seeking for crash-safe resume.
 */

#include "chess.hpp"
#include "sf_binpack_shim.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

struct BinpackEntry {
  chess::PackedBoard packed_board{};
  chess::Move move = chess::Move::NO_MOVE;
  int16_t score = 0;   // STM-relative centipawns
  int8_t result = 0;   // STM-relative: -1 loss, 0 draw, +1 win
  uint16_t ply = 0;    // >= 9000 flags sf-searchtree score-only entries
  uint16_t rule50 = 0;
  bool is_in_check = false;
  bool is_tactical = false;
};

class BinpackFileReader {
public:
  BinpackFileReader(const std::string &path, uint64_t start_offset = 0,
                    uint32_t file_id = 0, uint32_t val_mod = 0,
                    bool is_val_split = false)
      : path_(path) {
    handle_ = sf_binpack_open(path_.c_str(), start_offset, file_id, val_mod,
                              is_val_split ? 1 : 0);
    if (!handle_)
      throw std::runtime_error("Cannot open binpack file: " + path_);
  }

  ~BinpackFileReader() {
    if (handle_)
      sf_binpack_close(handle_);
  }

  BinpackFileReader(const BinpackFileReader &) = delete;
  BinpackFileReader &operator=(const BinpackFileReader &) = delete;

  bool next(BinpackEntry &out) {
    SfRawEntry raw{};
    if (!sf_binpack_next(handle_, &raw))
      return false;
    std::memcpy(out.packed_board.data(), raw.packed_board, 24);
    const auto from = chess::Square(raw.move_from);
    const auto to = chess::Square(raw.move_to);
    if (raw.move_type == 1) {
      static constexpr chess::PieceType kPromos[4] = {
          chess::PieceType::KNIGHT, chess::PieceType::BISHOP,
          chess::PieceType::ROOK, chess::PieceType::QUEEN};
      out.move = chess::Move::make<chess::Move::PROMOTION>(
          from, to, kPromos[raw.move_promo & 3u]);
    } else if (raw.move_type == 2) {
      out.move = chess::Move::make<chess::Move::ENPASSANT>(from, to);
    } else if (raw.move_type == 3) {
      out.move = chess::Move::make<chess::Move::CASTLING>(from, to);
    } else {
      out.move = chess::Move::make<chess::Move::NORMAL>(from, to);
    }
    out.score = raw.score;
    out.result = raw.result;
    out.ply = raw.ply;
    out.rule50 = raw.rule50;
    out.is_in_check = (raw.is_in_check != 0);
    out.is_tactical = (raw.is_tactical != 0);
    return true;
  }

  uint64_t current_offset() const {
    return handle_ ? sf_binpack_current_offset(handle_) : 0;
  }
  const std::string &path() const { return path_; }

private:
  std::string path_;
  void *handle_ = nullptr;
};
