#pragma once

/**
 * @file sf_binpack_shim.h
 * @brief Clean C-ABI shim isolating Stockfish nnue-pytorch's `namespace chess`
 *        from Disservin's `namespace chess` (chess.hpp).
 *
 * Converts Stockfish TrainingDataEntry directly to Disservin's 24-byte
 * PackedBoard without any ASCII FEN formatting or parsing, and supports
 * instant BINP chunk-byte-offset seeking for crash-safe resume.
 */

#include <cstdint>

struct SfRawEntry {
  uint8_t packed_board[24];
  uint8_t move_from;   // 0..63
  uint8_t move_to;     // 0..63
  uint8_t move_type;   // 0=normal, 1=promotion, 2=enpassant, 3=castling
  uint8_t move_promo;  // 0=N, 1=B, 2=R, 3=Q
  uint8_t is_in_check;
  uint8_t is_tactical; // capture or promotion
  int16_t score;
  int8_t result;       // -1, 0, +1
  uint8_t pad;
  uint16_t ply;
  uint16_t rule50;
};

#ifdef __cplusplus
extern "C" {
#endif

void *sf_binpack_open(const char *path, uint64_t start_offset, uint32_t file_id,
                      uint32_t val_mod, int is_val_split);
void sf_binpack_close(void *handle);
int sf_binpack_next(void *handle, SfRawEntry *out);
uint64_t sf_binpack_current_offset(void *handle);
int sf_binpack_write_test(const char *path, int num_games, int game_plies,
                          int is_searchtree, uint64_t seed);
// Debug helper: returns Stockfish's canonical FEN string for verification tests.
int sf_binpack_debug_next_with_fen(void *handle, SfRawEntry *out, char *fen_buf,
                                   int fen_buf_size, char *uci_buf,
                                   int uci_buf_size);

#ifdef __cplusplus
}
#endif
