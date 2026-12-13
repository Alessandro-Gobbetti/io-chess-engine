#pragma once

/**
 * @file MovePicker.h
 * @brief Move selection and ordering for the search algorithm.
 *
 * Implements a phased move picker that lazily generates, scores, and selects
 * moves to maximize Alpha-Beta cutoffs and reduce overall search time.
 */

#include "ISearch.h"
#include <array>

// Forward declarations
class Negamax;

/**
 * @class MovePicker
 * @brief Lazily selects the best move at each step of the search.
 *
 * Avoids scoring and sorting all moves upfront, which is crucial for 
 * cutoff-heavy nodes. Uses a phased approach: Transposition Table move, 
 * Queen Promotions, Good Captures (SEE > 0), Killer Moves, Countermoves, 
 * Quiet Moves, and finally Bad Captures (SEE < 0).
 */
class MovePicker {
private:
  Movelist &allMoves_;         ///< Reference to legal moves (populated lazily if allMovesGenerated_ is false).
  bool allMovesGenerated_ = true;
  
  // === OPTIMIZATION: Fixed-size arrays to avoid dynamic allocations ===
  // Max legal moves in any chess position is 218, but typical positions have <50
  static constexpr int MAX_MOVES = 256; ///< Maximum allowed moves, aligned to power of 2 for safety.
  
  std::array<Move, MAX_MOVES> &captures_;      ///< External buffer for capture moves.
  std::array<int, MAX_MOVES> &captureScores_;  ///< External buffer for capture scores.
  int captureCount_ = 0;                       ///< Number of captures populated.
  
  std::array<Move, 2> killerMoves_;            ///< Local cache of killer moves for this ply.
  int killerCount_ = 0;                        ///< Number of valid killer moves found.
  
  std::array<Move, MAX_MOVES> &quiets_;        ///< External buffer for quiet moves.
  std::array<int, MAX_MOVES> &quietScores_;    ///< External buffer for quiet scores.
  std::array<int, MAX_MOVES> &quietHistScores_; ///< Pure history scores for quiet moves.
  int quietCount_ = 0;                         ///< Number of quiets populated.
  
  Move ttMove_;      ///< Best move retrieved from the Transposition Table (searched first).
  Move countermove_; ///< Countermove heuristic response to the opponent's previous move.
  
  const std::array<std::array<Move, 2>, SearchConstants::MAX_PLY> *killers_; ///< Pointer to global killer heuristic table.
  const std::array<std::array<std::array<std::array<std::array<int16_t, 64>, 64>, 2>, 2>, 2> *history_; ///< Threat-conditioned butterfly history.
  const std::array<std::array<std::array<int16_t, 7>, 64>, 12> *captureHist_; ///< Pointer to global capture history table [attacker][to][capturedType].
  
  int ply_;          ///< Current distance from root.
  uint64_t enemyPawnThreats_ = 0ULL; ///< Bitboard of squares attacked by enemy pieces.
  uint64_t *enemyAttacksPtr_ = nullptr;
  uint64_t *enemyPawnAttacksPtr_ = nullptr;
  bool *hasEnemyAttacksPtr_ = nullptr;
  uint16_t pawnKey_ = 0; ///< 14-bit pawn-structure key for pawn history lookup.
  uint16_t *pawnKeyPtr_ = nullptr;
  bool *hasPawnKeyPtr_ = nullptr;
  void *checkInfoPtr_ = nullptr; ///< Optional precomputed CheckInfo from Negamax.

  int nextCapture_ = 0;          ///< Index of the next capture to return.
  int nextKiller_ = 0;           ///< Index of the next killer to return.
  int nextQuiet_ = 0;            ///< Index of the next quiet move to return.
  
  std::array<Move, MAX_MOVES> &badCaptures_; ///< External buffer for captures that fail SEE.
  int badCaptureCount_ = 0;                  ///< Number of bad captures found.
  int nextBadCapture_ = 0;                   ///< Index of the next bad capture to return.
  
  bool capturesGenerated_ = false;           ///< True if capture moves have been scored and sorted.
  bool killersGenerated_ = false;            ///< True if killer moves have been extracted.
  bool quietsGenerated_ = false;             ///< True if quiet moves have been scored and sorted.
  bool skipQuiets_ = false;                  ///< True when quiet phases (killers/counter/quiets) are pruned.
  
  Move stagedK1_ = Move(0);                  ///< First staged killer (to skip duplicate in Phase 5).
  Move stagedK2_ = Move(0);                  ///< Second staged killer (to skip duplicate in Phase 5).
  Move stagedCounter_ = Move(0);             ///< Staged countermove (to skip duplicate in Phase 5).
  bool foundCountermove_ = false;            ///< True if countermove was found/validated.
  bool countermoveReturned_ = false;         ///< True if the countermove has already been returned.
  bool hasLastQuietScore_ = false;           ///< True if last returned move had a precomputed quiet score.
  int lastQuietScore_ = 0;                   ///< Precomputed quiet score of the last returned move.
  int phase_ = 0;                            ///< Current phase: 0: TT, 2: Good Captures & Q-Promos, 3: Killers, 4: Countermove, 5: Quiets, 6: Bad Captures.

public:
  /**
   * @brief Constructs a MovePicker for a specific search node.
   * 
   * @param moves Generated legal moves.
   * @param ttMove Best move from TT (already validated against moves).
   * @param killers Pointer to killer heuristics.
   * @param history Pointer to history heuristics.
   * @param captureHist Pointer to capture history heuristics.
   * @param captures Pre-allocated buffer for captures.
   * @param captureScores Pre-allocated buffer for capture scores.
   * @param quiets Pre-allocated buffer for quiets.
   * @param quietScores Pre-allocated buffer for quiet scores.
   * @param badCaptures Pre-allocated buffer for bad captures.
   * @param ply Current ply from root.
   * @param threadId Thread ID for diversity.
   * @param countermove Candidate countermove.
   */
  MovePicker(
      Movelist &moves, Move ttMove,
      const std::array<std::array<Move, 2>, SearchConstants::MAX_PLY> *killers,
      const std::array<std::array<std::array<std::array<std::array<int16_t, 64>, 64>, 2>, 2>, 2> *history,
      const std::array<std::array<std::array<int16_t, 7>, 64>, 12> *captureHist,
      std::array<Move, MAX_MOVES> &captures,
      std::array<int, MAX_MOVES> &captureScores,
      std::array<Move, MAX_MOVES> &quiets,
      std::array<int, MAX_MOVES> &quietScores,
      std::array<int, MAX_MOVES> &quietHistScores,
      std::array<Move, MAX_MOVES> &badCaptures,
      int ply, int threadId = 0, Move countermove = Move(0),
      uint64_t *enemyAttacksPtr = nullptr,
      uint64_t *enemyPawnAttacksPtr = nullptr,
      bool *hasEnemyAttacksPtr = nullptr, bool allMovesGenerated = true,
      uint16_t *pawnKeyPtr = nullptr, bool *hasPawnKeyPtr = nullptr,
      void *checkInfoPtr = nullptr)
      : allMoves_(moves), allMovesGenerated_(allMovesGenerated),
        captures_(captures), captureScores_(captureScores),
        quiets_(quiets), quietScores_(quietScores),
        quietHistScores_(quietHistScores),
        ttMove_(ttMove), countermove_(countermove),
        killers_(killers), history_(history), captureHist_(captureHist),
        ply_(ply),
        enemyPawnThreats_((enemyAttacksPtr && hasEnemyAttacksPtr && *hasEnemyAttacksPtr)
                              ? *enemyAttacksPtr
                              : 0ULL),
        enemyAttacksPtr_(enemyAttacksPtr),
        enemyPawnAttacksPtr_(enemyPawnAttacksPtr),
        hasEnemyAttacksPtr_(hasEnemyAttacksPtr),
        pawnKey_((pawnKeyPtr && hasPawnKeyPtr && *hasPawnKeyPtr) ? *pawnKeyPtr : 0),
        pawnKeyPtr_(pawnKeyPtr), hasPawnKeyPtr_(hasPawnKeyPtr),
        checkInfoPtr_(checkInfoPtr),
        badCaptures_(badCaptures) {
    (void)threadId;
  }

  void skipQuiets() { skipQuiets_ = true; }
  bool hasLastQuietScore() const { return hasLastQuietScore_; }
  int lastQuietScore() const { return lastQuietScore_; }

  /**
   * @brief Returns the next best move according to the current phase.
   * 
   * Lazily processes and sorts moves only when a phase transition occurs.
   * 
   * @param board The current board state.
   * @param search Pointer to the active Negamax search instance for SEE evaluation.
   * @param inCheck True if the side to move is currently in check.
   * @return The next Move to evaluate, or Move(0) if all moves are exhausted.
   */
  Move nextMove(const Board &board, const Negamax *search, bool inCheck);

  /**
   * @brief Scores a move using various heuristics depending on its type.
   * @param move The move to score.
   * @param board The current board state.
   * @param search Pointer to the Negamax search instance.
   * @param isCapture True if the move is a capture.
   * @return The heuristic score for the move.
   */
  int scoreMove(const Move &move, const Board &board, const Negamax *search,
                bool isCapture);

  /**
   * @brief Generates, scores, and stores all valid capture moves for the current node.
   */
  void generateAndScoreCaptures(const Board &board, const Negamax *search,
                                bool inCheck);

  /**
   * @brief Extracts valid killer moves for the current ply and board state.
   */
  void generateAndScoreKillers(const Board &board, const Negamax *search,
                               bool inCheck);

  /**
   * @brief Generates, scores, and stores all quiet moves for the current node.
   */
  void generateAndScoreQuiets(const Board &board, const Negamax *search);
  
  /**
   * @brief Selects and removes the highest-scoring move from the remaining buffer.
   * @tparam N The size of the buffer.
   * @param list The array of moves.
   * @param scores The array of corresponding scores.
   * @param nextIdx The index marking the start of unselected moves.
   * @param count The total number of valid moves in the buffer.
   * @return The best Move.
   */
  template<size_t N>
  Move selectBestMove(std::array<Move, N> &list, std::array<int, N> &scores,
                      int &nextIdx, int count);

  template<size_t N>
  Move selectBestQuiet(std::array<Move, N> &list, std::array<int, N> &scores,
                       std::array<int, N> &histScores, int &nextIdx,
                       int count);
};
