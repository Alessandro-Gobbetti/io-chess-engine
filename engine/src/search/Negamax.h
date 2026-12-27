#pragma once

/**
 * @file Negamax.h
 * @brief Alpha-Beta search implementation with enhancements.
 *
 * Implements the core search algorithm using the Negamax framework with 
 * Alpha-Beta pruning, Iterative Deepening, Transposition Tables, Late Move 
 * Reductions (LMR), Null Move Pruning, and various move ordering heuristics 
 * (Killer, History, Countermove).
 */

#include "../eval/IEvaluator.h"
#include "../eval/SimpleEvalContext.h"
#include "../tablebases/Tablebase.h"
#include "ISearch.h"
#include "TT.h"
#include "TimeManager.h"
#include <array>
#include <chrono>

#include "MovePicker.h"
#include "SearchHeuristics.h"

/**
 * @class Negamax
 * @brief Implementation of the main Alpha-Beta search algorithm.
 *
 * This class encapsulates the search state for a single thread, including
 * local transposition table statistics, move ordering heuristics, and time management.
 * It coordinates with other search threads through `SearchSharedData`.
 */
class Negamax : public ISearch {
  // Grant MovePicker access to heap-allocated heuristics
  friend class MovePicker;

private:
  IEvaluator &evalCtx_;              ///< Reference to the thread-local evaluator.
  TranspositionTable &tt_;           ///< Reference to the global transposition table.

  // LAZY SMP: Shared State
  std::shared_ptr<SearchSharedData> shared_; ///< Shared state for thread coordination.
  bool isMainThread_;                ///< True if this is the primary search thread.
  int threadId_;                     ///< Unique ID for this thread (used for move ordering diversity).

  // Thread-local statistics
  uint64_t localNodes_ = 0;          ///< Nodes searched by this thread.
  uint64_t localTbHits_ = 0;         ///< Tablebase hits by this thread.
  uint64_t localTtHits_ = 0;         ///< TT hits by this thread.
  int localSelDepth_ = 0;            ///< Maximum selective depth reached by this thread.
  static constexpr uint64_t NODE_FLUSH_INTERVAL = 1024; ///< How often to flush local stats to the shared global counters.
  uint64_t nodeFlushInterval_ = NODE_FLUSH_INTERVAL; ///< Cached per-search flush cadence (tighter for small node limits).
  uint64_t maxNodesLimit_ = 0;       ///< Cached per-search node limit (avoids per-node atomic loads).

  // Time management
  TimeManager timeManager_;                  ///< Manages time limits and soft/hard stops.
  TimeManager::TimeAllocation timeAlloc_{};  ///< Pre-calculated time allocation constraints.
  std::atomic<float> lastEvalCp_{0.0f};      ///< Last evaluation score in centipawns (used for time decisions).
  std::atomic<bool> hasLastEvalCp_{false};   ///< True once lastEvalCp_ reflects a completed timed search.
  float prevMoveEvalCp_ = 0.0f;              ///< Previous move's completed evaluation (for cross-move fallingEval).
  bool hasPrevMoveEval_ = false;             ///< True when prevMoveEvalCp_ is valid for fallingEval.
  int64_t lastIterDurationMs_ = 0;           ///< Wall-clock duration of the latest completed root iteration (ms).

  // Iteration state tracking
  Move lastBestMove_;                ///< Best move found in the previous iterative deepening iteration.
  int lastScore_ = 0;                ///< Score returned in the previous iteration.
  int bestMoveChanges_ = 0;          ///< Count of how many times the best move changed at root.
  int stableBestMoveIters_ = 0;      ///< Consecutive iterations where best move remained unchanged.
  int scoreDrops_ = 0;               ///< Count of significant evaluation drops at root.
  bool rootFailLow_ = false;         ///< True while main thread is resolving an active root fail-low.
  std::array<uint64_t, 4096> rootNodeCounts_{}; ///< Number of nodes spent evaluating each root move.
  uint64_t searchNodes_ = 0;         ///< Total nodes searched during the current search session.
  uint64_t threadTotalNodes_ = 0;    ///< Cumulative nodes visited by this thread during the current search.

  std::unique_ptr<SearchHeuristics> h_; ///< Heap-allocated structure containing large arrays for search heuristics.

  /**
   * @brief Computes a hash key based on the pawn structure.
   * @param board The current board state.
   * @return The 64-bit Zobrist key for pawns only.
   */
  uint64_t getPawnKey(const Board& board) const;

  /**
   * @brief Computes a hash key based on non-pawn pieces of a given color.
   * @param board The current board state.
   * @param c The color of the pieces to hash.
   * @return The 64-bit non-pawn Zobrist key.
   */
  uint64_t getNonPawnKey(const Board& board, Color c) const;

  /**
   * @brief Computes a hash key based on major pieces (K, Q, R) of both colors.
   */
  uint64_t getMajorKey(const Board& board) const;

  /**
   * @brief Computes a hash key based on minor pieces (K, B, N) of both colors.
   */
  uint64_t getMinorKey(const Board& board) const;

  /**
   * @brief Retrieves or computes cached 14-bit correction history keys for the board at ply.
   */
  void getCorrKeys(const Board &board, int ply, uint16_t &pKey,
                   uint16_t &npKeyW, uint16_t &npKeyB, uint16_t &majKey,
                   uint16_t &minKey) const;

  bool prepareChildCorrKeys(const Board &boardBefore, Move move, int ply) const;
  bool prepareChildCorrKeysNull(const Board &boardBefore, int ply) const;

  // Search context tracking arrays
  std::array<Move, SearchConstants::MAX_PLY> prevMove_;  ///< Records the move made at each ply to reach the current state.
  std::array<Piece, SearchConstants::MAX_PLY> prevPiece_{}; ///< Records the piece that moved at each ply.
  std::array<int, SearchConstants::MAX_PLY> pvLength_;   ///< Tracks the length of the principal variation at each ply.
  std::array<int, SearchConstants::MAX_PLY> evalHistory_{}; ///< Tracks static evaluation history for pruning thresholds.
  std::array<int, SearchConstants::MAX_PLY> prevReduction_{}; ///< Tracks LMR reduction applied at each ply for hindsight adjustments.
  std::array<uint64_t, SearchConstants::MAX_PLY> searchKeys_{}; ///< Zobrist hash at each ply along the active search path.
  mutable std::array<uint64_t, SearchConstants::MAX_PLY> cachedCorrPosHash_{};
  mutable std::array<uint16_t, SearchConstants::MAX_PLY> cachedPawnKey_{};
  mutable std::array<std::array<uint16_t, 2>, SearchConstants::MAX_PLY> cachedNonPawnKey_{};
  mutable std::array<uint16_t, SearchConstants::MAX_PLY> cachedMajorKey_{};
  mutable std::array<uint16_t, SearchConstants::MAX_PLY> cachedMinorKey_{};
  
  int currentIter_ = 0; ///< The current depth iteration in Iterative Deepening.
  bool prepared_ = false; ///< True if prepareSearch() already initialized this search.
  int nmpMinPly_ = 0; ///< Minimum ply allowed for NMP (prevents recursive NMP during verification).
  int nmpVerifPly_ = -1; ///< Active ply performing NMP zugzwang verification (skips TT cutoff at this ply).
  int lastNullPly_ = -1; ///< Most recent ply where a null move was played (-1 if none on active path).

  std::vector<Move> searchMoves_; ///< Restricts the search to only these root moves (used for 'searchmoves' command).
  std::vector<Move> excludedRootMoves_; ///< Root moves already searched for higher-ranked PVs at current depth.
  Move rootMoveHint_ = Move(Move::NO_MOVE); ///< Best move hint from previous depth/fail-high for active PV at root.

public:
  /**
   * @struct RootResult
   * @brief Snapshot of the last fully completed root iteration for a thread.
   */
  struct RootResult {
    Move bestMove = Move(Move::NO_MOVE);
    int score = -SearchConstants::INFINITE;
    int completedDepth = 0;
    std::vector<Move> pv;
  };

private:
  RootResult completedResult_{};
  InfoCallback infoCallback_; ///< Callback function to output search progress to the UCI protocol.

public:
  /**
   * @brief Constructs a new Negamax search instance.
   * 
   * @param eval Thread-local evaluator instance.
   * @param table Global transposition table.
   * @param shared Shared state for Lazy SMP coordination.
   * @param isMainThread True if this instance is the primary search thread.
   * @param threadId Unique identifier for this thread.
   */
  Negamax(IEvaluator &eval, TranspositionTable &table,
          std::shared_ptr<SearchSharedData> shared, bool isMainThread,
          int threadId = 0);

  /**
   * @brief Initializes main-thread shared search state, TT generation, time
   * allocation, and root terminal/tablebase probes prior to spawning helpers.
   *
   * @param root The root board position.
   * @param params The search constraints.
   * @param immediateMove Set to the move to play if search concludes immediately.
   * @return True if search already concluded (immediateMove populated), false otherwise.
   */
  bool prepareSearch(Board &root, const SearchParams &params, Move &immediateMove);

  Move startSearch(Board &root, const SearchParams &params) override;
  
  void stop() override {
    if (shared_)
      shared_->stop = true;
  }
  
  bool isSearching() const override { return shared_ && !shared_->stop; }
  
  void setInfoCallback(InfoCallback callback) override {
    infoCallback_ = callback;
  }
  
  uint64_t getNodes() const override {
    return shared_ ? shared_->totalNodes.load(std::memory_order_relaxed) : 0;
  }

  /**
   * @brief Updates the shared search coordination data for a new search.
   */
  void setSharedData(std::shared_ptr<SearchSharedData> shared) {
    shared_ = std::move(shared);
  }

  /**
   * @brief Completely zeroes all persistent heuristics (for ucinewgame).
   */
  void resetHeuristics();

  /**
   * @brief Returns the last completed root evaluation in centipawns.
   */
  float lastEvalCp() const {
    return lastEvalCp_.load(std::memory_order_relaxed);
  }

  void setLastEvalCp(float cp) {
    lastEvalCp_.store(cp, std::memory_order_relaxed);
    hasLastEvalCp_.store(true, std::memory_order_relaxed);
  }

  /**
   * @brief Returns the last completed single-PV root iteration result.
   */
  const RootResult &completedRootResult() const { return completedResult_; }

  /**
   * @brief Resets the stored root iteration result before starting a search.
   */
  void clearRootResult() { completedResult_ = RootResult{}; }

  /**
   * @brief Returns the active root move filter (e.g. from searchmoves or TB optimal subset).
   */
  const std::vector<Move> &activeSearchMoves() const { return searchMoves_; }

  /**
   * @brief Static Exchange Evaluation (SEE) for a move.
   *
   * Evaluates the material consequence of a sequence of captures on a single square.
   *
   * @param board The board state.
   * @param move The capture move to evaluate.
   * @return The material gain/loss score.
   */
  int see(const Board &board, Move move) const;

  /**
   * @brief Threshold Static Exchange Evaluation (returns true iff SEE(move) >= threshold).
   */
  bool seeGe(const Board &board, Move move, int threshold) const;

  struct CheckInfo {
    std::array<Bitboard, 6> checkSq{};
    Bitboard discoveredCheckers{0ULL};
    bool initialized = false;

    void init(const Board &board);
    bool givesCheck(const Board &board, Move m) const;
  };

  /**
   * @brief Fast legality validator for TT/killer/countermove candidates.
   */
  static bool isLegalMove(const Board &board, Move move, bool inCheck);
  static uint64_t computeEnemyPawnAttacks(const Board &board, Color us);
  static uint64_t computeEnemyAttacks(const Board &board, Color us,
                                      uint64_t *enemyPawnAttacksOut = nullptr);

private:
  /**
   * @brief The core recursive Alpha-Beta search function.
   * 
   * @param board The current board state.
   * @param depth The remaining search depth.
   * @param alpha The lower bound of the current search window.
   * @param beta The upper bound of the current search window.
   * @param ply The current distance from the root.
   * @param allowNull True if Null Move Pruning is permitted at this node.
   * @param extensions The number of depth extensions applied so far along this path.
   * @param prevWasCapture True if the move that led to this node was a capture.
   * @param cutnode True if we expect this node to fail high (used for LMR scaling).
   * @param excludedMove A move to ignore during search (used for Singular Extensions).
   * @return The backed-up minimax score for the node.
   */
  int alphaBeta(Board &board, int depth, int alpha, int beta, int ply,
                bool allowNull, int extensions, bool prevWasCapture = false, bool cutnode = false, Move excludedMove = Move(0));

  /**
   * @brief Quiescence search to resolve tactical sequences before static evaluation.
   * 
   * Searches only captures and promotions to ensure the evaluation is stable.
   * 
   * @param board The current board state.
   * @param alpha The lower bound.
   * @param beta The upper bound.
   * @param ply The distance from the root.
   * @return The resolved stable score.
   */
  int quiescence(Board &board, int alpha, int beta, int ply, int qsDepth = 0);

  /**
   * @brief Updates killer move heuristics when a quiet move causes a beta cutoff.
   * 
   * @param move The move that caused the cutoff.
   * @param ply The distance from root where the cutoff occurred.
   */
  void updateKillers(Move move, int ply);

  /**
   * @brief Updates history and continuation history heuristics based on search results.
   * 
   * @param board The board state before the move.
   * @param move The move executed.
   * @param bonus The bonus/penalty to apply (based on search depth).
   * @param ply The current distance from root.
   */
  void updateHistory(const Board& board, Move move, int bonus, int ply,
                     uint64_t enemyPawnThreats = 0ULL, uint16_t pawnKey = 0);

  /**
   * @brief Updates continuation history entries (1, 2, 3, 4, 6 ply) using summed gravity.
   */
  void updateContHistory(Move move, Piece movingPiece, int bonus, int ply);

  /**
   * @brief Returns combined quiet history score (threat butterfly + pawn + 1/2/3/4/6-ply continuation).
   */
  int getQuietHistory(const Board &board, Move move, Piece movingPiece,
                      int ply, uint64_t enemyPawnThreats = 0ULL,
                      uint16_t pawnKey = 0) const;

  friend class MovePicker; ///< MovePicker requires access to heuristics.

  /**
   * @brief Returns the base material value of a piece type for SEE calculations.
   */
  int pieceValue(PieceType pt) const;

  /**
   * @brief Applies historical corrections to the raw neural network evaluation.
   * 
   * Corrects systematic evaluation errors based on pawn structures and piece configurations.
   * 
   * @param rawEval The raw static evaluation.
   * @param board The board state.
   * @param ply The distance from root.
   * @return The history-corrected evaluation.
   */
  int applyCorrHist(int rawEval, const Board &board, int ply,
                    int *outCorrVal = nullptr) const;

  // --- Time Management Helpers ---

  /**
   * @brief Syncs the thread-local elapsed time to the shared data for the main thread.
   */
  void syncTimeToShared();

  /**
   * @brief Checks if the search should be aborted due to time limits or external stop signals.
   * @return True if the search must stop immediately.
   */
  bool shouldStop() const;

  /**
   * @brief Calculates the elapsed time since the current time-budget phase started.
   * @return Elapsed time in milliseconds.
   */
  int64_t elapsedMs() const;

  /**
   * @brief Calculates monotonic elapsed time since the search began (spans ponder -> ponderhit).
   * @return Elapsed time in milliseconds.
   */
  int64_t searchElapsedMs() const;

  /**
   * @brief Decides whether to stop the search early at the end of an Iterative Deepening iteration.
   * 
   * Triggers soft time limits early if the best move seems stable and no score drops have occurred.
   * 
   * @param depth The completed search depth.
   * @param score The best score achieved at this depth.
   * @param bestMove The best move found.
   * @return True if the search should be terminated.
   */
  bool shouldStopIteration(int depth, int score, Move bestMove) const;

  /**
   * @brief Updates root best-move stability, score drops, and SMP helper instability counters.
   */
  void updateRootStability(int depth, Move newBestMove, int newScore);

  /**
   * @brief Interior draw value with +-1 cp jitter when Aggression == 0 to avoid draw-blindness.
   */
  int drawValue(const Board &board) const;

  // --- General Utilities ---

  /**
   * @brief Returns true if the move is a capture.
   */
  bool isCapture(const Board &board, Move move) const;

  /**
   * @brief Returns true if the position is a theoretical draw (50-move rule, in-tree 2-fold / game 3-fold repetition, insufficient material).
   */
  bool isDraw(const Board &board, int ply) const;

  /**
   * @brief Detects if a single reversible move can repeat a prior search position.
   */
  bool hasUpcomingRepetition(const Board &board, int ply, bool inCheck) const;

  /**
   * @brief Returns the mate score adjusted for the current ply (so closer mates score higher).
   */
  int mateScore(int ply) const;

  /**
   * @brief Checks if the given score is within the checkmate score range.
   */
  bool isMateScore(int score) const {
    return std::abs(score) >= SearchConstants::MATE_IN_MAX;
  }

  /**
   * @brief Resets transient state arrays and variables before starting a new search.
   */
  void clearState();

  /**
   * @brief Flushes local statistics (nodes, hits) to the global shared atomic counters.
   */
  void flushLocalSearchStats();
};