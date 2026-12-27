#pragma once

/**
 * @file ISearch.h
 * @brief Search interface and shared data structures.
 *
 * Defines the common interface for search algorithms (e.g., Negamax and MCTS)
 * and the shared state structures used for Lazy SMP, time management, and tree
 * export.
 */

#include "../Types.h"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

/**
 * @struct SearchSharedData
 * @brief Thread-safe shared state for search coordination and Lazy SMP.
 *
 * This struct holds the atomic variables used to coordinate multiple search
 * threads, manage time limits, and collect statistics across the entire engine.
 */
struct SearchSharedData {
  // Region 1: Read-mostly search control & time limits
  alignas(64) std::atomic<bool> stop{
      false}; ///< Global flag to immediately stop all search threads.
  std::atomic<bool> disableTablebase{
      false}; ///< Disables tablebase probing (e.g., when Syzygy coverage is
              ///< incomplete).
  std::atomic<bool> isPonder{false}; ///< True if currently in ponder mode
                                     ///< (waiting for ponderhit or stop).
  std::atomic<bool> isFixedMoveTime{
      false}; ///< True when active budget comes from fixed 'go movetime'.
  int syzygyProbeDepth =
      1;             ///< Minimum search depth to probe Syzygy tablebases in-tree.
  int numThreads{1}; ///< Total number of active search threads.
  int moveOverheadMs = 20;    ///< Move overhead margin in milliseconds.
  float initialEvalCp = 0.0f; ///< Baseline evaluation before depth 1 completes
                              ///< (fallback for immediate ponderhit).
  std::atomic<int64_t> startTimeNs{0}; ///< Budget start time in steady_clock
                                       ///< nanoseconds (reset on ponderhit).
  std::atomic<int64_t> searchStartTimeNs{
      0}; ///< Monotonic search start time across ponder -> ponderhit for
          ///< elapsed/NPS.
  std::atomic<int64_t> softLimit{0}; ///< Soft time limit in milliseconds.
  std::atomic<int64_t> hardLimit{0}; ///< Hard time limit in milliseconds.
  std::atomic<int64_t> emergencyHardLimit{
      0}; ///< Extended hard limit (ms) allowed during an active root fail-low.
  std::atomic<float> longGameFactor{
      0.0f}; ///< TC-blended long-game factor (updated on prepareSearch & ponderhit).
  std::atomic<uint64_t> maxNodes{
      0}; ///< Node limit across search (0 = unlimited).

  // Region 2: Worker-contended atomic counters
  alignas(64) std::atomic<uint64_t> totalNodes{
      0}; ///< Global node count across all threads.
  std::atomic<int> selDepth{
      0}; ///< Maximum selective depth reached by any thread.
  std::atomic<uint64_t> tbHits{0}; ///< Total tablebase hits across all threads.
  std::atomic<uint64_t> ttHits{
      0}; ///< Total transposition table hits across all threads.

  // Region 3: Main-thread Lazy SMP coordination state
  alignas(64) std::atomic<int> mainThreadScore{
      0}; ///< Main thread's current score (used by helpers for aspiration windows).
  std::atomic<int> mainThreadDepth{
      0}; ///< Main thread's completed depth (used by helpers for early termination).
  std::atomic<int> mainStableIters{
      0}; ///< Main thread's consecutive iterations with unchanged best move.
  std::atomic<bool> mainRootFailLow{
      false}; ///< True while main thread is resolving an active root fail-low.
  std::atomic<int> helperBestMoveChanges{
      0}; ///< Sum of best-move changes across helper threads (SMP instability).
  std::atomic<int> targetDepth{
      0}; ///< Target search depth (set by main thread at search start).

  /**
   * @struct SearchConfig
   * @brief Runtime tunable parameters for the search algorithm.
   */
  struct SearchConfig {
    int razorMarginD1 = 200;  ///< Razoring margin at depth 1.
    int razorMarginD2 = 360;  ///< Razoring margin at depth 2.
    int razorMarginD3 = 520;  ///< Razoring margin at depth 3.
    int futilityMargin = 140; ///< Futility pruning margin.
    int reverseFutilityMargin =
        60;                  ///< Reverse futility (static null move) margin.
    int lmpBase = 3;         ///< Late Move Pruning base threshold.
    int lmrThreshold = 2;    ///< Late Move Reduction threshold.
    int nullMoveR = 4;       ///< Null Move Pruning depth reduction factor.
    int deltaMargin = 160;   ///< Delta pruning margin.
    int singularMargin = 40; ///< Singular extension margin.
    int singularMinDepth =
        6; ///< Minimum depth required for singular extensions.
    int corrWeight =
        10; ///< Weight applied to the correction history heuristic.
    bool enableCorrHist =
        true; ///< Flag to enable or disable the correction history heuristic.
  } config;

  /**
   * @enum PruneReason
   * @brief Enumeration of reasons why a node might be pruned (used for tree
   * visualization).
   */
  enum class PruneReason : uint8_t {
    NONE = 0,         ///< Not pruned - fully searched
    LMP,              ///< Late Move Pruning
    FUTILITY,         ///< Futility Pruning
    SEE,              ///< Static Exchange Evaluation pruning
    DRAW,             ///< Draw by repetition or 50-move rule
    RAZOR,            ///< Razoring (drop to qsearch)
    REVERSE_FUTILITY, ///< Reverse Futility / Static Null Move
    NULL_MOVE,        ///< Null Move Pruning cutoff
    INTERNAL,         ///< Internal Node Pruning (Eval Margin)
    LAZY_EVAL,        ///< Lazy Eval skip (fast score sufficient)
    TB_CUTOFF,        ///< Tablebase cutoff
    TT_CUTOFF,        ///< Transposition table cutoff
    BETA_CUTOFF,      ///< Normal beta cutoff
    DEPTH_LIMIT,      ///< Beyond exportTreeDepth and not PV
    SINGULAR_SKIP     ///< Skipped during singular extension search
  };

  /**
   * @struct VizNode
   * @brief Represents a single node in the search tree for export and
   * visualization.
   */
  struct VizNode {
    uint64_t parentHash; ///< Zobrist hash of the parent position.
    uint64_t childHash;  ///< Zobrist hash of the child position.
    std::string move;    ///< UCI string representation of the move.
    int staticEval;      ///< NN evaluation at node (before search).
    int searchScore;     ///< Minimax backed-up score (after search).
    int depth;           ///< Search depth remaining.
    int ply;             ///< Ply from root (0 = root).
    int moveOrder; ///< Order this move was tried (0 = first, 1 = second, etc.).
    uint64_t subtreeNodes;   ///< Nodes searched below this move.
    bool isPV;               ///< True if on principal variation.
    PruneReason pruneReason; ///< Why this node was pruned.
  };

  std::vector<VizNode>
      vizTree;             ///< Stores edges for top layers of the search tree.
  bool exportTree = false; ///< Flag to enable tree export visualization.
  int exportTreeDepth =
      4; ///< Maximum depth to record nodes for tree visualization.
};

/**
 * @struct SearchParams
 * @brief Parameters defining the constraints for a search operation.
 */
struct SearchParams {
  int64_t wtime = 0; ///< White time remaining in ms.
  int64_t btime = 0; ///< Black time remaining in ms.
  int64_t winc = 0;  ///< White increment per move in ms.
  int64_t binc = 0;  ///< Black increment per move in ms.
  int64_t initialTimeMs = 0; ///< Peak side-to-move clock observed in the current game (for TC detection).
  int movestogo = 0; ///< Moves until next time control.
  int depth = SearchConstants::DEFAULT_DEPTH; ///< Target depth limit.
  bool hasDepth = false; ///< True if 'depth' was explicitly specified.
  bool hasTime =
      false; ///< True if 'wtime' or 'btime' was explicitly specified.
  bool hasWTime = false; ///< True if 'wtime' was explicitly specified.
  bool hasBTime = false; ///< True if 'btime' was explicitly specified.
  uint64_t nodes = 0;    ///< Node limit (0 = unlimited).
  int mate = 0;          ///< Search for mate in N moves (0 = disabled).
  int64_t movetime = 0;  ///< Fixed time per move in ms.
  bool hasMovetime = false; ///< True if 'movetime' was explicitly specified.
  bool infinite =
      false;           ///< True if search should run until explicitly stopped.
  bool ponder = false; ///< True if thinking during the opponent's time (wait
                       ///< for ponderhit/stop).
  bool ponderEnabled =
      false; ///< True when UCI Ponder option is enabled (pre-funds optimal time).
  int multiPV = 1; ///< Number of principal variations to search (1 = normal, >1
                   ///< = analysis mode).

  std::vector<Move> searchMoves; ///< Specific root moves to search (if empty,
                                 ///< search all legal moves).
};

/**
 * @typedef InfoCallback
 * @brief Callback function type for sending UCI 'info' updates during search.
 */
using InfoCallback =
    std::function<void(int depth, int score, uint64_t nodes, uint64_t nps,
                       const std::vector<Move> &pv, int multiPVIndex)>;

/**
 * @class ISearch
 * @brief Abstract interface for search algorithms.
 *
 * This interface defines the standard lifecycle of a search algorithm, allowing
 * the engine to switch between implementations (e.g., Negamax vs. MCTS).
 */
class ISearch {
public:
  virtual ~ISearch() = default;

  /**
   * @brief Starts the search process on the given root board.
   *
   * This is a blocking call that will execute the search algorithm until the
   * stopping conditions in `params` (or `stop()`) are met.
   *
   * @param root The starting board position.
   * @param params The time and depth constraints for the search.
   * @return The best move found.
   */
  virtual Move startSearch(Board &root, const SearchParams &params) = 0;

  /**
   * @brief Asynchronously signals the search to stop immediately.
   *
   * This method must be thread-safe.
   */
  virtual void stop() = 0;

  /**
   * @brief Checks if the search algorithm is currently running.
   *
   * @return True if a search is in progress.
   */
  virtual bool isSearching() const = 0;

  /**
   * @brief Sets the callback function for periodic information updates.
   *
   * @param callback The function to call with depth, score, node count, NPS,
   * and PV.
   */
  virtual void setInfoCallback(InfoCallback callback) = 0;

  /**
   * @brief Retrieves the total number of nodes evaluated by the search
   * algorithm.
   *
   * @return The node count.
   */
  virtual uint64_t getNodes() const = 0;
};