#pragma once

/**
 * @file UciOptions.h
 * @brief Management of UCI engine options.
 *
 * Defines the configurable options for the engine that can be set by the GUI.
 */

#include <string>
#include "../search/ISearch.h"

class UciProtocol;

/**
 * @struct UciOptions
 * @brief Holds all configurable engine parameters.
 */
struct UciOptions {
  std::string modelPath;         ///< Path to neural network weights.
  std::string tbPath;            ///< Path to Syzygy tablebases.
  std::string bookPath;          ///< Path to primary Polyglot opening book.
  std::string bookPath2;         ///< Path to secondary Polyglot opening book.
  size_t hashSizeMB = 128;       ///< Transposition table size in MB.
  int numThreads = 1;            ///< Number of search threads (Lazy SMP).
  int evalThreads = 0;           ///< Number of eval threads (0 = Auto).
  bool useMCTS = false;          ///< True to use MCTS, false for Alpha-Beta.
  bool useSimpleEval = false;    ///< True to fallback to non-neural evaluation.
  bool useBook = true;           ///< True to use opening books.
  bool analyseMode = false;      ///< True if analyzing (disables time management).
  bool chess960 = false;         ///< True if playing Chess960 (Fischer Random).
  bool ponder = true;            ///< True if pondering is enabled by GUI.
  float aggression = 0.0f;       ///< Playstyle aggression modifier.

  // Eval normalization
  int evalScaleBase = 750;       ///< Base scale for centipawn conversion.
  int evalScaleWeight = 25;      ///< Weight scalar for evaluation.
  bool enableEvalNormalization = true; ///< Normalizes scores.
  int nativeRebuildEveryNEvals = 10000; ///< Incremental MoE rebuild interval.
  int syzygyProbeDepth = 1;            ///< Minimum search depth to probe Syzygy tablebases in-tree.
#if defined(__ARM_NEON) && defined(__aarch64__) &&                             \
    defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) &&                           \
    defined(__ARM_FEATURE_FP16_FML)
  bool useHybridFP16 = true;           ///< Use FP16 SIMD + FP32 accumulators (M2) when supported.
#elif defined(__AVX2__) && defined(__F16C__)
  bool useHybridFP16 = true;           ///< Use FP16 wHT + FP32 accumulators when supported.
#else
  bool useHybridFP16 = false;          ///< Use FP16 SIMD + FP32 accumulators (M2) when supported.
#endif

  SearchSharedData::SearchConfig searchConfig; ///< Search-specific heuristics configuration.
  
  // Tree Export Options
  bool exportTree = false;       ///< True to export the search tree (debug).
  int exportTreeDepth = 4;       ///< Depth limit for tree export.

  // TT snapshot/debug workflow
  bool autoSaveTTSnapshots = false;    ///< True to automatically save TT.
  std::string ttSnapshotDir = "tt_snapshots"; ///< Directory for TT snapshots.
  int multiPV = 1;               ///< Number of principal variations to output.
  int moveOverheadMs = 20;       ///< Buffer for GUI/network latency (ms).

  /**
   * @brief Prints all standard options to standard output.
   */
  void printOptions() const;

  /**
   * @brief Parses a single option and applies it. 
   * 
   * Triggers side effects via the UciProtocol pointer if needed (e.g. resizing hash).
   * 
   * @param name The name of the option.
   * @param value The value of the option.
   * @param uci Pointer to the UCI controller.
   */
  void setOption(const std::string& name, const std::string& value, UciProtocol* uci);
};
