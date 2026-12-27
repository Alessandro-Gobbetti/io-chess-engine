#pragma once

/**
 * @file UCI.h
 * @brief Universal Chess Interface protocol implementation.
 *
 * Handles communication between the engine and external GUIs (e.g., Cutechess).
 * Parses standard UCI commands and drives the underlying search and evaluation components.
 */

#include "UciOptions.h"

#include "../Types.h"
#include "../book/polyglot_book.hpp"

#include "../eval/Evaluator.h"
#include "../search/ISearch.h"
#include "../search/MCTS.h"
#include "../search/Negamax.h"
#include "../search/TimeManager.h"
#include "../search/TT.h"
#include "../tablebases/Tablebase.h"
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#if defined(__APPLE__) || defined(__linux__)
#include <pthread.h>
#endif

// Engine constant for versioning
static constexpr const char *ENGINE_VERSION = "1.0";

/**
 * @class EngineThread
 * @brief Thread wrapper ensuring an 8 MB stack on macOS/Linux (avoids 512 KB default stack limits).
 */
class EngineThread {
private:
#if defined(__APPLE__) || defined(__linux__)
  pthread_t handle_{};
  bool active_ = false;

  struct TaskBase {
    virtual ~TaskBase() = default;
    virtual void run() = 0;
  };

  template <typename F> struct Task final : TaskBase {
    F fn;
    explicit Task(F &&f) : fn(std::forward<F>(f)) {}
    void run() override { fn(); }
  };

  static void *threadEntry(void *arg) {
    std::unique_ptr<TaskBase> task(static_cast<TaskBase *>(arg));
    task->run();
    return nullptr;
  }

public:
  EngineThread() = default;

  template <typename F,
            typename = std::enable_if_t<
                !std::is_same_v<std::decay_t<F>, EngineThread>>>
  explicit EngineThread(F &&fn) {
    auto *task = new Task<std::decay_t<F>>(std::forward<F>(fn));
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    constexpr size_t kStackSize = 8u * 1024u * 1024u;
    pthread_attr_setstacksize(&attr, kStackSize);
    const int rc =
        pthread_create(&handle_, &attr, &EngineThread::threadEntry, task);
    pthread_attr_destroy(&attr);
    if (rc == 0) {
      active_ = true;
    } else {
      delete task;
      std::terminate();
    }
  }

  ~EngineThread() {
    if (active_) {
      std::terminate();
    }
  }

  EngineThread(const EngineThread &) = delete;
  EngineThread &operator=(const EngineThread &) = delete;

  EngineThread(EngineThread &&other) noexcept
      : handle_(other.handle_), active_(other.active_) {
    other.active_ = false;
  }

  EngineThread &operator=(EngineThread &&other) noexcept {
    if (this != &other) {
      if (active_) {
        std::terminate();
      }
      handle_ = other.handle_;
      active_ = other.active_;
      other.active_ = false;
    }
    return *this;
  }

  bool joinable() const noexcept { return active_; }

  void join() {
    if (active_) {
      pthread_join(handle_, nullptr);
      active_ = false;
    }
  }
#else
  std::thread thread_;

public:
  EngineThread() = default;

  template <typename F,
            typename = std::enable_if_t<
                !std::is_same_v<std::decay_t<F>, EngineThread>>>
  explicit EngineThread(F &&fn) : thread_(std::forward<F>(fn)) {}

  EngineThread(const EngineThread &) = delete;
  EngineThread &operator=(const EngineThread &) = delete;
  EngineThread(EngineThread &&) noexcept = default;
  EngineThread &operator=(EngineThread &&) noexcept = default;
  ~EngineThread() = default;

  bool joinable() const noexcept { return thread_.joinable(); }
  void join() { thread_.join(); }
#endif
};

/**
 * @class UciProtocol
 * @brief Main engine controller implementing the UCI protocol.
 *
 * Orchestrates parsing input from standard input, managing engine options,
 * starting/stopping search threads, and reporting results to standard output.
 */
class UciProtocol {
private:
  // Engine name and author
  static constexpr const char *ENGINE_NAME = "io-chess-engine";
  static constexpr const char *ENGINE_AUTHOR = "Alessandro Gobbetti!";

  // Persistent Resources (loaded once)
  std::vector<std::unique_ptr<Evaluator>> evaluators_;
  std::vector<std::unique_ptr<IEvaluator>> evalCtxs_;
  TranspositionTable tt_;
  std::unique_ptr<PolyglotBook> book_;

  // Persistent Lazy SMP Helper Thread Pool and Shared Search State
  std::vector<EngineThread> helperThreads_;
  std::mutex helperPoolMutex_;
  std::condition_variable helperWakeCv_;
  std::condition_variable helperDoneCv_;
  uint64_t helperGeneration_ = 0;
  size_t helperActiveCount_ = 0;
  bool helperPoolShutdown_ = false;
  Board helperJobBoard_{};
  SearchParams helperJobParams_{};
  std::vector<Negamax *> helperJobWorkers_;
  std::shared_ptr<SearchSharedData> searchData_;

  // The active search algorithm
  std::unique_ptr<ISearch> searcher_;
  std::unique_ptr<Negamax> mainSearcher_;
  std::vector<std::unique_ptr<Negamax>> helperSearchers_;
  EngineThread searchThread_;
  std::atomic<bool> searchRunning_{false};
  std::atomic<bool> searchMayRunForever_{false};
  std::atomic<bool> pondering_{false};
  std::atomic<bool> infiniteWaiting_{false};
  std::atomic<bool> ponderResultReady_{false};
  Move ponderResultMove_{};
  Board ponderBoard_{};
  bool ponderResultIsBook_ = false;
  std::atomic<uint16_t> ponderMoveRaw_{Move::NO_MOVE}; ///< Expected opponent reply (2nd move in PV)
  SearchParams ponderParams_{}; ///< Time params from go ponder for ponderhit use
  std::mutex ponderMutex_;
  bool searchChess960_ = false;
  Color lastAggressionRootColor_ = Color::NONE;
  float lastAggressionValue_ = 0.0f;
  bool ttHasEntries_ = false;
  int64_t gamePeakTimeMs_ = 0;

  // Current position
  Board currentBoard_;

  // Options
  UciOptions options_;
  std::unique_ptr<PolyglotBook> book2_;
  int consecutiveBookMisses_ = 0;
  static constexpr int MAX_BOOK_MISSES = 3;

  std::string pendingTTLoadFile_;
  uint64_t ttSnapshotCounter_ = 0;

  // Per-search metric baselines (used to report deltas in info lines)
  uint64_t searchBaseFullRebuilds_ = 0;
  uint64_t searchBaseTbHits_ = 0;
  uint64_t searchBaseTtHits_ = 0;

public:
  /**
   * @brief Constructs the UCI Protocol handler.
   */
  explicit UciProtocol(const std::string &modelPath, bool useSimpleEval = false,
                       const std::string &tbPath = "",
                       const std::string &bookPath = "",
                       const std::string &bookPath2 = "", int evalThreads = 0);
  ~UciProtocol();

  /**
   * @brief The main blocking loop that reads commands from standard input.
   */
  void loop();

  // --- Callbacks for options ---
  
  /** @brief Resizes the transposition table memory block. */
  void resizeHash(size_t mb);

  /** @brief Clears the transposition table safely after stopping active search. */
  void clearHash();
  
  /** @brief Restarts the search thread pool with the specified number of threads. */
  void updateThreads(int numThreads);
  
  /** @brief Performs a full re-initialization of the engine and evaluator state. */
  void reinitEngine();
  
  /** @brief Refreshes the thread-local evaluation contexts. */
  void updateEvalContexts();

  /** @brief Propagates NativePrecision changes to all evaluation contexts. */
  void updateNativePrecision();
  
  /** @brief Reloads the Syzygy tablebases from the configured path. */
  void initTablebase();
  
  /** @brief Reloads the Polyglot opening books from the configured paths. */
  void loadBooks();
  
  /** @brief Disables or enables the transposition table globally. */
  void setTTDisabled(bool disable);

  /** @brief Stops any running search safely before mutating shared options. */
  void stopSearchIfRunning();

  /** @brief Queues a saved TT snapshot file to be loaded before the next search. */
  void setPendingTTLoadFile(const std::string& file) { pendingTTLoadFile_ = file; }

private:
  // --- Helper utilities ---
  void writeLine(const std::string &line);
  static Move parseLegalUciMove(const Board &board, const std::string &token);

  // --- UCI command handlers ---
  
  /** @brief Handles the 'uci' command (sends id and options). */
  void handleUci();
  
  /** @brief Handles the 'isready' command (initializes lazy resources). */
  void handleIsReady();
  
  /** @brief Handles the 'setoption' command to configure engine parameters. */
  void handleSetOption(std::istringstream &is);
  
  /** @brief Handles the 'ucinewgame' command (clears TT and search state). */
  void handleUciNewGame();
  
  /** @brief Handles the 'position' command to set up the board state. */
  void handlePosition(std::istringstream &is);
  
  /** @brief Handles the 'go' command to start a search with specified parameters. */
  void handleGo(std::istringstream &is);
  
  /** @brief Handles the 'ponderhit' command (converts a ponder search to a normal search). */
  void handlePonderHit();
  
  /** @brief Handles the 'stop' command to halt the current search immediately. */
  void handleStop();
  
  /** @brief Handles the 'quit' command to exit the engine process. */
  void handleQuit();
  
  /** @brief Handles the custom 'eval' command to print the static evaluation of the current position. */
  void handleEval();

  // --- Helper functions ---
  
  /** @brief Performs heavy lazy initialization of networks and threads. */
  void initializeEngine();

  /** @brief Ensures the persistent Lazy SMP helper pool has `count` threads. */
  void ensureHelperPool(size_t count);

  /** @brief Shuts down and joins all persistent helper threads. */
  void stopHelperPool();
  
  /** @brief Formats an internal centipawn/mate score into a UCI-compliant string. */
  static std::string formatScore(int score);
  
  /** @brief Sends search progress information via 'info' UCI strings. */
  void sendInfo(int depth, int score, uint64_t nodes, uint64_t nps,
                const std::vector<Move> &pv, const Board &board,
                int multiPVIndex = 0);
                
  /** @brief Validates a candidate ponder move after bestMove, falling back to TT. */
  Move resolvePonderMove(const Board &rootBoard, Move bestMove,
                         Move candidatePonder) const;

  /** @brief Sends the 'bestmove' UCI string to conclude a search. */
  void sendBestMove(Move move, Move ponderMove = Move(Move::NO_MOVE));
  
  /** @brief Dumps a snapshot of the Transposition Table to disk (for debugging). */
  void saveTTSnapshotForMove(const std::string &moveUci);
  
  /** @brief Sanitizes a UCI string to be safe for filesystem filenames. */
  static std::string sanitizeForFilename(const std::string &value);
};