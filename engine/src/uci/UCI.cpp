/**
 * @file UCI.cpp
 * @brief Universal Chess Interface (UCI) protocol parser and loop.
 *
 * Handles standard I/O communication with chess GUIs, parsing UCI commands
 * to set up the board, configure engine parameters, and start/stop searches.
 * @ingroup engine
 */
#include "UCI.h"
#include "../eval/Evaluator.h"
#include "../eval/SimpleEvalContext.h"

#include "../platform/WasmSupport.h"
#include "../tablebases/Tablebase.h"
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <thread>

namespace {

int64_t steadyNowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

int64_t elapsedSinceNs(int64_t startNs) {
  if (startNs <= 0)
    return 0;
  const int64_t nowNs = steadyNowNs();
  if (nowNs <= startNs)
    return 0;
  return (nowNs - startNs) / 1000000;
}

Negamax *selectBestSmpWorker(Negamax *mainWorker,
                             const std::vector<Negamax *> &helpers) {
  std::vector<Negamax *> valid;
  valid.reserve(1 + helpers.size());
  auto addIfValid = [&](Negamax *w) {
    if (!w)
      return;
    const auto &r = w->completedRootResult();
    if (r.completedDepth > 0 && r.bestMove != Move(Move::NO_MOVE)) {
      valid.push_back(w);
    }
  };
  addIfValid(mainWorker);
  for (Negamax *h : helpers) {
    addIfValid(h);
  }
  if (valid.empty())
    return mainWorker;
  if (valid.size() == 1)
    return valid[0];

  auto pickExtreme = [&](auto &&pred) -> Negamax * {
    Negamax *best = nullptr;
    for (Negamax *w : valid) {
      const auto &r = w->completedRootResult();
      if (!pred(r.score))
        continue;
      if (!best) {
        best = w;
      } else {
        const auto &br = best->completedRootResult();
        if (r.score > br.score ||
            (r.score == br.score && r.completedDepth > br.completedDepth)) {
          best = w;
        }
      }
    }
    return best;
  };

  if (Negamax *mateWinner = pickExtreme(
          [](int s) { return s >= SearchConstants::MATE_IN_MAX; })) {
    return mateWinner;
  }
  if (Negamax *tbWinner = pickExtreme(
          [](int s) { return s >= SearchConstants::TB_WIN_IN_MAX; })) {
    return tbWinner;
  }

  bool anyNonLosing = false;
  int minScore = SearchConstants::INFINITE;
  const auto &mainRes =
      mainWorker ? mainWorker->completedRootResult() : Negamax::RootResult{};
  const bool filterByMainDepth =
      (mainRes.completedDepth > 0 && mainRes.bestMove != Move(Move::NO_MOVE) &&
       mainRes.score > -SearchConstants::TB_WIN_IN_MAX);
  const int minVoteDepth =
      filterByMainDepth ? std::max(1, mainRes.completedDepth - 1) : 1;

  for (Negamax *w : valid) {
    const auto &r = w->completedRootResult();
    if (filterByMainDepth && w != mainWorker &&
        r.completedDepth < minVoteDepth) {
      continue;
    }
    const int s = r.score;
    if (s > -SearchConstants::TB_WIN_IN_MAX) {
      anyNonLosing = true;
      minScore = std::min(minScore, s);
    }
  }
  if (!anyNonLosing) {
    return pickExtreme([](int) { return true; });
  }

  std::vector<std::pair<uint16_t, int64_t>> votes;
  votes.reserve(valid.size());
  auto addVote = [&](uint16_t mvRaw, int64_t weight) {
    for (auto &kv : votes) {
      if (kv.first == mvRaw) {
        kv.second += weight;
        return;
      }
    }
    votes.emplace_back(mvRaw, weight);
  };

  for (Negamax *w : valid) {
    const auto &r = w->completedRootResult();
    if (filterByMainDepth && w != mainWorker &&
        r.completedDepth < minVoteDepth) {
      continue;
    }
    if (r.score <= -SearchConstants::TB_WIN_IN_MAX)
      continue;
    const int64_t scoreBonus = std::clamp<int64_t>(
        static_cast<int64_t>(r.score) - static_cast<int64_t>(minScore), 0LL,
        120LL);
    const int64_t weight = (scoreBonus + 14LL) *
                           static_cast<int64_t>(std::max(1, r.completedDepth));
    addVote(r.bestMove.move(), weight);
  }

  uint16_t winningMoveRaw = votes[0].first;
  int64_t bestVote = votes[0].second;
  for (size_t i = 1; i < votes.size(); ++i) {
    if (votes[i].second > bestVote) {
      bestVote = votes[i].second;
      winningMoveRaw = votes[i].first;
    }
  }

  Negamax *best = nullptr;
  for (Negamax *w : valid) {
    const auto &r = w->completedRootResult();
    if (r.bestMove.move() != winningMoveRaw)
      continue;
    if (!best) {
      best = w;
    } else {
      const auto &br = best->completedRootResult();
      if (r.completedDepth > br.completedDepth ||
          (r.completedDepth == br.completedDepth && r.score > br.score)) {
        best = w;
      }
    }
  }
  return best ? best : mainWorker;
}

} // namespace

UciProtocol::UciProtocol(const std::string &modelPath, bool useSimpleEval,
                         const std::string &tbPath, const std::string &bookPath,
                         const std::string &bookPath2, int evalThreads) {
  options_.modelPath = modelPath;
  options_.tbPath = tbPath;
  options_.bookPath = bookPath;
  options_.bookPath2 = bookPath2;
  options_.hashSizeMB = 128;
  options_.numThreads = 1;
  options_.evalThreads = evalThreads;
  options_.useMCTS = false;
  options_.useSimpleEval = useSimpleEval;

  // Initialize TT with default size
  tt_.resize(options_.hashSizeMB);

  // Initialize tablebases if path provided
  if (!options_.tbPath.empty()) {
    Tablebase::init(options_.tbPath);
  }

  // Initialize opening book if path provided
  if (!options_.bookPath.empty()) {
    book_ = std::make_unique<PolyglotBook>(options_.bookPath);
    if (book_) {
      book_->load();
    }
  }

  // Initialize secondary opening book if path provided
  if (!options_.bookPath2.empty()) {
    book2_ = std::make_unique<PolyglotBook>(options_.bookPath2);
    if (book2_) {
      book2_->load();
    }
  }
}

UciProtocol::~UciProtocol() {
  stopSearchIfRunning();
  stopHelperPool();
  Tablebase::free();
}

void UciProtocol::writeLine(const std::string &line) {
  std::lock_guard<std::mutex> lk(uciStdoutMutex());
  std::cout << line << '\n' << std::flush;
}

Move UciProtocol::parseLegalUciMove(const Board &board,
                                    const std::string &token) {
  Move parsed = chess::uci::uciToMove(board, token);
  if (parsed.move() == Move::NO_MOVE || parsed.move() == Move::NULL_MOVE) {
    return Move(Move::NO_MOVE);
  }
  Movelist legal;
  MoveGen::generateLegalMoves(legal, board);
  for (const auto &m : legal) {
    if (m == parsed) {
      return m;
    }
  }
  return Move(Move::NO_MOVE);
}

Move UciProtocol::resolvePonderMove(const Board &rootBoard, Move bestMove,
                                    Move candidatePonder) const {
  if (bestMove.move() == Move::NO_MOVE ||
      bestMove.move() == Move::NULL_MOVE ||
      !Negamax::isLegalMove(rootBoard, bestMove, rootBoard.inCheck())) {
    return Move(Move::NO_MOVE);
  }
  Board nextBoard = rootBoard;
  nextBoard.makeMove(bestMove);
  const bool nextInCheck = nextBoard.inCheck();
  if (candidatePonder.move() != Move::NO_MOVE &&
      candidatePonder.move() != Move::NULL_MOVE &&
      Negamax::isLegalMove(nextBoard, candidatePonder, nextInCheck)) {
    return candidatePonder;
  }
  const Move ttPonder = tt_.probeMove(nextBoard.hash());
  if (ttPonder.move() != Move::NO_MOVE &&
      ttPonder.move() != Move::NULL_MOVE &&
      Negamax::isLegalMove(nextBoard, ttPonder, nextInCheck)) {
    return ttPonder;
  }
  return Move(Move::NO_MOVE);
}

void UciProtocol::stopSearchIfRunning() {
  if (searchThread_.joinable() ||
      pondering_.load(std::memory_order_acquire) ||
      ponderResultReady_.load(std::memory_order_acquire)) {
    handleStop();
  }
}

void UciProtocol::ensureHelperPool(size_t count) {
  if (helperThreads_.size() == count)
    return;

  stopHelperPool();
  if (count == 0)
    return;

  {
    std::lock_guard<std::mutex> lk(helperPoolMutex_);
    helperPoolShutdown_ = false;
    helperActiveCount_ = 0;
    helperGeneration_ = 0;
    helperJobWorkers_.clear();
  }

  helperThreads_.reserve(count);
  for (size_t idx = 0; idx < count; ++idx) {
    helperThreads_.emplace_back([this, idx]() {
      uint64_t seenGen = 0;
      while (true) {
        Negamax *worker = nullptr;
        Board boardCopy;
        SearchParams paramsCopy{};
        {
          std::unique_lock<std::mutex> lk(helperPoolMutex_);
          helperWakeCv_.wait(lk, [&]() {
            return helperPoolShutdown_ || helperGeneration_ != seenGen;
          });
          if (helperPoolShutdown_)
            return;
          seenGen = helperGeneration_;
          if (idx < helperJobWorkers_.size()) {
            worker = helperJobWorkers_[idx];
            boardCopy = helperJobBoard_;
            paramsCopy = helperJobParams_;
          }
        }
        if (worker) {
          worker->startSearch(boardCopy, paramsCopy);
        }
        {
          std::lock_guard<std::mutex> lk(helperPoolMutex_);
          if (helperActiveCount_ > 0) {
            --helperActiveCount_;
            if (helperActiveCount_ == 0) {
              helperDoneCv_.notify_all();
            }
          }
        }
      }
    });
  }
}

void UciProtocol::stopHelperPool() {
  std::vector<EngineThread> toJoin;
  {
    std::lock_guard<std::mutex> lk(helperPoolMutex_);
    if (helperThreads_.empty())
      return;
    helperPoolShutdown_ = true;
    ++helperGeneration_;
    toJoin.swap(helperThreads_);
  }
  helperWakeCv_.notify_all();
  for (auto &t : toJoin) {
    if (t.joinable())
      t.join();
  }
  {
    std::lock_guard<std::mutex> lk(helperPoolMutex_);
    helperPoolShutdown_ = false;
    helperActiveCount_ = 0;
    helperJobWorkers_.clear();
  }
}

void UciProtocol::loop() {
  std::string line;

  while (true) {
    if (!std::getline(std::cin, line)) {
      if (platform::waitForStdin()) {
        continue;
      }
      // Native stdin closed (common for one-shot pipes). If a bounded search
      // is running, let it finish and emit bestmove before exiting. For
      // potentially unbounded searches (go infinite / ponder) or buffered book
      // ponders, force stop cleanly.
      if (searchThread_.joinable() ||
          pondering_.load(std::memory_order_acquire) ||
          ponderResultReady_.load(std::memory_order_acquire)) {
        if (searchMayRunForever_.load(std::memory_order_relaxed) ||
            !searchThread_.joinable()) {
          handleStop();
        } else {
          searchThread_.join();
        }
      }
      break; // Native: EOF on stdin means quit
    }
    std::istringstream is(line);
    std::string command;
    is >> command;

    if (command == "uci") {
      handleUci();
    } else if (command == "isready") {
      handleIsReady();
    } else if (command == "setoption") {
      handleSetOption(is);
    } else if (command == "ucinewgame") {
      handleUciNewGame();
    } else if (command == "position") {
      handlePosition(is);
    } else if (command == "go") {
      handleGo(is);
    } else if (command == "ponderhit") {
      handlePonderHit();
    } else if (command == "stop") {
      handleStop();
    } else if (command == "eval") {
      handleEval();
    } else if (command == "ttsave") {
      stopSearchIfRunning();
      std::string filename;
      is >> filename;
      if (filename.empty()) {
        writeLine("info string usage: ttsave <path>");
      } else if (tt_.saveFullToFile(filename)) {
        writeLine("info string TT saved to " + filename);
      } else {
        writeLine("info string failed to save TT to " + filename);
      }
    } else if (command == "ttload") {
      stopSearchIfRunning();
      std::string filename;
      is >> filename;
      if (filename.empty()) {
        writeLine("info string usage: ttload <path>");
      } else if (tt_.loadFullFromFile(filename)) {
        writeLine("info string TT loaded from " + filename);
      } else {
        writeLine("info string failed to load TT from " + filename);
      }
    } else if (command == "quit") {
      handleQuit();
      break;
    } else if (command == "d" || command == "display") {
      std::string subcommand;
      // Try to read a subcommand
      // Note: if line ends, 'is >> subcommand' sets failbit/eofbit and string
      // empty
      if (command == "display") {
        // "display" is always board
        std::ostringstream ss;
        ss << currentBoard_;
        writeLine(ss.str());
      } else {
        // command is "d", check subcommand
        is >> subcommand;

        if (subcommand.empty()) {
          // "d" alone means display
          std::ostringstream ss;
          ss << currentBoard_;
          writeLine(ss.str());
        } else if (subcommand == "tt") {
          stopSearchIfRunning();
          tt_.dumpToFile("tt_dump.bin");
          writeLine("TT dumped to tt_dump.bin");
        } else if (subcommand == "fen") {
          writeLine("FEN: " + currentBoard_.getFen());
        } else if (subcommand == "ttprobe") {
          stopSearchIfRunning();
          uint64_t key = currentBoard_.hash();
          Move ttMove;
          int ttScore;
          int ttDepth;
          Bound ttBound;
          if (tt_.probe(key, 0, ttScore, ttMove, ttDepth, ttBound)) {
            std::ostringstream ss;
            ss << "TT Hit! Score: " << ttScore << " Move: "
               << chess::uci::moveToUci(ttMove, currentBoard_.chess960())
               << " Depth: " << ttDepth;
            writeLine(ss.str());
          } else {
            int16_t cachedScore;
            if (tt_.probeEval(key, cachedScore)) {
              writeLine("TT Eval Hit! Score: " + std::to_string(cachedScore));
            } else {
              writeLine("TT Miss");
            }
          }
        }
      }
    }
  }
}

void UciProtocol::handleUci() {
  std::lock_guard<std::mutex> lk(uciStdoutMutex());
  std::cout << "id name " << ENGINE_NAME << "\n";
  std::cout << "id author " << ENGINE_AUTHOR << "\n";
  options_.printOptions();
  std::cout << "uciok" << std::endl;
}

void UciProtocol::handleIsReady() {
  // Initialize engine if not already done.
  // For SimpleEval mode, evaluators_ is always empty;
  // check evalCtxs_ instead to avoid re-initializing every time.
  bool needsInit =
      options_.useSimpleEval ? evalCtxs_.empty() : evaluators_.empty();
  if (needsInit) {
    initializeEngine();
  }
  writeLine("readyok");
}

void UciProtocol::handleSetOption(std::istringstream &is) {
  std::string token;
  if (!(is >> token) || token != "name") {
    return;
  }

  std::string optionName;
  bool sawValueKeyword = false;
  while (is >> token) {
    if (token == "value") {
      sawValueKeyword = true;
      break;
    }
    optionName += (optionName.empty() ? "" : " ") + token;
  }

  std::string value;
  if (sawValueKeyword && std::getline(is, value)) {
    const size_t firstNonWs = value.find_first_not_of(" \t\r\n");
    if (firstNonWs == std::string::npos) {
      value.clear();
    } else {
      const size_t lastNonWs = value.find_last_not_of(" \t\r\n");
      value = value.substr(firstNonWs, lastNonWs - firstNonWs + 1);
    }
  }

  options_.setOption(optionName, value, this);
}

void UciProtocol::handleUciNewGame() {
  stopSearchIfRunning();
  tt_.clear();
  lastAggressionRootColor_ = Color::NONE;
  lastAggressionValue_ = options_.aggression;
  ttHasEntries_ = false;
  if (mainSearcher_) {
    mainSearcher_->resetHeuristics();
  }
  for (auto &helper : helperSearchers_) {
    if (helper) {
      helper->resetHeuristics();
    }
  }
  for (auto &ctx : evalCtxs_) {
    if (ctx) {
      ctx->reset();
    }
  }
  consecutiveBookMisses_ = 0;
  gamePeakTimeMs_ = 0;
}

void UciProtocol::handlePosition(std::istringstream &is) {
  // Ensure any running search or buffered ponder is stopped before modifying
  // currentBoard_
  stopSearchIfRunning();

  std::string token;
  if (!(is >> token)) {
    return;
  }
  std::string lastAppliedMove;
  int appliedMoves = 0;
  bool isStartpos = false;

  if (token == "startpos") {
    isStartpos = true;
    currentBoard_ = Board(chess::constants::STARTPOS, options_.chess960);
    if (is >> token && token != "moves") {
      writeLine("info string Invalid position syntax after startpos: " + token);
      return;
    }
  } else if (token == "fen") {
    std::string fen;
    while (is >> token && token != "moves") {
      fen += (fen.empty() ? "" : " ") + token;
    }
    const size_t sp = fen.find(' ');
    int wK = 0, bK = 0;
    for (size_t i = 0; i < (sp == std::string::npos ? fen.size() : sp); ++i) {
      wK += (fen[i] == 'K');
      bK += (fen[i] == 'k');
    }
    Board parsedBoard(chess::constants::STARTPOS, options_.chess960);
    if (fen.empty() || wK != 1 || bK != 1 || !parsedBoard.setFen(fen) ||
        parsedBoard.isAttacked(parsedBoard.kingSq(~parsedBoard.sideToMove()),
                               parsedBoard.sideToMove())) {
      writeLine("info string Invalid FEN: " + fen);
      return;
    }
    currentBoard_ = std::move(parsedBoard);
  } else {
    writeLine("info string Unknown position command token: " + token);
    return;
  }

  // Apply validated legal moves
  while (is >> token) {
    Move move = parseLegalUciMove(currentBoard_, token);
    if (move.move() != Move::NO_MOVE) {
      currentBoard_.makeMove(move);
      lastAppliedMove = token;
      ++appliedMoves;
    } else {
      writeLine("info string Invalid or illegal move in position command: " +
                token + " FEN: " + currentBoard_.getFen());
      break;
    }
  }

  if (appliedMoves <= 1) {
    consecutiveBookMisses_ = 0;
    if (isStartpos) {
      gamePeakTimeMs_ = 0;
    }
  }

  // Save one TT snapshot per position update, keyed to the most recent move.
  // GUIs resend full move history on each position command, so saving inside
  // the loop would duplicate snapshots for old moves many times.
  if (!lastAppliedMove.empty()) {
    saveTTSnapshotForMove(lastAppliedMove);
  }
}

void UciProtocol::handleGo(std::istringstream &is) {
  // Wait for any previous search or buffered ponder to finish
  stopSearchIfRunning();

  // Initialize engine if needed (same SimpleEval-aware check as handleIsReady)
  bool needsInit =
      options_.useSimpleEval ? evalCtxs_.empty() : evaluators_.empty();
  if (needsInit) {
    initializeEngine();
  }

  if (!pendingTTLoadFile_.empty()) {
    const std::string fileToLoad = pendingTTLoadFile_;
    pendingTTLoadFile_.clear();
    if (tt_.loadFullFromFile(fileToLoad)) {
      std::cout << "info string TT preloaded for search from " << fileToLoad
                << std::endl;
    } else {
      std::cout << "info string TT preload failed from " << fileToLoad
                << std::endl;
    }
  }

  // Parse search parameters early (needed for ponder handling)
  SearchParams params;
  params.multiPV = std::max(1, options_.multiPV);
  params.ponderEnabled = options_.ponder;
  std::string token;
  bool hasBufferedToken = false;
  std::string bufferedToken;
  auto nextToken = [&](std::string &out) -> bool {
    if (hasBufferedToken) {
      out = std::move(bufferedToken);
      hasBufferedToken = false;
      return true;
    }
    return static_cast<bool>(is >> out);
  };
  auto isGoKeyword = [](const std::string &tok) -> bool {
    return tok == "wtime" || tok == "btime" || tok == "winc" || tok == "binc" ||
           tok == "movestogo" || tok == "depth" || tok == "nodes" ||
           tok == "movetime" || tok == "infinite" || tok == "multipv" ||
           tok == "ponder" || tok == "searchmoves" || tok == "mate";
  };

  auto parseInt64Val = [&](int64_t &out) -> bool {
    std::string numTok;
    if (!nextToken(numTok))
      return false;
    try {
      out = std::stoll(numTok);
      return true;
    } catch (const std::exception &) {
      return false;
    }
  };
  auto parseIntVal = [&](int &out) -> bool {
    int64_t tmp = 0;
    if (!parseInt64Val(tmp))
      return false;
    out = static_cast<int>(std::clamp<int64_t>(
        tmp, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
    return true;
  };
  auto parseUint64Val = [&](uint64_t &out) -> bool {
    std::string numTok;
    if (!nextToken(numTok) || numTok.empty() || numTok[0] == '-')
      return false;
    try {
      out = std::stoull(numTok);
      return true;
    } catch (const std::exception &) {
      return false;
    }
  };

  while (nextToken(token)) {
    if (token == "wtime") {
      if (parseInt64Val(params.wtime)) {
        params.hasTime = true;
        params.hasWTime = true;
      }
    } else if (token == "btime") {
      if (parseInt64Val(params.btime)) {
        params.hasTime = true;
        params.hasBTime = true;
      }
    } else if (token == "winc") {
      int64_t inc = 0;
      if (parseInt64Val(inc))
        params.winc = std::max<int64_t>(0, inc);
    } else if (token == "binc") {
      int64_t inc = 0;
      if (parseInt64Val(inc))
        params.binc = std::max<int64_t>(0, inc);
    } else if (token == "movestogo") {
      int mtg = 0;
      if (parseIntVal(mtg))
        params.movestogo = std::max(0, mtg);
    } else if (token == "depth") {
      int d = SearchConstants::DEFAULT_DEPTH;
      if (parseIntVal(d)) {
        params.depth = std::clamp(d, 1, SearchConstants::MAX_PLY);
        params.hasDepth = true;
      }
    } else if (token == "nodes") {
      parseUint64Val(params.nodes);
    } else if (token == "movetime") {
      int64_t mt = 0;
      if (parseInt64Val(mt)) {
        params.movetime = std::max<int64_t>(1, mt);
        params.hasMovetime = true;
      }
    } else if (token == "mate") {
      int m = 0;
      if (parseIntVal(m) && m > 0)
        params.mate = m;
    } else if (token == "infinite") {
      params.infinite = true;
    } else if (token == "multipv") {
      int mpv = 1;
      if (parseIntVal(mpv)) {
        params.multiPV = std::clamp(mpv, 1, 256);
      }
    } else if (token == "searchmoves") {
      std::string moveToken;
      while (nextToken(moveToken)) {
        if (isGoKeyword(moveToken)) {
          bufferedToken = moveToken;
          hasBufferedToken = true;
          break;
        }
        Move m = parseLegalUciMove(currentBoard_, moveToken);
        if (m.move() != Move::NO_MOVE && m.move() != Move::NULL_MOVE) {
          params.searchMoves.push_back(m);
        }
      }
    } else if (token == "ponder") {
      params.ponder = true;
      // Non-standard extension: support "go ponder <move>" where GUI provides
      // the predicted move inline. If present, validate & apply it to the
      // board.
      std::string ponderMoveStr;
      if (nextToken(ponderMoveStr)) {
        if (!isGoKeyword(ponderMoveStr) && ponderMoveStr.length() >= 4 &&
            ponderMoveStr.length() <= 5 && ponderMoveStr[0] >= 'a' &&
            ponderMoveStr[0] <= 'h') {
          Move pMove = parseLegalUciMove(currentBoard_, ponderMoveStr);
          if (pMove.move() != Move::NO_MOVE &&
              pMove.move() != Move::NULL_MOVE) {
            currentBoard_.makeMove(pMove);
          } else {
            bufferedToken = ponderMoveStr;
            hasBufferedToken = true;
          }
        } else {
          // Not a move, buffer token so the main loop parses it normally
          bufferedToken = ponderMoveStr;
          hasBufferedToken = true;
        }
      }
    }
  }

  // Clear TT if aggression changed or root STM flipped under non-zero
  // aggression (aggression is root-relative), avoiding redundant clears on an
  // empty TT after ucinewgame.
  const bool aggNonZero = std::abs(options_.aggression) > 1e-6f;
  const bool aggChanged =
      std::abs(options_.aggression - lastAggressionValue_) > 1e-6f;
  if (aggNonZero || aggChanged) {
    if (aggChanged || lastAggressionRootColor_ != currentBoard_.sideToMove()) {
      if (ttHasEntries_) {
        tt_.clear();
        ttHasEntries_ = false;
      }
      lastAggressionRootColor_ =
          aggNonZero ? currentBoard_.sideToMove() : Color::NONE;
      lastAggressionValue_ = options_.aggression;
    }
  } else {
    lastAggressionRootColor_ = Color::NONE;
    lastAggressionValue_ = 0.0f;
  }
  ttHasEntries_ = true;

  // Snapshot Chess960 setting for search callbacks
  searchChess960_ = options_.chess960;

  // Reset pondering / infinite waiting state
  {
    std::lock_guard<std::mutex> lk(ponderMutex_);
    pondering_.store(params.ponder, std::memory_order_release);
    infiniteWaiting_.store(params.infinite, std::memory_order_release);
    ponderResultReady_.store(false, std::memory_order_release);
    ponderBoard_ = currentBoard_;
    ponderResultIsBook_ = false;
  }
  ponderMoveRaw_.store(Move::NO_MOVE, std::memory_order_relaxed);

  // Snapshot peak side-to-move clock for smooth game-level TC detection
  {
    const Color stm = currentBoard_.sideToMove();
    const bool hasMyTime = (stm == Color::WHITE) ? params.hasWTime : params.hasBTime;
    const int64_t myClock = (stm == Color::WHITE) ? params.wtime : params.btime;
    if (hasMyTime && myClock > gamePeakTimeMs_) {
      gamePeakTimeMs_ = myClock;
    }
    params.initialTimeMs = gamePeakTimeMs_;
  }

  // Store params for potential ponderhit use
  if (params.ponder) {
    ponderParams_ = params;
  }

  // Track whether this search might run forever without explicit stop.
  const bool unclockedBareGo = !params.hasTime && params.winc <= 0 &&
                               params.binc <= 0 && !params.hasMovetime &&
                               !params.hasDepth && params.nodes == 0 &&
                               params.mate == 0;
  searchMayRunForever_.store(params.infinite || params.ponder ||
                                 unclockedBareGo,
                             std::memory_order_relaxed);

  // Check for book move:
  // - Standard timed/game play (including ponder): probe book so in-book
  //   positions never waste search time/clock.
  // - Skip Chess960, depth/nodes/mate/movetime/infinite/searchmoves.
  // - UCI_AnalyseMode: probe books to emit candidates for book-move
  //   classification, then fall through to normal search for full evaluation.
  const bool allowBookPlay = !params.infinite && !params.hasDepth &&
                             !params.hasMovetime && params.nodes == 0 &&
                             params.mate == 0;
  const bool allowBook = options_.useBook && !options_.chess960 &&
                         params.searchMoves.empty() &&
                         (options_.analyseMode || allowBookPlay);
  if (allowBook) {
    // Stop searching books if we have missed too many times consecutively
    if (options_.analyseMode || consecutiveBookMisses_ < MAX_BOOK_MISSES) {
      chess::Move bookMove = chess::Move::NULL_MOVE;
      std::string bookSource;

      // 1. Probe Primary Book
      if (book_) {
        bookMove = book_->probe(currentBoard_, "Book 1");
        if (bookMove != chess::Move::NULL_MOVE) {
          bookSource = "Book 1";
        }
      }

      // 2. Probe Secondary Book (always in analyseMode to collect all
      // candidates;
      //    otherwise only if Primary missed)
      if ((options_.analyseMode || bookMove == chess::Move::NULL_MOVE) &&
          book2_) {
        chess::Move bookMove2 = book2_->probe(currentBoard_, "Book 2");
        if (bookMove == chess::Move::NULL_MOVE &&
            bookMove2 != chess::Move::NULL_MOVE) {
          bookMove = bookMove2;
          bookSource = "Book 2";
        }
      }

      if (bookMove != chess::Move::NULL_MOVE) {
        consecutiveBookMisses_ = 0; // Reset on hit
        if (!options_.analyseMode && params.multiPV <= 1) {
          // Normal play: only emit a ponder move when the predicted reply
          // leaves the opening book, so we don't ponder in-book positions.
          Move bookPonderMove = Move(Move::NO_MOVE);
          if (options_.ponder) {
            Board afterBook = currentBoard_;
            afterBook.makeMove(bookMove);
            chess::Move candPonder = chess::Move::NULL_MOVE;
            if (book_) {
              candPonder = book_->probeBest(afterBook);
            }
            if (candPonder == chess::Move::NULL_MOVE && book2_) {
              candPonder = book2_->probeBest(afterBook);
            }
            if (candPonder != chess::Move::NULL_MOVE) {
              Board afterPonder = afterBook;
              afterPonder.makeMove(candPonder);
              chess::Move ourNextBook = chess::Move::NULL_MOVE;
              if (book_) {
                ourNextBook = book_->probeBest(afterPonder);
              }
              if (ourNextBook == chess::Move::NULL_MOVE && book2_) {
                ourNextBook = book2_->probeBest(afterPonder);
              }
              if (ourNextBook == chess::Move::NULL_MOVE) {
                bookPonderMove = candPonder;
              }
            }
          }
          if (params.ponder) {
            std::lock_guard<std::mutex> lk(ponderMutex_);
            ponderParams_ = params;
            ponderResultMove_ = bookMove;
            ponderBoard_ = currentBoard_;
            ponderResultIsBook_ = true;
            ponderMoveRaw_.store(bookPonderMove.move(),
                                 std::memory_order_relaxed);
            ponderResultReady_.store(true, std::memory_order_release);
            pondering_.store(true, std::memory_order_release);
            writeLine("info string Book move buffered during ponder (" +
                      bookSource + "): " +
                      chess::uci::moveToSan(currentBoard_, bookMove));
            return;
          }
          writeLine("info string Book move found in " + bookSource + ": " +
                    chess::uci::moveToSan(currentBoard_, bookMove));
          sendBestMove(bookMove, bookPonderMove);
          return;
        }
        // In analyse mode: probe() already printed candidates.
        // Fall through to the normal search for proper evaluation.
      } else {
        // Both books missed
        if (!options_.analyseMode && !params.ponder) {
          consecutiveBookMisses_++;
          if (consecutiveBookMisses_ >= MAX_BOOK_MISSES) {
            writeLine("info string Book moves exhausted. Stopping book "
                      "probing for this game.");
          }
        }
      }
    }
  }

  // Check if engine is ready
  bool hasEvaluators = !evaluators_.empty();
  if (options_.useSimpleEval) {
    hasEvaluators = !evalCtxs_.empty();
  }

  if (!hasEvaluators ||
      evalCtxs_.size() < static_cast<size_t>(options_.numThreads)) {
    std::cerr << "Engine not ready - model not loaded or thread count mismatch"
              << std::endl;
    writeLine("bestmove 0000");
    return;
  }

  // Snapshot baselines so all reported metrics are per-search deltas.
  searchBaseFullRebuilds_ = 0;
  for (const auto &ctx : evalCtxs_) {
    if (ctx) {
      searchBaseFullRebuilds_ += ctx->getFullRebuilds();
    }
  }
  searchBaseTbHits_ = 0;
  searchBaseTtHits_ = 0;

  // Prepare Workers
  if (options_.useMCTS) {
    // MCTS doesn't use SearchSharedData counters; avoid leaking stale values
    // from previous Negamax searches.
    searchData_.reset();

    // MCTS remains single-threaded for now as its parallelization logic differs
    // Use first context
    auto mcts = std::make_unique<MCTS>(*evalCtxs_[0]);
    mcts->setMoveOverheadMs(options_.moveOverheadMs);
    // Capture board BY VALUE at search start to avoid race condition
    Board searchBoard = currentBoard_;
    mcts->setInfoCallback(
        [this, searchBoard](int d, int s, uint64_t n, uint64_t nps,
                            const std::vector<Move> &pv, int multiPVIndex) {
          sendInfo(d, s, n, nps, pv, searchBoard, multiPVIndex);
          // Store the ponder move (2nd move in PV) for later
          if (multiPVIndex <= 1) {
            if (pv.size() >= 2) {
              ponderMoveRaw_.store(pv[1].move(), std::memory_order_relaxed);
            } else {
              ponderMoveRaw_.store(Move::NO_MOVE, std::memory_order_relaxed);
            }
          }
        });
    searcher_ = std::move(mcts);

    // Start MCTS search
    searchRunning_ = true;
    // Capture searchBoard to avoid race condition with position commands
    searchThread_ = EngineThread([this, params, searchBoard]() {
      Board board = searchBoard;
      Move bestMove = searcher_->startSearch(board, params);
      bool outputNow = false;
      {
        std::lock_guard<std::mutex> lk(ponderMutex_);
        if (pondering_.load(std::memory_order_acquire) ||
            infiniteWaiting_.load(std::memory_order_acquire)) {
          ponderResultMove_ = bestMove;
          ponderResultIsBook_ = false;
          ponderResultReady_.store(true, std::memory_order_release);
        } else {
          outputNow = true;
        }
      }
      if (outputNow) {
        const Move validPonder = resolvePonderMove(
            searchBoard, bestMove,
            Move(ponderMoveRaw_.load(std::memory_order_relaxed)));
        sendBestMove(bestMove, validPonder);
      }
      searchMayRunForever_.store(false, std::memory_order_relaxed);
      searchRunning_ = false;
    });

  } else {
    // --- Negamax (Lazy SMP) ---
    searcher_.reset();

    // 1. Create Shared Data
    auto searchShared = std::make_shared<SearchSharedData>();
    searchData_ = searchShared; // Store for handlePonderHit() access
    searchShared->isPonder.store(params.ponder, std::memory_order_release);
    // Set tuning params
    searchShared->syzygyProbeDepth = options_.syzygyProbeDepth;
    searchShared->moveOverheadMs = options_.moveOverheadMs;
    searchShared->config = options_.searchConfig;

    searchBaseTbHits_ = searchShared->tbHits.load(std::memory_order_relaxed);
    searchBaseTtHits_ = searchShared->ttHits.load(std::memory_order_relaxed);

    // LAZY SMP: Store thread count for helper coordination
    searchShared->numThreads = options_.numThreads;

    // Tree Export Shared Config
    searchShared->exportTree = options_.exportTree;
    searchShared->exportTreeDepth = options_.exportTreeDepth;
    searchShared->vizTree.clear(); // Clear previous tree
    if (options_.exportTree) {
      // approximate allocation for depth 4 branching factor ~30
      searchShared->vizTree.reserve(options_.exportTreeDepth * 50000);
    }

    // 2. Ensure persistent Negamax workers exist and share current
    // SearchSharedData
    if (!mainSearcher_) {
      mainSearcher_ = std::make_unique<Negamax>(
          *evalCtxs_[0], tt_, searchShared, true, 0);
    } else {
      mainSearcher_->setSharedData(searchShared);
    }
    searchShared->initialEvalCp = mainSearcher_->lastEvalCp();

    const size_t desiredHelpers =
        options_.numThreads > 1
            ? std::min(static_cast<size_t>(options_.numThreads - 1),
                       evalCtxs_.size() > 0 ? evalCtxs_.size() - 1 : 0)
            : 0;
    if (helperSearchers_.size() != desiredHelpers) {
      helperSearchers_.clear();
      helperSearchers_.reserve(desiredHelpers);
      for (size_t i = 0; i < desiredHelpers; ++i) {
        helperSearchers_.push_back(std::make_unique<Negamax>(
            *evalCtxs_[i + 1], tt_, searchShared, false,
            static_cast<int>(i + 1)));
      }
    } else {
      for (auto &helper : helperSearchers_) {
        helper->setSharedData(searchShared);
      }
    }

    // Capture board BY VALUE at search start to avoid race condition
    Board searchBoard = currentBoard_;
    mainSearcher_->setInfoCallback(
        [this, searchBoard](int d, int s, uint64_t n, uint64_t nps,
                            const std::vector<Move> &pv, int multiPVIndex) {
          sendInfo(d, s, n, nps, pv, searchBoard, multiPVIndex);
          // Store the ponder move (2nd move in PV) for later
          if (multiPVIndex <= 1) {
            if (pv.size() >= 2) {
              ponderMoveRaw_.store(pv[1].move(), std::memory_order_relaxed);
            } else {
              ponderMoveRaw_.store(Move::NO_MOVE, std::memory_order_relaxed);
            }
          }
        });

    Negamax *mainWorkerPtr = mainSearcher_.get();
    std::vector<Negamax *> helperPtrs;
    helperPtrs.reserve(helperSearchers_.size());
    for (auto &h : helperSearchers_) {
      helperPtrs.push_back(h.get());
    }
    ensureHelperPool(helperPtrs.size());

    // 3. Start Search Thread
    searchRunning_ = true;

    // NOTE: We do NOT move contexts or searchers. They stay in UciProtocol so
    // history tables, continuation histories, and correction histories persist
    // and decay across moves within a game.
    searchThread_ = EngineThread([this, params,
                                  helperPtrs = std::move(helperPtrs),
                                  searchShared, mainWorkerPtr,
                                  searchBoard]() mutable {
      Board board = searchBoard;

      // Initialize shared search state, time allocation, TT age, and root
      // terminal/tablebase checks on the main worker BEFORE launching helpers.
      Move immediateMove = Move(Move::NO_MOVE);
      const bool doneEarly =
          mainWorkerPtr->prepareSearch(board, params, immediateMove);

      Move bestMove = immediateMove;
      const bool launchedHelpers = (!doneEarly && !helperPtrs.empty());
      if (!doneEarly) {
        if (launchedHelpers) {
          for (Negamax *h : helperPtrs) {
            if (h) {
              h->clearRootResult();
            }
          }
          {
            std::lock_guard<std::mutex> lk(helperPoolMutex_);
            helperJobBoard_ = board;
            helperJobParams_ = params;
            if (!mainWorkerPtr->activeSearchMoves().empty()) {
              helperJobParams_.searchMoves = mainWorkerPtr->activeSearchMoves();
            }
            helperJobWorkers_ = helperPtrs;
            helperActiveCount_ = helperPtrs.size();
            ++helperGeneration_;
          }
          helperWakeCv_.notify_all();
        }

        // Run Main Search
        bestMove = mainWorkerPtr->startSearch(board, params);
      }

      // Ensure helpers terminate once main result is known.
      searchShared->stop.store(true, std::memory_order_relaxed);

      // Wait for persistent helpers BEFORE emitting bestmove so subsequent UCI
      // commands (like setoption Hash) never race with lingering helpers.
      if (launchedHelpers) {
        std::unique_lock<std::mutex> lk(helperPoolMutex_);
        helperDoneCv_.wait(lk, [&]() { return helperActiveCount_ == 0; });
      }

      // Lazy SMP best-thread root move voting across completed iterations
      if (launchedHelpers && !doneEarly && params.multiPV <= 1 &&
          !params.hasDepth && !searchShared->exportTree) {
        Negamax *winner = selectBestSmpWorker(mainWorkerPtr, helperPtrs);
        if (winner && winner != mainWorkerPtr) {
          const auto &wRes = winner->completedRootResult();
          if (wRes.bestMove != Move(Move::NO_MOVE) &&
              Negamax::isLegalMove(searchBoard, wRes.bestMove,
                                   searchBoard.inCheck())) {
            bestMove = wRes.bestMove;
            ponderMoveRaw_.store(wRes.pv.size() >= 2 ? wRes.pv[1].move()
                                                     : Move::NO_MOVE,
                                 std::memory_order_relaxed);
            if (std::abs(wRes.score) < SearchConstants::TB_WIN_IN_MAX) {
              mainWorkerPtr->setLastEvalCp(static_cast<float>(wRes.score));
            }
            int64_t startNs =
                searchShared->searchStartTimeNs.load(std::memory_order_acquire);
            if (startNs <= 0) {
              startNs =
                  searchShared->startTimeNs.load(std::memory_order_acquire);
            }
            const int64_t elapsed = elapsedSinceNs(startNs);
            const uint64_t totalNodes =
                searchShared->totalNodes.load(std::memory_order_relaxed);
            const uint64_t nps =
                elapsed > 0
                    ? (totalNodes * 1000ULL) / static_cast<uint64_t>(elapsed)
                    : 0ULL;
            sendInfo(wRes.completedDepth, wRes.score, totalNodes, nps, wRes.pv,
                     searchBoard, 0);
          }
        }
      }

      // --- Export Tree Data ---
      if (searchShared->exportTree && !searchShared->vizTree.empty()) {
        // Helper to convert PruneReason to string
        auto pruneReasonToStr =
            [](SearchSharedData::PruneReason r) -> const char * {
          using PR = SearchSharedData::PruneReason;
          switch (r) {
          case PR::NONE:
            return "none";
          case PR::LMP:
            return "lmp";
          case PR::FUTILITY:
            return "futility";
          case PR::SEE:
            return "see";
          case PR::DRAW:
            return "draw";
          case PR::RAZOR:
            return "razor";
          case PR::REVERSE_FUTILITY:
            return "rfp";
          case PR::NULL_MOVE:
            return "null";
          case PR::INTERNAL:
            return "internal";
          case PR::LAZY_EVAL:
            return "lazy";
          case PR::TB_CUTOFF:
            return "tb";
          case PR::TT_CUTOFF:
            return "tt";
          case PR::BETA_CUTOFF:
            return "beta";
          case PR::DEPTH_LIMIT:
            return "depth";
          case PR::SINGULAR_SKIP:
            return "singular";
          default:
            return "unknown";
          }
        };

        std::stringstream ss;
        ss << "info string json_tree [";
        bool first = true;
        for (const auto &node : searchShared->vizTree) {
          if (!first)
            ss << ",";
          first = false;
          ss << "{\"p\":\"" << node.parentHash << "\",\"c\":\""
             << node.childHash << "\",\"m\":\"" << node.move << "\""
             << ",\"se\":" << node.staticEval << ",\"ss\":" << node.searchScore
             << ",\"d\":" << node.depth << ",\"ply\":" << node.ply
             << ",\"ord\":" << node.moveOrder << ",\"n\":" << node.subtreeNodes
             << ",\"pv\":" << (node.isPV ? "true" : "false") << ",\"pr\":\""
             << pruneReasonToStr(node.pruneReason) << "\""
             << "}";
        }
        ss << "]";
        writeLine(ss.str());
      }

      // Output Result
      bool outputNow = false;
      {
        std::lock_guard<std::mutex> lk(ponderMutex_);
        if (searchShared->isPonder.load(std::memory_order_acquire) ||
            infiniteWaiting_.load(std::memory_order_acquire)) {
          ponderResultMove_ = bestMove;
          ponderResultIsBook_ = false;
          ponderResultReady_.store(true, std::memory_order_release);
        } else {
          outputNow = true;
        }
      }

      if (outputNow) {
        const Move validPonder = resolvePonderMove(
            searchBoard, bestMove,
            Move(ponderMoveRaw_.load(std::memory_order_relaxed)));
        sendBestMove(bestMove, validPonder);
      }

      searchMayRunForever_.store(false, std::memory_order_relaxed);
      searchRunning_ = false;
    });
  }
}

void UciProtocol::handlePonderHit() {
  if (!pondering_.load(std::memory_order_acquire)) {
    return;
  }

  // Precompute time allocation outside ponderMutex_
  const Color ponderSide = currentBoard_.sideToMove();
  const bool hasMyTimeParam =
      (ponderSide == Color::WHITE)
          ? (ponderParams_.hasWTime || ponderParams_.winc > 0)
          : (ponderParams_.hasBTime || ponderParams_.binc > 0);
  const bool hasTimeParams =
      (hasMyTimeParam || ponderParams_.hasMovetime || ponderParams_.movetime > 0);
  const bool hasBoundedTarget =
      (ponderParams_.hasDepth || ponderParams_.nodes > 0 ||
       ponderParams_.mate > 0);
  TimeManager::TimeAllocation allocation{};
  int64_t emergencyHardLimit = 0;
  int64_t ponderElapsedMs = 0;
  int64_t preCreditSoftLimit = 0;

  if (hasTimeParams) {
    TimeManager timeManager;
    timeManager.setMoveOverheadMs(options_.moveOverheadMs);
    const float mat = currentBoard_.pieces(PieceType::QUEEN).count() * 4.0f +
                      currentBoard_.pieces(PieceType::ROOK).count() * 2.0f +
                      currentBoard_.pieces(PieceType::BISHOP).count() * 1.0f +
                      currentBoard_.pieces(PieceType::KNIGHT).count() * 1.0f +
                      currentBoard_.pieces(PieceType::PAWN).count() * 0.2f;
    const float phase = 1.0f - std::clamp(mat / 27.2f, 0.0f, 1.0f);
    float evalCp = searchData_ ? searchData_->initialEvalCp : 0.0f;
    if (searchData_ &&
        searchData_->mainThreadDepth.load(std::memory_order_acquire) > 0) {
      const int liveScore =
          searchData_->mainThreadScore.load(std::memory_order_relaxed);
      evalCp = static_cast<float>(std::clamp(liveScore, -2000, 2000));
    }
    int moveNumber = currentBoard_.fullMoveNumber();
    Color side = currentBoard_.sideToMove();

    const int64_t nowNs = steadyNowNs();
    const int64_t ponderStartNs =
        searchData_ ? searchData_->startTimeNs.load(std::memory_order_acquire)
                    : 0;
    ponderElapsedMs = (ponderStartNs > 0 && nowNs > ponderStartNs)
                          ? (nowNs - ponderStartNs) / 1000000LL
                          : 0LL;

    SearchParams timedParams = ponderParams_;
    timedParams.ponder = false;
    timedParams.infinite = false;
    timedParams.ponderEnabled = true;
    // Decrement opponent's pre-think clock by how long they actually thought
    if (side == Color::WHITE && timedParams.hasBTime) {
      timedParams.btime =
          std::max<int64_t>(0, timedParams.btime - ponderElapsedMs);
    } else if (side == Color::BLACK && timedParams.hasWTime) {
      timedParams.wtime =
          std::max<int64_t>(0, timedParams.wtime - ponderElapsedMs);
    }

    allocation =
        timeManager.calculate(timedParams, side, phase, evalCp, moveNumber);
    preCreditSoftLimit = allocation.softLimit;
    emergencyHardLimit = allocation.emergencyHardLimit;

    if (!ponderParams_.hasMovetime && ponderParams_.movetime <= 0) {
      int64_t myTime =
          (side == Color::WHITE) ? ponderParams_.wtime : ponderParams_.btime;
      const bool hasMyTime = (side == Color::WHITE) ? ponderParams_.hasWTime
                                                    : ponderParams_.hasBTime;
      int64_t availableTime =
          hasMyTime ? std::max<int64_t>(1, myTime - options_.moveOverheadMs)
                    : std::max<int64_t>(1, allocation.hardLimit);
      const int64_t ponderCreditMs = (ponderElapsedMs * 3) / 4;
      const int64_t minSoft =
          std::min<int64_t>({10LL, allocation.softLimit, availableTime});
      const int64_t minHard =
          std::min<int64_t>({50LL, allocation.hardLimit, availableTime});
      const bool inFailLow =
          searchData_ &&
          searchData_->mainRootFailLow.load(std::memory_order_acquire);
      allocation.softLimit = std::clamp(allocation.softLimit - ponderCreditMs,
                                        minSoft, availableTime);
      if (!inFailLow) {
        allocation.hardLimit =
            std::clamp(std::max({allocation.hardLimit - ponderCreditMs,
                                 allocation.softLimit, minHard}),
                       allocation.softLimit, availableTime);
        emergencyHardLimit = std::clamp(
            std::max(allocation.hardLimit, emergencyHardLimit - ponderCreditMs),
            allocation.hardLimit, availableTime);
      } else {
        // Preserve full hard and emergency limits when resolving an active
        // root fail-low instead of clipping down to minHard.
        allocation.hardLimit =
            std::clamp(std::max(allocation.hardLimit, allocation.softLimit),
                       allocation.softLimit, availableTime);
        emergencyHardLimit =
            std::clamp(std::max(allocation.hardLimit, emergencyHardLimit),
                       allocation.hardLimit, availableTime);
      }

      if (!ponderParams_.infinite && !ponderParams_.hasDepth &&
          ponderParams_.nodes == 0 && ponderParams_.multiPV <= 1 && hasMyTime &&
          myTime > 0) {
        Movelist legalMoves;
        MoveGen::generateLegalMoves(legalMoves, currentBoard_);
        if (legalMoves.size() == 1) {
          allocation.softLimit = std::min<int64_t>(allocation.softLimit, 50);
          allocation.hardLimit = std::min<int64_t>(allocation.hardLimit, 150);
          emergencyHardLimit = allocation.hardLimit;
          preCreditSoftLimit =
              std::min<int64_t>(preCreditSoftLimit, allocation.softLimit);
        }
      }
    } else {
      emergencyHardLimit = allocation.hardLimit;
    }
  }

  bool emitSaved = false;
  Move savedMove = Move(Move::NO_MOVE);
  Board savedBoard{};
  bool savedIsBook = false;
  bool needStop = false;
  bool convertedToTimed = false;

  {
    std::lock_guard<std::mutex> lk(ponderMutex_);
    pondering_.store(false, std::memory_order_release);
    searchMayRunForever_.store(false, std::memory_order_relaxed);

    if (ponderResultReady_.load(std::memory_order_acquire)) {
      savedMove = ponderResultMove_;
      savedBoard = ponderBoard_;
      savedIsBook = ponderResultIsBook_;
      ponderResultReady_.store(false, std::memory_order_release);
      if (searchData_) {
        searchData_->isPonder.store(false, std::memory_order_release);
      }
      emitSaved = true;
    } else if (hasTimeParams && searchData_ && !ponderParams_.hasMovetime &&
               ponderParams_.movetime <= 0 &&
               ponderParams_.multiPV <= 1 && preCreditSoftLimit > 0 &&
               ponderElapsedMs >= preCreditSoftLimit &&
               searchData_->mainThreadDepth.load(std::memory_order_acquire) >=
                   10 &&
               searchData_->mainStableIters.load(std::memory_order_relaxed) >=
                   3 &&
               !searchData_->mainRootFailLow.load(std::memory_order_relaxed)) {
      searchData_->isPonder.store(false, std::memory_order_release);
      needStop = true;
    } else if (hasTimeParams && searchData_) {
      // Publish all supporting fields BEFORE hardLimit and clear isPonder
      // LAST, with release ordering so search threads never pair tight limits
      // with stale startTimeNs / 0 emergencyHardLimit / stale isFixedMoveTime.
      searchData_->startTimeNs.store(steadyNowNs(), std::memory_order_release);
      searchData_->softLimit.store(allocation.softLimit,
                                   std::memory_order_release);
      searchData_->emergencyHardLimit.store(emergencyHardLimit,
                                            std::memory_order_release);
      searchData_->isFixedMoveTime.store(allocation.isFixedMoveTime,
                                         std::memory_order_release);
      searchData_->longGameFactor.store(allocation.longGameFactor,
                                        std::memory_order_release);
      searchData_->hardLimit.store(allocation.hardLimit,
                                   std::memory_order_release);
      searchData_->isPonder.store(false, std::memory_order_release);
      convertedToTimed = true;
    } else if (hasBoundedTarget) {
      // Bounded ponder (go ponder depth/nodes/mate) without clock/movetime:
      // clear ponder flags and allow search to finish its bounded target
      // cleanly instead of aborting early.
      if (searchData_) {
        searchData_->isPonder.store(false, std::memory_order_release);
      } else if (searcher_) {
        needStop = true;
      }
    } else {
      if (searchData_) {
        searchData_->isPonder.store(false, std::memory_order_release);
      }
      needStop = true;
    }
  }

  if (emitSaved) {
    if (!savedIsBook && searchData_ && mainSearcher_ &&
        searchData_->mainThreadDepth.load(std::memory_order_acquire) > 0) {
      const int liveScore =
          searchData_->mainThreadScore.load(std::memory_order_relaxed);
      if (std::abs(liveScore) < SearchConstants::TB_WIN_IN_MAX) {
        mainSearcher_->setLastEvalCp(static_cast<float>(liveScore));
      }
    }
    const Move rawPonder(ponderMoveRaw_.load(std::memory_order_relaxed));
    const Move finalPonder =
        savedIsBook ? rawPonder
                    : resolvePonderMove(savedBoard, savedMove, rawPonder);
    sendBestMove(savedMove, finalPonder);
    return;
  }

  if (needStop) {
    if (searcher_) {
      searcher_->stop();
    }
    if (mainSearcher_) {
      mainSearcher_->stop();
    }
    return;
  }

  if (convertedToTimed) {
    std::ostringstream ss;
    ss << "info string ponderhit: time soft=" << allocation.softLimit
       << "ms hard=" << allocation.hardLimit
       << "ms failLowHard=" << emergencyHardLimit << "ms";
    writeLine(ss.str());
  }
}

void UciProtocol::handleStop() {
  {
    std::lock_guard<std::mutex> lk(ponderMutex_);
    pondering_.store(false, std::memory_order_release);
    infiniteWaiting_.store(false, std::memory_order_release);
    if (searchData_) {
      searchData_->isPonder.store(false, std::memory_order_release);
    }
  }
  if (searcher_) {
    searcher_->stop();
  }
  if (mainSearcher_) {
    mainSearcher_->stop();
  }
  if (searchThread_.joinable()) {
    searchThread_.join();
  }

  // If a search was pondering and finished before stop cleared isPonder,
  // ensure bestmove is sent as required by UCI specification.
  bool emitSaved = false;
  Move savedMove = Move(Move::NO_MOVE);
  Board savedBoard{};
  bool savedIsBook = false;
  {
    std::lock_guard<std::mutex> lk(ponderMutex_);
    if (ponderResultReady_.load(std::memory_order_acquire)) {
      savedMove = ponderResultMove_;
      savedBoard = ponderBoard_;
      savedIsBook = ponderResultIsBook_;
      ponderResultReady_.store(false, std::memory_order_release);
      emitSaved = true;
    }
  }
  if (emitSaved) {
    const Move rawPonder(ponderMoveRaw_.load(std::memory_order_relaxed));
    const Move finalPonder =
        savedIsBook ? rawPonder
                    : resolvePonderMove(savedBoard, savedMove, rawPonder);
    sendBestMove(savedMove, finalPonder);
  }

  searchMayRunForever_.store(false, std::memory_order_relaxed);
}

void UciProtocol::handleQuit() { handleStop(); }

void UciProtocol::initializeEngine() {
  stopSearchIfRunning();
  stopHelperPool();
  mainSearcher_.reset();
  helperSearchers_.clear();
  evaluators_.clear();
  evalCtxs_.clear();

  try {
    std::cout << "info string Initializing engine with " << options_.numThreads
              << " threads..." << std::endl;

    if (options_.useSimpleEval) {
      // Simple eval: one Evaluator with individual contexts
      std::cout
          << "info string Initializing Simple Evaluation (Hand-Crafted)..."
          << std::endl;
      for (int i = 0; i < options_.numThreads; ++i) {
        evalCtxs_.push_back(std::make_unique<SimpleEvalContext>());
      }
      // Note: evaluators_ list remains empty for SimpleEval.
    } else {
      // Neural eval: per-thread EvalContexts (no batching - simpler & faster)
      if (options_.modelPath.empty()) {
        std::cerr << "Error: Model path required for Neural evaluation"
                  << std::endl;
        return;
      }

      // Keep EvalThreads behavior for compatibility with existing UCI configs.
      // Native cache backend does not spawn separate evaluator worker pools.

      int evalThreadsPerInstance;
      if (options_.evalThreads == 0) {
        // Auto mode: smart allocation based on search threads
        int availableCores = std::thread::hardware_concurrency();
        if (availableCores <= 0)
          availableCores = 4;

        // Reserve cores for search threads, use remainder for eval
        int remainingCores = std::max(1, availableCores - options_.numThreads);

        if (options_.numThreads == 1) {
          evalThreadsPerInstance = std::min(4, remainingCores);
        } else if (options_.numThreads <= 2) {
          evalThreadsPerInstance = std::min(3, remainingCores);
        } else if (options_.numThreads <= 4) {
          evalThreadsPerInstance = std::min(2, remainingCores);
        } else {
          evalThreadsPerInstance = 1;
        }

        evalThreadsPerInstance = std::max(1, evalThreadsPerInstance);
      } else {
        evalThreadsPerInstance = options_.evalThreads;
      }

      auto sharedEvaluator = std::make_unique<Evaluator>(
          options_.modelPath, evalThreadsPerInstance);

      std::cout << "info string Using native incremental MoE cache backend"
                << std::endl;
      std::cout << "info string Lazy SMP (native cache): "
                << options_.numThreads << " search threads total" << std::endl;

      // Create lightweight contexts from shared evaluator
      for (int i = 0; i < options_.numThreads; ++i) {
        auto ctx = sharedEvaluator->createThreadContext();
        evalCtxs_.push_back(std::move(ctx));
      }

      // Keep evaluator alive (owns shared model weights)
      evaluators_.push_back(std::move(sharedEvaluator));

      std::cout << "info string Created " << options_.numThreads
                << " native incremental eval contexts" << std::endl;
    }

    std::cout << "info string Engine initialized with " << evalCtxs_.size()
              << " evaluation contexts" << std::endl;

    updateEvalContexts();

  } catch (const std::exception &e) {
    std::cerr << "Failed to initialize engine: " << e.what() << std::endl;
    mainSearcher_.reset();
    helperSearchers_.clear();
    evaluators_.clear();
    evalCtxs_.clear();
  }
}

// Helper to format score (cp or mate)
std::string UciProtocol::formatScore(int score) {
  using namespace SearchConstants;

  // Real checkmate found by search
  if (score >= MATE_IN_MAX) {
    int movesToMate = std::max(1, (MATE_SCORE - score + 1) / 2);
    return "mate " + std::to_string(movesToMate);
  } else if (score <= -MATE_IN_MAX) {
    int movesToMate = (MATE_SCORE + score + 1) / 2;
    if (movesToMate <= 0) {
      return "mate 0";
    }
    return "mate -" + std::to_string(movesToMate);
  }
  // Tablebase win/loss (report as high centipawn score per UCI convention)
  else if (score >= TB_WIN_IN_MAX) {
    int dtz = std::max(0, TB_WIN_SCORE - score);
    return "cp " + std::to_string(20000 - dtz);
  } else if (score <= -TB_WIN_IN_MAX) {
    int dtz = std::max(0, TB_WIN_SCORE + score);
    return "cp " + std::to_string(-20000 + dtz);
  } else {
    // Regular centipawn score
    return "cp " + std::to_string(score);
  }
}

void UciProtocol::sendInfo(int depth, int score, uint64_t nodes, uint64_t nps,
                           const std::vector<Move> &pv, const Board &board,
                           int multiPVIndex) {
  (void)board;

  int seldepth = 0;
  uint64_t tbHits = 0;
  uint64_t ttHits = 0;
  int64_t elapsedMs = 0;

  if (searchData_) {
    seldepth = searchData_->selDepth.load(std::memory_order_relaxed);
    const uint64_t tbHitsTotal =
        searchData_->tbHits.load(std::memory_order_relaxed);
    const uint64_t ttHitsTotal =
        searchData_->ttHits.load(std::memory_order_relaxed);
    tbHits =
        tbHitsTotal >= searchBaseTbHits_ ? tbHitsTotal - searchBaseTbHits_ : 0;
    ttHits =
        ttHitsTotal >= searchBaseTtHits_ ? ttHitsTotal - searchBaseTtHits_ : 0;
    int64_t startNs =
        searchData_->searchStartTimeNs.load(std::memory_order_acquire);
    if (startNs <= 0) {
      startNs = searchData_->startTimeNs.load(std::memory_order_acquire);
    }
    elapsedMs = elapsedSinceNs(startNs);
  }

  uint64_t fullRebuildsTotal = 0;
  for (const auto &ctx : evalCtxs_) {
    if (ctx) {
      fullRebuildsTotal += ctx->getFullRebuilds();
    }
  }
  const uint64_t fullRebuilds =
      fullRebuildsTotal >= searchBaseFullRebuilds_
          ? fullRebuildsTotal - searchBaseFullRebuilds_
          : 0;

  std::ostringstream ss;
  ss << "info depth " << depth << " seldepth " << seldepth;
  if (multiPVIndex >= 1) {
    ss << " multipv " << multiPVIndex;
  }
  ss << " score " << formatScore(score) << " nodes " << nodes << " nps " << nps
     << " hashfull " << tt_.hashfull() << " tbhits " << tbHits << " time "
     << elapsedMs;

  if (!pv.empty()) {
    ss << " pv";
    for (const Move &move : pv) {
      ss << " " << chess::uci::moveToUci(move, searchChess960_);
    }
  }

  if (multiPVIndex <= 1 && depth > 0) {
    ss << "\ninfo string tt_hits " << ttHits << " full_rebuilds "
       << fullRebuilds;
  }
  writeLine(ss.str());
}

void UciProtocol::sendBestMove(Move move, Move ponderMove) {
  if (move.move() == Move::NO_MOVE || move.move() == Move::NULL_MOVE) {
    writeLine("bestmove 0000");
    return;
  }

  std::ostringstream ss;
  ss << "bestmove " << chess::uci::moveToUci(move, searchChess960_);

  if (ponderMove.move() != Move::NO_MOVE &&
      ponderMove.move() != Move::NULL_MOVE) {
    try {
      ss << " ponder " << chess::uci::moveToUci(ponderMove, searchChess960_);
    } catch (const std::exception &) {
      // Ignore malformed ponder move; bestmove itself is authoritative.
    }
  }
  writeLine(ss.str());
}

void UciProtocol::saveTTSnapshotForMove(const std::string &moveUci) {
  if (!options_.autoSaveTTSnapshots)
    return;

  std::error_code ec;
  std::filesystem::create_directories(options_.ttSnapshotDir, ec);
  if (ec) {
    writeLine("info string TT snapshot mkdir failed for " +
              options_.ttSnapshotDir + ": " + ec.message());
    return;
  }

  const uint64_t snapshotId = ++ttSnapshotCounter_;
  const uint64_t hash = currentBoard_.hash();
  std::ostringstream hexHash;
  hexHash << std::hex << std::setw(16) << std::setfill('0') << hash;

  const std::string side =
      currentBoard_.sideToMove() == Color::WHITE ? "w" : "b";
  std::ostringstream filename;
  filename << "tt_" << std::setw(6) << std::setfill('0') << snapshotId << "_fm"
           << currentBoard_.fullMoveNumber() << "_" << side << "_"
           << sanitizeForFilename(moveUci) << "_" << hexHash.str() << ".bin";

  const std::filesystem::path outPath =
      std::filesystem::path(options_.ttSnapshotDir) / filename.str();
  if (tt_.saveFullToFile(outPath.string())) {
    writeLine("info string TT snapshot saved: " + outPath.string());
  } else {
    writeLine("info string TT snapshot save failed: " + outPath.string());
  }
}

std::string UciProtocol::sanitizeForFilename(const std::string &value) {
  std::string out;
  out.reserve(value.size());
  for (char c : value) {
    const unsigned char uc = static_cast<unsigned char>(c);
    if (std::isalnum(uc) || c == '_' || c == '-') {
      out.push_back(c);
    } else {
      out.push_back('_');
    }
  }
  return out.empty() ? "move" : out;
}

void UciProtocol::handleEval() {
  stopSearchIfRunning();

  // Initialize if needed
  bool needsInit =
      options_.useSimpleEval ? evalCtxs_.empty() : evaluators_.empty();
  if (needsInit) {
    initializeEngine();
  }

  if (evalCtxs_.empty()) {
    writeLine("info string Engine not ready");
    return;
  }

  // Use first context (main thread)
  evalCtxs_[0]->setRootColor(currentBoard_.sideToMove());
  auto wdl = evalCtxs_[0]->evaluateWDL(currentBoard_);

  std::ostringstream ss;
  ss << "wdl " << std::fixed << std::setprecision(4) << wdl.win << " "
     << wdl.draw << " " << wdl.loss;
  writeLine(ss.str());
}

void UciProtocol::resizeHash(size_t mb) {
  stopSearchIfRunning();
  tt_.resize(mb);
}

void UciProtocol::clearHash() {
  stopSearchIfRunning();
  tt_.clear();
}

void UciProtocol::updateThreads(int numThreads) {
  stopSearchIfRunning();
  stopHelperPool();
  tt_.setNumThreads(numThreads);
  mainSearcher_.reset();
  helperSearchers_.clear();
  evaluators_.clear();
  evalCtxs_.clear();
}

void UciProtocol::reinitEngine() {
  stopSearchIfRunning();
  stopHelperPool();
  mainSearcher_.reset();
  helperSearchers_.clear();
  evaluators_.clear();
  evalCtxs_.clear();
  initializeEngine();
}

void UciProtocol::updateEvalContexts() {
  stopSearchIfRunning();
  for (auto &ctx : evalCtxs_) {
    ctx->setAggression(options_.aggression);
    ctx->setEvalScale(options_.evalScaleBase, options_.evalScaleWeight);
    ctx->setEvalNormalization(options_.enableEvalNormalization);
    ctx->setIncrementalRebuildInterval(options_.nativeRebuildEveryNEvals);
    ctx->setUseHybridFP16(options_.useHybridFP16);
  }
}

void UciProtocol::updateNativePrecision() {
  stopSearchIfRunning();
  for (auto &ctx : evalCtxs_) {
    ctx->setUseHybridFP16(options_.useHybridFP16);
  }
  tt_.clear();
}

void UciProtocol::initTablebase() {
  stopSearchIfRunning();
  if (!options_.tbPath.empty() && options_.tbPath != "<empty>") {
    Tablebase::init(options_.tbPath);
  } else {
    Tablebase::free();
  }
}

void UciProtocol::loadBooks() {
  stopSearchIfRunning();
  if (!options_.bookPath.empty()) {
    book_ = std::make_unique<PolyglotBook>(options_.bookPath);
    if (book_)
      book_->load();
  } else {
    book_.reset();
  }

  if (!options_.bookPath2.empty()) {
    book2_ = std::make_unique<PolyglotBook>(options_.bookPath2);
    if (book2_)
      book2_->load();
  } else {
    book2_.reset();
  }
}

void UciProtocol::setTTDisabled(bool disable) {
  stopSearchIfRunning();
  tt_.setDisabled(disable);
}
