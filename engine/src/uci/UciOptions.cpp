/**
 * @file UciOptions.cpp
 * @brief UCI Options configuration manager.
 *
 * Parses, validates, and stores runtime configurable options exposed by the
 * engine over the Universal Chess Interface protocol (e.g. Hash size, Threads,
 * Hash table usage).
 * @ingroup engine
 */
#include "UciOptions.h"
#include "../Types.h"
#include "../eval/MoECacheModel.hpp"
#include "UCI.h"
#include <algorithm>
#include <cctype>
#include <iostream>
#include <sstream>

#ifdef __EMSCRIPTEN__
constexpr int kMaxSearchThreads = 7;
constexpr long long kMaxHashMB = 512;
#else
constexpr int kMaxSearchThreads = 128;
constexpr long long kMaxHashMB = 4096;
#endif

void UciOptions::printOptions() const {
  // Caller (UciProtocol::handleUci) already holds uciStdoutMutex().
  std::cout << "option name Hash type spin default 128 min 1 max " << kMaxHashMB
            << "\n";
  std::cout << "option name Clear Hash type button\n";
  std::cout << "option name Threads type spin default 1 min 1 max "
            << kMaxSearchThreads << "\n";
  std::cout << "option name MultiPV type spin default 1 min 1 max 256\n";
  std::cout << "option name Ponder type check default false\n";
  std::cout
      << "option name Move Overhead type spin default 20 min 0 max 5000\n";
  std::cout << "option name UCI_AnalyseMode type check default false\n";
  std::cout << "option name EvalThreads type spin default " << evalThreads
            << " min 0 max 128\n";
  std::cout << "option name ModelPath type string default " << modelPath
            << "\n";
  std::cout << "option name SearchType type combo default Negamax var Negamax "
               "var MCTS\n";
  std::cout << "option name EvalType type combo default "
            << (useSimpleEval ? "Simple" : "Neural")
            << " var Neural var Simple\n";
  std::cout << "option name OwnBook type check default true\n";
  std::cout << "option name BookPath type string default " << bookPath << "\n";
  std::cout << "option name BookPath2 type string default " << bookPath2
            << "\n";
  std::cout << "option name SyzygyPath type string default " << tbPath << "\n";
  std::cout
      << "option name SyzygyProbeDepth type spin default 1 min 0 max 100\n";
  std::cout << "option name Aggression type spin default 0 min -100 max 100\n";
  std::cout << "option name EvalNormalizationBase type spin default 750 min 0 "
               "max 2000\n";
  std::cout << "option name EvalNormalizationWeight type spin default 25 min 1 "
               "max 200\n";
  std::cout << "option name EnableEvalNormalization type check default true\n";
  std::cout << "option name NativeRebuildEveryNEvals type spin default 10000 "
               "min 0 max 1000000\n";
  std::cout << "option name NativePrecision type combo default "
            << (IO_CHESS_HAS_HYBRID_FP16 ? "HybridFP16" : "FP32")
            << " var FP32 var HybridFP16\n";
  std::cout << "option name DisableTT type check default false\n";
  std::cout << "option name UCI_Chess960 type check default false\n";
  std::cout << "option name AutoSaveTTSnapshots type check default false\n";
  std::cout << "option name TTSnapshotDir type string default " << ttSnapshotDir
            << "\n";
  std::cout << "option name TTLoadFile type string default\n";

  // Search Configuration
  std::cout << "option name RazorMarginD1 type spin default "
            << searchConfig.razorMarginD1 << " min 0 max 2000\n";
  std::cout << "option name RazorMarginD2 type spin default "
            << searchConfig.razorMarginD2 << " min 0 max 2000\n";
  std::cout << "option name RazorMarginD3 type spin default "
            << searchConfig.razorMarginD3 << " min 0 max 2000\n";
  std::cout << "option name FutilityMargin type spin default "
            << searchConfig.futilityMargin << " min 0 max 2000\n";
  std::cout << "option name ReverseFutilityMargin type spin default "
            << searchConfig.reverseFutilityMargin << " min 0 max 2000\n";
  std::cout << "option name LMPBase type spin default " << searchConfig.lmpBase
            << " min 0 max 10\n";
  std::cout << "option name LMRThreshold type spin default "
            << searchConfig.lmrThreshold << " min 1 max 10\n";
  std::cout << "option name NullMoveR type spin default "
            << searchConfig.nullMoveR << " min 1 max 10\n";
  std::cout << "option name DeltaMargin type spin default "
            << searchConfig.deltaMargin << " min 0 max 2000\n";
  std::cout << "option name SingularMargin type spin default "
            << searchConfig.singularMargin << " min 0 max 2000\n";
  std::cout << "option name SingularMinDepth type spin default "
            << searchConfig.singularMinDepth << " min 1 max 20\n";
  std::cout << "option name CorrWeight type spin default "
            << searchConfig.corrWeight << " min 0 max 25\n";
  std::cout << "option name EnableCorrHist type check default true\n";

  // Stats Export Options
  std::cout << "option name ExportTree type check default false\n";
  std::cout << "option name ExportTreeDepth type spin default 4 min 1 max 10\n";

  std::cout << std::flush;
}

void UciOptions::setOption(const std::string &optionName,
                           const std::string &value, UciProtocol *uci) {
  auto toLower = [](std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
      return static_cast<char>(std::tolower(c));
    });
    return s;
  };
  const std::string nameLower = toLower(optionName);
  const std::string valLower = toLower(value);

  auto logInfo = [](const std::string &msg) {
    std::lock_guard<std::mutex> lk(uciStdoutMutex());
    std::cout << "info string " << msg << std::endl;
  };

  try {
    if (nameLower == "hash") {
      hashSizeMB = static_cast<size_t>(
          std::clamp<long long>(std::stoll(value), 1LL, kMaxHashMB));
      if (uci)
        uci->resizeHash(hashSizeMB);
    } else if (nameLower == "clear hash") {
      if (uci)
        uci->clearHash();
    } else if (nameLower == "threads") {
      logInfo("Setting number of threads to " + value);
      int newThreads = std::clamp(std::stoi(value), 1, kMaxSearchThreads);
      logInfo("Actual number of threads set to " + std::to_string(newThreads));
      if (newThreads != numThreads) {
        numThreads = newThreads;
        if (uci)
          uci->updateThreads(numThreads);
      }
    } else if (nameLower == "evalthreads") {
      int newEvalThreads = std::clamp(std::stoi(value), 0, 128);
      if (newEvalThreads != evalThreads) {
        evalThreads = newEvalThreads;
        logInfo("EvalThreads set to " + std::to_string(evalThreads) +
                (evalThreads == 0
                     ? " (Auto, native runtime uses 1 context/thread)"
                     : ""));
      }
    } else if (nameLower == "modelpath") {
      modelPath = value;
      if (uci)
        uci->reinitEngine();
    } else if (nameLower == "searchtype") {
      useMCTS = (valLower == "mcts");
    } else if (nameLower == "evaltype") {
      useSimpleEval = (valLower == "simple");
      if (uci)
        uci->reinitEngine();
    } else if (nameLower == "evaldevice") {
      logInfo("EvalDevice ignored: engine runtime uses native bundle "
              "evaluation only");
    } else if (nameLower == "ownbook") {
      useBook = (valLower == "true");
    } else if (nameLower == "ponder") {
      ponder = (valLower == "true");
    } else if (nameLower == "uci_analysemode") {
      analyseMode = (valLower == "true");
    } else if (nameLower == "bookpath") {
      bookPath = (valLower == "<empty>") ? "" : value;
      if (uci)
        uci->loadBooks();
    } else if (nameLower == "bookpath2") {
      bookPath2 = (valLower == "<empty>") ? "" : value;
      if (uci)
        uci->loadBooks();
    } else if (nameLower == "aggression") {
      aggression = std::clamp(std::stof(value) / 100.0f, -1.0f, 1.0f);
      if (uci) {
        uci->updateEvalContexts();
        uci->clearHash();
      }
      {
        std::ostringstream oss;
        oss << "Aggression set to " << aggression;
        logInfo(oss.str());
      }
    } else if (nameLower == "evalnormalizationbase") {
      evalScaleBase = std::clamp(std::stoi(value), 0, 2000);
      if (uci) {
        uci->updateEvalContexts();
        uci->clearHash();
      }
      logInfo("EvalNormalizationBase set to " + std::to_string(evalScaleBase));
    } else if (nameLower == "evalnormalizationweight") {
      evalScaleWeight = std::clamp(std::stoi(value), 1, 200);
      if (uci) {
        uci->updateEvalContexts();
        uci->clearHash();
      }
      logInfo("EvalNormalizationWeight set to " +
              std::to_string(evalScaleWeight));
    } else if (nameLower == "enableevalnormalization") {
      enableEvalNormalization = (valLower == "true");
      if (uci) {
        uci->updateEvalContexts();
        uci->clearHash();
      }
      logInfo(std::string("EnableEvalNormalization set to ") +
              (enableEvalNormalization ? "true" : "false"));
    } else if (nameLower == "nativerebuildeverynevals") {
      nativeRebuildEveryNEvals = std::clamp(std::stoi(value), 0, 1000000);
      if (uci)
        uci->updateEvalContexts();
      logInfo("NativeRebuildEveryNEvals set to " +
              std::to_string(nativeRebuildEveryNEvals));
    } else if (nameLower == "nativeprecision") {
      if (valLower == "fp32") {
        useHybridFP16 = false;
      } else if (valLower == "hybridfp16" || valLower == "fp16") {
#if IO_CHESS_HAS_HYBRID_FP16
        useHybridFP16 = true;
#else
        useHybridFP16 = false;
        logInfo("NativePrecision HybridFP16 unsupported on this CPU/build; "
                "keeping FP32");
#endif
      } else {
        logInfo("Invalid NativePrecision value: " + value);
      }
      if (uci)
        uci->updateNativePrecision();
      logInfo(std::string("NativePrecision set to ") +
              (useHybridFP16 ? "HybridFP16" : "FP32"));
    } else if (nameLower == "syzygypath") {
      tbPath = (valLower == "<empty>") ? "" : value;
      if (uci)
        uci->initTablebase();
    } else if (nameLower == "syzygyprobedepth") {
      syzygyProbeDepth = std::clamp(std::stoi(value), 0, 100);
      logInfo("SyzygyProbeDepth set to " + std::to_string(syzygyProbeDepth));
    } else if (nameLower == "disablett") {
      bool disable = (valLower == "true");
      if (uci)
        uci->setTTDisabled(disable);
      logInfo(std::string("TT ") + (disable ? "disabled" : "enabled"));
    } else if (nameLower == "razormargind1") {
      searchConfig.razorMarginD1 = std::clamp(std::stoi(value), 0, 2000);
    } else if (nameLower == "razormargind2") {
      searchConfig.razorMarginD2 = std::clamp(std::stoi(value), 0, 2000);
    } else if (nameLower == "razormargind3") {
      searchConfig.razorMarginD3 = std::clamp(std::stoi(value), 0, 2000);
    } else if (nameLower == "futilitymargin") {
      searchConfig.futilityMargin = std::clamp(std::stoi(value), 0, 2000);
    } else if (nameLower == "reversefutilitymargin") {
      searchConfig.reverseFutilityMargin =
          std::clamp(std::stoi(value), 0, 2000);
    } else if (nameLower == "lmpbase") {
      searchConfig.lmpBase = std::clamp(std::stoi(value), 0, 10);
    } else if (nameLower == "lmrthreshold") {
      searchConfig.lmrThreshold = std::clamp(std::stoi(value), 1, 10);
    } else if (nameLower == "nullmover") {
      searchConfig.nullMoveR = std::clamp(std::stoi(value), 1, 10);
    } else if (nameLower == "deltamargin") {
      searchConfig.deltaMargin = std::clamp(std::stoi(value), 0, 2000);
    } else if (nameLower == "singularmargin") {
      searchConfig.singularMargin = std::clamp(std::stoi(value), 0, 2000);
    } else if (nameLower == "singularmindepth") {
      searchConfig.singularMinDepth = std::clamp(std::stoi(value), 1, 20);
    } else if (nameLower == "corrweight") {
      searchConfig.corrWeight = std::clamp(std::stoi(value), 0, 25);
    } else if (nameLower == "enablecorrhist") {
      searchConfig.enableCorrHist = (valLower == "true");
    } else if (nameLower == "exporttree") {
      exportTree = (valLower == "true");
    } else if (nameLower == "exporttreedepth") {
      exportTreeDepth = std::clamp(std::stoi(value), 1, 10);
    } else if (nameLower == "uci_chess960") {
      if (uci)
        uci->stopSearchIfRunning();
      chess960 = (valLower == "true");
    } else if (nameLower == "autosavettsnapshots") {
      autoSaveTTSnapshots = (valLower == "true");
    } else if (nameLower == "ttsnapshotdir") {
      ttSnapshotDir = value;
    } else if (nameLower == "ttloadfile") {
      if (uci)
        uci->setPendingTTLoadFile(value);
    } else if (nameLower == "multipv") {
      multiPV = std::clamp(std::stoi(value), 1, 256);
    } else if (nameLower == "move overhead") {
      moveOverheadMs = std::clamp(std::stoi(value), 0, 5000);
    }
  } catch (const std::exception &) {
    logInfo("Invalid value for option " + optionName + ": " + value);
  }
}
