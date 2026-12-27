/**
 * @file MCTS.cpp
 * @brief Monte Carlo Tree Search (MCTS) implementation.
 *
 * Implements a standard UCT (Upper Confidence bound applied to Trees) 
 * based MCTS as an alternative to Alpha-Beta search. Largely experimental.
 * @ingroup engine
 */
#include "MCTS.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>

MCTS::MCTS(IEvaluator &eval) : evalCtx_(eval) {}

float MCTS::cpToWinProb(float evalCp) {
  const float x = std::clamp(-evalCp / 271.58f, -40.0f, 40.0f);
  return std::clamp(1.0f / (1.0f + std::exp(x)), 0.0f, 1.0f);
}

Move MCTS::startSearch(Board &root, const SearchParams &params) {
  stopFlag_.store(false, std::memory_order_release);
  searching_ = true;
  nodes_ = 0;
  evalCtx_.setRootColor(root.sideToMove());

  // Create root node
  root_ = std::make_unique<MCTSNode>();
  root_->expanded = true;

  // Expand root with legal moves (respecting searchMoves if provided)
  Movelist moves;
  MoveGen::generateLegalMoves(moves, root);
  if (!params.searchMoves.empty()) {
    Movelist filtered;
    for (const Move &m : moves) {
      for (const Move &sm : params.searchMoves) {
        if (m == sm) {
          filtered.add(m);
          break;
        }
      }
    }
    if (!filtered.empty()) {
      moves = filtered;
    }
  }

  if (moves.size() == 0) {
    root_.reset();
    searching_ = false;
    return Move(Move::NO_MOVE); // No legal moves
  }

  if (moves.size() == 1 && !params.infinite && !params.ponder) {
    root_.reset();
    searching_ = false;
    return moves[0]; // Only one move
  }

  // Create children for root candidate moves
  for (const Move &move : moves) {
    root_->children.push_back(std::make_unique<MCTSNode>(move, root_.get()));
  }

  auto startTime = std::chrono::steady_clock::now();
  int64_t timeLimit = 0;
  const int64_t overhead = std::clamp(moveOverheadMs_, 0, 5000);
  if (params.movetime > 0) {
    timeLimit = params.movetime;
  } else if (!params.infinite && !params.ponder) {
    int64_t myTime = (root.sideToMove() == Color::WHITE) ? params.wtime : params.btime;
    int64_t myInc = (root.sideToMove() == Color::WHITE) ? params.winc : params.binc;
    if (myTime > 0) {
      int movesToGo = params.movestogo > 0 ? params.movestogo : 25;
      int64_t avail = std::max<int64_t>(10, myTime - overhead);
      timeLimit = std::max<int64_t>(10, (myTime / movesToGo) + (myInc / 2) - overhead);
      timeLimit = std::min<int64_t>(timeLimit, avail);
    } else if (params.nodes == 0 && !params.hasDepth) {
      timeLimit = 5000; // Default 5 seconds when no clock, node, or depth limit provided
    }
  }

  uint64_t playoutLimit = std::numeric_limits<uint64_t>::max();
  if (params.nodes > 0) {
    playoutLimit = params.nodes;
  } else if (params.hasDepth && !params.infinite && !params.ponder &&
             timeLimit == 0) {
    const uint64_t depthTarget =
        static_cast<uint64_t>(std::max(1, params.depth)) * 400ULL;
    playoutLimit =
        std::min<uint64_t>(static_cast<uint64_t>(maxPlayouts_), depthTarget);
  } else if (!(params.infinite || params.ponder || timeLimit > 0)) {
    playoutLimit = static_cast<uint64_t>(maxPlayouts_);
  }

  // Main MCTS loop
  uint64_t playouts = 0;
  std::vector<uint64_t> pathHashes;
  pathHashes.reserve(SearchConstants::MAX_PLY);

  while (!stopFlag_.load(std::memory_order_acquire) && playouts < playoutLimit) {
    // Check time
    if (timeLimit > 0) {
      auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::steady_clock::now() - startTime)
                         .count();
      if (elapsed >= timeLimit)
        break;
    }

    // Copy board for this playout
    Board boardCopy = root;
    pathHashes.clear();

    // Selection: traverse to leaf
    MCTSNode *leaf = selection(root_.get(), boardCopy, pathHashes);

    // Expansion & simulation without redundant move generation:
    // Expand on revisit (visits > 0) and descend into the first new child so
    // the parent leaf is not double-evaluated; reuse cached terminal values.
    float value = 0.5f;
    if (leaf->isTerminal) {
      value = leaf->terminalValue;
    } else if (!leaf->expanded && leaf->visits > 0) {
      bool terminal = false;
      float termVal = 0.5f;
      expansion(leaf, boardCopy, pathHashes, terminal, termVal);
      if (terminal) {
        value = termVal;
      } else if (!leaf->children.empty()) {
        pathHashes.push_back(boardCopy.hash());
        leaf = leaf->children[0].get();
        boardCopy.makeMove(leaf->move);
        value = simulation(boardCopy, pathHashes, false);
      } else {
        value = simulation(boardCopy, pathHashes, true);
      }
    } else {
      value = simulation(boardCopy, pathHashes, false);
    }

    // Backpropagation: update statistics
    backpropagation(leaf, value);

    playouts++;
    nodes_++;

    // Periodic info output
    if (infoCallback_ && (playouts % 1000 == 0)) {
      MCTSNode *bestChild = selectBestChild(root_.get());
      if (bestChild) {
        float winProb = std::clamp(bestChild->meanValue(), 0.001f, 0.999f);
        int score = static_cast<int>(-271.58f * std::log((1.0f / winProb) - 1.0f));
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - startTime)
                           .count();
        uint64_t nps = elapsed > 0
                           ? (nodes_.load() * 1000ULL) / static_cast<uint64_t>(elapsed)
                           : 0ULL;

        std::vector<Move> pv = extractPV(root_.get());
        int reportDepth = std::max(1, static_cast<int>(pv.size()));
        infoCallback_(reportDepth, score, nodes_.load(), nps, pv, 0);
      }
    }
  }

  // Select best move (most visits) and extract full PV before resetting root_
  MCTSNode *bestChild = selectBestChild(root_.get());
  Move bestMove = bestChild ? bestChild->move : moves[0];
  std::vector<Move> finalPv = extractPV(root_.get());
  if (finalPv.empty()) {
    finalPv.push_back(bestMove);
  }

  if (infoCallback_) {
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - startTime)
                       .count();
    uint64_t nps = elapsed > 0
                       ? (nodes_.load() * 1000ULL) / static_cast<uint64_t>(elapsed)
                       : 0ULL;
    int score = 0;
    if (bestChild && bestChild->visits > 0) {
      float winProb = std::clamp(bestChild->meanValue(), 0.001f, 0.999f);
      score = static_cast<int>(-271.58f * std::log((1.0f / winProb) - 1.0f));
    }
    int reportDepth = std::max(1, static_cast<int>(finalPv.size()));
    infoCallback_(reportDepth, score, nodes_.load(), nps, finalPv, 0);
  }

  root_.reset();
  searching_ = false;
  return bestMove;
}

MCTSNode *MCTS::selection(MCTSNode *node, Board &board,
                          std::vector<uint64_t> &pathHashes) {
  while (node && node->expanded && !node->children.empty()) {
    MCTSNode *next = selectUCBChild(node);
    if (!next)
      break;
    pathHashes.push_back(board.hash());
    node = next;
    board.makeMove(node->move);
  }
  return node;
}

void MCTS::expansion(MCTSNode *node, Board &board,
                     const std::vector<uint64_t> &pathHashes,
                     bool &outTerminal, float &outTerminalValue) {
  outTerminal = false;
  const uint64_t curHash = board.hash();
  const bool inPathRep =
      std::find(pathHashes.begin(), pathHashes.end(), curHash) !=
      pathHashes.end();

  if (inPathRep || board.isRepetition(2) || board.isInsufficientMaterial()) {
    node->expanded = true;
    outTerminal = true;
    outTerminalValue = cpToWinProb(static_cast<float>(evalCtx_.drawScore(board)));
    node->isTerminal = true;
    node->terminalValue = outTerminalValue;
    return;
  }

  Movelist moves;
  MoveGen::generateLegalMoves(moves, board);

  // Check terminal states (checkmate/stalemate take precedence over 50-move draw)
  if (moves.size() == 0) {
    node->expanded = true;
    outTerminal = true;
    outTerminalValue =
        board.inCheck()
            ? 0.0f
            : cpToWinProb(static_cast<float>(evalCtx_.drawScore(board)));
    node->isTerminal = true;
    node->terminalValue = outTerminalValue;
    return;
  }

  if (board.halfMoveClock() >= 100) {
    node->expanded = true;
    outTerminal = true;
    outTerminalValue = cpToWinProb(static_cast<float>(evalCtx_.drawScore(board)));
    node->isTerminal = true;
    node->terminalValue = outTerminalValue;
    return;
  }

  // Create children for all legal moves
  for (const Move &move : moves) {
    node->children.push_back(std::make_unique<MCTSNode>(move, node));
  }

  node->expanded = true;
}

float MCTS::simulation(Board &board, const std::vector<uint64_t> &pathHashes,
                       bool legalMovesKnownNonEmpty) {
  if (!legalMovesKnownNonEmpty) {
    const uint64_t curHash = board.hash();
    const bool inPathRep =
        std::find(pathHashes.begin(), pathHashes.end(), curHash) !=
        pathHashes.end();
    if (inPathRep || board.isRepetition(2) || board.isInsufficientMaterial()) {
      return cpToWinProb(static_cast<float>(evalCtx_.drawScore(board)));
    }

    Movelist moves;
    MoveGen::generateLegalMoves(moves, board);
    if (moves.empty()) {
      return board.inCheck()
                 ? 0.0f
                 : cpToWinProb(static_cast<float>(evalCtx_.drawScore(board)));
    }

    if (board.halfMoveClock() >= 100) {
      return cpToWinProb(static_cast<float>(evalCtx_.drawScore(board)));
    }
  }

  // Evaluate position (centipawns from side-to-move perspective)
  float evalCp = evalCtx_.evaluate(board);
  return cpToWinProb(evalCp);
}

void MCTS::backpropagation(MCTSNode *node, float value) {
  while (node != nullptr) {
    node->visits++;
    // Flip value first so node->valueSum stores value from node->parent's
    // perspective (matching parent->selectUCBChild()).
    value = 1.0f - value;
    node->valueSum += value;
    node = node->parent;
  }
}

MCTSNode *MCTS::selectBestChild(MCTSNode *node) const {
  if (node->children.empty())
    return nullptr;

  // Select child with most visits (robust choice)
  MCTSNode *best = nullptr;
  int maxVisits = -1;

  for (const auto &child : node->children) {
    if (child->visits > maxVisits) {
      maxVisits = child->visits;
      best = child.get();
    }
  }

  return best;
}

MCTSNode *MCTS::selectUCBChild(MCTSNode *node) const {
  if (node->children.empty())
    return nullptr;

  MCTSNode *best = nullptr;
  float bestUcb = -1e30f;

  for (const auto &child : node->children) {
    float ucb = child->ucb(explorationConstant_);
    if (ucb > bestUcb) {
      bestUcb = ucb;
      best = child.get();
    }
  }

  return best;
}

std::vector<Move> MCTS::extractPV(MCTSNode *node) const {
  std::vector<Move> pv;
  MCTSNode *cur = node;
  for (int ply = 0; ply < SearchConstants::MAX_PLY && cur; ++ply) {
    MCTSNode *best = selectBestChild(cur);
    if (!best || best->visits <= 0 || best->move == Move(Move::NO_MOVE)) {
      break;
    }
    pv.push_back(best->move);
    cur = best;
  }
  return pv;
}