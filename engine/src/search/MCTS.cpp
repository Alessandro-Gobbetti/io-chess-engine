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

MCTS::MCTS(IEvaluator &eval) : evalCtx_(eval) {}

Move MCTS::startSearch(Board &root, const SearchParams &params) {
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
  if (params.movetime > 0) {
    timeLimit = params.movetime;
  } else if (!params.infinite && !params.ponder) {
    int64_t myTime = (root.sideToMove() == Color::WHITE) ? params.wtime : params.btime;
    int64_t myInc = (root.sideToMove() == Color::WHITE) ? params.winc : params.binc;
    if (myTime > 0) {
      int movesToGo = params.movestogo > 0 ? params.movestogo : 25;
      timeLimit = std::max<int64_t>(10, (myTime / movesToGo) + (myInc / 2) - 20);
      timeLimit = std::min<int64_t>(timeLimit, std::max<int64_t>(10, myTime - 50));
    } else if (params.nodes == 0) {
      timeLimit = 5000; // Default 5 seconds when no clock or node limit provided
    }
  }

  const uint64_t playoutLimit =
      params.nodes > 0
          ? params.nodes
          : ((params.infinite || params.ponder || timeLimit > 0)
                 ? std::numeric_limits<uint64_t>::max()
                 : static_cast<uint64_t>(maxPlayouts_));

  // Main MCTS loop
  uint64_t playouts = 0;
  while (!stopFlag_ && playouts < playoutLimit) {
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

    // Selection: traverse to leaf
    MCTSNode *leaf = selection(root_.get(), boardCopy);

    // Expansion: add children if not terminal
    if (!leaf->expanded) {
      expansion(leaf, boardCopy);
    }

    // Simulation: evaluate position with NN
    float value = simulation(boardCopy);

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

        std::vector<Move> pv;
        pv.push_back(bestChild->move);
        infoCallback_(1, score, nodes_.load(), nps, pv, 0);
      }
    }
  }

  // Select best move (most visits)
  MCTSNode *bestChild = selectBestChild(root_.get());
  Move bestMove = bestChild ? bestChild->move : moves[0];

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
    infoCallback_(1, score, nodes_.load(), nps, {bestMove}, 0);
  }

  root_.reset();
  searching_ = false;
  return bestMove;
}

MCTSNode *MCTS::selection(MCTSNode *node, Board &board) {
  while (node && node->expanded && !node->children.empty()) {
    MCTSNode *next = selectUCBChild(node);
    if (!next)
      break;
    node = next;
    board.makeMove(node->move);
  }
  return node;
}

void MCTS::expansion(MCTSNode *node, Board &board) {
  if (board.isRepetition(2) || board.isInsufficientMaterial()) {
    node->expanded = true;
    return;
  }

  Movelist moves;
  MoveGen::generateLegalMoves(moves, board);

  // Terminal node (checkmate, stalemate, or 50-move draw when not checkmated)
  if (moves.size() == 0 || board.halfMoveClock() >= 100) {
    node->expanded = true;
    return;
  }

  // Create children for all legal moves
  for (const Move &move : moves) {
    node->children.push_back(std::make_unique<MCTSNode>(move, node));
  }

  node->expanded = true;
}

float MCTS::simulation(Board &board) {
  // Check for repetition / insufficient material first, then checkmate/stalemate
  // before 50-move rule (checkmate takes precedence over 50-move draw).
  if (board.isRepetition(2) || board.isInsufficientMaterial()) {
    return 0.5f;
  }

  Movelist moves;
  MoveGen::generateLegalMoves(moves, board);
  if (moves.empty()) {
    return board.inCheck() ? 0.0f : 0.5f;
  }

  if (board.halfMoveClock() >= 100) {
    return 0.5f;
  }

  // Evaluate position (centipawns from side-to-move perspective)
  float evalCp = evalCtx_.evaluate(board);

  // Convert centipawns to win probability in [0, 1] using logistic sigmoid
  const float x = std::clamp(-evalCp / 271.58f, -40.0f, 40.0f);
  float value = 1.0f / (1.0f + std::exp(x));
  return std::clamp(value, 0.0f, 1.0f);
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