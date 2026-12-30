#pragma once

/**
 * @file EvalContextMoECache.h
 * @brief Thread-local evaluator for the Factorized Mixture of Experts (MoE)
 * network.
 *
 * Implements an incremental network evaluation context that safely updates its
 * hidden state during the search tree traversal.
 */

#include "IEvaluator.h"
#include "MoECacheModel.hpp"
#include "WDLConverter.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

/**
 * @struct EvalContextMoECacheSharedModel
 * @brief Contains the shared neural network weights.
 */
struct EvalContextMoECacheSharedModel {
  BenchConfig cfg;          ///< Configuration of the MoE architecture.
  SharedMoEWeights weights; ///< Thread-safe shared weights container.
  PackedCompactWeights
      packedWeights{}; ///< Contiguous packed weight views for SIMD.
#if IO_CHESS_HAS_NEON_FP16
  PackedWeightsF16
      packedWeightsF16{}; ///< FP16-packed weights for NEON HybridFP16.
#elif IO_CHESS_HAS_AVX2_F16C
  PackedWeightsF16C
      packedWeightsF16C{}; ///< FP16 wHT weights for x86_64 AVX2+F16C.
#endif
};

/**
 * @class EvalContextMoECache
 * @brief Thread-local evaluator context utilizing the MoE network.
 *
 * Maintains incremental accumulator state and evaluates positions rapidly.
 */
class EvalContextMoECache : public IEvaluator {
public:
  explicit EvalContextMoECache(const std::string &weightsPath);
  explicit EvalContextMoECache(
      std::shared_ptr<const EvalContextMoECacheSharedModel> sharedModel);

  /**
   * @brief Loads the shared model weights from disk.
   */
  static std::shared_ptr<const EvalContextMoECacheSharedModel>
  loadSharedModel(const std::string &weightsPath);

  float evaluate(const Board &board, int ply = 0) override;
  WDLConverter::WDL evaluateWDL(const Board &board, int ply = 0) override;
  int drawScore(const Board &board) const override;

  void setAggression(float aggression) override {
    wdlConverter_.aggression = aggression;
  }
  void setRootColor(Color rootColor) override { rootColor_ = rootColor; }
  void setEvalScale(int base, int weight) override {
    evalScaleBase_ = base;
    evalScaleWeight_ = std::max(1, weight);
  }
  void setEvalNormalization(bool enable) override {
    enableEvalNormalization_ = enable;
  }
  void setIncrementalRebuildInterval(int interval) override {
    rebuildEveryNEvals_ = std::max(0, interval);
  }
  void setUseHybridFP16(bool enable) override;
  uint64_t getFullRebuilds() const override {
    return totalRebuilds_.load(std::memory_order_relaxed);
  }
  void reset() override {
    if (nonFlatState_) {
      nonFlatState_->models[0].initialized = false;
      nonFlatState_->models[1].initialized = false;
    }
    hasPrevByStm_ = {false, false};
    evalsSinceFullByStm_ = {0, 0};
    compactValidMask_ = {0, 0};
    compactSlotAge_[0].fill(0);
    compactSlotAge_[1].fill(0);
    if (compactSlots_) {
      for (auto &stmSlots : *compactSlots_) {
        for (auto &slot : stmSlots) {
          slot.valid = false;
          slot.evalsSinceFull = 0;
          slot.exValid.fill(0);
        }
      }
    }
    if (compactSlotBits_) {
      compactSlotBits_->fill({});
    }
    if (branchOutputCache_) {
      branchOutputCache_->clear();
    }
#if IO_CHESS_HAS_NEON_FP16
    compactValidMaskF16_ = {0, 0};
    compactSlotAgeF16_[0].fill(0);
    compactSlotAgeF16_[1].fill(0);
    if (compactSlotsF16_) {
      for (auto &stmSlots : *compactSlotsF16_) {
        for (auto &slot : stmSlots) {
          slot.valid = false;
          slot.evalsSinceFull = 0;
          slot.exValid.fill(0);
        }
      }
    }
    if (compactSlotBitsF16_) {
      compactSlotBitsF16_->fill({});
    }
    if (branchOutputCacheF16_) {
      branchOutputCacheF16_->clear();
    }
#endif
  }

private:
  float applyEvalNormalization(float rawEval, const Board &board) const;
  static constexpr uint32_t kMagicWeights = 0x32454F4D; // MOE2
  static constexpr uint32_t kVersionMin = 1;
  static constexpr uint32_t kVersionMax = 3;
  static constexpr int kPlySlots = 16;

  /**
   * @brief Initializes the thread-local context from the pre-loaded shared
   * weights.
   */
  void init_from_shared_model(
      std::shared_ptr<const EvalContextMoECacheSharedModel> shared);

  /**
   * @brief Lazily allocates compact buffers for the active precision mode.
   */
  void ensureCompactBuffers();

  struct NonFlatState {
    std::array<MoEDoubleAccumulator, 2> models{};
    FactorizedInput scratchInput{};
    std::array<FactorizedInput, 2> prevInputByStm{};
  };

  BenchConfig cfg_{};
  std::shared_ptr<const EvalContextMoECacheSharedModel> sharedModel_{};
  std::unique_ptr<NonFlatState> nonFlatState_{};

  using SlotBranchBitsArray =
      std::array<std::array<std::array<std::array<uint64_t, 5>, 12>, kPlySlots>, 2>;

  std::unique_ptr<std::array<std::array<MoECompactState, kPlySlots>, 2>>
      compactSlots_{};
  std::unique_ptr<SlotBranchBitsArray> compactSlotBits_{};
  std::unique_ptr<MoECompactScratch> compactScratch_{};
  std::unique_ptr<BranchOutputCache> branchOutputCache_{};
  std::array<uint32_t, 2> compactValidMask_{{0, 0}};
  std::array<std::array<uint32_t, kPlySlots>, 2> compactSlotAge_{};
  bool useHybridFP16_ = (IO_CHESS_HAS_HYBRID_FP16 != 0);
#if IO_CHESS_HAS_NEON_FP16
  std::unique_ptr<
      std::array<std::array<MoECompactStateF16F32Acc, kPlySlots>, 2>>
      compactSlotsF16_{};
  std::unique_ptr<SlotBranchBitsArray> compactSlotBitsF16_{};
  std::unique_ptr<MoECompactScratchF16> compactScratchF16_{};
  std::unique_ptr<BranchOutputCacheF16> branchOutputCacheF16_{};
  std::array<uint32_t, 2> compactValidMaskF16_{{0, 0}};
  std::array<std::array<uint32_t, kPlySlots>, 2> compactSlotAgeF16_{};
#endif

  std::array<bool, 2> hasPrevByStm_{{false, false}};

  WDLConverter wdlConverter_;
  Color rootColor_ = Color::WHITE;

  int evalScaleBase_ = 750;
  int evalScaleWeight_ = 25;
  bool enableEvalNormalization_ = true;
  int rebuildEveryNEvals_ = 10000;
  std::array<uint32_t, 2> evalsSinceFullByStm_{{0, 0}};
  std::atomic<uint64_t> totalRebuilds_{0};

  /**
   * @brief Reads a 32-bit unsigned integer from the binary weights stream.
   */
  static uint32_t read_u32(std::ifstream &in);

  /**
   * @brief Reads a block of float values into a resizing container from the
   * binary stream.
   */
  template <typename FloatContainer>
  static void read_floats(std::ifstream &in, FloatContainer &dst, size_t n) {
    if constexpr (requires(FloatContainer &c, size_t m) { c.resize(m); }) {
      dst.resize(n);
    } else {
      if (n > dst.size())
        throw std::runtime_error(
            "Fixed-size tensor shape mismatch while reading");
    }
    in.read(reinterpret_cast<char *>(dst.data()),
            static_cast<std::streamsize>(n * sizeof(float)));
    if (!in.good())
      throw std::runtime_error("Failed reading float block");
  }

  /**
   * @brief Reads a raw block of floats into a contiguous C-style array.
   */
  static void read_floats_raw(std::ifstream &in, float *dst, size_t n);

  /**
   * @brief Converts an integer ID stored in the weights file to an
   * ExpertPoolMode enum.
   */
  static ExpertPoolMode pool_mode_from_code(int code);

  /**
   * @brief Copies and transposes a matrix tensor (used to align weights for
   * faster cache hits during inference).
   */
  template <typename SrcContainer, typename DstContainer>
  static void transpose_copy(const SrcContainer &src, DstContainer &dst,
                             int rows, int cols) {
    const size_t n = static_cast<size_t>(rows) * cols;
    if constexpr (requires(DstContainer &c, size_t m) { c.resize(m); }) {
      dst.resize(n);
    } else {
      if (dst.size() != n)
        throw std::runtime_error(
            "Fixed-size tensor shape mismatch while transposing");
    }
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        dst[(size_t)c * rows + r] = src[(size_t)r * cols + c];
      }
    }
  }

  /**
   * @brief Loads neural network weights from a binary file into a shared
   * weights container.
   */
  static void load_weights_into_target(const std::string &weightsPath,
                                       BenchConfig &cfg,
                                       SharedMoEWeights &weights);

  /**
   * @brief Loads neural network weights directly into the thread-local model
   * (legacy usage).
   */
  void load_weights_into_model(const std::string &weightsPath);
};
