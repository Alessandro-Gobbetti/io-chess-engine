/**
 * @file EvalContextMoECache.cpp
 * @brief Implementation of the thread-local MoE evaluator.
 *
 * Implements the incremental accumulator state updates and rapid board
 * evaluation logic using the Factorized Mixture of Experts (MoE) network.
 * @ingroup engine
 */
#include "EvalContextMoECache.h"

#include "MoERouting.h"

#include <FactorizedFeatureExtractor.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>

uint32_t EvalContextMoECache::read_u32(std::ifstream &in) {
  uint32_t v = 0;
  in.read(reinterpret_cast<char *>(&v), sizeof(v));
  if (!in.good())
    throw std::runtime_error("Failed reading u32");
  return v;
}

void EvalContextMoECache::read_floats_raw(std::ifstream &in, float *dst,
                                          size_t n) {
  in.read(reinterpret_cast<char *>(dst),
          static_cast<std::streamsize>(n * sizeof(float)));
  if (!in.good())
    throw std::runtime_error("Failed reading float block");
}

ExpertPoolMode EvalContextMoECache::pool_mode_from_code(int code) {
  switch (code) {
  case 0:
    return ExpertPoolMode::Flat;
  case 1:
    return ExpertPoolMode::Gap;
  case 2:
    return ExpertPoolMode::Pool2x2Avg;
  case 3:
    return ExpertPoolMode::Pool2x2Max;
  default:
    return ExpertPoolMode::Flat;
  }
}

void EvalContextMoECache::load_weights_into_target(
    const std::string &weightsPath, BenchConfig &cfg,
    SharedMoEWeights &weights) {
  std::ifstream in(weightsPath, std::ios::binary);
  if (!in.is_open())
    throw std::runtime_error("Cannot open weights file: " + weightsPath);

  const uint32_t magic = read_u32(in);
  const uint32_t version = read_u32(in);
  if (magic != kMagicWeights || version < kVersionMin || version > kVersionMax)
    throw std::runtime_error("Invalid weights header");

  if (version == 3) {
    cfg.branchMid = static_cast<int>(read_u32(in));
    cfg.branchDim = static_cast<int>(read_u32(in));
    cfg.mixerOut = static_cast<int>(read_u32(in));
    cfg.nBypass = static_cast<int>(read_u32(in));
    cfg.nGlobals = static_cast<int>(read_u32(in));
    cfg.nExperts = static_cast<int>(read_u32(in));
    cfg.expertBottleneck = static_cast<int>(read_u32(in));
    cfg.expertHidden = static_cast<int>(read_u32(in));
    cfg.expertHidden2 = static_cast<int>(read_u32(in));
    const uint32_t gModeCode = read_u32(in);
    if (gModeCode > 1u)
      throw std::runtime_error("Invalid globalInjectMode in MOE2 v3 header");
    cfg.globalInjectMode = (gModeCode == 1u) ? GlobalInjectMode::ExpertHidden
                                             : GlobalInjectMode::Mixer;
  } else if (version == 2) {
    cfg.branchMid = static_cast<int>(read_u32(in));
    cfg.branchDim = static_cast<int>(read_u32(in));
    cfg.mixerOut = static_cast<int>(read_u32(in));
    cfg.nBypass = static_cast<int>(read_u32(in));
    cfg.nGlobals = static_cast<int>(read_u32(in));
    cfg.nExperts = static_cast<int>(read_u32(in));
    cfg.expertBottleneck = static_cast<int>(read_u32(in));
    cfg.expertHidden = static_cast<int>(read_u32(in));
    cfg.expertHidden2 = static_cast<int>(read_u32(in));
    cfg.globalInjectMode = GlobalInjectMode::Mixer;
  } else {
    cfg.branchDim = static_cast<int>(read_u32(in));
    cfg.branchMid = cfg.branchDim;
    cfg.mixerOut = static_cast<int>(read_u32(in));
    cfg.nBypass = static_cast<int>(read_u32(in));
    cfg.nGlobals = static_cast<int>(read_u32(in));
    cfg.nExperts = static_cast<int>(read_u32(in));
    cfg.expertBottleneck = static_cast<int>(read_u32(in));
    cfg.expertHidden = static_cast<int>(read_u32(in));
    cfg.expertHidden2 = 0;
    cfg.globalInjectMode = GlobalInjectMode::Mixer;
  }
  cfg.expertPoolMode = pool_mode_from_code(static_cast<int>(read_u32(in)));
  const int numBranches = static_cast<int>(read_u32(in));
  const int maxBranchPlanes = static_cast<int>(read_u32(in));

  if (numBranches != 12)
    throw std::runtime_error("Expected 12 branches");
  const bool validMid = (cfg.branchMid == 16 || cfg.branchMid == 32);
  const bool validEbo = (cfg.expertBottleneck >= 8 &&
                         cfg.expertBottleneck <= NET_EXPERT_BOTTLENECK &&
                         (cfg.expertBottleneck % 8) == 0);
  const bool validEh2 = (cfg.expertHidden2 == 0 ||
                         (cfg.expertHidden2 >= 8 &&
                          cfg.expertHidden2 <= kMaxExpertHidden2 &&
                          (cfg.expertHidden2 % 8) == 0));
  if (!validMid || cfg.branchDim != NET_BRANCH_DIM ||
      cfg.mixerOut != NET_MIXER_OUT || cfg.nBypass != NET_BYPASS ||
      cfg.nGlobals != NET_GLOBALS || cfg.nExperts != NET_EXPERTS ||
      !validEbo || cfg.expertHidden != NET_EXPERT_HIDDEN || !validEh2) {
    std::ostringstream oss;
    oss << "Weights dimensions do not match supported native architectures: "
        << "bin=[mid=" << cfg.branchMid << ", bd=" << cfg.branchDim
        << ", nf=" << cfg.mixerOut << ", bypass=" << cfg.nBypass
        << ", globals=" << cfg.nGlobals << ", experts=" << cfg.nExperts
        << ", ebo=" << cfg.expertBottleneck << ", eh=" << cfg.expertHidden
        << ", eh2=" << cfg.expertHidden2 << "]";
    throw std::runtime_error(oss.str());
  }
  if (maxBranchPlanes != FactorizedInput::MAX_BRANCH_PLANES)
    throw std::runtime_error("weights maxBranchPlanes mismatch");

  std::array<int, 12> planesPerType{};
  for (int i = 0; i < 12; ++i)
    planesPerType[(size_t)i] = static_cast<int>(read_u32(in));

  for (int i = 0; i < 12; ++i) {
    if (planesPerType[(size_t)i] != active_channels_for_branch(i))
      throw std::runtime_error(
          "weights planes-per-branch mismatch with feature extractor");
  }

  cfg.nThreads = 1;
  weights.init_architecture(cfg.branchConvLayers, cfg.branchMid,
                            cfg.expertBottleneck, cfg.expertHidden2,
                            cfg.globalInjectMode);

  for (int b = 0; b < 12; ++b) {
    auto &br = weights.branches[(size_t)b];
    const int ic = active_channels_for_branch(b);
    br.l0.w.fill(0.0f);
    br.l0.b.fill(0.0f);
    br.l1.w.fill(0.0f);
    br.l1.b.fill(0.0f);
    br.l2.w.fill(0.0f);
    br.l2.b.fill(0.0f);

    read_floats(in, br.l0.w, (size_t)cfg.branchMid * ic * 9);
    read_floats(in, br.l0.b, (size_t)cfg.branchMid);
    read_floats(in, br.l1.w, (size_t)cfg.branchMid * 9);
    read_floats(in, br.l1.b, (size_t)cfg.branchMid);
    read_floats(in, br.l2.w, (size_t)cfg.branchDim * cfg.branchMid);
    read_floats(in, br.l2.b, (size_t)cfg.branchDim);
  }

  // Export stores mixer as one contiguous matrix
  // [mixerOut][12*branchDim+nBypass]. Re-split into runtime layout expected by
  // MoEDoubleAccumulator.
  std::vector<float> mixerW;
  const int mixerIn = 12 * cfg.branchDim + cfg.nBypass;
  read_floats(in, mixerW, (size_t)cfg.mixerOut * mixerIn);
  for (int oc = 0; oc < cfg.mixerOut; ++oc) {
    const float *row = &mixerW[(size_t)oc * mixerIn];
    for (int b = 0; b < 12; ++b) {
      for (int c = 0; c < cfg.branchDim; ++c) {
        weights.mixerWBr[((size_t)b * cfg.mixerOut + oc) * cfg.branchDim + c] =
            row[b * cfg.branchDim + c];
      }
    }
    for (int bp = 0; bp < cfg.nBypass; ++bp) {
      weights.mixerWBp[(size_t)bp * cfg.mixerOut + oc] =
          row[12 * cfg.branchDim + bp];
    }
  }
  read_floats(in, weights.mixerB, (size_t)cfg.mixerOut);
  if (cfg.globalInjectMode == GlobalInjectMode::Mixer) {
    read_floats(in, weights.globalW, (size_t)cfg.mixerOut * cfg.nGlobals);
    read_floats(in, weights.globalB, (size_t)cfg.mixerOut);
  } else {
    weights.globalW.fill(0.0f);
    weights.globalB.fill(0.0f);
  }
  read_floats(in, weights.gateW, (size_t)cfg.nExperts * cfg.nGlobals);
  read_floats(in, weights.gateB, (size_t)cfg.nExperts);

  const int hiddenIn = (cfg.expertPoolMode == ExpertPoolMode::Flat)
                           ? (cfg.expertBottleneck * 64)
                       : (cfg.expertPoolMode == ExpertPoolMode::Gap)
                           ? cfg.expertBottleneck
                           : (cfg.expertBottleneck * kPool2x2Regions);

  for (int e = 0; e < cfg.nExperts; ++e) {
    auto &ex = weights.experts[(size_t)e];
    ex.wConv.fill(0.0f);
    ex.bConv.fill(0.0f);
    ex.wHT.fill(0.0f);
    ex.bH.fill(0.0f);
    ex.wGlobal.fill(0.0f);
    ex.wH2.fill(0.0f);
    ex.bH2.fill(0.0f);
    ex.wWdl.fill(0.0f);
    ex.bWdl.fill(0.0f);
    ex.eh2 = cfg.expertHidden2;

    read_floats(in, ex.wConv, (size_t)cfg.expertBottleneck * cfg.mixerOut);
    read_floats(in, ex.bConv, (size_t)cfg.expertBottleneck);

    std::vector<float> wHidden;
    read_floats(in, wHidden, (size_t)cfg.expertHidden * hiddenIn);

    if (cfg.expertPoolMode == ExpertPoolMode::Flat) {
      for (int h = 0; h < cfg.expertHidden; ++h) {
        for (int f = 0; f < hiddenIn; ++f) {
          ex.wHT[(size_t)f * cfg.expertHidden + h] =
              wHidden[(size_t)h * hiddenIn + f];
        }
      }
    } else if (cfg.expertPoolMode == ExpertPoolMode::Gap) {
      ex.wHG.resize((size_t)cfg.expertHidden * hiddenIn);
      ex.wHGT.resize((size_t)hiddenIn * cfg.expertHidden);
      std::copy(wHidden.begin(), wHidden.end(), ex.wHG.begin());
      transpose_copy(ex.wHG, ex.wHGT, cfg.expertHidden, hiddenIn);
    } else {
      ex.wH16.resize((size_t)cfg.expertHidden * hiddenIn);
      ex.wH16T.resize((size_t)hiddenIn * cfg.expertHidden);
      std::copy(wHidden.begin(), wHidden.end(), ex.wH16.begin());
      transpose_copy(ex.wH16, ex.wH16T, cfg.expertHidden, hiddenIn);
    }

    read_floats(in, ex.bH, (size_t)cfg.expertHidden);
    if (cfg.globalInjectMode == GlobalInjectMode::ExpertHidden) {
      read_floats(in, ex.wGlobal, (size_t)cfg.expertHidden * cfg.nGlobals);
    }
    if (cfg.expertHidden2 > 0) {
      read_floats(in, ex.wH2, (size_t)cfg.expertHidden2 * cfg.expertHidden);
      read_floats(in, ex.bH2, (size_t)cfg.expertHidden2);
      read_floats(in, ex.wWdl, (size_t)3 * cfg.expertHidden2);
    } else {
      read_floats(in, ex.wWdl, (size_t)3 * cfg.expertHidden);
    }
    read_floats(in, ex.bWdl, (size_t)3);
  }
}

void EvalContextMoECache::load_weights_into_model(
    const std::string &weightsPath) {
  init_from_shared_model(loadSharedModel(weightsPath));
}

std::shared_ptr<const EvalContextMoECacheSharedModel>
EvalContextMoECache::loadSharedModel(const std::string &weightsPath) {
  auto shared = std::make_shared<EvalContextMoECacheSharedModel>();
  load_weights_into_target(weightsPath, shared->cfg, shared->weights);
  shared->packedWeights.build(shared->weights);
#if IO_CHESS_HAS_NEON_FP16
  shared->packedWeightsF16.build(shared->weights, shared->packedWeights);
#elif IO_CHESS_HAS_AVX2_F16C
  shared->packedWeightsF16C.build(shared->weights);
#endif
  return shared;
}

void EvalContextMoECache::ensureCompactBuffers() {
  if (!sharedModel_ || cfg_.expertPoolMode != ExpertPoolMode::Flat ||
      cfg_.branchConvLayers != 3) {
    return;
  }
#if IO_CHESS_HAS_NEON_FP16
  if (useHybridFP16_) {
    compactSlots_.reset();
    compactSlotBits_.reset();
    compactScratch_.reset();
    branchOutputCache_.reset();
    compactValidMask_ = {0, 0};
    if (!compactSlotsF16_) {
      compactSlotsF16_ = std::make_unique<
          std::array<std::array<MoECompactStateF16F32Acc, kPlySlots>, 2>>();
      compactValidMaskF16_ = {0, 0};
    }
    if (!compactSlotBitsF16_) {
      compactSlotBitsF16_ = std::make_unique<SlotBranchBitsArray>();
      compactSlotBitsF16_->fill({});
    }
    if (!compactScratchF16_) {
      compactScratchF16_ = std::make_unique<MoECompactScratchF16>();
    }
    if (!branchOutputCacheF16_) {
      branchOutputCacheF16_ = std::make_unique<BranchOutputCacheF16>();
    }
    return;
  }
  compactSlotsF16_.reset();
  compactSlotBitsF16_.reset();
  compactScratchF16_.reset();
  branchOutputCacheF16_.reset();
  compactValidMaskF16_ = {0, 0};
#endif
  if (!compactSlots_) {
    compactSlots_ =
        std::make_unique<std::array<std::array<MoECompactState, kPlySlots>, 2>>();
    compactValidMask_ = {0, 0};
  }
  if (!compactSlotBits_) {
    compactSlotBits_ = std::make_unique<SlotBranchBitsArray>();
    compactSlotBits_->fill({});
  }
  if (!compactScratch_) {
    compactScratch_ = std::make_unique<MoECompactScratch>();
  }
  if (!branchOutputCache_) {
    branchOutputCache_ = std::make_unique<BranchOutputCache>();
  }
}

void EvalContextMoECache::init_from_shared_model(
    std::shared_ptr<const EvalContextMoECacheSharedModel> shared) {
  if (!shared)
    throw std::runtime_error("Null shared native model handle");

  sharedModel_ = std::move(shared);
  cfg_ = sharedModel_->cfg;
  const bool useCompact =
      (cfg_.expertPoolMode == ExpertPoolMode::Flat && cfg_.branchConvLayers == 3);
  if (useCompact) {
    nonFlatState_.reset();
    ensureCompactBuffers();
  } else {
    compactSlots_.reset();
    compactSlotBits_.reset();
    compactScratch_.reset();
    branchOutputCache_.reset();
#if IO_CHESS_HAS_NEON_FP16
    compactSlotsF16_.reset();
    compactSlotBitsF16_.reset();
    compactScratchF16_.reset();
    branchOutputCacheF16_.reset();
#endif
    if (!nonFlatState_) {
      nonFlatState_ = std::make_unique<NonFlatState>();
    }
    nonFlatState_->models[0].init(&sharedModel_->weights, cfg_);
    nonFlatState_->models[1].init(&sharedModel_->weights, cfg_);
  }
  reset();
}

void EvalContextMoECache::setUseHybridFP16(bool enable) {
#if IO_CHESS_HAS_NEON_FP16
  const bool changed = (useHybridFP16_ != enable);
  useHybridFP16_ = enable;
  ensureCompactBuffers();
  if (changed) {
    reset();
  }
#elif IO_CHESS_HAS_AVX2_F16C
  const bool changed = (useHybridFP16_ != enable);
  useHybridFP16_ = enable;
  ensureCompactBuffers();
  if (changed) {
    reset();
  }
#else
  (void)enable;
  useHybridFP16_ = false;
#endif
}

EvalContextMoECache::EvalContextMoECache(const std::string &weightsPath) {
  load_weights_into_model(weightsPath);
}

EvalContextMoECache::EvalContextMoECache(
    std::shared_ptr<const EvalContextMoECacheSharedModel> sharedModel) {
  init_from_shared_model(std::move(sharedModel));
}

namespace {
inline bool compact_branch_changed_bits(
    const CompactFactorizedInput &a,
    const std::array<std::array<uint64_t, 5>, 12> &sb, int branchIdx) {
  const uint64_t *pa = a.branchBits[branchIdx];
  const uint64_t *pb = sb[branchIdx].data();
  if ((pa[0] ^ pb[0]) | (pa[1] ^ pb[1]) | (pa[2] ^ pb[2]) | (pa[3] ^ pb[3]))
    return true;
  return is_slider_branch_rich(branchIdx) && (pa[4] ^ pb[4]) != 0ULL;
}

template <typename StateT, typename BranchElemT>
inline void copy_compact_state_fields(StateT &dst, const StateT &src,
                                      const int *active_experts,
                                      int activeExpertCount, int ebo,
                                      bool globalsInHead) {
  std::memcpy(dst.branchCache.data(), src.branchCache.data(),
              dst.branchCache.size() * sizeof(BranchElemT));
  std::memcpy(dst.mixerLinearAccum.data(), src.mixerLinearAccum.data(),
              dst.mixerLinearAccum.size() * sizeof(float));
  std::memcpy(dst.mixerReluCache.data(), src.mixerReluCache.data(),
              dst.mixerReluCache.size() * sizeof(BranchElemT));
  if (!globalsInHead) {
    std::memcpy(dst.oldGlobalV.data(), src.oldGlobalV.data(),
                sizeof(float) * NET_GLOBALS);
    std::memcpy(dst.oldGproj.data(), src.oldGproj.data(),
                sizeof(float) * NET_MIXER_OUT);
  }
  dst.prevInput = src.prevInput;
  dst.exValid.fill(0);
  const size_t exElems = static_cast<size_t>(ebo) * 64;
  for (int k = 0; k < activeExpertCount; ++k) {
    const int e = active_experts[k];
    if (!dst.exValid[(size_t)e] && src.exValid[(size_t)e]) {
      std::memcpy(dst.exPreAccum[(size_t)e].data(),
                  src.exPreAccum[(size_t)e].data(),
                  exElems * sizeof(float));
      std::memcpy(dst.exPropRelu[(size_t)e].data(),
                  src.exPropRelu[(size_t)e].data(),
                  exElems * sizeof(BranchElemT));
      std::memcpy(dst.hiddenAcc[(size_t)e].data(),
                  src.hiddenAcc[(size_t)e].data(),
                  sizeof(float) * NET_EXPERT_HIDDEN);
      dst.exValid[(size_t)e] = 1;
    }
  }
  dst.valid = true;
}

template <typename StateT, int PlySlots, typename BranchElemT,
          typename UpdateFn, typename RebuildFn, typename EnsureExpertsFn>
inline StateT *evaluate_compact_slots(
    std::array<std::array<StateT, PlySlots>, 2> &slots,
    std::array<std::array<std::array<std::array<uint64_t, 5>, 12>, PlySlots>, 2>
        &slotBits,
    std::array<std::array<uint32_t, PlySlots>, 2> &slotAges,
    uint32_t &validMask, const CompactFactorizedInput &cur, int stm, int ply,
    uint32_t effectiveRebuildInterval, const int *active_experts,
    int activeExpertCount, int ebo, bool globalsInHead,
    std::atomic<uint64_t> &totalRebuilds,
    UpdateFn &&updateFn, RebuildFn &&rebuildFn,
    EnsureExpertsFn &&ensureExpertsFn) {
  static_assert(PlySlots <= 32, "PlySlots must fit in uint32_t bitmask");
  auto &stmSlots = slots[(size_t)stm];
  auto &stmSlotBits = slotBits[(size_t)stm];
  auto &stmSlotAge = slotAges[(size_t)stm];
  const int dstIdx = std::clamp(ply >> 1, 0, PlySlots - 1);
  StateT &dst = stmSlots[(size_t)dstIdx];

  auto isEligible = [&](int sIdx) {
    return (validMask & (1u << sIdx)) != 0u &&
           (effectiveRebuildInterval == 0 ||
            stmSlotAge[(size_t)sIdx] < effectiveRebuildInterval);
  };

  auto scanDirty = [&](int sIdx, int limit, uint16_t &outMask) {
    const auto &sb = stmSlotBits[(size_t)sIdx];
    int cnt = 0;
    uint16_t mask = 0u;
    for (int b = 0; b < 12; ++b) {
      if (compact_branch_changed_bits(cur, sb, b)) {
        mask |= static_cast<uint16_t>(1u << b);
        if (++cnt > limit) {
          outMask = mask;
          return cnt;
        }
      }
    }
    outMask = mask;
    return cnt;
  };

  const bool dstEligible = isEligible(dstIdx);
  uint16_t dstMask = 0u;
  const int dstDirty = dstEligible ? scanDirty(dstIdx, 12, dstMask) : 99;

  int bestSrc = dstEligible ? dstIdx : -1;
  int bestDirty = dstDirty;
  uint16_t bestMask = dstMask;
  uint32_t bestAge = dstEligible ? stmSlotAge[(size_t)dstIdx] : UINT32_MAX;

  if (!(dstEligible && dstDirty <= 1)) {
    uint32_t scanMask = validMask & ~(1u << dstIdx);
    while (scanMask) {
#if defined(__clang__) || defined(__GNUC__)
      const int sIdx = __builtin_ctz(scanMask);
#else
      int sIdx = 0;
      while (((scanMask >> sIdx) & 1u) == 0u) {
        ++sIdx;
      }
#endif
      scanMask &= (scanMask - 1u);
      const uint32_t age = stmSlotAge[(size_t)sIdx];
      if (effectiveRebuildInterval != 0 && age >= effectiveRebuildInterval) {
        validMask &= ~(1u << sIdx);
        continue;
      }
      uint16_t m = 0u;
      const int d = scanDirty(sIdx, bestDirty, m);
      if (d < bestDirty || (d == bestDirty && age < bestAge)) {
        bestDirty = d;
        bestSrc = sIdx;
        bestMask = m;
        bestAge = age;
      }
    }
  }

  if (bestSrc >= 0 && bestDirty == 0) {
    StateT &src = stmSlots[(size_t)bestSrc];
    const bool metaExact =
        (src.prevInput.usKingSq == cur.usKingSq &&
         src.prevInput.themKingSq == cur.themKingSq &&
         src.prevInput.chebIdx == cur.chebIdx &&
         std::memcmp(src.prevInput.bypassBits + 2, cur.bypassBits + 2,
                     10 * sizeof(uint64_t)) == 0 &&
         (globalsInHead || std::memcmp(src.oldGlobalV.data(), cur.global,
                                       sizeof(float) * NET_GLOBALS) == 0));
    if (metaExact) {
      bool expertsReady = true;
      for (int k = 0; k < activeExpertCount; ++k) {
        if (src.exValid[(size_t)active_experts[k]] == 0) {
          expertsReady = false;
          break;
        }
      }
      if (!expertsReady) {
        ensureExpertsFn(src);
      }
      if (!dstEligible && bestSrc != dstIdx) {
        validMask &= ~(1u << dstIdx);
      }
      return &src;
    }
  }

  auto unpackDirtyMask = [](uint16_t mask, std::array<int, 12> &dirty) {
    int cnt = 0;
    uint32_t m = mask;
    while (m) {
#if defined(__clang__) || defined(__GNUC__)
      dirty[(size_t)cnt++] = __builtin_ctz(m);
#else
      int b = 0;
      while (((m >> b) & 1u) == 0u)
        ++b;
      dirty[(size_t)cnt++] = b;
#endif
      m &= (m - 1u);
    }
    return cnt;
  };

  if (dstEligible && dstDirty <= bestDirty + 1 && dstDirty <= 10) {
    std::array<int, 12> dirty{};
    const int dirtyCount = unpackDirtyMask(dstMask, dirty);
    updateFn(dst, dirty.data(), dirtyCount);
    ++dst.evalsSinceFull;
    stmSlotAge[(size_t)dstIdx] = dst.evalsSinceFull;
    std::memcpy(stmSlotBits[(size_t)dstIdx].data(), cur.branchBits,
                sizeof(cur.branchBits));
    validMask |= (1u << dstIdx);
  } else if (bestSrc >= 0 && bestDirty <= 9) {
    const StateT &src = stmSlots[(size_t)bestSrc];
    std::array<int, 12> dirty{};
    const int dirtyCount = unpackDirtyMask(bestMask, dirty);
    copy_compact_state_fields<StateT, BranchElemT>(dst, src, active_experts,
                                                   activeExpertCount, ebo,
                                                   globalsInHead);
    updateFn(dst, dirty.data(), dirtyCount);
    dst.evalsSinceFull = src.evalsSinceFull + 1;
    stmSlotAge[(size_t)dstIdx] = dst.evalsSinceFull;
    std::memcpy(stmSlotBits[(size_t)dstIdx].data(), cur.branchBits,
                sizeof(cur.branchBits));
    validMask |= (1u << dstIdx);
  } else {
    rebuildFn(dst);
    dst.evalsSinceFull = 0;
    stmSlotAge[(size_t)dstIdx] = 0;
    std::memcpy(stmSlotBits[(size_t)dstIdx].data(), cur.branchBits,
                sizeof(cur.branchBits));
    validMask |= (1u << dstIdx);
    totalRebuilds.fetch_add(1, std::memory_order_relaxed);
  }
  return &dst;
}
} // namespace

WDLConverter::WDL EvalContextMoECache::evaluateWDL(const Board &board,
                                                   int ply) {
  if (cfg_.expertPoolMode == ExpertPoolMode::Flat &&
      cfg_.branchConvLayers == 3 && sharedModel_) {
    ensureCompactBuffers();
    CompactFactorizedInput cur;
    FactorizedFeatureExtractor::fill_compact_rich(board, cur);

    int active_e0 = 0;
    int active_e1 = 1;
    float active_w0 = 0.5f;
    float active_w1 = 0.5f;
    const int activeExpertCount =
        MoERouting::route_and_collapse_top2_base_experts(
            cur, active_e0, active_e1, active_w0, active_w1);
    const bool useDominantExpertOnly = (activeExpertCount == 1);
    const int active_experts[2] = {active_e0, active_e1};

    const int stm = (board.sideToMove() == Color::WHITE) ? 1 : 0;
    const bool globalsInHead =
        (sharedModel_->weights.globalInjectMode == GlobalInjectMode::ExpertHidden);

#if IO_CHESS_HAS_NEON_FP16
    if (useHybridFP16_ && compactSlotsF16_ && compactScratchF16_) {
#if defined(__ARM_FEATURE_FP16_FML)
      constexpr uint32_t kMaxF16RebuildInterval = 256u;
#else
      constexpr uint32_t kMaxF16RebuildInterval = 64u;
#endif
      const uint32_t effectiveRebuild =
          (rebuildEveryNEvals_ == 0)
              ? kMaxF16RebuildInterval
              : std::min<uint32_t>(static_cast<uint32_t>(rebuildEveryNEvals_),
                                     kMaxF16RebuildInterval);
      MoECompactStateF16F32Acc *usedSlot =
          evaluate_compact_slots<MoECompactStateF16F32Acc, kPlySlots, float16_t>(
              *compactSlotsF16_, *compactSlotBitsF16_, compactSlotAgeF16_,
              compactValidMaskF16_[(size_t)stm], cur, stm, ply,
              effectiveRebuild, active_experts, activeExpertCount,
              sharedModel_->weights.ebo, globalsInHead, totalRebuilds_,
              [&](MoECompactStateF16F32Acc &dst, const int *dirty, int dc) {
                update_incremental_f16_f32acc(
                    sharedModel_->weights, sharedModel_->packedWeightsF16, dst,
                    *compactScratchF16_, cur, dirty, dc, active_experts,
                    activeExpertCount, branchOutputCacheF16_.get());
              },
              [&](MoECompactStateF16F32Acc &dst) {
                full_rebuild_f16_f32acc(
                    sharedModel_->weights, sharedModel_->packedWeightsF16, dst,
                    *compactScratchF16_, cur, active_experts, activeExpertCount,
                    branchOutputCacheF16_.get());
              },
              [&](MoECompactStateF16F32Acc &src) {
                for (int k = 0; k < activeExpertCount; ++k) {
                  const int e = active_experts[k];
                  if (src.exValid[(size_t)e] == 0) {
                    rebuild_compact_expert_f16_f32acc(
                        sharedModel_->weights, sharedModel_->packedWeightsF16,
                        src, *compactScratchF16_, e);
                  }
                }
              });

      float wdl[3] = {0.0f, 0.0f, 0.0f};
      if (useDominantExpertOnly) {
        run_active_expert_f16_f32acc(sharedModel_->weights,
                                     sharedModel_->packedWeightsF16, *usedSlot,
                                     active_e0, wdl, cur.global);
      } else {
        run_top2_experts_f16_f32acc(sharedModel_->weights,
                                    sharedModel_->packedWeightsF16, *usedSlot,
                                    active_e0, active_e1, active_w0, active_w1,
                                    wdl, cur.global);
      }
      return {wdl[0], wdl[1], wdl[2]};
    }
#endif

#if IO_CHESS_HAS_AVX2_F16C
    const PackedWeightsF16C *f16c =
        useHybridFP16_ ? &sharedModel_->packedWeightsF16C : nullptr;
#endif
    MoECompactState *usedSlot =
        evaluate_compact_slots<MoECompactState, kPlySlots, float>(
            *compactSlots_, *compactSlotBits_, compactSlotAge_,
            compactValidMask_[(size_t)stm],
            cur, stm, ply, static_cast<uint32_t>(rebuildEveryNEvals_),
            active_experts, activeExpertCount, sharedModel_->weights.ebo,
            globalsInHead, totalRebuilds_,
            [&](MoECompactState &dst, const int *dirty, int dc) {
              update_incremental_compact(
                  sharedModel_->weights, sharedModel_->packedWeights, dst,
                  *compactScratch_, cur, dirty, dc, active_experts,
                  activeExpertCount, branchOutputCache_.get()
#if IO_CHESS_HAS_AVX2_F16C
                  ,
                  f16c
#endif
              );
            },
            [&](MoECompactState &dst) {
              full_rebuild_compact(
                  sharedModel_->weights, sharedModel_->packedWeights, dst,
                  *compactScratch_, cur, active_experts, activeExpertCount,
                  branchOutputCache_.get()
#if IO_CHESS_HAS_AVX2_F16C
                  ,
                  f16c
#endif
              );
            },
            [&](MoECompactState &src) {
              for (int k = 0; k < activeExpertCount; ++k) {
                const int e = active_experts[k];
                if (src.exValid[(size_t)e] == 0) {
                  rebuild_compact_expert(sharedModel_->weights,
                                         sharedModel_->packedWeights, src,
                                         *compactScratch_, e
#if IO_CHESS_HAS_AVX2_F16C
                                         ,
                                         f16c
#endif
                  );
                }
              }
            });

    float wdl[3] = {0.0f, 0.0f, 0.0f};
    if (useDominantExpertOnly) {
      run_active_expert_compact(sharedModel_->weights, *usedSlot, active_e0,
                                wdl, &sharedModel_->packedWeights, cur.global
#if IO_CHESS_HAS_AVX2_F16C
                                ,
                                f16c
#endif
      );
    } else {
      run_top2_experts_compact(sharedModel_->weights, *usedSlot, active_e0,
                               active_e1, active_w0, active_w1, wdl,
                               &sharedModel_->packedWeights, cur.global
#if IO_CHESS_HAS_AVX2_F16C
                               ,
                               f16c
#endif
      );
    }
    return {wdl[0], wdl[1], wdl[2]};
  }

  FactorizedInput &cur = nonFlatState_->scratchInput;
  FactorizedFeatureExtractor::fill_input_rich(board, cur);

  const int stm_bucket = (board.sideToMove() == Color::WHITE) ? 1 : 0;
  MoEDoubleAccumulator &model = nonFlatState_->models[(size_t)stm_bucket];
  FactorizedInput &prevInput = nonFlatState_->prevInputByStm[(size_t)stm_bucket];
  bool &hasPrev = hasPrevByStm_[(size_t)stm_bucket];

  int active_e0 = 0;
  int active_e1 = 1;
  float active_w0 = 0.5f;
  float active_w1 = 0.5f;
  MoERouting::route_top2_base_experts(cur, active_e0, active_e1, active_w0,
                                      active_w1);
  const int activeExpertCount =
      MoERouting::collapse_top2_if_dominant(active_w0, active_w1);
  const bool useDominantExpertOnly = (activeExpertCount == 1);
  const int active_experts[2] = {active_e0, active_e1};

  bool didFullRebuild = false;
  const bool forcePeriodicRebuild =
      rebuildEveryNEvals_ > 0 && evalsSinceFullByStm_[(size_t)stm_bucket] >=
                                     static_cast<uint32_t>(rebuildEveryNEvals_);

  if (!hasPrev || forcePeriodicRebuild) {
    model.full_rebuild_accumulators(cur, active_experts, activeExpertCount);
    hasPrev = true;
    didFullRebuild = true;
  } else {
    std::array<int, 12> dirty{};
    int dirtyCount = 0;
    for (int b = 0; b < 12; ++b) {
      if (branch_planes_changed(cur, prevInput, b))
        dirty[(size_t)dirtyCount++] = b;
    }

    if (dirtyCount > 6) {
      model.full_rebuild_accumulators(cur, active_experts, activeExpertCount);
      didFullRebuild = true;
    } else {
      model.update_incremental(cur, prevInput, dirty.data(), dirtyCount,
                               active_experts, activeExpertCount);
    }
  }

  float wdl[3] = {0.0f, 0.0f, 0.0f};
  if (useDominantExpertOnly) {
    model.run_active_expert(active_e0, wdl, cur.global);
  } else {
    model.run_top2_experts(active_e0, active_e1, active_w0, active_w1, wdl,
                           cur.global);
  }

  prevInput = cur;

  if (didFullRebuild) {
    totalRebuilds_.fetch_add(1, std::memory_order_relaxed);
    evalsSinceFullByStm_[(size_t)stm_bucket] = 0;
  } else {
    ++evalsSinceFullByStm_[(size_t)stm_bucket];
  }

  return {wdl[0], wdl[1], wdl[2]};
}

float EvalContextMoECache::applyEvalNormalization(float raw_eval,
                                                  const Board &board) const {
  if (!enableEvalNormalization_)
    return std::clamp(raw_eval, -15000.0f, 15000.0f);

  int total_mat = 0;
  total_mat += board.pieces(PieceType::PAWN).count() * 100;
  total_mat += board.pieces(PieceType::KNIGHT).count() * 320;
  total_mat += board.pieces(PieceType::BISHOP).count() * 330;
  total_mat += board.pieces(PieceType::ROOK).count() * 500;
  total_mat += board.pieces(PieceType::QUEEN).count() * 900;

  float multiplier =
      (static_cast<float>(evalScaleBase_) +
       static_cast<float>(total_mat) / static_cast<float>(evalScaleWeight_)) /
      1024.0f;

  const Color us = board.sideToMove();
  const bool weAreWinning = (raw_eval > 0.0f);
  const bool theyHaveNoPawns = board.pieces(PieceType::PAWN, ~us).empty();
  const bool weHaveNoPawns = board.pieces(PieceType::PAWN, us).empty();

  if ((weAreWinning && weHaveNoPawns) || (!weAreWinning && theyHaveNoPawns)) {
    multiplier -= 0.1f;
  }

  // Opposite-colored bishop endgame dampening (pure K+B+P vs K+B+P)
  const int wBishops = board.pieces(PieceType::BISHOP, Color::WHITE).count();
  const int bBishops = board.pieces(PieceType::BISHOP, Color::BLACK).count();
  if (wBishops == 1 && bBishops == 1 &&
      board.pieces(PieceType::QUEEN).empty() &&
      board.pieces(PieceType::ROOK).empty() &&
      board.pieces(PieceType::KNIGHT).empty()) {
    const Square wb = board.pieces(PieceType::BISHOP, Color::WHITE).lsb();
    const Square bb = board.pieces(PieceType::BISHOP, Color::BLACK).lsb();
    const int wbColor =
        (static_cast<int>(wb.file()) + static_cast<int>(wb.rank())) & 1;
    const int bbColor =
        (static_cast<int>(bb.file()) + static_cast<int>(bb.rank())) & 1;
    if (wbColor != bbColor) {
      multiplier *= 0.65f;
    }
  }

  // Insufficient winning chances dampening in pawnless/queenless endgames
  if (raw_eval != 0.0f && board.pieces(PieceType::QUEEN).empty()) {
    const Color winner = weAreWinning ? us : ~us;
    const Color loser = ~winner;
    const int wP = board.pieces(PieceType::PAWN, winner).count();
    if (wP == 0) {
      const int wN = board.pieces(PieceType::KNIGHT, winner).count();
      const int wB = board.pieces(PieceType::BISHOP, winner).count();
      const int wR = board.pieces(PieceType::ROOK, winner).count();
      const int lP = board.pieces(PieceType::PAWN, loser).count();
      const int lN = board.pieces(PieceType::KNIGHT, loser).count();
      const int lB = board.pieces(PieceType::BISHOP, loser).count();
      const int lR = board.pieces(PieceType::ROOK, loser).count();
      if (wR == 0 && wB == 0 && wN <= 2 && (lP + lN + lB + lR) == 0) {
        multiplier *= 0.05f;
      } else if (wR == 0 && (wN + wB) <= 1) {
        multiplier *= 0.10f;
      } else if (lP == 0 && wR == 1 && (wN + wB) == 0 && lR == 0 &&
                 (lN + lB) == 1) {
        multiplier *= 0.35f;
      } else if (lP == 0 && wR == 1 && lR == 1 &&
                 (wN + wB + lN + lB) == 0) {
        multiplier *= 0.15f;
      }
    }
  }

  multiplier = std::max(0.05f, multiplier);
  const float scaled = raw_eval * multiplier;
  return std::clamp(scaled, -15000.0f, 15000.0f);
}

int EvalContextMoECache::drawScore(const Board &board) const {
  if (std::abs(wdlConverter_.aggression) < 1e-6f) {
    return SearchConstants::DRAW_SCORE;
  }
  const float aggSign = (board.sideToMove() == rootColor_) ? 1.0f : -1.0f;
  const float raw =
      static_cast<float>(wdlConverter_.convert(0.0f, 1.0f, 0.0f, aggSign));
  return static_cast<int>(std::lround(applyEvalNormalization(raw, board)));
}

namespace {
inline float computeEndgameMopup(const Board &board, float normEval) {
  const int wCount = board.us(Color::WHITE).count();
  const int bCount = board.us(Color::BLACK).count();
  if (wCount > 2 && bCount > 2) {
    return 0.0f;
  }
  const bool bareKingMode =
      ((wCount == 1 && bCount > 1) || (bCount == 1 && wCount > 1));
  bool lonePawnMode = false;
  float loneScale = 1.0f;
  Color winner = Color::WHITE;
  if (bareKingMode) {
    winner = (bCount == 1) ? Color::WHITE : Color::BLACK;
    const float winnerEval =
        (winner == board.sideToMove()) ? normEval : -normEval;
    if (winnerEval <= 0.0f) {
      return 0.0f;
    }
  } else {
    auto nonPawnMat = [&](Color c) {
      return board.pieces(PieceType::KNIGHT, c).count() * 320 +
             board.pieces(PieceType::BISHOP, c).count() * 330 +
             board.pieces(PieceType::ROOK, c).count() * 500 +
             board.pieces(PieceType::QUEEN, c).count() * 900;
    };
    const int wNp = nonPawnMat(Color::WHITE);
    const int bNp = nonPawnMat(Color::BLACK);
    const int wP = board.pieces(PieceType::PAWN, Color::WHITE).count();
    const int bP = board.pieces(PieceType::PAWN, Color::BLACK).count();
    if (bCount == 2 && bNp == 0 && bP == 1 && wNp >= 500) {
      winner = Color::WHITE;
      lonePawnMode = true;
    } else if (wCount == 2 && wNp == 0 && wP == 1 && bNp >= 500) {
      winner = Color::BLACK;
      lonePawnMode = true;
    } else {
      return 0.0f;
    }
    const float winnerEval =
        (winner == board.sideToMove()) ? normEval : -normEval;
    if (winnerEval <= 350.0f) {
      return 0.0f;
    }
    loneScale = 0.5f * std::clamp((winnerEval - 350.0f) / 300.0f, 0.0f, 1.0f);
  }

  const Color loser = ~winner;
  const int winnerCount = (winner == Color::WHITE) ? wCount : bCount;

  const int q = board.pieces(PieceType::QUEEN, winner).count();
  const int r = board.pieces(PieceType::ROOK, winner).count();
  const int bi = board.pieces(PieceType::BISHOP, winner).count();
  const int kn = board.pieces(PieceType::KNIGHT, winner).count();
  bool hasOppositeColoredBishops = false;
  if (bi >= 2) {
    constexpr uint64_t kLightSquares = 0x55AA55AA55AA55AAULL;
    const uint64_t bBits = board.pieces(PieceType::BISHOP, winner).getBits();
    hasOppositeColoredBishops =
        (bBits & kLightSquares) != 0ULL && (bBits & ~kLightSquares) != 0ULL;
  }
  if (!(q > 0 || r > 0 || hasOppositeColoredBishops || (bi >= 1 && kn >= 1)))
    return 0.0f;

  const Square lk = board.kingSq(loser);
  const Square wk = board.kingSq(winner);
  const int lf = static_cast<int>(lk.file());
  const int lr = static_cast<int>(lk.rank());
  const int wf = static_cast<int>(wk.file());
  const int wr = static_cast<int>(wk.rank());

  const int cmd = (lf < 4 ? 3 - lf : lf - 4) + (lr < 4 ? 3 - lr : lr - 4);
  const int md = std::abs(lf - wf) + std::abs(lr - wr);
  int term = 70 * cmd + 15 * (14 - md);

  if (winnerCount == 3 && bi == 1 && kn == 1) {
    const Square bsq = board.pieces(PieceType::BISHOP, winner).lsb();
    const bool light = ((static_cast<int>(bsq.file()) + static_cast<int>(bsq.rank())) & 1) == 1;
    const int d1 = light ? (std::abs(lf - 0) + std::abs(lr - 7))
                         : (std::abs(lf - 0) + std::abs(lr - 0));
    const int d2 = light ? (std::abs(lf - 7) + std::abs(lr - 0))
                         : (std::abs(lf - 7) + std::abs(lr - 7));
    const int dmin = std::min(d1, d2);
    term += 80 * (7 - dmin);
  }

  if (lonePawnMode) {
    term = static_cast<int>(std::lround(static_cast<float>(term) * loneScale));
  }

  return static_cast<float>((winner == board.sideToMove()) ? term : -term);
}
} // namespace

float EvalContextMoECache::evaluate(const Board &board, int ply) {
  const WDLConverter::WDL wdl = evaluateWDL(board, ply);
  const float aggSign = (board.sideToMove() == rootColor_) ? 1.0f : -1.0f;
  const float raw_eval = static_cast<float>(
      wdlConverter_.convert(wdl.win, wdl.draw, wdl.loss, aggSign));
  float norm = applyEvalNormalization(raw_eval, board);
  const float absNorm = std::abs(norm);
  if (absNorm > 1800.0f) {
    auto sideMat = [&](Color c) {
      return board.pieces(PieceType::PAWN, c).count() * 100 +
             board.pieces(PieceType::KNIGHT, c).count() * 320 +
             board.pieces(PieceType::BISHOP, c).count() * 330 +
             board.pieces(PieceType::ROOK, c).count() * 500 +
             board.pieces(PieceType::QUEEN, c).count() * 900;
    };
    const Color us = board.sideToMove();
    const int matDiff = sideMat(us) - sideMat(~us);
    if ((norm > 0.0f && matDiff > 0) || (norm < 0.0f && matDiff < 0)) {
      const float ramp = std::clamp((absNorm - 1800.0f) / 800.0f, 0.0f, 1.0f);
      norm +=
          ramp * std::clamp(static_cast<float>(matDiff) * 0.05f, -300.0f, 300.0f);
    }
  }
  const float mopup = computeEndgameMopup(board, norm);
  return std::clamp(norm + mopup, -15000.0f, 15000.0f);
}
