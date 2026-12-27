/**
 * @file TT.cpp
 * @brief Transposition Table (TT) implementation.
 *
 * A lock-less, aging-based hash table that caches previously evaluated
 * positions to dramatically reduce the search tree size. Includes methods for
 * saving, probing, and prefetching.
 * @ingroup engine
 */
#include "TT.h"
#include "../Types.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>

#ifdef __linux__
#include <sys/mman.h>
#endif

namespace {
constexpr std::array<char, 8> kTTFileMagic = {'I', 'O', 'T', 'T',
                                              'F', 'U', 'L', 'L'};
constexpr uint32_t kTTFileVersion = 2;

struct TTFileHeader {
  char magic[8];
  uint32_t version;
  uint64_t clusterCount;
  uint8_t currentAge;
  uint8_t reserved[7];
};

struct TTDiskCluster {
  uint64_t entryData[3];
  uint64_t entrySignature[3];
  uint64_t evalSlots[2];
};
static_assert(sizeof(TTDiskCluster) == 64, "TTDiskCluster must stay 64 bytes");
} // namespace

TranspositionTable::~TranspositionTable() {
  if (table_) {
#ifdef __linux__
    if (usingHugePages_) {
      munmap(table_, clusterCount_ * sizeof(Cluster));
    } else {
      free(table_);
    }
#else
    free(table_);
#endif
  }
}

void TranspositionTable::resize(size_t mb) {
  [[maybe_unused]] size_t oldClusterCount = clusterCount_;
  constexpr uint64_t kMaxClusters =
      static_cast<uint64_t>(std::numeric_limits<size_t>::max()) /
      sizeof(Cluster);
  const uint64_t bytes64 = static_cast<uint64_t>(mb) * 1024ULL * 1024ULL;
  const uint64_t requested64 =
      std::min<uint64_t>(bytes64 / sizeof(Cluster), kMaxClusters);
  const size_t requested = static_cast<size_t>(requested64);

  // Power-of-two sizing for fast masking (guarded against shift overflow)
  size_t newClusterCount = 1;
  while (newClusterCount <= requested / 2)
    newClusterCount <<= 1;

  // Free old table
  if (table_) {
#ifdef __linux__
    if (usingHugePages_) {
      munmap(table_, oldClusterCount * sizeof(Cluster));
    } else {
      free(table_);
    }
#else
    free(table_);
#endif
    table_ = nullptr;
  }
  clusterCount_ = 0;
  indexMask_ = 0;

  size_t allocSize = newClusterCount * sizeof(Cluster);

#ifdef __linux__
  // Try Linux Huge Pages first (requires: sudo sysctl -w vm.nr_hugepages=N)
  table_ = static_cast<Cluster *>(
      mmap(nullptr, allocSize, PROT_READ | PROT_WRITE,
           MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0));

  if (table_ != MAP_FAILED) {
    usingHugePages_ = true;
    clusterCount_ = newClusterCount;
    indexMask_ = clusterCount_ - 1;
    std::cout << "info string TT: Using Linux Huge Pages (" << mb << " MB, "
              << clusterCount_ << " clusters)" << std::endl;
  } else {
    usingHugePages_ = false;
    table_ = nullptr;
    // Fallback to aligned_alloc
    table_ = static_cast<Cluster *>(aligned_alloc(64, allocSize));
    if (!table_) {
      std::cerr << "FATAL: TT allocation failed!" << std::endl;
      return;
    }
    clusterCount_ = newClusterCount;
    indexMask_ = clusterCount_ - 1;
    std::cout << "info string TT: Using aligned_alloc (" << mb << " MB)"
              << std::endl;
  }
#else
  // macOS/Windows: Use aligned_alloc or posix_memalign
  usingHugePages_ = false;
  if (posix_memalign(reinterpret_cast<void **>(&table_), 64, allocSize) != 0) {
    std::cerr << "FATAL: TT allocation failed!" << std::endl;
    table_ = nullptr;
    return;
  }
  clusterCount_ = newClusterCount;
  indexMask_ = clusterCount_ - 1;
  std::cout << "info string TT: 3+1 Cluster (" << mb << " MB, " << clusterCount_
            << " clusters)" << std::endl;
#endif

  clear();
}

void TranspositionTable::clear() {
  if (!table_)
    return;
  std::memset(table_, 0, clusterCount_ * sizeof(Cluster));
  currentAge_.store(0, std::memory_order_relaxed);
}

void TranspositionTable::prefetch(uint64_t key) const {
  if (!table_)
    return;
  __builtin_prefetch(&table_[index(key)]);
}

bool TranspositionTable::probe(uint64_t key, int depth, int &score,
                               Move &bestMove, int &entryDepth,
                               Bound &entryBound) const {
  if (disableTT_.load(std::memory_order_relaxed) || !table_)
    return false;

  const Cluster &cluster = table_[index(key)];
  int maxMoveDepth = -1000;
  int maxScorePriority = -1000;
  int maxCutoffPriority = -1000;
  bool foundCutoff = false;

  // Check all 3 slots in the cluster
  for (int i = 0; i < 3; ++i) {
    uint64_t d;
    if (cluster.entries[i].probe(key, d)) {
      // Found matching entry (verified against full 64-bit Zobrist key)
      uint16_t move = TTEntry::getMove(d);
      uint8_t eDepth = TTEntry::getDepth(d);
      uint8_t eAge = TTEntry::getAge(d);
      Bound boundRaw = TTEntry::getBound(d);

      // Strip Lazy Flag for logic
      Bound bound = static_cast<Bound>(static_cast<uint8_t>(boundRaw) & 0x3);
      int16_t eScore = TTEntry::getScore(d);
      int priority = static_cast<int>(eDepth) - ageDiff(eAge);

      if (move != 0 && priority > maxMoveDepth) {
        maxMoveDepth = priority;
        bestMove = Move(move);
      }

      // Depth check for score cutoff
      if (static_cast<int>(eDepth) >= depth) {
        if (!foundCutoff || priority > maxCutoffPriority) {
          maxCutoffPriority = priority;
          score = eScore;
          entryDepth = static_cast<int>(eDepth);
          entryBound = bound;
          foundCutoff = true;
        }
      } else if (!foundCutoff && priority > maxScorePriority) {
        maxScorePriority = priority;
        score = eScore;
        entryDepth = static_cast<int>(eDepth);
        entryBound = bound;
      }
    }
  }

  return foundCutoff;
}

bool TranspositionTable::probeWithEval(uint64_t key, int depth, int &score,
                                       Move &bestMove, int &entryDepth,
                                       Bound &entryBound, bool wantEval,
                                       int16_t &staticEval, bool &hasStaticEval,
                                       bool *outTtPv) const {
  hasStaticEval = false;
  if (outTtPv)
    *outTtPv = false;
  if (disableTT_.load(std::memory_order_relaxed) || !table_)
    return false;

  const Cluster &cluster = table_[index(key)];
  int maxMoveDepth = -1000;
  int maxScorePriority = -1000;
  int maxCutoffPriority = -1000;
  bool foundCutoff = false;
  bool foundTtPv = false;
  int16_t fallbackEval = SearchConstants::INVALID_EVAL;
  bool hasFallbackEval = false;

  for (int i = 0; i < 3; ++i) {
    uint64_t d;
    if (cluster.entries[i].probe(key, d)) {
      uint16_t move = TTEntry::getMove(d);
      uint8_t eDepth = TTEntry::getDepth(d);
      uint8_t eAge = TTEntry::getAge(d);
      Bound boundRaw = TTEntry::getBound(d);

      if ((static_cast<uint8_t>(boundRaw) &
           static_cast<uint8_t>(Bound::PV_MASK)) != 0) {
        foundTtPv = true;
      }

      Bound bound = static_cast<Bound>(static_cast<uint8_t>(boundRaw) & 0x3);
      int16_t eScore = TTEntry::getScore(d);
      int priority = static_cast<int>(eDepth) - ageDiff(eAge);

      if (move != 0 && priority > maxMoveDepth) {
        maxMoveDepth = priority;
        bestMove = Move(move);
      }

      if (static_cast<int>(eDepth) >= depth) {
        if (!foundCutoff || priority > maxCutoffPriority) {
          maxCutoffPriority = priority;
          score = eScore;
          entryDepth = static_cast<int>(eDepth);
          entryBound = bound;
          foundCutoff = true;
        }
      } else if (!foundCutoff && priority > maxScorePriority) {
        maxScorePriority = priority;
        score = eScore;
        entryDepth = static_cast<int>(eDepth);
        entryBound = bound;
      }

      if (wantEval && !hasFallbackEval) {
        int16_t sEval = TTEntry::getStaticEval(d);
        if (sEval != SearchConstants::INVALID_EVAL) {
          fallbackEval = sEval;
          hasFallbackEval = true;
        }
      }
    }
  }

  if (outTtPv)
    *outTtPv = foundTtPv;

  if (wantEval) {
    if (cluster.eval.probe(key, staticEval)) {
      hasStaticEval = true;
    } else if (hasFallbackEval) {
      staticEval = fallbackEval;
      hasStaticEval = true;
    }
  }

  return foundCutoff;
}

Move TranspositionTable::probeMove(uint64_t key) const {
  if (disableTT_.load(std::memory_order_relaxed) || !table_)
    return Move(Move::NO_MOVE);

  const Cluster &cluster = table_[index(key)];
  Move bestFound = Move(Move::NO_MOVE);
  int maxDepth = -1000;

  for (int i = 0; i < 3; ++i) {
    uint64_t d;
    if (cluster.entries[i].probe(key, d)) {
      uint16_t move = TTEntry::getMove(d);
      uint8_t eAge = TTEntry::getAge(d);
      if (move != 0) {
        int eDepth = static_cast<int>(TTEntry::getDepth(d));
        int priority = eDepth - ageDiff(eAge);

        if (priority > maxDepth) {
          maxDepth = priority;
          bestFound = Move(move);
        }
      }
    }
  }

  return bestFound;
}

std::optional<int> TranspositionTable::probeScore(uint64_t key) const {
  if (disableTT_.load(std::memory_order_relaxed) || !table_)
    return std::nullopt;

  const Cluster &cluster = table_[index(key)];
  std::optional<int> bestScore = std::nullopt;
  int maxPriority = -1000;

  for (int i = 0; i < 3; ++i) {
    uint64_t d;
    if (cluster.entries[i].probe(key, d)) {
      uint8_t eAge = TTEntry::getAge(d);
      int eDepth = static_cast<int>(TTEntry::getDepth(d));
      int priority = eDepth - ageDiff(eAge);
      if (priority > maxPriority) {
        maxPriority = priority;
        bestScore = static_cast<int>(TTEntry::getScore(d));
      }
    }
  }

  return bestScore;
}

// --- Dedicated Eval Cache ---
bool TranspositionTable::probeEval(uint64_t key, int16_t &score) const {
  if (disableTT_.load(std::memory_order_relaxed) || !table_)
    return false;

  const Cluster &cluster = table_[index(key)];

  // 1. Check dedicated eval entry (fastest)
  if (cluster.eval.probe(key, score))
    return true;

  // 2. Fallback: Check search entries!
  // They contain staticEval, which might be valid even if search score isn't.
  for (int i = 0; i < 3; ++i) {
    uint64_t d;
    if (cluster.entries[i].probe(key, d)) {
      // Found signature match -> return the stored static eval
      score = TTEntry::getStaticEval(d);

      // Filter out invalid static evals
      if (score == SearchConstants::INVALID_EVAL)
        continue;

      return true;
    }
  }

  return false;
}

void TranspositionTable::storeEval(uint64_t key, int16_t score) {
  if (disableTT_.load(std::memory_order_relaxed) || !table_)
    return;
  table_[index(key)].eval.store(key, score);
}

// --- Smart Replacement Store ---
void TranspositionTable::store(uint64_t key, int depth, int score, Bound bound,
                               Move bestMove, int staticEval, bool ttPv) {
  if (disableTT_.load(std::memory_order_relaxed) || !table_)
    return;

  Bound baseNewBound = static_cast<Bound>(static_cast<uint8_t>(bound) & 0x3);
  Bound packedBound =
      ttPv ? static_cast<Bound>(static_cast<uint8_t>(baseNewBound) |
                                static_cast<uint8_t>(Bound::PV_MASK))
           : baseNewBound;

  Cluster &cluster = table_[index(key)];
  TTEntry *replaceTarget = &cluster.entries[0];
  int minPriority = 100000;

  for (int i = 0; i < 3; ++i) {
    uint64_t d;
    if (cluster.entries[i].probe(key, d)) {
      // Found exact key match.
      // Protect deep current-generation entries from being overwritten by
      // shallow stores (e.g., qsearch transpositions).
      uint8_t oldDepth = TTEntry::getDepth(d);
      uint8_t oldAge = TTEntry::getAge(d);
      Bound oldBoundRaw = TTEntry::getBound(d);
      Bound newBound = baseNewBound;
      const bool oldPv = (static_cast<uint8_t>(oldBoundRaw) &
                          static_cast<uint8_t>(Bound::PV_MASK)) != 0;
      if (oldPv) {
        packedBound = static_cast<Bound>(static_cast<uint8_t>(packedBound) |
                                         static_cast<uint8_t>(Bound::PV_MASK));
      }
      const bool sameGen = (ageDiff(oldAge) == 0);
      const bool protectDeep =
          sameGen &&
          ((depth == 0 && static_cast<int>(oldDepth) > 0) ||
           (newBound != Bound::EXACT && depth + 2 * static_cast<int>(ttPv) <=
                                            static_cast<int>(oldDepth) - 4));
      if (protectDeep) {
        const uint16_t oldMove = TTEntry::getMove(d);
        const uint16_t newMove = static_cast<uint16_t>(bestMove.move());
        const bool backfillMove = (oldMove == 0 && newMove != 0);
        if (backfillMove || (ttPv && !oldPv)) {
          uint16_t keepMove = backfillMove ? newMove : oldMove;
          Bound keepBound =
              ttPv ? static_cast<Bound>(static_cast<uint8_t>(oldBoundRaw) |
                                        static_cast<uint8_t>(Bound::PV_MASK))
                   : oldBoundRaw;
          cluster.entries[i].save(key, TTEntry::getScore(d),
                                  TTEntry::getStaticEval(d), oldDepth,
                                  keepBound, keepMove, oldAge);
        }
        return;
      }

      replaceTarget = &cluster.entries[i];

      // Preserve move if new entry has no move
      if (bestMove.move() == 0) {
        uint16_t oldMove = TTEntry::getMove(d);
        if (oldMove != 0)
          bestMove = Move(oldMove);
      }

      if (staticEval == SearchConstants::INVALID_EVAL) {
        int16_t oldStaticEval = TTEntry::getStaticEval(d);
        if (oldStaticEval != SearchConstants::INVALID_EVAL) {
          staticEval = oldStaticEval;
        }
      }
      break;
    }

    // Calculate replaceability score: prefer empty slots, then shallow/stale
    // entries
    d = __atomic_load_n(&cluster.entries[i].data, __ATOMIC_RELAXED);
    Bound storedBound = TTEntry::getBound(d);
    Bound storedBoundBase =
        static_cast<Bound>(static_cast<uint8_t>(storedBound) & 0x3);
    int priority;
    if (d == 0 || storedBoundBase == Bound::NONE) {
      priority = -100000;
    } else {
      uint8_t entryAge = TTEntry::getAge(d);
      uint8_t entryDepth = TTEntry::getDepth(d);

      int ageDelta = ageDiff(entryAge);
      priority = static_cast<int>(entryDepth) -
                 (ageDelta * 8); // Stale = lower priority

      // Bonus for EXACT entries (more valuable)
      if (storedBoundBase == Bound::EXACT)
        priority += 4;

      // Bonus for PV-node entries
      if (static_cast<uint8_t>(storedBound) &
          static_cast<uint8_t>(Bound::PV_MASK))
        priority += 2;

      // Bonus for having a move (valuable for ordering)
      if (TTEntry::getMove(d) != 0)
        priority += 2;
    }

    if (priority < minPriority) {
      minPriority = priority;
      replaceTarget = &cluster.entries[i];
    }
  }

  // Store the entry
  // Clamp score and staticEval to int16_t range to prevent overflow
  // but preserve INVALID_EVAL (32001) since it acts as a sentinel.
  int16_t clampedScore =
      static_cast<int16_t>(score == SearchConstants::INVALID_EVAL
                               ? score
                               : std::clamp(score, -32000, 32000));
  int16_t clampedEval =
      static_cast<int16_t>(staticEval == SearchConstants::INVALID_EVAL
                               ? staticEval
                               : std::clamp(staticEval, -32000, 32000));
  replaceTarget->save(key, clampedScore, clampedEval,
                      static_cast<uint8_t>(std::clamp(depth, 0, 255)),
                      packedBound, static_cast<uint16_t>(bestMove.move()),
                      currentAge_.load(std::memory_order_relaxed));
}

int TranspositionTable::hashfull() const {
  if (clusterCount_ == 0 || !table_)
    return 0;

  int used = 0;
  size_t samplesToCheck = std::min<size_t>(1000, clusterCount_);
  const uint8_t age = currentAge_.load(std::memory_order_relaxed);

  for (size_t i = 0; i < samplesToCheck; ++i) {
    const Cluster &cluster = table_[i];
    for (int j = 0; j < 3; ++j) {
      uint64_t d = __atomic_load_n(&cluster.entries[j].data, __ATOMIC_RELAXED);
      if (d != 0 && TTEntry::getAge(d) == age) {
        used++;
      }
    }
  }

  return (used * 1000) / static_cast<int>(samplesToCheck * 3);
}

void TranspositionTable::dumpToFile(const std::string &filename) const {
  if (!table_)
    return;

  std::ofstream out(filename, std::ios::binary);
  if (!out)
    return;

  // Header
  const uint8_t age = currentAge_.load(std::memory_order_relaxed);
  out.write(reinterpret_cast<const char *>(&clusterCount_),
            sizeof(clusterCount_));
  out.write(reinterpret_cast<const char *>(&age), sizeof(age));

  // Write non-empty entries
  for (size_t i = 0; i < clusterCount_; ++i) {
    const Cluster &cluster = table_[i];
    for (int j = 0; j < 3; ++j) {
      uint64_t d = __atomic_load_n(&cluster.entries[j].data, __ATOMIC_RELAXED);
      uint64_t s =
          __atomic_load_n(&cluster.entries[j].signature, __ATOMIC_RELAXED);
      if (d != 0) {
        out.write(reinterpret_cast<const char *>(&i), sizeof(i));
        out.write(reinterpret_cast<const char *>(&j), sizeof(j));
        out.write(reinterpret_cast<const char *>(&d), sizeof(d));
        out.write(reinterpret_cast<const char *>(&s), sizeof(s));
      }
    }
  }
}

bool TranspositionTable::saveFullToFile(const std::string &filename) const {
  if (!table_)
    return false;

  std::ofstream out(filename, std::ios::binary);
  if (!out)
    return false;

  TTFileHeader header{};
  std::memcpy(header.magic, kTTFileMagic.data(), kTTFileMagic.size());
  header.version = kTTFileVersion;
  header.clusterCount = static_cast<uint64_t>(clusterCount_);
  header.currentAge = currentAge_.load(std::memory_order_relaxed);

  out.write(reinterpret_cast<const char *>(&header), sizeof(header));
  if (!out)
    return false;

  for (size_t i = 0; i < clusterCount_; ++i) {
    const Cluster &cluster = table_[i];
    TTDiskCluster dc{};

    for (int j = 0; j < 3; ++j) {
      dc.entryData[j] =
          __atomic_load_n(&cluster.entries[j].data, __ATOMIC_RELAXED);
      dc.entrySignature[j] =
          __atomic_load_n(&cluster.entries[j].signature, __ATOMIC_RELAXED);
    }

    for (int j = 0; j < 2; ++j) {
      dc.evalSlots[j] =
          __atomic_load_n(&cluster.eval.slots[j], __ATOMIC_RELAXED);
    }

    out.write(reinterpret_cast<const char *>(&dc), sizeof(dc));
    if (!out)
      return false;
  }

  return true;
}

bool TranspositionTable::loadFullFromFile(const std::string &filename) {
  if (!table_)
    return false;

  std::ifstream in(filename, std::ios::binary);
  if (!in)
    return false;

  TTFileHeader header{};
  in.read(reinterpret_cast<char *>(&header), sizeof(header));
  if (!in)
    return false;

  if (std::memcmp(header.magic, kTTFileMagic.data(), kTTFileMagic.size()) !=
      0) {
    std::cerr << "info string TT load failed: invalid file magic" << std::endl;
    return false;
  }
  if (header.version != kTTFileVersion) {
    std::cerr << "info string TT load failed: unsupported version "
              << header.version << std::endl;
    return false;
  }
  if (header.clusterCount != static_cast<uint64_t>(clusterCount_)) {
    std::cerr
        << "info string TT load failed: hash size mismatch (file clusters="
        << header.clusterCount << ", engine clusters=" << clusterCount_ << ")"
        << std::endl;
    return false;
  }

  for (size_t i = 0; i < clusterCount_; ++i) {
    TTDiskCluster dc{};
    in.read(reinterpret_cast<char *>(&dc), sizeof(dc));
    if (!in) {
      clear();
      return false;
    }

    Cluster &cluster = table_[i];
    for (int j = 0; j < 3; ++j) {
      __atomic_store_n(&cluster.entries[j].signature, dc.entrySignature[j],
                       __ATOMIC_RELAXED);
      __atomic_store_n(&cluster.entries[j].data, dc.entryData[j],
                       __ATOMIC_RELAXED);
    }

    for (int j = 0; j < 2; ++j) {
      __atomic_store_n(&cluster.eval.slots[j], dc.evalSlots[j],
                       __ATOMIC_RELAXED);
    }
  }

  currentAge_.store(header.currentAge & 0x1F, std::memory_order_relaxed);
  return true;
}