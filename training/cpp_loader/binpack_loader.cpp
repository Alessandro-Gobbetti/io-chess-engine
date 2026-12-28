/**
 * @file binpack_loader.cpp
 * @brief Multi-source interleaved .binpack streamer with reservoir shuffling
 *        and multi-threaded C++ FactorizedFeatureExtractor + MoERouting.
 *
 * Exports a clean C ABI consumed by training/binpack_dataset.py via ctypes.
 */

#include "binpack_reader.hpp"
#include "ExpertRouter.hpp"
#include "FactorizedFeatureExtractor.hpp"
#include "MoERouting.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

struct ShuffleRecord {
  chess::PackedBoard packed{};
  int16_t score = 0;
  int8_t result = 0;
  uint8_t source_id = 0;
  uint16_t ply = 0;
  uint8_t is_score_only = 0;
  uint8_t pad = 0;
};
static_assert(sizeof(ShuffleRecord) == 32, "ShuffleRecord must stay compact (32B)");

struct SourceState {
  std::vector<std::string> files;
  double weight = 1.0;
  uint8_t source_id = 0;
  bool force_score_only = false;

  size_t file_idx = 0;
  uint64_t file_offset = 0;
  uint64_t positions_read = 0;
  uint64_t epochs_completed = 0;
  std::unique_ptr<BinpackFileReader> reader;
};

struct LoaderConfig {
  int shuffle_buffer_size = 1000000;
  int num_threads = 4;
  int min_ply = 8;
  int max_abs_score = 30000;
  double tactical_keep_prob = 0.25;
  bool skip_in_check = true;
  double random_skip_prob = 0.5;
  int val_mod = 500;
  bool is_val_split = false;
  uint64_t seed = 42;
  bool loop = true;
};

static std::vector<std::string> split_file_list(const char *s) {
  std::vector<std::string> out;
  if (!s)
    return out;
  std::string cur;
  for (const char *p = s; *p; ++p) {
    if (*p == ',' || *p == '\n' || *p == ';' || *p == '\r') {
      if (!cur.empty()) {
        out.push_back(cur);
        cur.clear();
      }
    } else {
      cur.push_back(*p);
    }
  }
  if (!cur.empty())
    out.push_back(cur);
  return out;
}

class BinpackMultiLoader {
public:
  BinpackMultiLoader(const LoaderConfig &cfg,
                     std::vector<SourceState> sources)
      : cfg_(cfg), sources_(std::move(sources)), rng_(cfg.seed),
        uni_(0.0, 1.0) {
    if (sources_.empty())
      throw std::runtime_error("At least one binpack source is required");
    double wsum = 0.0;
    for (auto &src : sources_) {
      if (src.files.empty())
        throw std::runtime_error("Source has no .binpack files");
      wsum += std::max(0.0, src.weight);
    }
    if (wsum <= 0.0)
      throw std::runtime_error("Source weights must sum to > 0");
    cdf_.reserve(sources_.size());
    double acc = 0.0;
    for (auto &src : sources_) {
      acc += std::max(0.0, src.weight) / wsum;
      cdf_.push_back(acc);
    }
    cdf_.back() = 1.0;

    buffer_.reserve(static_cast<size_t>(std::max(1, cfg_.shuffle_buffer_size)));
    for (size_t i = 0; i < sources_.size(); ++i)
      open_reader(sources_[i], i, sources_[i].file_offset);
    prefill();
  }

  int next_batch(int batch_size,
                 int64_t *branch_bits,
                 int64_t *bypass_bits,
                 uint8_t *king_sqs,
                 float *globals_f32,
                 float *base_weights,
                 float *top2_weights,
                 int16_t *scores,
                 int8_t *results,
                 uint16_t *plies,
                 uint8_t *source_ids,
                 uint8_t *is_score_only) {
    if (batch_size <= 0)
      return 0;

    std::vector<ShuffleRecord> batch;
    batch.reserve(static_cast<size_t>(batch_size));

    for (int i = 0; i < batch_size; ++i) {
      if (buffer_.empty()) {
        ShuffleRecord rec;
        if (!read_one_filtered(rec))
          break;
        batch.push_back(rec);
        continue;
      }
      const size_t idx = static_cast<size_t>(rng_() % buffer_.size());
      batch.push_back(buffer_[idx]);

      ShuffleRecord replacement;
      if (read_one_filtered(replacement)) {
        buffer_[idx] = replacement;
      } else {
        buffer_[idx] = buffer_.back();
        buffer_.pop_back();
      }
    }

    const int n = static_cast<int>(batch.size());
    if (n == 0)
      return 0;

    const int nthreads =
        std::min(n, std::max(1, cfg_.num_threads));
    auto worker = [&](int tid) {
      const int start = (n * tid) / nthreads;
      const int end = (n * (tid + 1)) / nthreads;
      chess::Board board;
      CompactFactorizedInput feat;
      ExpertRouter::ExpertWeights ew{};

      for (int i = start; i < end; ++i) {
        const ShuffleRecord &rec = batch[static_cast<size_t>(i)];
        board = chess::Board::Compact::decode(rec.packed);
        FactorizedFeatureExtractor::fill_compact_rich(board, feat);
        ExpertRouter::compute_weights(feat, 0.0f, ew);

        int e0 = 0, e1 = 1;
        float w0 = 0.5f, w1 = 0.5f;
        const int active = MoERouting::route_and_collapse_top2_base_experts(
            feat, e0, e1, w0, w1);

        int64_t *bb_dst = &branch_bits[static_cast<size_t>(i) * 12 * 5];
        for (int g = 0; g < 12; ++g) {
          for (int p = 0; p < 5; ++p) {
            int64_t v = 0;
            std::memcpy(&v, &feat.branchBits[g][p], sizeof(int64_t));
            bb_dst[g * 5 + p] = v;
          }
        }

        int64_t *bp_dst = &bypass_bits[static_cast<size_t>(i) * 10];
        for (int bp = 0; bp < 10; ++bp) {
          int64_t v = 0;
          std::memcpy(&v, &feat.bypassBits[bp + 2], sizeof(int64_t));
          bp_dst[bp] = v;
        }

        uint8_t *k_dst = &king_sqs[static_cast<size_t>(i) * 3];
        k_dst[0] = feat.usKingSq;
        k_dst[1] = feat.themKingSq;
        k_dst[2] = feat.chebIdx;

        std::memcpy(&globals_f32[static_cast<size_t>(i) * 21], feat.global,
                    21 * sizeof(float));

        float *bw_dst = &base_weights[static_cast<size_t>(i) * 4];
        for (int e = 0; e < 4; ++e)
          bw_dst[e] = ew.weights[e];

        float *tw_dst = &top2_weights[static_cast<size_t>(i) * 4];
        tw_dst[0] = 0.0f;
        tw_dst[1] = 0.0f;
        tw_dst[2] = 0.0f;
        tw_dst[3] = 0.0f;
        tw_dst[e0] = w0;
        if (active == 2)
          tw_dst[e1] = w1;

        scores[i] = rec.score;
        results[i] = rec.result;
        plies[i] = rec.ply;
        source_ids[i] = rec.source_id;
        is_score_only[i] = rec.is_score_only;
      }
    };

    if (nthreads == 1 || n < 64) {
      worker(0);
    } else {
      std::vector<std::thread> threads;
      threads.reserve(static_cast<size_t>(nthreads));
      for (int t = 0; t < nthreads; ++t)
        threads.emplace_back(worker, t);
      for (auto &th : threads)
        th.join();
    }

    total_emitted_ += static_cast<uint64_t>(n);
    return n;
  }

  std::string get_state_json() const {
    std::ostringstream oss;
    oss << "{\"total_emitted\":" << total_emitted_
        << ",\"rng_calls\":" << rng_calls_
        << ",\"sources\":[";
    for (size_t i = 0; i < sources_.size(); ++i) {
      const auto &s = sources_[i];
      const uint64_t off = s.reader ? s.reader->current_offset() : s.file_offset;
      if (i > 0)
        oss << ",";
      oss << "{\"file_idx\":" << s.file_idx
          << ",\"file_offset\":" << off
          << ",\"positions_read\":" << s.positions_read
          << ",\"epochs_completed\":" << s.epochs_completed << "}";
    }
    oss << "]}";
    return oss.str();
  }

  void set_state_json(const std::string &json) {
    // Minimal deterministic JSON extractor for our exact state schema.
    auto find_u64 = [&](const std::string &src, const char *key,
                        size_t start_pos, uint64_t &out) -> bool {
      const std::string pat = std::string("\"") + key + "\":";
      const size_t p = src.find(pat, start_pos);
      if (p == std::string::npos)
        return false;
      out = std::strtoull(src.c_str() + p + pat.size(), nullptr, 10);
      return true;
    };

    uint64_t emitted = 0;
    if (find_u64(json, "total_emitted", 0, emitted))
      total_emitted_ = emitted;

    uint64_t rcalls = 0;
    if (find_u64(json, "rng_calls", 0, rcalls)) {
      // O(1) deterministic re-seed on resume (avoids O(N) discard at 500M+ pos).
      auto sm64 = [](uint64_t x) {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
      };
      rng_.seed(sm64(cfg_.seed ^ sm64(total_emitted_ ^ rcalls)));
      rng_calls_ = rcalls;
    }

    size_t pos = json.find("\"sources\":[");
    if (pos != std::string::npos) {
      for (size_t i = 0; i < sources_.size(); ++i) {
        const size_t obj = json.find("{", pos);
        if (obj == std::string::npos)
          break;
        uint64_t fidx = 0, foff = 0, pread = 0, ep = 0;
        find_u64(json, "file_idx", obj, fidx);
        find_u64(json, "file_offset", obj, foff);
        find_u64(json, "positions_read", obj, pread);
        find_u64(json, "epochs_completed", obj, ep);
        sources_[i].file_idx =
            static_cast<size_t>(fidx % sources_[i].files.size());
        sources_[i].file_offset = foff;
        sources_[i].positions_read = pread;
        sources_[i].epochs_completed = ep;
        open_reader(sources_[i], i, foff);
        pos = obj + 1;
      }
    }

    buffer_.clear();
    prefill();
  }

private:
  void open_reader(SourceState &src, size_t src_idx, uint64_t start_offset) {
    const uint32_t file_id = static_cast<uint32_t>((src_idx << 16) ^ src.file_idx);
    src.reader = std::make_unique<BinpackFileReader>(
        src.files[src.file_idx], start_offset, file_id,
        static_cast<uint32_t>(std::max(0, cfg_.val_mod)), cfg_.is_val_split);
  }

  size_t pick_source_index() {
    ++rng_calls_;
    const double u = uni_(rng_);
    for (size_t i = 0; i < cdf_.size(); ++i) {
      if (u <= cdf_[i])
        return i;
    }
    return sources_.size() - 1;
  }

  bool read_one_from_source(size_t src_idx, ShuffleRecord &out) {
    SourceState &src = sources_[src_idx];
    BinpackEntry e;
    size_t consecutive_eof_files = 0;

    for (int guard = 0; guard < 1000000; ++guard) {
      if (!src.reader || !src.reader->next(e)) {
        // Advance to next file in this source, guarding against empty/all-filtered sources.
        consecutive_eof_files++;
        if (consecutive_eof_files > src.files.size())
          return false;
        src.file_idx++;
        if (src.file_idx >= src.files.size()) {
          if (!cfg_.loop)
            return false;
          src.file_idx = 0;
          src.epochs_completed++;
        }
        src.file_offset = 0;
        open_reader(src, src_idx, 0);
        if (!src.reader->next(e)) {
          continue;
        }
      }
      consecutive_eof_files = 0;

      if (std::abs(static_cast<int>(e.score)) > cfg_.max_abs_score)
        continue;

      const bool is_score_only = src.force_score_only || (e.ply >= 9000);
      if (!is_score_only) {
        if (static_cast<int>(e.ply) < cfg_.min_ply)
          continue;
        if (cfg_.random_skip_prob > 0.0) {
          ++rng_calls_;
          if (uni_(rng_) < cfg_.random_skip_prob)
            continue;
        }
      }

      if (cfg_.skip_in_check && e.is_in_check)
        continue;
      if (!is_score_only && e.is_tactical) {
        if (cfg_.tactical_keep_prob <= 0.0)
          continue;
        if (cfg_.tactical_keep_prob < 1.0) {
          ++rng_calls_;
          if (uni_(rng_) >= cfg_.tactical_keep_prob)
            continue;
        }
      }

      src.positions_read++;
      out.packed = e.packed_board;
      out.score = e.score;
      out.result = is_score_only ? static_cast<int8_t>(0) : e.result;
      out.source_id = src.source_id;
      out.ply = e.ply;
      out.is_score_only = is_score_only ? 1 : 0;
      out.pad = 0;
      return true;
    }
    return false;
  }

  bool read_one_filtered(ShuffleRecord &out) {
    if (sources_.size() == 1)
      return read_one_from_source(0, out);

    const size_t primary = pick_source_index();
    if (read_one_from_source(primary, out))
      return true;
    for (size_t i = 0; i < sources_.size(); ++i) {
      if (i == primary)
        continue;
      if (read_one_from_source(i, out))
        return true;
    }
    return false;
  }

  void prefill() {
    const size_t target = static_cast<size_t>(std::max(1, cfg_.shuffle_buffer_size));
    ShuffleRecord rec;
    while (buffer_.size() < target) {
      if (!read_one_filtered(rec))
        break;
      buffer_.push_back(rec);
    }
  }

  LoaderConfig cfg_;
  std::vector<SourceState> sources_;
  std::vector<double> cdf_;
  std::vector<ShuffleRecord> buffer_;
  std::mt19937_64 rng_;
  std::uniform_real_distribution<double> uni_;
  uint64_t rng_calls_ = 0;
  uint64_t total_emitted_ = 0;
};

} // namespace

extern "C" {

void *loader_create(int num_sources,
                    const char **file_lists,
                    const double *weights,
                    const uint8_t *source_ids,
                    const uint8_t *force_score_only,
                    int shuffle_buffer_size,
                    int num_threads,
                    int min_ply,
                    int max_abs_score,
                    double tactical_keep_prob,
                    int skip_in_check,
                    double random_skip_prob,
                    int val_mod,
                    int is_val_split,
                    uint64_t seed,
                    int loop) {
  try {
    LoaderConfig cfg;
    cfg.shuffle_buffer_size = shuffle_buffer_size;
    cfg.num_threads = num_threads;
    cfg.min_ply = min_ply;
    cfg.max_abs_score = max_abs_score;
    cfg.tactical_keep_prob = std::clamp(tactical_keep_prob, 0.0, 1.0);
    cfg.skip_in_check = (skip_in_check != 0);
    cfg.random_skip_prob = random_skip_prob;
    cfg.val_mod = val_mod;
    cfg.is_val_split = (is_val_split != 0);
    cfg.seed = seed;
    cfg.loop = (loop != 0);

    std::vector<SourceState> sources;
    sources.reserve(static_cast<size_t>(num_sources));
    for (int i = 0; i < num_sources; ++i) {
      SourceState s;
      s.files = split_file_list(file_lists[i]);
      s.weight = weights[i];
      s.source_id = source_ids ? source_ids[i] : static_cast<uint8_t>(i);
      s.force_score_only = force_score_only ? (force_score_only[i] != 0) : false;
      sources.push_back(std::move(s));
    }
    return new BinpackMultiLoader(cfg, std::move(sources));
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "[binpack_loader] loader_create failed: %s\n", ex.what());
    return nullptr;
  }
}

void loader_destroy(void *handle) {
  delete static_cast<BinpackMultiLoader *>(handle);
}

int loader_next_batch(void *handle,
                      int batch_size,
                      int64_t *branch_bits,
                      int64_t *bypass_bits,
                      uint8_t *king_sqs,
                      float *globals_f32,
                      float *base_weights,
                      float *top2_weights,
                      int16_t *scores,
                      int8_t *results,
                      uint16_t *plies,
                      uint8_t *source_ids,
                      uint8_t *is_score_only) {
  if (!handle)
    return -1;
  try {
    return static_cast<BinpackMultiLoader *>(handle)->next_batch(
        batch_size, branch_bits, bypass_bits, king_sqs, globals_f32,
        base_weights, top2_weights, scores, results, plies, source_ids,
        is_score_only);
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "[binpack_loader] loader_next_batch failed: %s\n", ex.what());
    return -1;
  }
}

int loader_get_state(void *handle, char *buf, int buf_size) {
  if (!handle || !buf || buf_size <= 0)
    return -1;
  const std::string s =
      static_cast<BinpackMultiLoader *>(handle)->get_state_json();
  if (static_cast<int>(s.size()) + 1 > buf_size)
    return -2;
  std::memcpy(buf, s.c_str(), s.size() + 1);
  return static_cast<int>(s.size());
}

int loader_set_state(void *handle, const char *json) {
  if (!handle || !json)
    return -1;
  try {
    static_cast<BinpackMultiLoader *>(handle)->set_state_json(json);
    return 0;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "[binpack_loader] loader_set_state failed: %s\n", ex.what());
    return -1;
  }
}

int loader_inspect_file(const char *path, int max_entries, char *buf,
                        int buf_size) {
  if (!path || !buf || buf_size <= 0)
    return -1;
  try {
    BinpackFileReader r(path, 0, 0, 0, false);
    BinpackEntry e;
    chess::Board b;
    std::ostringstream oss;
    int total = 0, legal = 0, in_check = 0, captures = 0, score_only = 0;
    int n_skip_none = 0, n_pos500 = 0, n_neg500 = 0, n_tactical = 0;
    std::vector<int> valid_scores;
    valid_scores.reserve(static_cast<size_t>(std::max(0, max_entries)));
    while (total < max_entries && r.next(e)) {
      b = chess::Board::Compact::decode(e.packed_board);
      const bool chk = b.inCheck();
      bool is_cap = false;
      bool is_legal = false;
      std::string uci = "none";
      if (e.move != chess::Move::NO_MOVE) {
        uci = chess::uci::moveToUci(e.move);
        is_cap = b.isCapture(e.move);
        chess::Movelist ml;
        chess::movegen::legalmoves(ml, b);
        for (const auto &m : ml) {
          if (m == e.move) {
            is_legal = true;
            break;
          }
        }
      }
      if (is_legal)
        ++legal;
      if (chk)
        ++in_check;
      if (is_cap)
        ++captures;
      if (e.is_tactical)
        ++n_tactical;
      if (e.ply >= 9000)
        ++score_only;
      const int sc = static_cast<int>(e.score);
      if (std::abs(sc) > 30000) {
        ++n_skip_none;
      } else {
        valid_scores.push_back(sc);
        if (sc > 500)
          ++n_pos500;
        else if (sc < -500)
          ++n_neg500;
      }
      if (total < 10) {
        oss << "[" << total << "] fen=" << b.getFen() << " move=" << uci
            << " legal=" << (is_legal ? 1 : 0) << " score=" << e.score
            << " res=" << int(e.result) << " ply=" << e.ply
            << " chk=" << (chk ? 1 : 0) << " cap=" << (is_cap ? 1 : 0)
            << " score_only=" << (e.ply >= 9000 ? 1 : 0) << "\n";
      }
      ++total;
    }
    oss << "SUMMARY total=" << total << " legal=" << legal
        << " in_check=" << in_check << " captures=" << captures
        << " score_only=" << score_only << "\n";
    if (!valid_scores.empty()) {
      std::sort(valid_scores.begin(), valid_scores.end());
      const size_t vn = valid_scores.size();
      const auto pct = [&](double p) -> int {
        const size_t idx = std::min(vn - 1, static_cast<size_t>(p * static_cast<double>(vn - 1)));
        return valid_scores[idx];
      };
      const double tac_pct =
          (total > 0) ? (100.0 * static_cast<double>(n_tactical) / static_cast<double>(total)) : 0.0;
      oss << "SCORES valid=" << vn << " skip_gt30k=" << n_skip_none
          << " neg500=" << n_neg500 << " pos500=" << n_pos500
          << " min=" << valid_scores.front() << " p5=" << pct(0.05)
          << " p50=" << pct(0.50) << " p95=" << pct(0.95)
          << " max=" << valid_scores.back()
          << " tactical_pct=" << tac_pct << "\n";
    } else {
      oss << "SCORES valid=0 skip_gt30k=" << n_skip_none << "\n";
    }
    const std::string out = oss.str();
    const int n = std::min(static_cast<int>(out.size()), buf_size - 1);
    std::memcpy(buf, out.data(), static_cast<size_t>(n));
    buf[n] = '\0';
    return n;
  } catch (const std::exception &ex) {
    std::snprintf(buf, static_cast<size_t>(buf_size), "ERROR: %s\n", ex.what());
    return -1;
  }
}

int loader_featurize_fens(const char *fens_newline_sep,
                          int max_n,
                          int64_t *branch_bits,
                          int64_t *bypass_bits,
                          uint8_t *king_sqs,
                          float *globals_f32,
                          float *top2_weights) {
  if (!fens_newline_sep || max_n <= 0)
    return 0;
  try {
    std::istringstream iss(fens_newline_sep);
    std::string line;
    CompactFactorizedInput feat;
    int idx = 0;
    while (idx < max_n && std::getline(iss, line)) {
      if (!line.empty() && line.back() == '\r')
        line.pop_back();
      if (line.empty())
        continue;
      chess::Board board(line);
      FactorizedFeatureExtractor::fill_compact_rich(board, feat);
      int e0 = 0, e1 = 1;
      float w0 = 0.5f, w1 = 0.5f;
      const int active = MoERouting::route_and_collapse_top2_base_experts(
          feat, e0, e1, w0, w1);

      int64_t *bb_dst = &branch_bits[static_cast<size_t>(idx) * 12 * 5];
      for (int g = 0; g < 12; ++g) {
        for (int p = 0; p < 5; ++p) {
          int64_t v = 0;
          std::memcpy(&v, &feat.branchBits[g][p], sizeof(int64_t));
          bb_dst[g * 5 + p] = v;
        }
      }
      int64_t *bp_dst = &bypass_bits[static_cast<size_t>(idx) * 10];
      for (int bp = 0; bp < 10; ++bp) {
        int64_t v = 0;
        std::memcpy(&v, &feat.bypassBits[bp + 2], sizeof(int64_t));
        bp_dst[bp] = v;
      }
      uint8_t *k_dst = &king_sqs[static_cast<size_t>(idx) * 3];
      k_dst[0] = feat.usKingSq;
      k_dst[1] = feat.themKingSq;
      k_dst[2] = feat.chebIdx;

      std::memcpy(&globals_f32[static_cast<size_t>(idx) * 21], feat.global,
                  21 * sizeof(float));

      float *tw_dst = &top2_weights[static_cast<size_t>(idx) * 4];
      tw_dst[0] = 0.0f;
      tw_dst[1] = 0.0f;
      tw_dst[2] = 0.0f;
      tw_dst[3] = 0.0f;
      tw_dst[e0] = w0;
      if (active == 2)
        tw_dst[e1] = w1;
      ++idx;
    }
    return idx;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "[binpack_loader] loader_featurize_fens failed: %s\n", ex.what());
    return -1;
  }
}

// Helper for unit tests: write a valid multi-chunk .binpack file with both
// test80 games and ply>=9000 sf-searchtree entries.
int loader_write_test_binpack(const char *path, int num_games, int game_plies,
                              int is_searchtree, uint64_t seed) {
  return sf_binpack_write_test(path, num_games, game_plies, is_searchtree, seed);
}

} // extern "C"
