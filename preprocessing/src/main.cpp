/**
 * @file main.cpp
 * @brief Main entry point for the preprocessing pipeline.
 */
#include "ExpertRouter.hpp"
#include "FactorizedFeatureExtractor.hpp"
#include "FeatureExtractor.hpp"
#include "WDLNormalizer.hpp"
#include "Writers.hpp"
#include "chess.hpp"
#include "progressbar.hpp"
#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

enum class FeatureMode { Standard, Factorized };

constexpr std::array<uint8_t, 12> kPackedPlanesPerGroup = [] {
  std::array<uint8_t, 12> out{};
  for (int g = 0; g < 12; ++g) {
    out[g] = static_cast<uint8_t>(FactorizedFeatureExtractor::PLANES_PER_TYPE[g % 6]);
  }
  return out;
}();

constexpr std::array<uint16_t, 12> kPackedPlaneOffsets = [] {
  std::array<uint16_t, 12> out{};
  uint16_t offset = 0;
  for (int g = 0; g < 12; ++g) {
    out[g] = offset;
    offset += kPackedPlanesPerGroup[g];
  }
  return out;
}();

constexpr int kPackedBranchPlaneTotal = [] {
  int total = 0;
  for (int g = 0; g < 12; ++g) {
    total += static_cast<int>(kPackedPlanesPerGroup[g]);
  }
  return total;
}();
static_assert(kPackedPlaneOffsets[11] + kPackedPlanesPerGroup[11] ==
                  kPackedBranchPlaneTotal,
              "Packed branch layout mismatch");

struct alignas(64) PackedFactorizedInput {
  uint64_t branches[kPackedBranchPlaneTotal];
  uint8_t bypass_continuous[2][64]; // US_KING_DIST(0), THEM_KING_DIST(1)
  uint64_t bypass_categorical[10];  // Remaining boolean bypass layers
  float global[32];
};

constexpr float kAuxGateThreshold = 0.1f;
constexpr float kBaseExpertThreshold = 1.8f;

void print_usage(const char *exe_name) {
  std::cout << "Usage: " << exe_name
            << " [fens_file] [output_dir] [--factorized|--standard] [--limit N] [--skip N]"
            << std::endl;
  std::cout << "  Default extractor: factorized (PackedFactorizedInput)" << std::endl;
  std::cout << "  Default input: ../data/shuffled.csv" << std::endl;
  std::cout << "  Optional flags:" << std::endl;
  std::cout << "    --factorized, -f : write factorized features (default)"
            << std::endl;
  std::cout << "    --standard        : write standard features" << std::endl;
  std::cout << "    --limit, -l N     : only process the first N samples" << std::endl;
  std::cout << "    --skip, -s N      : skip the first N input rows (after header)"
            << std::endl;
  std::cout << "    --threads, -t N   : number of worker threads (default: hardware_concurrency)"
            << std::endl;
  std::cout << "    --factorized-global-only : in factorized mode, skip"
               " per-expert factorized feature files"
            << std::endl;
  std::cout << "    --factorized-use-standard-router : in factorized mode,"
               " route experts using standard features"
            << std::endl;
}

void pack_factorized_input(const FactorizedInput &in, PackedFactorizedInput &out) {
  auto q01 = [](float v) -> uint8_t {
    const float clamped = std::clamp(v, 0.0f, 1.0f);
    return static_cast<uint8_t>(clamped * 255.0f + 0.5f);
  };
  
  auto pack_bits = [](const float* plane) -> uint64_t {
    uint64_t bb = 0;
    for (int sq = 0; sq < 64; ++sq) {
      if (plane[sq] > 0.5f) {
        bb |= (1ULL << sq);
      }
    }
    return bb;
  };

  for (int g = 0; g < 12; ++g) {
    const int offset = kPackedPlaneOffsets[g];
    const int planes = kPackedPlanesPerGroup[g];
    for (int p = 0; p < planes; ++p) {
      out.branches[offset + p] = pack_bits(in.branches[g][p]);
    }
    
    if (g < 2) {
      for (int sq = 0; sq < 64; ++sq) {
        out.bypass_continuous[g][sq] = q01(in.bypass[g][sq]);
      }
    } else {
      out.bypass_categorical[g - 2] = pack_bits(in.bypass[g]);
    }
  }
  std::memcpy(out.global, in.global, sizeof(out.global));
}

void flush_factorized_buffer(std::ofstream &file,
                             std::vector<PackedFactorizedInput> &buffer) {
  if (buffer.empty()) {
    return;
  }

  file.write(reinterpret_cast<const char *>(buffer.data()),
             static_cast<std::streamsize>(buffer.size() *
                                          sizeof(PackedFactorizedInput)));
  buffer.clear();
}

void flush_index_buffer(std::ofstream &file,
                        std::vector<uint32_t> &buffer) {
  if (buffer.empty()) {
    return;
  }

  file.write(reinterpret_cast<const char *>(buffer.data()),
             static_cast<std::streamsize>(buffer.size() * sizeof(uint32_t)));
  buffer.clear();
}

struct ProcessedSample {
  PackedFactorizedInput packed_factorized;
  WDLOutput wdl;
  ExpertRouter::ExpertWeights expert_weights;
  uint8_t is_val = 0;
  uint8_t valid = 0;
};

} // namespace

int main(int argc, char **argv) {
  std::string fens_file =
      "../data/shuffled.csv";
  std::string output_dir = "../data/processed";
  FeatureMode feature_mode = FeatureMode::Factorized;
  bool factorized_global_only = false;
  bool factorized_use_standard_router = false;
  size_t limit = 0;
  size_t skip = 0;
  unsigned int num_threads = std::max(1u, std::thread::hardware_concurrency());

  // Parse command line args
  std::vector<std::string> positional_args;
  positional_args.reserve(2);

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--factorized" || arg == "-f") {
      feature_mode = FeatureMode::Factorized;
      continue;
    }
    if (arg == "--standard") {
      feature_mode = FeatureMode::Standard;
      continue;
    }
    if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    }
    if (arg == "--factorized-global-only") {
      factorized_global_only = true;
      continue;
    }
    if (arg == "--factorized-use-standard-router") {
      factorized_use_standard_router = true;
      continue;
    }

    if (arg == "--limit" || arg == "-l") {
      if (i + 1 < argc) {
        limit = std::stoull(argv[++i]);
      } else {
        std::cerr << "Error: --limit requires a value" << std::endl;
        return 1;
      }
      continue;
    }

    if (arg == "--skip" || arg == "-s") {
      if (i + 1 < argc) {
        skip = std::stoull(argv[++i]);
      } else {
        std::cerr << "Error: --skip requires a value" << std::endl;
        return 1;
      }
      continue;
    }

    if (arg == "--threads" || arg == "-t") {
      if (i + 1 < argc) {
        unsigned long parsed = std::stoul(argv[++i]);
        num_threads = static_cast<unsigned int>(std::max(1ul, parsed));
      } else {
        std::cerr << "Error: --threads requires a value" << std::endl;
        return 1;
      }
      continue;
    }

    positional_args.push_back(arg);
  }

  if (!positional_args.empty()) {
    fens_file = positional_args[0];
  }
  if (positional_args.size() >= 2) {
    output_dir = positional_args[1];
  }
  if (positional_args.size() > 2) {
    std::cerr << "Error: Too many positional arguments." << std::endl;
    print_usage(argv[0]);
    return 1;
  }

  // Create output directories
  std::string train_dir = output_dir + "/train";
  std::string val_dir = output_dir + "/val";

  fs::create_directories(train_dir);
  fs::create_directories(val_dir);

  std::cout << "Feature mode: "
            << (feature_mode == FeatureMode::Standard ? "standard"
                                                      : "factorized")
            << std::endl;
  if (feature_mode == FeatureMode::Factorized && factorized_global_only) {
    std::cout << "Factorized output mode: global-only" << std::endl;
  }
  if (feature_mode == FeatureMode::Factorized) {
    std::cout << "Routing source: "
              << (factorized_use_standard_router ? "standard features"
                                                : "factorized features")
              << std::endl;
  }

  // 1. Count lines for progress bar
  size_t total_lines = 0;
  if (limit > 0) {
    total_lines = limit;
    if (skip > 0) {
      std::cout << "Skipping first " << skip
                << " rows, then processing up to " << limit
                << " samples from " << fens_file << "..." << std::endl;
    } else {
      std::cout << "Processing first " << limit << " samples from "
                << fens_file << "..." << std::endl;
    }
  } else {
    std::cout << "Counting lines in " << fens_file << "..." << std::endl;
    std::ifstream file_count(fens_file, std::ios::binary);
    if (!file_count.is_open()) {
      std::cerr << "Error: Could not open file " << fens_file << std::endl;
      return 1;
    }
    std::vector<char> count_buf(8 * 1024 * 1024);
    while (file_count.read(count_buf.data(), static_cast<std::streamsize>(count_buf.size())) ||
           file_count.gcount() > 0) {
      const auto bytes_read = file_count.gcount();
      total_lines += static_cast<size_t>(
          std::count(count_buf.data(), count_buf.data() + bytes_read, '\n'));
    }
    if (total_lines > 0)
      total_lines--; // Subtract header
    if (skip > 0) {
      if (skip >= total_lines) {
        total_lines = 0;
      } else {
        total_lines -= skip;
      }
      std::cout << "Skipping first " << skip << " rows after header." << std::endl;
    }
    std::cout << "Found " << total_lines << " examples." << std::endl;
  }

  // 2. Setup Writers for train and val separately
  // Large sequential buffers to avoid small random-write stalls on USB/HDD drives:
  // - Features: 32,768 * 768 B = ~24 MB per flush
  // - Labels:  131,072 * 12 B  = ~1.5 MB per flush
  // - Weights: 131,072 * 24 B  = ~3.0 MB per flush
  // - Indices: 262,144 * 4 B   = ~1.0 MB per flush
  const size_t FEATURES_BATCH_CAPACITY = 32768;
  const size_t LABELS_BATCH_CAPACITY = 131072;
  const size_t WEIGHTS_BATCH_CAPACITY = 131072;
  const size_t INDEX_BATCH_CAPACITY = 262144;

  // Train writers (global)
  std::unique_ptr<DatasetWriter> train_feature_writer;
  WDLWriter train_wdl_writer(train_dir + "/labels.bin", LABELS_BATCH_CAPACITY);
  ExpertWeightsWriter train_expert_weight_writer(
      train_dir + "/expert_weights.bin", WEIGHTS_BATCH_CAPACITY);

  // Val writers (global)
  std::unique_ptr<DatasetWriter> val_feature_writer;
  WDLWriter val_wdl_writer(val_dir + "/labels.bin", LABELS_BATCH_CAPACITY);
  ExpertWeightsWriter val_expert_weight_writer(val_dir + "/expert_weights.bin",
                                               WEIGHTS_BATCH_CAPACITY);

  // Per-expert writers (train and val)
  std::unique_ptr<ExpertDatasetWriter> train_expert_datasets;
  std::unique_ptr<ExpertDatasetWriter> val_expert_datasets;

  std::vector<PackedFactorizedInput> train_factorized_buffer;
  std::vector<PackedFactorizedInput> val_factorized_buffer;
  std::ofstream train_factorized_file;
  std::ofstream val_factorized_file;
  std::array<std::vector<uint32_t>, ExpertRouter::NUM_EXPERTS>
      train_factorized_expert_index_buffers;
  std::array<std::vector<uint32_t>, ExpertRouter::NUM_EXPERTS>
      val_factorized_expert_index_buffers;
  std::array<size_t, ExpertRouter::NUM_EXPERTS> train_expert_counts{};
  std::array<size_t, ExpertRouter::NUM_EXPERTS> val_expert_counts{};
  std::array<std::ofstream, ExpertRouter::NUM_EXPERTS> train_expert_index_files;
  std::array<std::ofstream, ExpertRouter::NUM_EXPERTS> val_expert_index_files;

  if (feature_mode == FeatureMode::Standard) {
    train_feature_writer = std::make_unique<DatasetWriter>(
        train_dir + "/features.bin", FEATURES_BATCH_CAPACITY);
    val_feature_writer = std::make_unique<DatasetWriter>(
        val_dir + "/features.bin", FEATURES_BATCH_CAPACITY);

    train_expert_datasets = std::make_unique<ExpertDatasetWriter>(
        train_dir, FEATURES_BATCH_CAPACITY);
    val_expert_datasets = std::make_unique<ExpertDatasetWriter>(
        val_dir, FEATURES_BATCH_CAPACITY);
  } else {
    train_factorized_file.open(train_dir + "/features.bin",
                               std::ios::binary | std::ios::trunc);
    val_factorized_file.open(val_dir + "/features.bin",
                             std::ios::binary | std::ios::trunc);
    if (!train_factorized_file.is_open() || !val_factorized_file.is_open()) {
      std::cerr << "Error: Failed to create factorized feature files."
                << std::endl;
      return 1;
    }

    train_factorized_buffer.reserve(FEATURES_BATCH_CAPACITY);
    val_factorized_buffer.reserve(FEATURES_BATCH_CAPACITY);

    if (!factorized_global_only) {
      for (int i = 0; i < ExpertRouter::NUM_EXPERTS; ++i) {
        train_factorized_expert_index_buffers[i].reserve(INDEX_BATCH_CAPACITY);
        val_factorized_expert_index_buffers[i].reserve(INDEX_BATCH_CAPACITY);

        const std::string train_idx_path =
            train_dir + "/expert" + std::to_string(i) + "_indices.bin";
        const std::string val_idx_path =
            val_dir + "/expert" + std::to_string(i) + "_indices.bin";

        train_expert_index_files[i].open(train_idx_path,
                                         std::ios::binary | std::ios::trunc);
        val_expert_index_files[i].open(val_idx_path,
                                       std::ios::binary | std::ios::trunc);
        if (!train_expert_index_files[i].is_open() ||
            !val_expert_index_files[i].is_open()) {
          std::cerr << "Error: Failed to create per-expert index files."
                    << std::endl;
          return 1;
        }
      }
    }
  }

  // 3. Process File
  std::ifstream file(fens_file);
  if (!file.is_open()) {
    std::cerr << "Error: Could not open file " << fens_file << std::endl;
    return 1;
  }
  std::vector<char> io_buf(8 * 1024 * 1024);
  file.rdbuf()->pubsetbuf(io_buf.data(),
                          static_cast<std::streamsize>(io_buf.size()));

  std::string line;
  std::getline(file, line); // Skip header

  std::cout << "Worker threads: " << num_threads << " (+ 1 async I/O writer)"
            << std::endl;

  ProgressBar pbar(total_lines, 50, false);
  size_t processed = 0;
  size_t total_valid_queued = 0;
  size_t lines_read = 0;
  size_t train_count = 0;
  size_t val_count = 0;

  // Fast skip loop using stream buffer scan (memchr) without string allocation
  while (lines_read < skip &&
         file.ignore(std::numeric_limits<std::streamsize>::max(), '\n')) {
    lines_read++;
  }

  const size_t CHUNK_SIZE = 32768;
  std::vector<std::string> line_batch;
  line_batch.reserve(CHUNK_SIZE);

  // Double buffers: compute_* is used by CPU workers while write_* is flushed to disk
  std::vector<ProcessedSample> compute_results(CHUNK_SIZE);
  std::vector<ProcessedSample> write_results(CHUNK_SIZE);
  std::vector<ChessInput> compute_standard_features;
  std::vector<ChessInput> write_standard_features;
  if (feature_mode == FeatureMode::Standard) {
    compute_standard_features.resize(CHUNK_SIZE);
    write_standard_features.resize(CHUNK_SIZE);
  }

  auto flush_factorized_global = [&](std::vector<PackedFactorizedInput> &buffer,
                                     std::ofstream &out_file) {
    if (buffer.size() >= FEATURES_BATCH_CAPACITY) {
      flush_factorized_buffer(out_file, buffer);
    }
  };

  auto add_factorized_expert_index_entry =
      [&](std::array<std::vector<uint32_t>, ExpertRouter::NUM_EXPERTS>
              &expert_index_buffers,
          std::array<size_t, ExpertRouter::NUM_EXPERTS> &expert_counts,
          std::array<std::ofstream, ExpertRouter::NUM_EXPERTS> &index_files,
          uint32_t sample_index, const ExpertRouter::ExpertWeights &weights) {
        int best_expert = 0;
        float best_score = weights.raw_scores[0];
        for (int i = 1; i < ExpertRouter::NUM_BASE; ++i) {
          if (weights.raw_scores[i] > best_score) {
            best_score = weights.raw_scores[i];
            best_expert = i;
          }
        }

        for (int i = 0; i < ExpertRouter::NUM_BASE; ++i) {
          if (i == best_expert ||
              weights.raw_scores[i] > kBaseExpertThreshold) {
            expert_index_buffers[i].push_back(sample_index);
            expert_counts[i]++;

            if (expert_index_buffers[i].size() >= INDEX_BATCH_CAPACITY) {
              flush_index_buffer(index_files[i], expert_index_buffers[i]);
            }
          }
        }

        if (weights.weights[4] > kAuxGateThreshold) {
          expert_index_buffers[4].push_back(sample_index);
          expert_counts[4]++;
          if (expert_index_buffers[4].size() >= INDEX_BATCH_CAPACITY) {
            flush_index_buffer(index_files[4], expert_index_buffers[4]);
          }
        }

        if (weights.weights[5] > kAuxGateThreshold) {
          expert_index_buffers[5].push_back(sample_index);
          expert_counts[5]++;
          if (expert_index_buffers[5].size() >= INDEX_BATCH_CAPACITY) {
            flush_index_buffer(index_files[5], expert_index_buffers[5]);
          }
        }
      };

  // Background writer thread state
  std::mutex writer_mtx;
  std::condition_variable writer_cv;
  bool writer_has_work = false;
  bool writer_stop = false;
  size_t write_chunk_len = 0;

  std::thread writer_thread([&]() {
    std::unique_lock<std::mutex> lock(writer_mtx);
    while (true) {
      writer_cv.wait(lock, [&]() { return writer_has_work || writer_stop; });
      if (!writer_has_work && writer_stop) {
        break;
      }
      const size_t current_len = write_chunk_len;
      lock.unlock();

      // Sequential write of results in exact input line order
      for (size_t j = 0; j < current_len; ++j) {
        const ProcessedSample &res = write_results[j];
        if (!res.valid) {
          continue;
        }

        if (res.is_val) {
          const uint32_t sample_index = static_cast<uint32_t>(val_count);
          if (feature_mode == FeatureMode::Standard) {
            val_feature_writer->add(write_standard_features[j]);
          } else {
            val_factorized_buffer.push_back(res.packed_factorized);
            flush_factorized_global(val_factorized_buffer, val_factorized_file);
          }

          val_wdl_writer.add(res.wdl);
          val_expert_weight_writer.add(res.expert_weights);

          if (feature_mode == FeatureMode::Standard) {
            val_expert_datasets->add(write_standard_features[j], res.wdl,
                                     res.expert_weights);
          } else if (!factorized_global_only) {
            add_factorized_expert_index_entry(
                val_factorized_expert_index_buffers, val_expert_counts,
                val_expert_index_files, sample_index, res.expert_weights);
          }

          val_count++;
        } else {
          const uint32_t sample_index = static_cast<uint32_t>(train_count);
          if (feature_mode == FeatureMode::Standard) {
            train_feature_writer->add(write_standard_features[j]);
          } else {
            train_factorized_buffer.push_back(res.packed_factorized);
            flush_factorized_global(train_factorized_buffer,
                                    train_factorized_file);
          }

          train_wdl_writer.add(res.wdl);
          train_expert_weight_writer.add(res.expert_weights);

          if (feature_mode == FeatureMode::Standard) {
            train_expert_datasets->add(write_standard_features[j], res.wdl,
                                       res.expert_weights);
          } else if (!factorized_global_only) {
            add_factorized_expert_index_entry(
                train_factorized_expert_index_buffers, train_expert_counts,
                train_expert_index_files, sample_index, res.expert_weights);
          }

          train_count++;
        }

        processed++;
      }

      lock.lock();
      writer_has_work = false;
      writer_cv.notify_one();
    }
  });

  while (true) {
    line_batch.clear();
    while (line_batch.size() < CHUNK_SIZE) {
      if (limit > 0 && (total_valid_queued + line_batch.size()) >= limit) {
        break;
      }
      if (!std::getline(file, line)) {
        break;
      }
      lines_read++;
      line_batch.push_back(std::move(line));
    }

    const size_t chunk_len = line_batch.size();
    if (chunk_len == 0) {
      break;
    }

    auto process_slice = [&](size_t start_idx, size_t end_idx) {
      ChessInput local_standard{};
      FactorizedInput local_factorized{};

      for (size_t j = start_idx; j < end_idx; ++j) {
        ProcessedSample &out = compute_results[j];
        std::string_view sv(line_batch[j]);
        if (!sv.empty() && sv.back() == '\r') {
          sv.remove_suffix(1);
        }
        const size_t comma_pos = sv.find(',');
        if (comma_pos == std::string_view::npos) {
          out.valid = 0;
          continue;
        }

        const std::string_view fen = sv.substr(0, comma_pos);
        const std::string_view eval_str = sv.substr(comma_pos + 1);

        chess::Board board(fen);

        ChessInput &std_target = (feature_mode == FeatureMode::Standard)
                                     ? compute_standard_features[j]
                                     : local_standard;

        if (feature_mode == FeatureMode::Standard ||
            factorized_use_standard_router) {
          FeatureExtractor::fill_input(board, std_target);
        }
        if (feature_mode == FeatureMode::Factorized) {
          FactorizedFeatureExtractor::fill_input_rich(board, local_factorized);
          pack_factorized_input(local_factorized, out.packed_factorized);
        }

        const bool is_white = board.sideToMove() == chess::Color::WHITE;
        out.wdl = WDLNormalizer::convert(eval_str, is_white);
        const float eval_cp = WDLNormalizer::to_centipawns(eval_str, is_white);

        if (feature_mode == FeatureMode::Standard ||
            factorized_use_standard_router) {
          ExpertRouter::compute_weights(std_target, eval_cp,
                                        out.expert_weights);
        } else {
          ExpertRouter::compute_weights(local_factorized, eval_cp,
                                        out.expert_weights);
        }

        out.is_val = (board.zobrist() % 100 < 10) ? 1 : 0;
        out.valid = 1;
      }
    };

    const unsigned int active_threads = std::min<unsigned int>(
        num_threads, static_cast<unsigned int>((chunk_len + 255) / 256));
    if (active_threads <= 1) {
      process_slice(0, chunk_len);
    } else {
      std::vector<std::thread> workers;
      workers.reserve(active_threads - 1);
      const size_t per_thread = (chunk_len + active_threads - 1) / active_threads;
      for (unsigned int t = 0; t < active_threads; ++t) {
        const size_t s = t * per_thread;
        const size_t e = std::min(chunk_len, s + per_thread);
        if (s >= e)
          break;
        if (t + 1 == active_threads) {
          process_slice(s, e);
        } else {
          workers.emplace_back(process_slice, s, e);
        }
      }
      for (auto &w : workers) {
        w.join();
      }
    }

    for (size_t j = 0; j < chunk_len; ++j) {
      if (compute_results[j].valid) {
        if (limit > 0 && total_valid_queued >= limit) {
          compute_results[j].valid = 0;
        } else {
          total_valid_queued++;
        }
      }
    }

    // Hand off computed batch to background writer thread (non-blocking for next chunk)
    {
      std::unique_lock<std::mutex> lock(writer_mtx);
      writer_cv.wait(lock, [&]() { return !writer_has_work; });
      pbar.update(processed);
      std::swap(compute_results, write_results);
      if (feature_mode == FeatureMode::Standard) {
        std::swap(compute_standard_features, write_standard_features);
      }
      write_chunk_len = chunk_len;
      writer_has_work = true;
    }
    writer_cv.notify_one();

    if (limit > 0 && total_valid_queued >= limit) {
      break;
    }
  }

  // Wait for final background write to finish
  {
    std::unique_lock<std::mutex> lock(writer_mtx);
    writer_cv.wait(lock, [&]() { return !writer_has_work; });
    writer_stop = true;
  }
  writer_cv.notify_one();
  writer_thread.join();

  pbar.update(processed);
  pbar.complete();

  if (feature_mode == FeatureMode::Factorized) {
    flush_factorized_buffer(train_factorized_file, train_factorized_buffer);
    flush_factorized_buffer(val_factorized_file, val_factorized_buffer);

    if (!factorized_global_only) {
      for (int i = 0; i < ExpertRouter::NUM_EXPERTS; ++i) {
        flush_index_buffer(train_expert_index_files[i],
                           train_factorized_expert_index_buffers[i]);
        flush_index_buffer(val_expert_index_files[i],
                           val_factorized_expert_index_buffers[i]);
      }
    }
  }

  const double train_pct =
      processed > 0 ? (100.0 * static_cast<double>(train_count) / processed)
                    : 0.0;
  const double val_pct =
      processed > 0 ? (100.0 * static_cast<double>(val_count) / processed)
                    : 0.0;
  const size_t feature_size =
      feature_mode == FeatureMode::Standard ? sizeof(PackedChessInput)
                                            : sizeof(PackedFactorizedInput);

  // Print summary
  std::cout << "\n=== Dataset Summary ===" << std::endl;
  std::cout << "Total processed: " << processed << std::endl;
  std::cout << "Train samples:   " << train_count << " ("
            << train_pct << "%)" << std::endl;
  std::cout << "Val samples:     " << val_count << " ("
            << val_pct << "%)" << std::endl;

  std::cout << "\n--- Train Directory: " << train_dir << " ---" << std::endl;
  std::cout << "Global files:" << std::endl;
  std::cout << "  - features.bin       ("
            << train_count * feature_size / (1024 * 1024) << " MB)"
            << std::endl;
  std::cout << "  - labels.bin         ("
            << train_count * sizeof(WDLOutput) / (1024 * 1024) << " MB)"
            << std::endl;
  std::cout << "  - expert_weights.bin ("
            << train_count * 6 * sizeof(float) / (1024 * 1024) << " MB)"
            << std::endl;
  std::cout << "Per-expert files:" << std::endl;
  if (feature_mode == FeatureMode::Standard) {
    train_expert_datasets->print_stats();
  } else if (factorized_global_only) {
    std::cout << "  (skipped in global-only factorized mode)" << std::endl;
  } else {
    std::cout << "  (factorized index mode: expertN_indices.bin)" << std::endl;
    static const char *EXPERT_NAMES[] = {"Tactical",      "Strategic",
                                         "Major Endgame", "Minor Endgame",
                                         "Survivor",      "Killer"};
    size_t total = 0;
    std::cout << "\nExpert Dataset Statistics:" << std::endl;
    for (int i = 0; i < ExpertRouter::NUM_EXPERTS; ++i) {
      std::cout << "  Expert " << i << " (" << EXPERT_NAMES[i]
                << "): " << train_expert_counts[i] << " samples" << std::endl;
      total += train_expert_counts[i];
    }
    std::cout << "  Total entries: " << total << std::endl;
  }

  std::cout << "\n--- Val Directory: " << val_dir << " ---" << std::endl;
  std::cout << "Global files:" << std::endl;
  std::cout << "  - features.bin       ("
            << val_count * feature_size / (1024 * 1024) << " MB)"
            << std::endl;
  std::cout << "  - labels.bin         ("
            << val_count * sizeof(WDLOutput) / (1024 * 1024) << " MB)"
            << std::endl;
  std::cout << "  - expert_weights.bin ("
            << val_count * 6 * sizeof(float) / (1024 * 1024) << " MB)"
            << std::endl;
  std::cout << "Per-expert files:" << std::endl;
  if (feature_mode == FeatureMode::Standard) {
    val_expert_datasets->print_stats();
  } else if (factorized_global_only) {
    std::cout << "  (skipped in global-only factorized mode)" << std::endl;
  } else {
    std::cout << "  (factorized index mode: expertN_indices.bin)" << std::endl;
    static const char *EXPERT_NAMES[] = {"Tactical",      "Strategic",
                                         "Major Endgame", "Minor Endgame",
                                         "Survivor",      "Killer"};
    size_t total = 0;
    std::cout << "\nExpert Dataset Statistics:" << std::endl;
    for (int i = 0; i < ExpertRouter::NUM_EXPERTS; ++i) {
      std::cout << "  Expert " << i << " (" << EXPERT_NAMES[i]
                << "): " << val_expert_counts[i] << " samples" << std::endl;
      total += val_expert_counts[i];
    }
    std::cout << "  Total entries: " << total << std::endl;
  }

  return 0;
}
