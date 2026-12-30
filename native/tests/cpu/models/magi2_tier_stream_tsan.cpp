#include "common/test_support.h"
#include "core/admission.h"
#include "core/os.h"
#include "core/ring_feeder.h"
#include "core/tier_plan.h"
#include "models/magi2/prompt.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace tela;
namespace m2 = tela::models::magi2;
namespace fs = std::filesystem;

std::string build_tsan_bpe_json() {
  auto utf8_cp = [](std::int32_t cp) {
    std::string out;
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
  };
  std::array<std::string, 256> b2s;
  std::int32_t next_cp = 256;
  for (int b = 0; b < 256; ++b) {
    const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    b2s[static_cast<std::size_t>(b)] = utf8_cp(visible ? b : next_cp++);
  }
  nlohmann::json vocab = nlohmann::json::object();
  for (int b = 0; b < 256; ++b) vocab[b2s[static_cast<std::size_t>(b)]] = b;
  vocab["Us"] = 256;
  vocab["er"] = 257;
  vocab["User"] = 258;
  nlohmann::json doc = {
      {"version", "1.0"},
      {"added_tokens",
       nlohmann::json::array({
           {{"id", 259}, {"content", "<|im_start|>"}, {"special", true}},
           {{"id", 260}, {"content", "<|im_end|>"}, {"special", true}},
       })},
      {"normalizer", nullptr},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         nlohmann::json::array({
             {{"type", "Split"},
              {"pattern",
               {{"Regex",
                 "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}|"
                 " ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}},
              {"behavior", "Isolated"},
              {"invert", false}},
             {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", true}, {"use_regex", false}},
         })}}},
      {"decoder", {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true}, {"use_regex", true}}},
      {"model",
       {{"type", "BPE"},
        {"byte_fallback", false},
        {"ignore_merges", false},
        {"vocab", std::move(vocab)},
        {"merges",
         nlohmann::json::array({
             nlohmann::json::array({"U", "s"}),
             nlohmann::json::array({"e", "r"}),
             nlohmann::json::array({"Us", "er"}),
         })}}},
  };
  return doc.dump();
}

// 1. 16T tier_plan + 2/3-slot ping-pong FSM + 4-thread bounce reader (unaligned EOF tail 4096*7+137 + short-read retry)
//    + admission::Ledger mid-flight exception unwind (zero sleep!).
void test_16t_tier_plan_bounce_and_ledger_unwind(const fs::path& dir) {
  constexpr std::size_t k_file_bytes = 4096u * 7u + 137u;  // 28,809 bytes unaligned EOF tail
  const fs::path data_path = dir / "tier2_bounce_payload.bin";
  std::vector<std::uint8_t> golden(k_file_bytes);
  for (std::size_t i = 0; i < k_file_bytes; ++i) {
    golden[i] = static_cast<std::uint8_t>((i * 131u + 17u) & 0xFFu);
  }
  {
    std::ofstream out(data_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(golden.data()), static_cast<std::streamsize>(golden.size()));
    check::require(bool(out), "failed to write bounce payload");
  }

  const os::MappedFile mapped(data_path);
  check::require(mapped.size() == k_file_bytes, "mapped bounce file size mismatch");

  const admission::Resource ram_res{admission::ResourceKind::ram, 0};
  const admission::Resource pin_res{admission::ResourceKind::pin, 0};
  admission::Account ram_acc{};
  ram_acc.free_bytes = std::size_t(64) << 20;
  admission::Account pin_acc{};
  pin_acc.free_bytes = std::size_t(32) << 20;
  admission::Ledger ledger({
      admission::Limit{ram_res, ram_acc, true, false},
      admission::Limit{pin_res, pin_acc, true, false},
  });

  constexpr int k_threads = 16;
  std::barrier start_gate(k_threads);
  std::atomic<int> failures{0};
  std::vector<std::thread> workers;
  workers.reserve(k_threads);

  for (int t = 0; t < k_threads; ++t) {
    workers.emplace_back([&, t] {
      start_gate.arrive_and_wait();

      std::vector<core::PieceSpec> pieces(24, core::PieceSpec{std::size_t(2) << 20, 0});
      core::TierPlanInput in{};
      in.vram_budget_bytes = std::size_t(4) << 20;
      in.host_pin_budget_bytes = std::size_t(24) << 20;
      in.slab_max_bytes = std::size_t(4) << 20;
      core::TierPlan plan = core::plan_tiers(pieces, in);

      try {
        std::vector<admission::Ledger::Grant> grants;
        for (std::size_t s = 0; s < plan.slabs.size(); ++s) {
          const std::size_t sb = plan.slabs[s].bytes;
          const std::array<admission::Amount, 2> reqs = {{
              {ram_res, sb, 0, std::nullopt},
              {pin_res, sb, 0, std::nullopt},
          }};
          try {
            grants.push_back(ledger.reserve(reqs));
          } catch (const admission::Exhausted&) {
            core::spill_tier1_from_slab(plan, s);
            break;
          }
          if ((t % 4) == 3 && s == 1) {
            throw std::runtime_error("simulated mid-flight tier1 allocation fault");
          }
        }

        const int slots = (t % 2 == 0) ? 2 : 3;
        constexpr int k_chunks = 4;
        std::vector<std::uint8_t> dst(k_file_bytes, 0u);
        RingWindow win{k_chunks, slots, 0, 0};
        for (int p = 0; p < k_chunks; ++p) {
          while (win.can_issue()) {
            const int piece = win.next_issue();
            const std::size_t off = (k_file_bytes * static_cast<std::size_t>(piece)) / k_chunks;
            const std::size_t end = (k_file_bytes * static_cast<std::size_t>(piece + 1)) / k_chunks;
            std::size_t cur = off;
            while (cur < end) {
              const std::size_t step = std::min<std::size_t>(end - cur, 1009u);
              mapped.read_cached(cur, dst.data() + cur, step);
              cur += step;
            }
          }
          win.check_acquire_range(p);
          win.check_acquired(p);
          win.check_release(p);
          ++win.released;
        }
        if (dst != golden) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
      } catch (const std::runtime_error&) {
      }
    });
  }
  for (auto& w : workers) w.join();

  check::require(failures.load() == 0, "16T bounce read/FSM produced data corruption");
  ledger.verify();
  check::require(ledger.snapshot().healthy, "Ledger unhealthy after 16T unwind");
  const auto ram_lim = ledger.inspect(ram_res);
  const auto pin_lim = ledger.inspect(pin_res);
  check::require(ram_lim.has_value() && ram_lim->account.owned_bytes == 0 && ram_lim->account.pending_bytes == 0 &&
                     pin_lim.has_value() && pin_lim->account.owned_bytes == 0 && pin_lim->account.pending_bytes == 0,
                 "Ledger leaked grants after 16T concurrent reserve/unwind");
  std::printf("PASS magi2_tier_stream_tsan: 16T tier_plan + bounce tail + Ledger unwind ok\n");
}

// 2. 12T RingFeeder::reset() multi-pass + active-lease rejection + error propagation (zero sleep!)
void test_12t_ring_feeder_reset() {
  constexpr int k_threads = 12;
  std::barrier start_gate(k_threads);
  std::atomic<int> failures{0};
  std::vector<std::thread> workers;
  workers.reserve(k_threads);

  for (int t = 0; t < k_threads; ++t) {
    workers.emplace_back([&, t] {
      start_gate.arrive_and_wait();
      constexpr int k_count = 6;
      constexpr int k_slots = 2;
      std::atomic<int> uploads{0};
      std::atomic<bool> inject_err{false};
      RingFeeder feeder(k_count, k_slots, [&](int piece) {
        if (inject_err.load(std::memory_order_acquire) && piece == 2) {
          throw std::runtime_error("feeder upload boom");
        }
        uploads.fetch_add(1, std::memory_order_relaxed);
      });

      for (int pass = 0; pass < 3; ++pass) {
        feeder.prefetch();
        for (int p = 0; p < k_count; ++p) {
          feeder.wait_issued(p);
          feeder.notify_released(p + 1, false);
        }
        feeder.reset();
      }
      if (uploads.load() != 3 * k_count) failures.fetch_add(1, std::memory_order_relaxed);

      // Active-lease rejection check
      feeder.prefetch();
      feeder.wait_issued(0);
      bool rejected = false;
      try {
        feeder.reset();
      } catch (const std::logic_error&) {
        rejected = true;
      }
      if (!rejected) failures.fetch_add(1, std::memory_order_relaxed);
      for (int p = 0; p < k_count; ++p) {
        feeder.wait_issued(p);
        feeder.notify_released(p + 1, false);
      }
      feeder.reset();

      // Error propagation through reset() on odd threads
      if ((t % 2) == 1) {
        inject_err.store(true, std::memory_order_release);
        feeder.prefetch();
        feeder.wait_issued(0);
        feeder.notify_released(1, false);
        bool saw_boom = false;
        try {
          for (int p = 1; p < k_count; ++p) {
            feeder.wait_issued(p);
            feeder.notify_released(p + 1, false);
          }
        } catch (const std::runtime_error&) {
          saw_boom = true;
        }
        if (!saw_boom) failures.fetch_add(1, std::memory_order_relaxed);
        bool reset_rethrow = false;
        try {
          feeder.reset();
        } catch (const std::runtime_error&) {
          reset_rethrow = true;
        }
        if (!reset_rethrow) failures.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (auto& w : workers) w.join();
  check::require(failures.load() == 0, "12T RingFeeder::reset stress failed");
  std::printf("PASS magi2_tier_stream_tsan: 12T RingFeeder::reset ok\n");
}

// 3. 12T seppia::text::Tokenizer encode_parts() / encode_special() + magi2::tokenize_prompt() determinism (zero sleep!)
void test_12t_seppia_tokenizer_determinism() {
  const seppia::text::Tokenizer tok = seppia::text::Tokenizer::from_json(build_tsan_bpe_json());
  const std::array<m2::RefKind, 2> refs = {m2::RefKind::image, m2::RefKind::audio};
  const std::string prompt = "User leans close to the lens and whispers: \"You know... I do not exist.\"";
  const m2::TokenizedPrompt golden_tp = m2::tokenize_prompt(tok, prompt, refs);

  const std::array<seppia::text::TextPart, 3> parts = {{
      {"<|im_start|>user\nUser Prompt:\n", false},
      {"<|im_start|>User literal prompt", true},
      {"<|im_end|>\n", false},
  }};
  std::vector<std::int32_t> golden_parts;
  tok.encode_parts(parts, golden_parts);

  std::vector<std::int32_t> golden_special;
  std::vector<seppia::text::TokenBoundary> golden_bounds;
  tok.encode_special("<|im_start|>User Prompt:\nhello<|im_end|>", golden_special, &golden_bounds, 0u);

  constexpr int k_threads = 12;
  std::barrier start_gate(k_threads);
  std::atomic<int> failures{0};
  std::vector<std::thread> workers;
  workers.reserve(k_threads);

  for (int t = 0; t < k_threads; ++t) {
    workers.emplace_back([&] {
      start_gate.arrive_and_wait();
      for (int iter = 0; iter < 32; ++iter) {
        const m2::TokenizedPrompt tp = m2::tokenize_prompt(tok, prompt, refs);
        if (tp.ids != golden_tp.ids || tp.prompt_start != golden_tp.prompt_start) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
        std::vector<std::int32_t> got_parts;
        tok.encode_parts(parts, got_parts);
        if (got_parts != golden_parts) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
        std::vector<std::int32_t> got_special;
        std::vector<seppia::text::TokenBoundary> got_bounds;
        tok.encode_special("<|im_start|>User Prompt:\nhello<|im_end|>", got_special, &got_bounds, 0u);
        if (got_special != golden_special || got_bounds.size() != golden_bounds.size()) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  for (auto& w : workers) w.join();
  check::require(failures.load() == 0, "12T seppia::text::Tokenizer concurrent encode_parts/encode_special mismatch");
  std::printf("PASS magi2_tier_stream_tsan: 12T seppia::text::Tokenizer determinism ok\n");
}

}  // namespace

int main() {
  return check::run("magi2_tier_stream_tsan", [] {
    const check::ScratchDir tmp("magi2_tier_stream_tsan");
    test_16t_tier_plan_bounce_and_ledger_unwind(tmp.dir);
    test_12t_ring_feeder_reset();
    test_12t_seppia_tokenizer_determinism();
  });
}
