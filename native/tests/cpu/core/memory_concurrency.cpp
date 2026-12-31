#include "common/test_support.h"
#include "core/admission.h"
#include "core/arena.h"
#include "core/bump.h"
#include "core/capacity_host.h"
#include "core/tier_plan.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using namespace tela::admission;
using check::error_of;
using check::require;

constexpr std::size_t MiB = std::size_t(1) << 20;
constexpr std::size_t GiB = std::size_t(1) << 30;
constexpr Resource k_gpu0{ResourceKind::device, 0};
constexpr Resource k_ram{ResourceKind::ram, 0};
constexpr Resource k_pin{ResourceKind::pin, 0};
constexpr Resource k_commit{ResourceKind::commit, 0};

std::size_t align_up_nz(std::size_t b, std::size_t align) noexcept {
  return b == 0 ? 0 : ((b + align - 1u) / align) * align;
}

int test_bump_and_pack_slots_tsan() {
  constexpr int k_threads = 8;
  constexpr int k_iters = 24;
  std::barrier gate(k_threads);
  std::atomic<int> failures{0};
  std::mutex mu;
  std::string first_err;
  auto record_fail = [&](const std::string& msg) {
    failures.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(mu);
    if (first_err.empty()) first_err = msg;
  };

  std::vector<std::thread> threads;
  threads.reserve(k_threads);
  for (int tid = 0; tid < k_threads; ++tid) {
    threads.emplace_back([&, tid] {
      std::mt19937 rng(static_cast<std::uint32_t>(0x5A17u + tid * 97));
      constexpr std::array<std::size_t, 5> k_aligns = {64, 128, 256, 512, 4096};
      std::vector<std::byte> storage(16384u);
      for (int it = 0; it < k_iters; ++it) {
        gate.arrive_and_wait();

        const std::size_t align = k_aligns[static_cast<std::size_t>((tid + it) % k_aligns.size())];
        Bump m = Bump::measure();
        const std::size_t n1 = 16u + (rng() % 256u);
        const std::size_t n2 = 32u + (rng() % 512u);
        const std::size_t n3 = 32u + (rng() % 512u);
        (void)m.alloc<std::byte>(n1, align);
        Bump fa = m.fork();
        Bump fb = m.fork();
        (void)fa.alloc<std::byte>(n2, align);
        (void)fb.alloc<std::byte>(n3, align);
        m.take_max(fa);
        m.take_max(fb);
        if (m.offset > storage.size()) storage.resize(m.offset + align);
        const std::uintptr_t base_addr = reinterpret_cast<std::uintptr_t>(storage.data());
        const std::size_t pad = (align - (base_addr % align)) % align;
        if (pad + m.offset > storage.size()) storage.resize(pad + m.offset);

        Bump live = Bump::over(storage.data() + pad, m.offset);
        std::byte* p1 = live.alloc<std::byte>(n1, align);
        Bump la = live.fork();
        Bump lb = live.fork();
        std::byte* pa = la.alloc<std::byte>(n2, align);
        std::byte* pb = lb.alloc<std::byte>(n3, align);
        live.take_max(la);
        live.take_max(lb);
        if (!p1 || !pa || !pb || live.offset != m.offset || pa != pb) {
          record_fail("Bump fork/over mismatch on tid=" + std::to_string(tid));
          continue;
        }
        if (error_of([&] { (void)Bump::over(storage.data() + pad, m.offset - 1u).alloc<std::byte>(m.offset, 1); })
                .empty()) {
          record_fail("Bump overflow did not throw");
          continue;
        }

        const std::size_t count = 8u + (rng() % 16u);
        std::vector<Slot> slots(count);
        for (Slot& s : slots) {
          s.bytes = (rng() % 8u) * 256u;
          s.first = static_cast<int>(rng() % 10u);
          s.last = s.first + static_cast<int>(rng() % (11u - static_cast<std::size_t>(s.first)));
          s.align_bytes = (rng() % 2u == 0u) ? 0u : align;
        }
        const Placement pl = arena::pack_slots(slots, 256u);
        if (pl.offsets.size() != slots.size()) {
          record_fail("pack_slots offset count mismatch");
          continue;
        }
        std::size_t max_end = 0;
        for (std::size_t i = 0; i < slots.size(); ++i) {
          const std::size_t req_a = slots[i].align_bytes ? slots[i].align_bytes : 256u;
          if (slots[i].bytes > 0 && (pl.offsets[i] % req_a) != 0) {
            record_fail("pack_slots alignment violation");
            break;
          }
          max_end = std::max(max_end, pl.offsets[i] + slots[i].bytes);
          for (std::size_t j = i + 1; j < slots.size(); ++j) {
            const bool co = slots[i].first <= slots[j].last && slots[j].first <= slots[i].last;
            const bool sep = pl.offsets[i] + slots[i].bytes <= pl.offsets[j] ||
                             pl.offsets[j] + slots[j].bytes <= pl.offsets[i];
            if (co && !sep) {
              record_fail("pack_slots live overlap");
              break;
            }
          }
        }
        if (pl.peak != max_end) record_fail("pack_slots peak mismatch");

        Arena empty_a;
        empty_a.ensure(0u);
        if (!empty_a.try_resize(0u) || empty_a.capacity() != 0u) record_fail("Arena(0) failed");
        Arena moved_a(std::move(empty_a));
        moved_a.release();
      }
    });
  }
  for (std::thread& t : threads) t.join();
  require(failures.load() == 0, "test_bump_and_pack_slots_tsan failed: " + first_err);
  return k_threads * k_iters;
}

int test_tier_plan_cartesian_matrix() {
  constexpr std::array<std::size_t, 5> k_vram = {8 * GiB, 12 * GiB, 16 * GiB, 24 * GiB, 96 * GiB};
  constexpr std::array<std::size_t, 4> k_ram = {16 * GiB, 32 * GiB, 64 * GiB, 128 * GiB};
  constexpr std::array<std::size_t, 4> k_pin_cap = {0, 4 * GiB, 16 * GiB, 64 * GiB};
  constexpr std::array<int, 3> k_modes = {0, 1, 2};

  std::vector<core::PieceSpec> pieces;
  pieces.reserve(16);
  for (int i = 0; i < 16; ++i) {
    pieces.push_back({std::size_t(1024 + (i % 4) * 256) * MiB, 0});
  }

  int cells = 0;
  for (std::size_t vram_b : k_vram) {
    for (std::size_t ram_b : k_ram) {
      for (std::size_t pin_cap : k_pin_cap) {
        for (int mode : k_modes) {
          const bool is_wddm = (mode == 1);
          const bool is_uma = (mode == 2);
          os::HostCapacity cap{};
          cap.memory.total_bytes = ram_b;
          cap.memory.available_bytes = (ram_b * 3u) / 4u;
          cap.memory.commit_available_bytes = (ram_b * 3u) / 4u;
          cap.memory.reclaimable_ws_bytes = is_wddm ? (2 * GiB) : 0u;
          cap.pin_limit_bytes = pin_cap;
          cap.pin_headroom_bytes = 256 * MiB;

          const std::optional<std::size_t> dxgi = is_wddm ? std::optional<std::size_t>(ram_b / 2u) : std::nullopt;
          const os::HostBudget hb = cuda::build_live_host_budget(cap, nullptr, 0u, 512u * MiB, !is_uma, dxgi, is_wddm);
          const core::Tier1Budget t1 = core::plan_tier1_budget(hb, 1 * GiB, 256 * MiB);

          const core::TierPlanInput in{
              .vram_budget_bytes = vram_b,
              .host_pin_budget_bytes = t1.host_pin_budget_bytes,
              .order = (cells % 2 == 0) ? core::PlacementOrder::prefix : core::PlacementOrder::interleaved,
          };
          const core::TierPlan plan = core::plan_tiers(pieces, in);
          if (is_uma || pin_cap == 0u) {
            require(t1.host_pin_budget_bytes == 0u && plan.host_pinned_count == 0,
                    "UMA or zero pin cap must disable host_pinned tier");
          }
          require(plan.pieces.size() == pieces.size(), "piece count exact");
          require(plan.vram_count + plan.host_pinned_count + plan.disk_count == static_cast<int>(pieces.size()),
                  "tier counts sum");
          require(plan.vram_bytes <= in.vram_budget_bytes, "vram respects budget");
          require(plan.host_pinned_bytes <= in.host_pin_budget_bytes, "host_pinned respects budget");
          require(plan.slabs.size() <= in.max_slabs, "slab count within max_slabs");

          std::size_t sum_aligned = 0;
          for (std::size_t i = 0; i < pieces.size(); ++i) {
            const std::size_t ab = align_up_nz(pieces[i].bytes, in.piece_align_bytes);
            sum_aligned += ab;
            const auto& pl = plan.pieces[i];
            if (pl.tier == core::ResidencyTier::host_pinned) {
              require(pl.slab_index >= 0 && static_cast<std::size_t>(pl.slab_index) < plan.slabs.size(),
                      "valid slab index");
              require(pl.slab_offset_bytes + ab <= plan.slabs[static_cast<std::size_t>(pl.slab_index)].bytes,
                      "piece fits inside slab");
            }
          }
          require(plan.vram_bytes + plan.host_pinned_bytes + plan.disk_bytes == sum_aligned, "total bytes conserved");
          ++cells;
        }
      }
    }
  }
  return cells;
}

int test_admission_16t_stress_tsan() {
  constexpr int k_threads = 16;
  constexpr int k_iters = 16;
  constexpr std::size_t k_pool = 4096u;

  Ledger ledger(std::vector<Limit>{
      {k_gpu0, Account{.free_bytes = k_pool, .floor_bytes = 256u}},
      {k_ram, Account{.free_bytes = k_pool * 2u, .floor_bytes = 256u}},
      {k_pin, Account{.free_bytes = k_pool, .floor_bytes = 128u}},
      {k_commit, Account{.free_bytes = k_pool * 2u, .floor_bytes = 256u}},
  });

  std::barrier gate(k_threads);
  std::atomic<int> failures{0};
  std::atomic<std::size_t> backed_ops{0};
  std::mutex err_mu;
  std::string first_err;
  auto record_fail = [&](const std::string& msg) {
    failures.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(err_mu);
    if (first_err.empty()) first_err = msg;
  };

  std::vector<std::thread> threads;
  threads.reserve(k_threads);
  for (int tid = 0; tid < k_threads; ++tid) {
    threads.emplace_back([&, tid] {
      for (int it = 0; it < k_iters; ++it) {
        gate.arrive_and_wait();
        const std::size_t req = 128u + static_cast<std::size_t>((tid * 37 + it * 53) % 768);
        const std::array<Amount, 3> amounts = {{
            {k_gpu0, req, 0, std::nullopt},
            {k_ram, req / 2u, 0, std::nullopt},
            {k_pin, req / 4u, 0, std::nullopt},
        }};
        try {
          std::optional<Ledger::Budget> cap_guard;
          if ((tid + it) % 5 == 0) {
            cap_guard.emplace(ledger, std::vector<Ledger::Ceiling>{{k_gpu0, 0, k_pool / 2u}});
          }
          Ledger::Grant grant = ledger.reserve(amounts);
          if ((tid + it) % 3 == 0) {
            grant.back([&] { backed_ops.fetch_add(1, std::memory_order_relaxed); });
            grant.release([] {});
          } else if ((tid + it) % 3 == 1) {
            grant.back([&] { backed_ops.fetch_add(1, std::memory_order_relaxed); });
            grant.teardown([] {});
          }
          if ((tid + it) % 4 == 0) {
            const auto snap = ledger.inspect(k_gpu0);
            if (!snap.has_value()) record_fail("inspect(k_gpu0) missing");
          }
        } catch (const Exhausted&) {
        } catch (const std::exception& ex) {
          record_fail(std::string("unexpected admission exception: ") + ex.what());
        }
      }
    });
  }
  for (std::thread& t : threads) t.join();

  require(failures.load() == 0, "admission 16T stress failed: " + first_err);
  require(backed_ops.load(std::memory_order_relaxed) > 0u, "expected at least one backed grant");
  ledger.verify();
  const auto snap = ledger.snapshot();
  require(snap.healthy, "ledger unhealthy after 16T stress");
  for (Resource r : {k_gpu0, k_ram, k_pin, k_commit}) {
    const auto acc = ledger.inspect(r);
    require(acc.has_value(), "missing resource after stress");
    require(acc->account.owned_bytes == 0u && acc->account.pending_bytes == 0u &&
                acc->account.pending_owned_bytes == 0u,
            "leaked bytes in ledger account after 16T stress");
  }
  return k_threads * k_iters;
}

}  // namespace

int main() {
  return check::run("memory_concurrency", [] {
    const int c_bump = test_bump_and_pack_slots_tsan();
    const int c_tier = test_tier_plan_cartesian_matrix();
    const int c_adm = test_admission_16t_stress_tsan();
    const int total = c_bump + c_tier + c_adm;
    std::printf("PASS memory_concurrency: %d cells (bump_pack=%d tier_plan=%d admission_16t=%d)\n",
                total, c_bump, c_tier, c_adm);
  });
}
