// L0: the encoder's group-norm statistics and prepare pass against an FP64 oracle, on seeded random clips of the shapes
// the encoder runs (level 0 down to level 5, a single-frame sheet, conv_in's 3 channels, batches of 1 and 2), in both
// formats. The statistics must match the oracle's per frame and group. The fp16 output must land within the larger of
// the output rounding floor (the error of rounding the oracle itself to FP16) and the reference kernel's own error from
// results/R3-VAE/prepare-reference-errors.json when it exists; padding must be exact; the int8 scale must be the
// oracle's and every code its round(value / scale) except where the value sits on a tie. Both passes must run at 70 %
// of the card's DRAM bandwidth on the level-0 shape. `small` runs the cases under 4M values, for a sanitizer. A hash of
// every output locks the build: a change that moves one bit fails until the new hash is written down on purpose.
#include "check.h"
#include "core/check.h"
#include "kernels/conv/conv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

namespace {

using namespace h3;
using check::require;
using conv::Format;
using conv::Pad;
using conv::Shape;

constexpr conv::Path path = conv::Path::base;
constexpr int groups = 32;
constexpr float eps = 1e-6f;
constexpr double floor_margin = 1.02;     // FP32 arithmetic flips a few FP16 roundings; the rest is the floor
constexpr double stats_bar = 1e-5;        // mean in units of the group's std, rstd relative: a few FP32 ulps of the data
constexpr double scale_bar = 1e-6;        // the int8 scale relative to the oracle's
constexpr double tie_band = 1e-3;         // a code may differ by one where value / scale is this near a half
constexpr double dram_bar = 0.70;
constexpr std::uint64_t locked_hash = 0x9f223f4d2e3ee599ull;  // the outputs of the build that cleared this file's checks, written down on purpose

std::uint64_t hash = 14695981039346656037ull;

void lock(const void* bytes, std::size_t count) {
  const std::uint64_t* words = static_cast<const std::uint64_t*>(bytes);
  for (std::size_t i = 0; i < count / 8; ++i) hash = (hash ^ words[i]) * 1099511628211ull;
  for (std::size_t i = count / 8 * 8; i < count; ++i) hash = (hash ^ static_cast<const unsigned char*>(bytes)[i]) * 1099511628211ull;
}

// Runs body(i) for i in [0, n) on the machine's threads; each i writes only its own slot.
void parallel_for(int n, const std::function<void(int)>& body) {
  const int threads = std::max(1, std::min<int>(n, static_cast<int>(std::thread::hardware_concurrency())));
  std::vector<std::jthread> pool;
  for (int t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      for (int i = t; i < n; i += threads) body(i);
    });
}

std::uint64_t mix(std::uint64_t z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// A pure function of (seed, index), so a clip fills in parallel: uniform in [-1, 1), exact in FP32.
double unit(std::uint64_t seed, std::uint64_t index) {
  return double(mix(seed + (index + 1) * 0x9E3779B97F4A7C15ull) >> 40) * (2.0 / 16777216.0) - 1.0;
}

struct Case {
  const char* name;
  Shape x;
  bool is_norm;
  Pad pad;
  std::uint64_t seed;
  bool is_speed = false;
  std::size_t values() const { return std::size_t(x.n) * x.d * x.h * x.w * x.c; }
};

int channels_of(const Case& c, Format format) { return c.x.c == 3 ? (format == Format::fp16 ? 8 : 16) : c.x.c; }

int reflect(int i, int n) { return i < 0 ? -i : i >= n ? 2 * n - 2 - i : i; }

// The oracle: the clip, its gamma and beta, and every per-frame statistic and per-item maximum in FP64.
struct Oracle {
  Case c;
  std::vector<__half> x, gamma, beta;
  std::vector<double> mean, rstd, peak;  // [frames, groups] x2, [n]

  std::size_t rows() const { return std::size_t(c.x.h) * c.x.w; }
  int frames() const { return c.x.n * c.x.d; }

  // Every channel has its own offset and spread (a few are far off zero), each frame its own gain, and one value
  // in 4096 is an outlier that grows with the frame number: so the frames' groups differ in mean and variance, a
  // statistic over the wrong frames or an E[x^2] - E[x]^2 shows, and the largest value of an item is not in its first frame.
  explicit Oracle(const Case& cs) : c(cs) {
    const int channels = c.x.c;
    x.resize(c.values()), gamma.resize(channels), beta.resize(channels);
    for (int ch = 0; ch < channels; ++ch) {
      gamma[ch] = __float2half_rn(float(1.0 + 0.7 * unit(c.seed + 1, ch)));
      beta[ch] = __float2half_rn(float(0.5 * unit(c.seed + 2, ch)));
    }
    parallel_for(frames(), [&](int f) {
      const double gain = 1.0 + 0.3 * ((f * 7) % 5);
      for (std::size_t r = 0; r < rows(); ++r)
        for (int ch = 0; ch < channels; ++ch) {
          const std::size_t i = (std::size_t(f) * rows() + r) * channels + ch;
          const double offset = 20.0 * unit(c.seed + 3, ch) * (ch % 31 == 0 ? 10.0 : 1.0), spread = 0.1 + 1.5 * (unit(c.seed + 4, ch) + 1.0);
          double v = offset + spread * gain * (unit(c.seed, 3 * i) + unit(c.seed, 3 * i + 1) + unit(c.seed, 3 * i + 2));
          if (mix(c.seed + 5 + i) % 4096 == 0) v = offset + (v - offset) * (1 + f) * 12.0;
          x[i] = __float2half_rn(float(std::clamp(v, -60000.0, 60000.0)));
        }
    });
    if (c.is_norm) {
      mean.resize(std::size_t(frames()) * groups), rstd.resize(mean.size());
      const int per_group = channels / groups;
      parallel_for(frames() * groups, [&](int fg) {
        const int f = fg / groups, g = fg % groups;
        double sum = 0, squares = 0;
        for (std::size_t r = 0; r < rows(); ++r)
          for (int k = 0; k < per_group; ++k) sum += double(__half2float(x[(std::size_t(f) * rows() + r) * channels + g * per_group + k]));
        const double m = sum / (double(rows()) * per_group);
        for (std::size_t r = 0; r < rows(); ++r)
          for (int k = 0; k < per_group; ++k) {
            const double d = double(__half2float(x[(std::size_t(f) * rows() + r) * channels + g * per_group + k])) - m;
            squares += d * d;
          }
        mean[fg] = m, rstd[fg] = 1.0 / std::sqrt(squares / (double(rows()) * per_group) + double(eps));
      });
    }
    std::vector<double> frame_peak(frames(), 0.0);
    parallel_for(frames(), [&](int f) {
      for (int y = 0; y < c.x.h; ++y)
        for (int xx = 0; xx < c.x.w; ++xx)
          for (int ch = 0; ch < channels; ++ch) frame_peak[f] = std::max(frame_peak[f], std::fabs(value(f, y, xx, ch)));
    });
    peak.assign(c.x.n, 0.0);
    for (int f = 0; f < frames(); ++f) peak[f / c.x.d] = std::max(peak[f / c.x.d], frame_peak[f]);
  }

  // What the next convolution reads at (frame, y, x, channel) of the unpadded clip.
  double value(int f, int y, int xx, int ch) const {
    const double v = double(__half2float(x[((std::size_t(f) * c.x.h + y) * c.x.w + xx) * c.x.c + ch]));
    if (!c.is_norm) return v;
    const int g = ch / (c.x.c / groups);
    const double z = (v - mean[std::size_t(f) * groups + g]) * rstd[std::size_t(f) * groups + g] * double(__half2float(gamma[ch])) +
                     double(__half2float(beta[ch]));
    return z / (1.0 + std::exp(-z));
  }
};

template <class T>
T* upload(const std::vector<T>& host) {
  T* device = nullptr;
  CUDA_CHECK(cudaMalloc(&device, host.size() * sizeof(T)));
  CUDA_CHECK(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  return device;
}

template <class T>
std::vector<T> download(const void* device, std::size_t count) {
  std::vector<T> host(count);
  CUDA_CHECK(cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost));
  return host;
}

// The reference kernel's rel L2 error against the oracle per case, from the lead's measurement; empty before it exists.
std::vector<std::pair<std::string, double>> reference_errors() {
  const std::filesystem::path root = check::data_root();
  const std::filesystem::path file = root.empty() ? std::filesystem::path{} : (root / "refs/R3-VAE/prepare-reference-errors.json");
  std::vector<std::pair<std::string, double>> out;
  if (!std::filesystem::exists(file)) return out;
  std::ifstream in(file);
  const nlohmann::json parsed = nlohmann::json::parse(in);
  for (const auto& [name, entry] : parsed.items()) out.emplace_back(name, entry.at("kitchen_rel_l2").get<double>());
  return out;
}

// What one frame of the compare adds up.
struct Sums {
  double ours = 0, floor = 0, norm = 0, worst_tie = 0;
  long long bad_pad = 0, flips = 0, bad_codes = 0;
};

// One output frame of the padded tensor against the oracle. A padded position (a zero frame, a filled channel, a
// reflected row or column) must be bit-equal to what it copies: zero, or our own output at the reflected source, so a
// wrong reflect or a zero border fails here even where the oracle's error is small. In int8, ties are the one place a
// code may differ from round(value / scale): within `tie_band` of a half, by one.
template <class Code>
Sums compare_frame(const Oracle& o, const Case& c, int channels, int fo, const Code* out, double scale) {
  const int frames_out = c.x.d + c.pad.front, item = fo / frames_out, t = fo % frames_out - c.pad.front;
  const int h_out = c.x.h + c.pad.top + c.pad.bottom, w_out = c.x.w + c.pad.left + c.pad.right;
  Sums s;
  const auto at = [&](int frame, int y, int xx, int ch) { return ((std::size_t(frame) * h_out + y) * w_out + xx) * channels + ch; };
  for (int y = 0; y < h_out; ++y)
    for (int xx = 0; xx < w_out; ++xx)
      for (int ch = 0; ch < channels; ++ch) {
        const int ys = reflect(y - c.pad.top, c.x.h), xs = reflect(xx - c.pad.left, c.x.w);
        const bool is_pad = t < 0 || ch >= c.x.c || y < c.pad.top || y >= c.pad.top + c.x.h || xx < c.pad.left || xx >= c.pad.left + c.x.w;
        const double want = t < 0 || ch >= c.x.c ? 0.0 : o.value(item * c.x.d + t, ys, xs, ch);
        const Code got = out[at(fo, y, xx, ch)];
        if (is_pad) {
          const Code copy = t < 0 || ch >= c.x.c ? Code{} : out[at(fo, ys + c.pad.top, xs + c.pad.left, ch)];
          if (std::memcmp(&got, &copy, sizeof(Code)) != 0) ++s.bad_pad;
        }
        if constexpr (std::is_same_v<Code, __half>) {
          const double rounded = double(__half2float(__float2half_rn(float(want))));
          s.ours += (double(__half2float(got)) - want) * (double(__half2float(got)) - want);
          s.floor += (rounded - want) * (rounded - want);
          s.norm += want * want;
        } else {
          const double q = scale > 0 ? want / scale : 0.0, expected = std::clamp(std::nearbyint(q), -127.0, 127.0), tie = std::fabs(q - std::floor(q) - 0.5);
          if (double(got) != expected) {
            if (std::fabs(double(got) - expected) == 1.0 && tie <= tie_band) ++s.flips, s.worst_tie = std::max(s.worst_tie, tie_band - tie);
            else ++s.bad_codes;
          }
        }
      }
  return s;
}

struct Device {
  __half *x = nullptr, *gamma = nullptr, *beta = nullptr;
  float* stats = nullptr;
  void* prepared = nullptr;
};

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Both passes back to back, timed with events over `runs` launches after a warm-up. The bytes are what each pass
// moves through DRAM once: one read of x per pass (the statistics, the int8 maximum, the write) and the padded output
// written; the reflected rows are re-reads that hit the cache.
void check_speed(const Case& c, Format format, const Device& d, std::size_t prepared_bytes) {
  constexpr int runs = 7;
  const int channels = channels_of(c, format);
  const Pad pad = c.pad;
  const Shape shape = c.x;
  cudaEvent_t begin, end;
  CUDA_CHECK(cudaEventCreate(&begin)), CUDA_CHECK(cudaEventCreate(&end));
  std::vector<double> ms;
  for (int i = 0; i < runs + 1; ++i) {
    CUDA_CHECK(cudaEventRecord(begin, nullptr));
    conv::stats(path, d.x, shape, groups, eps, d.stats, nullptr);
    conv::prepare(path, format, d.x, shape, d.stats, d.gamma, d.beta, groups, pad, channels, d.prepared, nullptr);
    CUDA_CHECK(cudaEventRecord(end, nullptr));
    CUDA_CHECK(cudaEventSynchronize(end));
    float elapsed = 0;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed, begin, end));
    if (i > 0) ms.push_back(elapsed);
  }
  CUDA_CHECK(cudaEventDestroy(begin)), CUDA_CHECK(cudaEventDestroy(end));
  int clock_khz = 0, bus_bits = 0, sm_khz = 0, integrated = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, 0));
  CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, 0));
  CUDA_CHECK(cudaDeviceGetAttribute(&sm_khz, cudaDevAttrClockRate, 0));
  CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, 0));
  // GDDR reports half its transfer rate; integrated LPDDR (GB10: 8533 MHz on 256 bits = 273 GB/s) reports all of it.
  const double peak = (integrated ? 1.0 : 2.0) * clock_khz * 1e3 * bus_bits / 8 / 1e9;
  const double x_bytes = double(c.values()) * sizeof(__half), passes = format == Format::int8 ? 3 : 2;
  const double gbps = (passes * x_bytes + double(prepared_bytes)) / (median(ms) * 1e-3) / 1e9;
  std::printf("  speed %-10s %s: %.3f ms (min %.3f, max %.3f of %d), %.0f GB/s = %.1f %% of %.0f GB/s DRAM peak (SM clock cap %d MHz)\n", c.name,
              format == Format::fp16 ? "fp16" : "int8", median(ms), *std::min_element(ms.begin(), ms.end()),
              *std::max_element(ms.begin(), ms.end()), runs, gbps, 100 * gbps / peak, peak, sm_khz / 1000);
  require(gbps >= dram_bar * peak, std::string("speed ") + c.name + ": under the DRAM bar");
}

void run_case(const Case& c, bool is_small, const std::vector<std::pair<std::string, double>>& references) {
  const Oracle o(c);
  Device d;
  d.x = upload(o.x), d.gamma = upload(o.gamma), d.beta = upload(o.beta);
  const std::size_t frames = std::size_t(c.x.n) * c.x.d;

  if (c.is_norm) {
    CUDA_CHECK(cudaMalloc(&d.stats, conv::stats_bytes(c.x, groups)));
    CUDA_CHECK(cudaMemset(d.stats, 0xFF, conv::stats_bytes(c.x, groups)));
    conv::stats(path, d.x, c.x, groups, eps, d.stats, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<float> got = download<float>(d.stats, frames * groups * 2);
    double worst_mean = 0, worst_rstd = 0;
    for (std::size_t i = 0; i < frames * groups; ++i) {
      worst_mean = std::max(worst_mean, std::fabs(double(got[2 * i]) - o.mean[i]) * o.rstd[i]);
      worst_rstd = std::max(worst_rstd, std::fabs(double(got[2 * i + 1]) - o.rstd[i]) / o.rstd[i]);
    }
    std::printf("  %-10s stats: worst mean error %.2e std, worst rstd error %.2e (bar %.0e)\n", c.name, worst_mean, worst_rstd, stats_bar);
    require(worst_mean <= stats_bar && worst_rstd <= stats_bar, std::string(c.name) + ": statistics off the oracle");
    lock(got.data(), got.size() * sizeof(float));
  }

  for (Format format : {Format::fp16, Format::int8}) {
    const int channels = channels_of(c, format);
    const std::size_t bytes = conv::prepared_bytes(format, c.x, c.pad, channels);
    CUDA_CHECK(cudaMalloc(&d.prepared, bytes));
    CUDA_CHECK(cudaMemset(d.prepared, 0x7F, bytes));
    const conv::Input in = conv::prepare(path, format, d.x, c.x, d.stats, c.is_norm ? d.gamma : nullptr, c.is_norm ? d.beta : nullptr, groups,
                                         c.pad, channels, d.prepared, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const Shape s = in.shape;
    require(s.n == c.x.n && s.d == c.x.d + c.pad.front && s.h == c.x.h + c.pad.top + c.pad.bottom && s.w == c.x.w + c.pad.left + c.pad.right &&
                s.c == channels,
            "prepare returned the wrong shape");
    const std::size_t count = std::size_t(s.n) * s.d * s.h * s.w * s.c;
    const int frames_out = s.n * s.d;
    std::vector<Sums> sums(frames_out);
    const std::string label = std::string(c.name) + (format == Format::fp16 ? " fp16" : " int8");
    if (format == Format::fp16) {
      const std::vector<__half> got = download<__half>(in.codes, count);
      parallel_for(frames_out, [&](int fo) { sums[fo] = compare_frame<__half>(o, c, channels, fo, got.data(), 0.0); });
      lock(got.data(), count * sizeof(__half));
    } else {
      const std::vector<float> scale = download<float>(in.scale, c.x.n);
      const std::vector<std::int8_t> got = download<std::int8_t>(in.codes, count);
      double worst_scale = 0;
      for (int n = 0; n < c.x.n; ++n) worst_scale = std::max(worst_scale, std::fabs(double(scale[n]) - o.peak[n] / 127.0) / (o.peak[n] / 127.0));
      std::printf("  %-18s scale: worst error %.2e of the oracle's (bar %.0e)\n", label.c_str(), worst_scale, scale_bar);
      require(worst_scale <= scale_bar, label + ": the int8 scale is not the item's largest magnitude / 127");
      parallel_for(frames_out, [&](int fo) {
        sums[fo] = compare_frame<std::int8_t>(o, c, channels, fo, got.data(), o.peak[fo / s.d] / 127.0);
      });
      lock(got.data(), count);
      lock(scale.data(), scale.size() * sizeof(float));
    }
    Sums total;
    for (const Sums& f : sums) {
      total.ours += f.ours, total.floor += f.floor, total.norm += f.norm, total.worst_tie = std::max(total.worst_tie, f.worst_tie);
      total.bad_pad += f.bad_pad, total.flips += f.flips, total.bad_codes += f.bad_codes;
    }
    require(total.bad_pad == 0, label + ": padded positions are not exact (" + std::to_string(total.bad_pad) + " wrong)");
    if (format == Format::fp16) {
      const double mine = std::sqrt(total.ours / total.norm), floor = std::sqrt(total.floor / total.norm);
      double bar = floor_margin * floor;
      for (const auto& [name, error] : references)
        if (name == c.name) bar = std::max(bar, error);
      std::printf("  %-18s rel L2 %.3e  rounding floor %.3e  ratio %.4f  bar %.3e\n", label.c_str(), mine, floor, mine / floor, bar);
      require(mine <= bar, label + ": over the bar");
    } else {
      std::printf("  %-18s codes: %lld wrong, %lld one-off on ties (of %zu), padding exact\n", label.c_str(), total.bad_codes, total.flips, count);
      require(total.bad_codes == 0, label + ": codes are not round(value / scale)");
    }
    if (c.is_speed && !is_small) check_speed(c, format, d, bytes);
    CUDA_CHECK(cudaFree(d.prepared));
  }
  for (void* p : {static_cast<void*>(d.x), static_cast<void*>(d.gamma), static_cast<void*>(d.beta), static_cast<void*>(d.stats)}) CUDA_CHECK(cudaFree(p));
}

}  // namespace

int main(int argc, char** argv) {
  return check::run("kernels_conv_prepare", [&] {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) throw check::Skip{"no CUDA device"};
    const bool is_small = argc > 1 && std::string(argv[1]) == "small";

    // The causal 3x3x3 pad (2 frames in front, 1 reflected on every side) and the downsample's (bottom and right only).
    constexpr Pad same{2, 1, 1, 1, 1}, down{2, 0, 1, 0, 1}, sheet{0, 1, 1, 1, 1};
    const std::vector<Case> cases = {
        {"tile", {2, 3, 20, 18, 64}, true, same, 11},
        {"frame", {2, 1, 12, 12, 128}, true, sheet, 12},
        {"down-tail", {1, 4, 17, 13, 32}, false, down, 13},
        {"conv_in", {1, 3, 16, 16, 3}, false, same, 14},
        {"tail-1024", {1, 3, 9, 13, 1024}, true, same, 15},
        {"level-5", {2, 5, 16, 16, 1024}, true, same, 16},
        {"level-3", {2, 5, 32, 32, 512}, true, same, 17},
        {"level-2", {2, 9, 64, 64, 256}, true, same, 18},
        {"level-1", {2, 17, 128, 128, 256}, true, same, 19},
        {"down-1", {1, 17, 128, 128, 256}, false, down, 20},
        {"sheet", {2, 1, 256, 256, 128}, true, sheet, 21},
        {"conv_in-256", {1, 17, 256, 256, 3}, false, same, 22},
        {"level-0", {1, 17, 256, 256, 128}, true, same, 23, true},
    };

    const __half dummy{};
    float out[4];
    require(!check::error_of([&] { conv::stats(path, &dummy, {1, 1, 4, 4, 96}, groups, eps, out, nullptr); }).empty(),
            "a row of 12 vectors must throw");
    require(!check::error_of([&] { conv::prepare(path, Format::fp16, &dummy, {1, 1, 1, 8, 8}, nullptr, nullptr, nullptr, groups, sheet, 8, nullptr, nullptr); })
                 .empty(),
            "reflect padding of a one-row frame must throw");

    const auto references = reference_errors();
    std::printf("reference errors: %s\n", references.empty() ? "none yet (rounding floor only)" : "read");
    for (const Case& c : cases)
      if (!is_small || c.values() <= 4'000'000) run_case(c, is_small, references);
    if (is_small) return;
    std::printf("output hash %016llx (locked %016llx)\n", static_cast<unsigned long long>(hash), static_cast<unsigned long long>(locked_hash));
    require(hash == locked_hash, "outputs changed from the locked build: if on purpose, write the new hash into locked_hash");
  });
}
