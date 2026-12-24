// QwenImage-2.1 end-to-end gate: one prompt in, one 1024x1024 PNG out.
//
// Chain (single serial GPU job; TE fully released before DiT load):
//   phase 1  TE encode x2 prompts through the production qwen3vl face
//            (apply_final_norm=false: pipeline_qwenimage21.py :303-313 takes hidden_states[-1]
//             BEFORE the text tower's final RMSNorm; drop = tokenize("<|im_start|>system\n{sys}"
//             "<|im_end|>\n") per _drop_idx :229-231 + chat_template.jinja :22-34).
//   phase 2  QiDit load + QiFlowSchedule(image_seq_len=64*64, n=40); seeded N(0,1) latent state
//            [64][64][64] f32; per step: forward(z,t_i)->v(f32 on bf16 grid) -> exact widen to
//            bf16 -> euler_update(x = rnd_bf16(x + dt*v)) with dt = sigma[i+1]-sigma[i].
//   phase 3  VaeDecoder::decode_z64 (denorm happens inside, vae.h contract) -> RGBA f32 CHW
//            (inferred [-1,1]) -> white-composite -> u8 RGB -> store-block PNG.
//
// Outputs: qwenimage_e2e_en.png / qwenimage_e2e_zh.png under the scratch output dir.
// This probe gates finiteness, schedule sanity,
// pixel-band sanity and file materialization only.
#include "check.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "models/common/tokenizer.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/qwenimage/dit.h"
#include "models/qwenimage/kernels/qi_ops.h"
#include "models/qwenimage/qi_sampler.h"
#include "models/qwenimage/vae.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace tela;
namespace te = tela::text_encoder;
namespace qi = tela::models::qwenimage;
namespace fs = std::filesystem;

#define CUDA_OK(call)                                                                              \
  do {                                                                                             \
    cudaError_t err__ = (call);                                                                    \
    check::require(err__ == cudaSuccess, std::string("CUDA: ") + #call + " -> " +                 \
                                                             cudaGetErrorString(err__));          \
  } while (0)

// ---- prompt template transcription (pipeline_qwenimage21.py :215-221) --------------------------
const char* k_sys_prompt = "Comprehend and analyze the provided prompt.";

std::string t2i_prompt(const std::string& user_text) {
  return std::string("<|im_start|>system\n") + k_sys_prompt + "<|im_end|>\n" +
         "<|im_start|>user\n" + user_text + "<|im_end|>\n<|im_start|>assistant\n";
}

// The reference derives _drop_idx from apply_chat_template over a system-only message list;
// chat_template.jinja :22-34 renders exactly "<|im_start|>system\n{content}<|im_end|>\n" there
// (add_generation_prompt unset -> falsy), so tokenizing that string standalone reproduces it.
std::string sys_drop_string() {
  return std::string("<|im_start|>system\n") + k_sys_prompt + "<|im_end|>\n";
}

// ---- self-contained PNG writer (engine's fast writer has internal linkage; shared files stay untouched) --
// PNG-writer correctness note: an earlier draft corrupted payloads via a wrong CRC composition --
// a structural rescan showed IHDR/IDAT chunk lengths, decompressed total and per-row filter bytes all
// consistent with an RGB reading; the corruption was in the CRC field: the composition
//   crc32(type, seed=crc32(data)) evaluated CRC over data||type instead of the spec'd type||data,
// so every payload-bearing chunk carried a wrong CRC (only empty-payload IEND happened to be right).
// Strict decoders reject on CRC mismatch -> UnidentifiedImageError from every standard decoder while
// probe exit=0. Fixes here: (1) chunk CRC now updated register-wise over type-then-data (table and
// bitwise algorithms kept as mutual cross-check); (2) colour type 6 true RGBA,
// four planes stored linearly ((v+1)/2 -> u8), mirroring official diffusers postprocess_image which
// saves this model's RGBA output verbatim; (3) new assert_png_readable re-walks the written file with
// independent logic (bitwise CRC, length-driven chunk walk, stored-block inflate, adler32, three-way
// IHDR/raw-total/channel-count consistency) so silent truncation/CRC rot can never pass exit=0 again.
std::uint32_t crc_table[256];
struct CrcInit {
  CrcInit() {
    for (std::uint32_t n = 0; n < 256; ++n) {
      std::uint32_t c = n;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
      crc_table[n] = c;
    }
  }
};
const CrcInit g_crc_init{};

// Independent (table-free) bitwise CRC-32 used ONLY by the read-back verifier: two implementations
// of the same reflected polynomial must agree, so a single defective routine cannot self-certify.
std::uint32_t crc32_bitwise(const std::uint8_t* p, std::size_t n) {
  std::uint32_t c = 0xffffffffu;
  for (std::size_t i = 0; i < n; ++i) {
    c ^= p[i];
    for (int k = 0; k < 8; ++k) c = (c & 1) ? ((c >> 1) ^ 0xedb88320u) : (c >> 1);
  }
  return ~c;
}

// Table-driven CRC over the concatenated type||data span -- second implementation for the
// verifier's algorithm cross-check (the writer's own png_chunk path is NOT reused here on purpose).
std::uint32_t crc32_type_data(const std::uint8_t* type, const std::uint8_t* data, std::size_t len) {
  std::uint32_t reg = 0xffffffffu;
  for (std::size_t i = 0; i < 4; ++i) reg = crc_table[(reg ^ type[i]) & 0xff] ^ (reg >> 8);
  for (std::size_t i = 0; i < len; ++i) reg = crc_table[(reg ^ data[i]) & 0xff] ^ (reg >> 8);
  return reg ^ 0xffffffffu;
}

void png_chunk(std::FILE* f, const char type[4], const std::uint8_t* data, std::size_t len) {
  std::uint8_t hdr[8];
  hdr[0] = static_cast<std::uint8_t>(len >> 24);
  hdr[1] = static_cast<std::uint8_t>(len >> 16);
  hdr[2] = static_cast<std::uint8_t>(len >> 8);
  hdr[3] = static_cast<std::uint8_t>(len);
  std::memcpy(hdr + 4, type, 4);
  std::fwrite(hdr, 1, 8, f);
  if (len) std::fwrite(data, 1, len, f);
  // Register-continued chaining: init once over NOTHING, feed type FIRST then data (PNG spec order),
  // complement out only at finalize. The old nested call reordered to data||type -- that bug shipped
  // a bad-CRC pair that passed exit=0; do not reintroduce.
  const auto type_u = reinterpret_cast<const std::uint8_t*>(type);
  std::uint32_t reg = 0xffffffffu;
  for (std::size_t i = 0; i < 4; ++i) reg = crc_table[(reg ^ type_u[i]) & 0xff] ^ (reg >> 8);
  for (std::size_t i = 0; i < len; ++i) reg = crc_table[(reg ^ data[i]) & 0xff] ^ (reg >> 8);
  const std::uint32_t c = reg ^ 0xffffffffu;
  std::uint8_t tail[4] = {static_cast<std::uint8_t>(c >> 24), static_cast<std::uint8_t>(c >> 16),
                          static_cast<std::uint8_t>(c >> 8), static_cast<std::uint8_t>(c)};
  std::fwrite(tail, 1, 4, f);
}

// Colour type per channel count: 2=truecolour RGB, 6=truecolour+alpha RGBA. Rows are filter-0 and
// zlib-stored, as before; the layout constants all derive from `channels` in one place.
void write_png_channels(const fs::path& path, int w, int h, int channels,
                        const std::uint8_t* interleaved) {
  check::require(channels == 3 || channels == 4, "png: unsupported channel count");
  fs::create_directories(path.parent_path());
  std::FILE* f = std::fopen(path.string().c_str(), "wb");
  check::require(f != nullptr, "png: cannot open " + path.string());
  const std::uint8_t sig[8] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
  std::fwrite(sig, 1, 8, f);
  std::uint8_t ihdr[13];
  ihdr[0] = static_cast<std::uint8_t>(w >> 24);
  ihdr[1] = static_cast<std::uint8_t>(w >> 16);
  ihdr[2] = static_cast<std::uint8_t>(w >> 8);
  ihdr[3] = static_cast<std::uint8_t>(w);
  ihdr[4] = static_cast<std::uint8_t>(h >> 24);
  ihdr[5] = static_cast<std::uint8_t>(h >> 16);
  ihdr[6] = static_cast<std::uint8_t>(h >> 8);
  ihdr[7] = static_cast<std::uint8_t>(h);
  ihdr[8] = 8;                                   // bit depth
  ihdr[9] = channels == 4 ? 6 : 2;               // colour type: truecolour(+alpha)
  std::memset(ihdr + 10, 0, 3);
  png_chunk(f, "IHDR", ihdr, sizeof(ihdr));

  // zlib: header + stored (uncompressed) deflate blocks + adler32 trailer.
  const std::size_t stride = 1 + static_cast<std::size_t>(channels) * w;
  const std::size_t raw_size = static_cast<std::size_t>(h) * stride;
  std::vector<std::uint8_t> raw(raw_size);
  for (int y = 0; y < h; ++y) {
    std::uint8_t* dst = raw.data() + static_cast<std::size_t>(y) * stride;
    dst[0] = 0;  // filter: none
    std::memcpy(dst + 1, interleaved + static_cast<std::size_t>(y) * channels * w,
                static_cast<std::size_t>(channels) * w);
  }
  std::vector<std::uint8_t> z;
  z.reserve(raw_size + 16);
  z.push_back(0x78);
  z.push_back(0x01);
  for (std::size_t off = 0; off < raw_size;) {
    const std::size_t take = std::min<std::size_t>(raw_size - off, 65535);
    const bool last = (off + take >= raw_size);
    z.push_back(last ? 1 : 0);
    z.push_back(static_cast<std::uint8_t>(take));
    z.push_back(static_cast<std::uint8_t>(take >> 8));
    const std::uint16_t nlen = static_cast<std::uint16_t>(~static_cast<std::uint32_t>(take));
    z.push_back(static_cast<std::uint8_t>(nlen));
    z.push_back(static_cast<std::uint8_t>(nlen >> 8));
    z.insert(z.end(), raw.begin() + static_cast<std::ptrdiff_t>(off),
             raw.begin() + static_cast<std::ptrdiff_t>(off + take));
    off += take;
  }
  std::uint32_t s1 = 1, s2 = 0;
  for (std::size_t i = 0; i < raw_size; ++i) {
    s1 = (s1 + raw[i]) % 65521;
    s2 = (s2 + s1) % 65521;
  }
  const std::uint32_t adler = (s2 << 16) | s1;
  z.push_back(static_cast<std::uint8_t>(adler >> 24));
  z.push_back(static_cast<std::uint8_t>(adler >> 16));
  z.push_back(static_cast<std::uint8_t>(adler >> 8));
  z.push_back(static_cast<std::uint8_t>(adler));
  png_chunk(f, "IDAT", z.data(), z.size());
  png_chunk(f, "IEND", nullptr, 0);
  std::fclose(f);
}

// RGBA f32 CHW [-1,1] (VAE output semantics) -> u8 RGBA interleaved,
// every plane mapped linearly ((v+1)*0.5 clamped -> round(v'*255)). This mirrors the official
// diffusers postprocess path for this model (4-channel output is saved as PNG RGBA verbatim;
// the white-composite belongs to the engine render path and is not applied here).
std::vector<std::uint8_t> rgba_chw_to_u8_rgba(int w, int h, const float* chw) {
  const std::size_t hw = static_cast<std::size_t>(w) * h;
  std::vector<std::uint8_t> out(hw * 4);
  for (std::size_t px = 0; px < hw; ++px) {
    for (int c = 0; c < 4; ++c) {
      const float v = (chw[static_cast<std::size_t>(c) * hw + px] + 1.0f) * 0.5f;
      out[px * 4 + c] =
          static_cast<std::uint8_t>(std::lround(std::max(0.0f, std::min(1.0f, v)) * 255.0f));
    }
  }
  return out;
}

// Read-back verifier: re-open the written file and prove it decodable using
// logic independent of the writer -- length-driven chunk walk, bitwise (non-table) CRC cross-check,
// stored-block inflate + adler32, and three-way consistency IHDR geometry <-> decompressed raw total
// <-> caller channel count. Scope note: inflate supports stored blocks only, which is exactly what
// the writer emits (documented mirror assumption; any Huffman stream would fail loudly here rather
// than pass silently).
void assert_png_readable(const fs::path& path, int w, int h, int channels) {
  std::FILE* f = std::fopen(path.string().c_str(), "rb");
  check::require(f != nullptr, "png verify: cannot reopen " + path.string());
  std::vector<std::uint8_t> buf;
  std::fseek(f, 0, SEEK_END);
  const long flen = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  // NOTE: `1L << 31` is signed-overflow UB on MSVC (long=32bit) -- compare against INT_MAX directly.
  check::require(flen > 0 && flen < 0x7fffffffL, "png verify: implausible file size");
  buf.resize(static_cast<std::size_t>(flen));
  check::require(std::fread(buf.data(), 1, buf.size(), f) == buf.size(), "png verify: short read");
  std::fclose(f);
  const std::uint8_t* p = buf.data();
  const std::size_t n = buf.size();
  const std::uint8_t sig[8] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
  check::require(n >= 8 && std::memcmp(p, sig, 8) == 0, "png verify: bad signature");
  std::size_t off = 8;
  bool have_ihdr = false, have_iend = false;
  int ih_w = 0, ih_h = 0, ih_depth = 0, ih_ct = 0, ih_comp = 0, ih_filt = 0, ih_inter = 0;
  std::vector<std::uint8_t> idat;
  while (off + 12 <= n) {
    auto be32 = [&](std::size_t o) {
      return (std::size_t(p[o]) << 24) | (std::size_t(p[o + 1]) << 16) | (std::size_t(p[o + 2]) << 8) |
             std::size_t(p[o + 3]);
    };
    const std::size_t len = be32(off);
    if (off + 12 + len > n)
      check::require(false, "png verify: chunk length runs past EOF at offset " + std::to_string(off));
    const std::uint8_t* type = p + off + 4;
    const std::uint8_t* data = p + off + 8;
    const std::uint32_t crc_field = static_cast<std::uint32_t>(be32(off + 8 + len));
    const std::uint32_t crc_calc_bitwise = crc32_bitwise(type, 4 + len);
    // Cross-check the two independent implementations over type||data (bitwise is spec-literal).
    check::require(crc_calc_bitwise == crc32_type_data(type, data, len),
                   "png verify: CRC algorithm cross-check diverged (table vs bitwise)");
    check::require(crc_field == crc_calc_bitwise,
                   std::string("png verify: bad CRC on chunk '") + reinterpret_cast<const char*>(type) +
                       "' (stored " + std::to_string(crc_field) + ", calc " +
                       std::to_string(crc_calc_bitwise) + ")");
    if (std::memcmp(type, "IHDR", 4) == 0) {
      check::require(len == 13 && !have_ihdr && off == 8, "png verify: malformed/late/duplicate IHDR");
      ih_w = be32(off + 8);
      ih_h = be32(off + 12);
      ih_depth = data[8];
      ih_ct = data[9];
      ih_comp = data[10];
      ih_filt = data[11];
      ih_inter = data[12];
      have_ihdr = true;
    } else if (std::memcmp(type, "IDAT", 4) == 0) {
      check::require(have_ihdr, "png verify: IDAT precedes IHDR");
      idat.insert(idat.end(), data, data + len);
    } else if (std::memcmp(type, "IEND", 4) == 0) {
      have_iend = true;
    }
    off += 12 + len;
  }
  check::require(off == n && have_ihdr && have_iend, "png verify: trailing garbage or missing IHDR/IEND");
  // three-way consistency: IHDR geometry & colour type <-> buffer channel count <-> raw total.
  check::require(ih_w == w && ih_h == h, "png verify: IHDR geometry != requested");
  check::require(ih_depth == 8 && ih_comp == 0 && ih_filt == 0 && ih_inter == 0,
                 "png verify: non-default IHDR fields");
  const int ct_expect = channels == 4 ? 6 : 2;
  check::require(ih_ct == ct_expect, "png verify: colour type != channel count contract");
  // zlib stream: header, stored-block-only inflate, adler32 trailer.
  check::require(idat.size() >= 6, "png verify: empty/degenerate IDAT payload");
  check::require((idat[0] & 0x0f) == 8 && ((idat[0] << 8 | idat[1]) % 31) == 0,
                 "png verify: bad zlib header");
  std::size_t z = 2;
  std::vector<std::uint8_t> raw;
  bool final_block = false;
  while (!final_block) {
    check::require(z + 5 <= idat.size(), "png verify: truncated deflate block header");
    final_block = (idat[z] & 1) != 0;
    check::require(((idat[z] >> 1) & 3u) == 0u,
                   "png verify: non-stored deflate block unsupported by verifier");
    const std::size_t blen = std::size_t(idat[z + 1]) | (std::size_t(idat[z + 2]) << 8);
    const std::size_t nlen = std::size_t(idat[z + 3]) | (std::size_t(idat[z + 4]) << 8);
    check::require(((blen ^ 0xffffu) & 0xffffu) == nlen, "png verify: LEN/NLEN mismatch");
    check::require(z + 5 + blen <= idat.size(), "png verify: deflate block runs past stream end");
    raw.insert(raw.end(), idat.begin() + static_cast<std::ptrdiff_t>(z + 5),
               idat.begin() + static_cast<std::ptrdiff_t>(z + 5 + blen));
    z += 5 + blen;
  }
  check::require(z + 4 == idat.size(), "png verify: bytes left over after last deflate block");
  std::uint32_t a1 = 1, a2 = 0;
  for (std::uint8_t b : raw) {
    a1 = (a1 + b) % 65521;
    a2 = (a2 + a1) % 65521;
  }
  const std::uint32_t adler_field = (std::uint32_t(idat[z]) << 24) | (std::uint32_t(idat[z + 1]) << 16) |
                                    (std::uint32_t(idat[z + 2]) << 8) | std::uint32_t(idat[z + 3]);
  check::require(adler_field == ((a2 << 16) | a1), "png verify: adler32 mismatch");
  const std::size_t stride = 1 + static_cast<std::size_t>(channels) * ih_w;
  check::require(raw.size() == stride * static_cast<std::size_t>(ih_h),
                 "png verify: decompressed total != h*(1+channels*w) -- silent truncation class");
  for (std::size_t y = 0; y < static_cast<std::size_t>(ih_h); ++y)
    check::require(raw[y * stride] <= 4, "png verify: illegal scanline filter byte");
  std::printf(
      "[e2e-verify] %s: signature/chunk-walk/CRC(bitwise==table)/inflate/adler all OK; "
      "%dx%d ct=%d depth=8 raw=%zu==%zu stride=%zu chunks walked to EOF\n",
      path.filename().string().c_str(), ih_w, ih_h, ih_ct, raw.size(),
      stride * static_cast<std::size_t>(ih_h), stride);
}

struct BandStats {
  double mean = 0, stddev = 0;
  std::size_t nonfinite = 0;
};

BandStats channel_stats(const char* tag, const float* p, std::size_t n) {
  BandStats s{};
  double sum = 0, sumsq = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(p[i])) {
      ++s.nonfinite;
      continue;
    }
    const double d = p[i];
    sum += d;
    sumsq += d * d;
  }
  const std::size_t ok = n - s.nonfinite;
  if (ok) {
    s.mean = sum / double(ok);
    const double var = std::max(0.0, sumsq / double(ok) - s.mean * s.mean);
    s.stddev = std::sqrt(var);
  }
  std::printf("[e2e] %-28s mean=%+.4f std=%.4f min-side nonfinite=%zu\n", tag, s.mean, s.stddev,
              s.nonfinite);
  check::require(s.nonfinite == 0, std::string(tag) + ": non-finite values downstream");
  return s;
}

}  // namespace

int main() {
  return check::run("qwenimage_e2e_probe", [] {
    const fs::path dit_ckpt = check::repo(".scratch/T3A/comfy-org/qwen_image_2.1_int8_convrot.safetensors");
    const fs::path te_ckpt = check::repo(".scratch/T3A/comfy-org/qwen3vl_8b_int8_convrot.safetensors");
    const fs::path vae_ckpt = check::repo(".scratch/T3A/comfy-org/qwen_image_2.1_vae_bf16.safetensors");
    const fs::path tok_dir = check::repo(".scratch/T3A/qwen-image-2.1/processor");
    for (const auto& p : {dit_ckpt, te_ckpt, vae_ckpt})
      if (!fs::exists(p)) throw check::Skip{"missing " + p.string()};
    if (!fs::is_directory(tok_dir)) throw check::Skip{"missing " + tok_dir.string()};
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};

    cudaStream_t stream;
    CUDA_OK(cudaStreamCreate(&stream));

    struct PromptCase {
      const char* label;
      std::string text;  // UTF-8 source text (zh literal kept as bytes)
      const char* out_name;
    };
    const std::vector<PromptCase> prompts = {
        {"en", "A cat wearing a wizard hat", "qwenimage_e2e_en.png"},
        {"zh", "\xe4\xb8\x80\xe5\x8f\xaa\xe6\x88\xb4\xe5\xb8\x88\xe5\xb7\xbd\xe5\xb8\xbd\xe7\x9a\x84\xe7\x8c\xab",
         "qwenimage_e2e_zh.png"}};

    // ---- optional VAE differential dump (QI_E2E_VAE_DUMP=<dir>): fixed-seed raw latent through
    // decode_z64 at grid 4x4, dumps pre-denorm latent + decoded RGBA planes as raw f32 for an
    // external reference-side diff (tools/ref_vae_decode_diff.py). Exits before any GPU-heavy leg.
    if (const char* dump_dir_c = std::getenv("QI_E2E_VAE_DUMP")) {
      const fs::path dump_dir = dump_dir_c;
      fs::create_directories(dump_dir);
      // Grid/shape knobs for differential triage: QI_E2E_VAE_GRID=<g>, QI_E2E_VAE_CONST=<v|absent>
      // (const mode fills the latent with a constant instead of seeded normal).
      const int g = std::getenv("QI_E2E_VAE_GRID") ? std::atoi(std::getenv("QI_E2E_VAE_GRID")) : 4;
      check::require(g >= 1 && g <= 64, "bad QI_E2E_VAE_GRID");
      std::mt19937 rng(0xC0FFEEu);
      std::normal_distribution<float> ndist(0.0f, 1.0f);
      const bool konst = std::getenv("QI_E2E_VAE_CONST") != nullptr;
      std::vector<float> zg(std::size_t(g) * g * qi::k_dit_latent_in);
      for (float& v : zg) v = konst ? 0.0f : ndist(rng);
      auto vae = qi::VaeDecoder::load(vae_ckpt, stream);
      check::require(vae && vae->is_loaded(), "VAE load failed (dump leg)");
      const std::size_t vsc = vae->scratch_bytes(g, g) + (64ull << 20);
      void* arena = nullptr;
      CUDA_OK(cudaMalloc(&arena, vsc));
      nn::Ctx vc = nn::Ctx::over(arena, vsc, stream);
      float* dz = nullptr;
      CUDA_OK(cudaMalloc(&dz, zg.size() * sizeof(float)));
      CUDA_OK(cudaMemcpy(dz, zg.data(), zg.size() * sizeof(float), cudaMemcpyHostToDevice));
      const std::size_t pxg = std::size_t(g) * qi::k_vae_spatial_scale;
      const std::size_t rgb_elems = std::size_t(qi::k_vae_out_channels) * pxg * pxg;
      float* drgb = nullptr;  // device destination contract (head kernels write here)
      CUDA_OK(cudaMalloc(&drgb, rgb_elems * sizeof(float)));
      vae->decode_z64(vc, dz, g, g, drgb, stream);
      CUDA_OK(cudaStreamSynchronize(stream));
      std::vector<float> rgb(rgb_elems);
      CUDA_OK(cudaMemcpy(rgb.data(), drgb, rgb_elems * sizeof(float), cudaMemcpyDeviceToHost));
      {
        std::ofstream fLat(dump_dir / "latent_raw.f32", std::ios::binary);
        fLat.write(reinterpret_cast<const char*>(zg.data()), std::streamsize(zg.size() * sizeof(float)));
        std::ofstream fRgb(dump_dir / "decoded_rgba.f32", std::ios::binary);
        fRgb.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size() * sizeof(float)));
        std::ofstream fMeta(dump_dir / "meta.json");
        fMeta << "{\"grid\": " << g << ", \"z_dim\": " << qi::k_dit_latent_in
              << ", \"spatial_scale\": " << qi::k_vae_spatial_scale
              << ", \"out_channels\": " << qi::k_vae_out_channels
              << ", \"seed\": \"mt19937(0xC0FFEE) standard_normal f32 row-major [c][h][w]\"}";
      }
      std::printf("[dump] wrote %s (latent %zu f32, rgb %zu f32)\n", dump_dir.string().c_str(),
                  zg.size(), rgb.size());
      CUDA_OK(cudaFree(drgb));
      CUDA_OK(cudaFree(dz));
      CUDA_OK(cudaFree(arena));
      vae.reset();
      CUDA_OK(cudaStreamDestroy(stream));
      return 0;
    }

    // ---- phase 1: TE encode both prompts on the production face ----------------------------------
    std::vector<std::vector<__nv_bfloat16>> ctx_rows(prompts.size());  // [kept][4096] bf16
    {
      te::OpenOptions opts{};
      opts.load_vision = false;  // T2I conditioning is text-only
      auto enc = te::open(te_ckpt, tok_dir, opts);
      check::require(enc != nullptr, "TE open failed on the QI checkpoint");
      const te::Tokenizer& tok = te::tokenizer(*enc);

      const std::vector<std::int32_t> drop_ids = tok.encode(sys_drop_string());
      check::require(!drop_ids.empty(), "system drop segment tokenized to zero rows");
      std::printf("[e2e] drop_idx=%zu tokens\n", drop_ids.size());

      for (std::size_t pi = 0; pi < prompts.size(); ++pi) {
        const std::string full = t2i_prompt(prompts[pi].text);
        const std::vector<std::int32_t> ids = tok.encode(full);
        check::require(ids.size() > drop_ids.size(),
                       std::string(prompts[pi].label) + ": prompt shorter than system prefix");
        te::TokenBatch batch{.ids = std::span<const std::int32_t>(ids)};
        batch.apply_final_norm = false;  // ref hooks out the tower's final RMSNorm (:303-313)
        const std::vector<__nv_bfloat16> states = te::encode(*enc, batch, stream);
        CUDA_OK(cudaStreamSynchronize(stream));
        check::require(states.size() == ids.size() * 4096, "state element count != rows*hidden");
        // The state vector is flat [rows][4096]: the _drop_idx slice advances drop ROWS, i.e.
        // drop*4096 elements -- not drop elements.
        const std::size_t keep_rows = ids.size() - drop_ids.size();
        std::vector<__nv_bfloat16> kept(
            states.begin() + static_cast<std::ptrdiff_t>(drop_ids.size()) * 4096, states.end());
        check::require(kept.size() == keep_rows * 4096 && keep_rows > 0, "kept-row arithmetic broke");
        double acc = 0;
        for (const __nv_bfloat16 v : kept) {
          const float fv = __bfloat162float(v);
          check::require(std::isfinite(fv), "TE hidden carries non-finite values");
          acc += double(fv) * fv;
        }
        std::printf("[e2e] %-2s tokens=%zu dropped=%zu kept S=%zu rms=%.4f\n", prompts[pi].label,
                    ids.size(), drop_ids.size(), keep_rows, std::sqrt(acc / kept.size()));
        ctx_rows[pi] = std::move(kept);
      }
      te::release_vram(*enc);
      enc.reset();  // TE residency fully released before DiT load (serial single-shot discipline)
    }

    // ---- schedule + seeded latent state ------------------------------------------------------------
    constexpr int k_lat = 64;                      // 1024 px / vae_scale_factor 16
    constexpr int k_steps = 40;
    constexpr std::size_t k_toks = std::size_t(k_lat) * k_lat;       // target tokens
    const qi::QiFlowSchedule sched = qi::QiFlowSchedule::build(static_cast<int>(k_toks), k_steps);
    check::require(std::isfinite(sched.mu()), "schedule mu non-finite");
    printf("[e2e] schedule mu=%.15f sigma0=%.6f sigmaN=%.6f ts0=%.1f\n", sched.mu(), sched.sigma(0),
           sched.sigma_next(k_steps - 1), sched.timesteps()[0]);

    std::mt19937 rng(20261220);  // deterministic init draw (torch rand_tensor parity is not claimed;
    std::normal_distribution<float> ndist(0.0f, 1.0f);                // distribution identity only)
    std::vector<float> z_host(k_toks * 64);
    for (float& v : z_host) v = ndist(rng);

    // ---- phase 2: DiT load ------------------------------------------------------------------------
    const auto st_shared = std::make_shared<Safetensors>(dit_ckpt);
    qi::QiDit dit;
    dit.load(st_shared, 0, stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    std::printf("[e2e] DiT loaded arch layers=%d\n", dit.arch().layers);

    float* z_dev = nullptr;
    float* v_dev = nullptr;         // f32 velocity carrier (values sit exactly on the bf16 grid)
    __nv_bfloat16* v_bf = nullptr;  // scheduler-side model_output (bf16 tensor in the reference)
    CUDA_OK(cudaMalloc(&z_dev, z_host.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&v_dev, z_host.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&v_bf, z_host.size() * sizeof(__nv_bfloat16)));

    // ---- optional single-step GT dump + ctx ablation (QI_E2E_GT_DUMP=<dir>) -------------------------
    // Optional triage dump: ONE step-0 forward leg (bit-exact inputs for a torch-side
    // reference ring diff: ctx bf16 rows, seeded latent f32 CHW, resulting velocity f32 CHW) and
    // prints layer-1 circuit readings (ctx sensitivity / prompt differentiation) without running
    // the 40-step loops. Exits before any heavy phase. Mirrors the QI_E2E_VAE_DUMP precedent.
    if (const char* gt_dir_c = std::getenv("QI_E2E_GT_DUMP")) {
      const fs::path dir = gt_dir_c;
      fs::create_directories(dir);
      const int S_en = static_cast<int>(ctx_rows[0].size() / 4096);
      const std::size_t scratch_bytes = qi::QiDit::scratch_bytes(S_en, static_cast<int>(k_toks));
      void* arena = nullptr;
      CUDA_OK(cudaMalloc(&arena, scratch_bytes));
      nn::Ctx c = nn::Ctx::over(arena, scratch_bytes, stream);
      __nv_bfloat16* ctx_dev = nullptr;
      CUDA_OK(cudaMalloc(&ctx_dev, ctx_rows[0].size() * sizeof(__nv_bfloat16)));
      std::vector<__nv_bfloat16> ctx_zero_host(ctx_rows[0].size(), __float2bfloat16(0.f));

      // v_out is a DEVICE destination (head kernels write there): land in v_dev, copy back per leg,
      // exactly like the sampling loop does. Passing a host vector address crashes the kernel.
      auto run_fwd = [&](const void* ctx_src, int rows_ctx, std::vector<float>& v_out_host) {
        CUDA_OK(cudaMemcpy(ctx_dev, ctx_src, ctx_rows[0].size() * sizeof(__nv_bfloat16),
                           cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(z_dev, z_host.data(), z_host.size() * sizeof(float),
                           cudaMemcpyHostToDevice));
        qi::QiFwdArgs args{};
        args.z_chw = z_dev;
        args.lat_h = k_lat;
        args.lat_w = k_lat;
        args.ctx = reinterpret_cast<const __nv_bfloat16*>(ctx_dev);
        args.text_rows = rows_ctx;
        args.timestep = sched.timesteps()[0];
        dit.forward(args, v_dev, c, stream);
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaMemcpy(v_out_host.data(), v_dev, v_out_host.size() * sizeof(float),
                           cudaMemcpyDeviceToHost));
      };
      std::vector<float> v_en(z_host.size()), v_zh(z_host.size()), v_zero(z_host.size());
      run_fwd(ctx_rows[0].data(), S_en, v_en);
      // zh ctx has its own row count; one forward against an arena sized for it.
      {
        const int S_zh = static_cast<int>(ctx_rows[1].size() / 4096);
        const std::size_t sb2 = qi::QiDit::scratch_bytes(S_zh, static_cast<int>(k_toks));
        void* arena2 = nullptr;
        CUDA_OK(cudaMalloc(&arena2, sb2));
        nn::Ctx c2 = nn::Ctx::over(arena2, sb2, stream);
        __nv_bfloat16* ctx_zh_dev = nullptr;  // zh row count exceeds the en-sized ctx_dev slot
        CUDA_OK(cudaMalloc(&ctx_zh_dev, ctx_rows[1].size() * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMemcpy(z_dev, z_host.data(), z_host.size() * sizeof(float),
                           cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(ctx_zh_dev, ctx_rows[1].data(), ctx_rows[1].size() * sizeof(__nv_bfloat16),
                           cudaMemcpyHostToDevice));
        qi::QiFwdArgs args{};
        args.z_chw = z_dev;
        args.lat_h = k_lat;
        args.lat_w = k_lat;
        args.ctx = ctx_zh_dev;
        args.text_rows = S_zh;
        args.timestep = sched.timesteps()[0];
        dit.forward(args, v_dev, c2, stream);
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaMemcpy(v_zh.data(), v_dev, v_zh.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaFree(ctx_zh_dev));
        CUDA_OK(cudaFree(arena2));
      }
      run_fwd(ctx_zero_host.data(), S_en, v_zero);
      auto rel_l2 = [](const std::vector<float>& a, const std::vector<float>& b) {
        double num = 0, den = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
          const double d = double(a[i]) - double(b[i]);
          num += d * d;
          den += double(b[i]) * double(b[i]);
        }
        return std::sqrt(num) / (std::sqrt(den) + 1e-30);
      };
      // Layer-1 circuit readings (text-consumption evidence; whole tensor is target velocity).
      auto rms_of = [](const std::vector<float>& a) {
        double s = 0;
        for (float x : a) s += double(x) * x;
        return std::sqrt(s / a.size());
      };
      std::printf("[gt-dump] rel_l2(v_en, v_zh)         = %.6f\n", rel_l2(v_en, v_zh));
      std::printf("[gt-dump] rel_l2(v_en, v_ctx_zero)   = %.6f\n", rel_l2(v_en, v_zero));
      std::printf("[gt-dump] rms en/zh/zero = %.6f / %.6f / %.6f\n", rms_of(v_en), rms_of(v_zh),
                  rms_of(v_zero));
      auto dump_bin = [&](const char* name, const void* p, std::size_t bytes) {
        std::ofstream fo(dir / name, std::ios::binary);
        fo.write(reinterpret_cast<const char*>(p), std::streamsize(bytes));
      };
      dump_bin("ctx_en.bf16", ctx_rows[0].data(), ctx_rows[0].size() * sizeof(__nv_bfloat16));
      dump_bin("z_init.f32", z_host.data(), z_host.size() * sizeof(float));
      dump_bin("v_step0_en.f32", v_en.data(), v_en.size() * sizeof(float));
      {
        std::ofstream fm(dir / "meta.txt");
        fm << "S_en=" << S_en << "\n"
           << "lat_h=" << k_lat << "\nlat_w=" << k_lat << "\n"
           << "timestep=" << sched.timesteps()[0] << "\n"
           << "mu=" << std::format("{:.17g}", sched.mu()) << "\n"
           << "sigma0=" << std::format("{:.17g}", sched.sigma(0)) << "\n"
           << "sigma_next0=" << std::format("{:.17g}", sched.sigmas()[1]) << "\n"
           << "ctx_layout=[S][4096] bf16 LE raw\n"
           << "z_layout=[64][" << k_lat << "][" << k_lat << "] f32 LE CHW row-major [c][h][w]\n"
           << "v_layout=same as z, f32 LE (values on bf16 grid by construction)\n";
      }
      std::printf("[gt-dump] wrote %s (ctx %zu B, z %zu f32, v %zu f32)\n", dir.string().c_str(),
                  ctx_rows[0].size() * sizeof(__nv_bfloat16), z_host.size(), v_en.size());
      CUDA_OK(cudaFree(ctx_dev));
      CUDA_OK(cudaFree(arena));
      CUDA_OK(cudaFree(z_dev));
      CUDA_OK(cudaFree(v_dev));
      CUDA_OK(cudaFree(v_bf));
      CUDA_OK(cudaStreamDestroy(stream));
      std::printf("qwenimage_e2e_probe gt-dump ok\n");
      return 0;
    }

    // VAE loads once after sampling completes (its arena would otherwise idle across steps).
    for (std::size_t pi = 0; pi < prompts.size(); ++pi) {
      const auto& pc = prompts[pi];
      check::require(ctx_rows[pi].size() % 4096 == 0, "kept context is not row-aligned");
      const int S = static_cast<int>(ctx_rows[pi].size() / 4096);  // bf16 elements -> token rows

      __nv_bfloat16* ctx_dev = nullptr;
      CUDA_OK(cudaMalloc(&ctx_dev, ctx_rows[pi].size() * sizeof(__nv_bfloat16)));
      CUDA_OK(cudaMemcpy(ctx_dev, ctx_rows[pi].data(), ctx_rows[pi].size() * sizeof(__nv_bfloat16),
                         cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(z_dev, z_host.data(), z_host.size() * sizeof(float), cudaMemcpyHostToDevice));

      const std::size_t scratch_bytes = qi::QiDit::scratch_bytes(S, static_cast<int>(k_toks));
      void* arena = nullptr;
      CUDA_OK(cudaMalloc(&arena, scratch_bytes));
      nn::Ctx c = nn::Ctx::over(arena, scratch_bytes, stream);
      std::printf("[e2e] === '%s' S=%d steps=%d scratch=%.3f GiB ===\n", pc.label, S, k_steps,
                  scratch_bytes / double(1 << 30));

      for (int i = 0; i < k_steps; ++i) {
        qi::QiFwdArgs args{};
        args.z_chw = z_dev;
        args.lat_h = k_lat;
        args.lat_w = k_lat;
        args.ctx = ctx_dev;
        args.text_rows = S;
        args.timestep = sched.timesteps()[static_cast<std::size_t>(i)];
        dit.forward(args, v_dev, c, stream);
        // Scheduler consumes model_output as a bf16 tensor (:495-530); our carrier widened losslessly
        // from bf16 inside forward, so this round-trip is exact by construction.
        qi::qi_ops::convert_f32_to_bf16(v_bf, v_dev, k_toks * 64, stream);
        const float dt = sched.sigmas()[static_cast<std::size_t>(i) + 1] -
                         sched.sigmas()[static_cast<std::size_t>(i)];
        qi::qi_ops::euler_update_bf16_round(z_dev, v_bf, dt, k_toks * 64, stream);
        if (i == 0 || i == k_steps / 4 || i == k_steps / 2 || i == 3 * k_steps / 4 || i == k_steps - 1) {
          CUDA_OK(cudaStreamSynchronize(stream));
          std::vector<float> probe(z_host.size());
          CUDA_OK(cudaMemcpy(probe.data(), z_dev, probe.size() * sizeof(float),
                             cudaMemcpyDeviceToHost));
          double acc = 0;
          for (float v : probe) {
            check::require(std::isfinite(v), "latent state went non-finite mid-sampling");
            acc += double(v) * v;
          }
          printf("[e2e] %-2s step %2d/%d t=%8.1f sigma=%.6f rms(z)=%.4f\n", pc.label, i + 1, k_steps,
                 args.timestep, sched.sigma_next(i), std::sqrt(acc / probe.size()));
        }
      }
      CUDA_OK(cudaStreamSynchronize(stream));
      CUDA_OK(cudaFree(arena));
      CUDA_OK(cudaFree(ctx_dev));

      // ---- phase 3: VAE decode + PNG ---------------------------------------------------------------
      auto vae = qi::VaeDecoder::load(vae_ckpt, stream);
      check::require(vae && vae->is_loaded(), "VAE load failed");
      // +64 MiB slack mirrors the green qwenimage_vae_probe sizing precedent (scratch_bytes is a
      // grid-proportional estimate; fixed internal buffers ride on top of it).
      const std::size_t vae_scratch = vae->scratch_bytes(k_lat, k_lat) + (64ull << 20);
      void* vae_arena = nullptr;
      CUDA_OK(cudaMalloc(&vae_arena, vae_scratch));
      nn::Ctx vc = nn::Ctx::over(vae_arena, vae_scratch, stream);
      std::printf("[e2e] %-2s VAE loaded (weights %.3f GiB scratch %.3f GiB)\n", pc.label,
                  vae->weight_bytes() / double(1 << 30), vae_scratch / double(1 << 30));

      constexpr int k_px = k_lat * 16;  // 1024

      // rgb_chw is a DEVICE destination (head kernels write planes there); D2H copy-back afterwards.
      // The green qwenimage_vae_probe pattern (device d_rgb -> async copy out) is mirrored exactly.
      float* rgb_dev = nullptr;
      const std::size_t rgb_elems = static_cast<std::size_t>(4) * k_px * k_px;
      CUDA_OK(cudaMalloc(&rgb_dev, rgb_elems * sizeof(float)));
      vae->decode_z64(vc, z_dev, k_lat, k_lat, rgb_dev, stream);
      CUDA_OK(cudaStreamSynchronize(stream));
      std::vector<float> rgb(rgb_elems);  // RGBA f32 CHW [-1,1] inferred
      CUDA_OK(cudaMemcpy(rgb.data(), rgb_dev, rgb_elems * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_OK(cudaFree(rgb_dev));
      CUDA_OK(cudaFree(vae_arena));
      vae.reset();

      for (int ch = 0; ch < 4; ++ch) {
        char tag[48];
        std::snprintf(tag, sizeof(tag), "rgb ch%d (%c)", ch, "RGBA"[ch]);
        channel_stats(tag, rgb.data() + static_cast<std::size_t>(ch) * k_px * k_px,
                      static_cast<std::size_t>(k_px) * k_px);
      }
      // Store the four planes verbatim as PNG RGBA (official diffusers semantics),
      // linear [-1,1]->u8 per channel INCLUDING alpha -- no white-composite pre-multiply here.
      const std::vector<std::uint8_t> u8 = rgba_chw_to_u8_rgba(k_px, k_px, rgb.data());
      double sum = 0, sumsq = 0;
      for (std::uint8_t b : u8) {
        sum += b;
        sumsq += double(b) * b;
      }
      const double mean = sum / u8.size();
      const double sd = std::sqrt(std::max(0.0, sumsq / u8.size() - mean * mean));
      // Per-channel u8 means/stds for cross-run comparison.
      for (int c = 0; c < 4; ++c) {
        double cs = 0, cq = 0;
        constexpr std::size_t k_np = std::size_t(k_px) * k_px;
        for (std::size_t px = 0; px < k_np; ++px) {
          const double d = double(u8[px * 4 + c]);
          cs += d;
          cq += d * d;
        }
        const double cm = cs / k_np;
        std::printf("[e2e] %-2s u8 ch%d (%c) mean=%.2f std=%.2f\n", pc.label, c, "RGBA"[c], cm,
                    std::sqrt(std::max(0.0, cq / k_np - cm * cm)));
      }
      std::printf("[e2e] %-2s u8 RGBA all-plane mean=%.2f std=%.2f\n", pc.label, mean, sd);
      check::require(sd >= 1.0, "image is degenerate flat grey (std<1)");

      const fs::path out_path = check::repo(".scratch/T3C/out") / pc.out_name;
      write_png_channels(out_path, k_px, k_px, 4, u8.data());
      const auto size = fs::file_size(out_path);
      check::require(size > 50000, "PNG implausibly small: " + std::to_string(size));
      // Decode-level self-consistency gate BEFORE declaring success (lesson: exit=0 != readable).
      assert_png_readable(out_path, k_px, k_px, 4);
      std::printf("[e2e] wrote+verified %s (%lld bytes)\n", out_path.string().c_str(),
                  static_cast<long long>(size));
    }

    CUDA_OK(cudaFree(z_dev));
    CUDA_OK(cudaFree(v_dev));
    CUDA_OK(cudaFree(v_bf));
    CUDA_OK(cudaStreamDestroy(stream));
    std::printf("qwenimage_e2e_probe ok\n");
    return 0;
  });
}