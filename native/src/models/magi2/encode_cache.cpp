#include "models/magi2/encode_cache.h"

#include "core/checked.h"
#include "core/sha256.h"
#include "tela/version.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace tela::models::magi2 {
namespace {

constexpr std::array<std::uint8_t, 4> k_magic_prompt = {'M', 'G', '2', 'P'};
constexpr std::array<std::uint8_t, 4> k_magic_first = {'M', 'G', '2', 'V'};
constexpr std::array<std::uint8_t, 4> k_magic_refs = {'M', 'G', '2', 'R'};
constexpr std::size_t k_max_blob_payload_bytes = std::size_t{256} << 20;

void hash_picture_view(Sha256& out, const PictureView& pic) {
  out.update_val(static_cast<std::int32_t>(pic.width)).update_val(static_cast<std::int32_t>(pic.height));
  if (pic.rgb != nullptr && pic.width > 0 && pic.height > 0) {
    const std::size_t bytes =
        checked::mul(checked::mul(static_cast<std::size_t>(pic.width), static_cast<std::size_t>(pic.height)),
                     std::size_t{3});
    out.update_val(static_cast<std::uint64_t>(bytes));
    cache::hash_bulk(out, pic.rgb, bytes);
  } else {
    out.update_val(static_cast<std::uint64_t>(0));
  }
}

template <class T>
void append_pod(std::vector<std::byte>& dst, const T& val) {
  const std::size_t at = dst.size();
  dst.resize(at + sizeof(T));
  std::memcpy(dst.data() + at, &val, sizeof(T));
}

template <class T>
bool read_pod(std::span<const std::byte> src, std::size_t& off, T& out) noexcept {
  if (off > src.size() || sizeof(T) > src.size() - off) return false;
  std::memcpy(&out, src.data() + off, sizeof(T));
  off += sizeof(T);
  return true;
}

void hash_tokenizer_identity(Sha256& out, const std::filesystem::path& text_encoder,
                             const std::filesystem::path& tokenizer) {
  if (!tokenizer.empty()) {
    out.update_val(std::uint8_t{'E'});
    cache::hash_file_identity(out, tokenizer);
    return;
  }
  std::error_code ec;
  std::filesystem::path dir;
  if (!text_encoder.empty()) {
    if (std::filesystem::is_directory(text_encoder, ec)) {
      dir = text_encoder;
    } else if (std::filesystem::is_regular_file(text_encoder, ec)) {
      dir = text_encoder.parent_path();
    }
  }
  if (!dir.empty()) {
    const std::filesystem::path tok_json = dir / "tokenizer.json";
    if (std::filesystem::is_regular_file(tok_json, ec)) {
      out.update_val(std::uint8_t{'A'});
      cache::hash_file_identity(out, tok_json);
      return;
    }
    const std::filesystem::path vocab_json = dir / "vocab.json";
    const std::filesystem::path merges_txt = dir / "merges.txt";
    if (std::filesystem::is_regular_file(vocab_json, ec) && std::filesystem::is_regular_file(merges_txt, ec)) {
      out.update_val(std::uint8_t{'V'});
      cache::hash_file_identity(out, vocab_json);
      cache::hash_file_identity(out, merges_txt);
      return;
    }
  }
  out.update_val(std::uint8_t{'N'});
  cache::hash_file_identity(out, tokenizer);
}

}  // namespace

cache::Digest prompt_cache_digest(const PromptKeyInput& in) {
  Sha256 h;
  h.update_len_str("tela.magi2.prompt.v1");
  h.update_len_str(in.version.empty() ? std::string_view(TELA_VERSION) : in.version);
  cache::hash_file_identity(h, in.text_encoder);
  hash_tokenizer_identity(h, in.text_encoder, in.tokenizer);
  h.update_len_str(in.prompt)
      .update_val(static_cast<std::int32_t>(in.tap_layer))
      .update_val(static_cast<std::int32_t>(in.text_in_channels))
      .update_val(static_cast<std::uint64_t>(in.ref_pics.size()));
  for (const PictureView& pic : in.ref_pics) hash_picture_view(h, pic);
  return h.digest();
}

cache::Digest first_frame_cache_digest(const FirstFrameKeyInput& in) {
  Sha256 h;
  h.update_len_str("tela.magi2.first_frame.v1");
  h.update_len_str(in.version.empty() ? std::string_view(TELA_VERSION) : in.version);
  h.update_val(static_cast<std::uint8_t>(in.enabled ? 1 : 0));
  if (!in.enabled) return h.digest();
  cache::hash_file_identity(h, in.video_vae);
  h.update_val(static_cast<std::int32_t>(in.width))
      .update_val(static_cast<std::int32_t>(in.height))
      .update_val(static_cast<std::int32_t>(in.video_in_channels));
  if (!in.first_frame_path.empty()) {
    h.update_val(std::uint8_t{'P'});
    cache::hash_file_identity(h, in.first_frame_path);
  } else {
    h.update_val(std::uint8_t{'B'});
    hash_picture_view(h, in.inline_rgb);
  }
  return h.digest();
}

cache::Digest ref_images_cache_digest(const RefImagesKeyInput& in) {
  Sha256 h;
  h.update_len_str("tela.magi2.ref_images.v1");
  h.update_len_str(in.version.empty() ? std::string_view(TELA_VERSION) : in.version);
  h.update_val(static_cast<std::uint64_t>(in.ref_pics.size()));
  if (in.ref_pics.empty()) return h.digest();
  cache::hash_file_identity(h, in.video_vae);
  h.update_val(static_cast<std::int32_t>(in.video_in_channels));
  for (const PictureView& pic : in.ref_pics) hash_picture_view(h, pic);
  return h.digest();
}

cache::Digest coords_cache_digest(const CoordsKeyInput& in) {
  Sha256 h;
  h.update_len_str("tela.magi2.coords.v1");
  h.update_val(static_cast<std::int32_t>(in.lat_t))
      .update_val(static_cast<std::int32_t>(in.lat_h))
      .update_val(static_cast<std::int32_t>(in.lat_w));
  cache::hash_f64(h, in.fps);
  h.update_val(static_cast<std::int32_t>(in.n_audio)).update_val(static_cast<std::int32_t>(in.l_text));
  if (in.ref_specs != nullptr) {
    h.update_val(static_cast<std::uint64_t>(in.ref_specs->image_hw.size()));
    for (const auto& hw : in.ref_specs->image_hw) {
      h.update_val(static_cast<std::int32_t>(hw[0])).update_val(static_cast<std::int32_t>(hw[1]));
    }
    h.update_val(static_cast<std::uint64_t>(in.ref_specs->video_thw.size()));
    for (const auto& thw : in.ref_specs->video_thw) {
      h.update_val(static_cast<std::int32_t>(thw[0]))
          .update_val(static_cast<std::int32_t>(thw[1]))
          .update_val(static_cast<std::int32_t>(thw[2]));
    }
    h.update_val(static_cast<std::uint64_t>(in.ref_specs->audio_lengths.size()));
    for (int len : in.ref_specs->audio_lengths) h.update_val(static_cast<std::int32_t>(len));
    h.update_val(static_cast<std::uint64_t>(in.ref_specs->audio_parents.size()));
    for (int parent : in.ref_specs->audio_parents) h.update_val(static_cast<std::int32_t>(parent));
  } else {
    h.update_val(static_cast<std::uint64_t>(0));
  }
  return h.digest();
}

std::vector<std::byte> pack_prompt_blob(const PromptBlob& in) {
  if (in.tokens < 0 || in.hidden <= 0) {
    throw std::invalid_argument("magi2 encode_cache: invalid prompt blob dimensions");
  }
  const std::size_t elems =
      checked::mul(static_cast<std::size_t>(in.tokens), static_cast<std::size_t>(in.hidden));
  if (in.bf16_bits.size() != elems) {
    throw std::invalid_argument("magi2 encode_cache: prompt blob size mismatch");
  }
  const std::size_t data_bytes = checked::mul(elems, sizeof(std::uint16_t));
  std::vector<std::byte> out;
  out.reserve(checked::add(std::size_t{16}, data_bytes));
  append_pod(out, k_magic_prompt);
  append_pod(out, k_encode_blob_version);
  append_pod(out, static_cast<std::int32_t>(in.tokens));
  append_pod(out, static_cast<std::int32_t>(in.hidden));
  if (data_bytes > 0) {
    const std::size_t at = out.size();
    out.resize(at + data_bytes);
    std::memcpy(out.data() + at, in.bf16_bits.data(), data_bytes);
  }
  return out;
}

bool unpack_prompt_blob(std::span<const std::byte> blob, int expected_hidden, PromptBlob& out) {
  if (expected_hidden <= 0) return false;
  std::size_t off = 0;
  std::array<std::uint8_t, 4> magic{};
  std::uint32_t ver = 0;
  std::int32_t tokens = 0;
  std::int32_t hidden = 0;
  if (!read_pod(blob, off, magic) || magic != k_magic_prompt) return false;
  if (!read_pod(blob, off, ver) || ver != k_encode_blob_version) return false;
  if (!read_pod(blob, off, tokens) || !read_pod(blob, off, hidden)) return false;
  if (tokens < 0 || hidden != expected_hidden) return false;
  constexpr std::uint64_t k_max_u16 = k_max_blob_payload_bytes / sizeof(std::uint16_t);
  const std::uint64_t utok = static_cast<std::uint64_t>(tokens);
  const std::uint64_t uhid = static_cast<std::uint64_t>(hidden);
  if (uhid > k_max_u16 || utok > k_max_u16 / uhid) return false;
  const std::uint64_t elems_u64 = utok * uhid;
  const std::size_t data_bytes = static_cast<std::size_t>(elems_u64) * sizeof(std::uint16_t);
  if (blob.size() - off != data_bytes) return false;

  PromptBlob staged{};
  staged.tokens = tokens;
  staged.hidden = hidden;
  staged.bf16_bits.resize(static_cast<std::size_t>(elems_u64));
  if (data_bytes > 0) std::memcpy(staged.bf16_bits.data(), blob.data() + off, data_bytes);
  out = std::move(staged);
  return true;
}

std::vector<std::byte> pack_first_frame_blob(const FirstFrameBlob& in) {
  if (in.channels <= 0 || in.lat_h <= 0 || in.lat_w <= 0) {
    throw std::invalid_argument("magi2 encode_cache: invalid first-frame blob dimensions");
  }
  const std::size_t elems =
      checked::mul(checked::mul(static_cast<std::size_t>(in.channels), static_cast<std::size_t>(in.lat_h)),
                   static_cast<std::size_t>(in.lat_w));
  if (in.latents.size() != elems) {
    throw std::invalid_argument("magi2 encode_cache: first-frame blob size mismatch");
  }
  const std::size_t data_bytes = checked::mul(elems, sizeof(float));
  std::vector<std::byte> out;
  out.reserve(checked::add(std::size_t{20}, data_bytes));
  append_pod(out, k_magic_first);
  append_pod(out, k_encode_blob_version);
  append_pod(out, static_cast<std::int32_t>(in.channels));
  append_pod(out, static_cast<std::int32_t>(in.lat_h));
  append_pod(out, static_cast<std::int32_t>(in.lat_w));
  const std::size_t at = out.size();
  out.resize(at + data_bytes);
  std::memcpy(out.data() + at, in.latents.data(), data_bytes);
  return out;
}

bool unpack_first_frame_blob(std::span<const std::byte> blob, int expected_channels, int expected_lat_h,
                             int expected_lat_w, FirstFrameBlob& out) {
  if (expected_channels <= 0 || expected_lat_h <= 0 || expected_lat_w <= 0) return false;
  std::size_t off = 0;
  std::array<std::uint8_t, 4> magic{};
  std::uint32_t ver = 0;
  std::int32_t ch = 0, lh = 0, lw = 0;
  if (!read_pod(blob, off, magic) || magic != k_magic_first) return false;
  if (!read_pod(blob, off, ver) || ver != k_encode_blob_version) return false;
  if (!read_pod(blob, off, ch) || !read_pod(blob, off, lh) || !read_pod(blob, off, lw)) return false;
  if (ch != expected_channels || lh != expected_lat_h || lw != expected_lat_w) return false;
  constexpr std::uint64_t k_max_floats = k_max_blob_payload_bytes / sizeof(float);
  const std::uint64_t uch = static_cast<std::uint64_t>(ch);
  const std::uint64_t ulh = static_cast<std::uint64_t>(lh);
  const std::uint64_t ulw = static_cast<std::uint64_t>(lw);
  if (uch > k_max_floats || ulh > k_max_floats / uch) return false;
  const std::uint64_t ch_lh = uch * ulh;
  if (ulw > k_max_floats / ch_lh) return false;
  const std::uint64_t elems_u64 = ch_lh * ulw;
  const std::size_t data_bytes = static_cast<std::size_t>(elems_u64) * sizeof(float);
  if (blob.size() - off != data_bytes) return false;

  FirstFrameBlob staged{};
  staged.channels = ch;
  staged.lat_h = lh;
  staged.lat_w = lw;
  staged.latents.resize(static_cast<std::size_t>(elems_u64));
  std::memcpy(staged.latents.data(), blob.data() + off, data_bytes);
  out = std::move(staged);
  return true;
}

std::vector<std::byte> pack_ref_images_blob(const RefImagesBlob& in) {
  if (in.channels <= 0) throw std::invalid_argument("magi2 encode_cache: invalid ref-images channels");
  if (in.image_hw.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("magi2 encode_cache: too many reference images");
  }
  std::size_t total_rows = 0;
  for (const auto& hw : in.image_hw) {
    if (hw[0] <= 0 || hw[1] <= 0) {
      throw std::invalid_argument("magi2 encode_cache: invalid ref image latent dimensions");
    }
    total_rows = checked::add(total_rows, checked::mul(static_cast<std::size_t>(hw[0]), static_cast<std::size_t>(hw[1])));
  }
  const std::size_t elems = checked::mul(total_rows, static_cast<std::size_t>(in.channels));
  if (in.rows.size() != elems) {
    throw std::invalid_argument("magi2 encode_cache: ref-images blob size mismatch");
  }
  const std::size_t data_bytes = checked::mul(elems, sizeof(float));
  const std::size_t hw_bytes = checked::mul(in.image_hw.size(), std::size_t{8});
  std::vector<std::byte> out;
  out.reserve(checked::add(checked::add(std::size_t{16}, hw_bytes), data_bytes));
  append_pod(out, k_magic_refs);
  append_pod(out, k_encode_blob_version);
  append_pod(out, static_cast<std::int32_t>(in.channels));
  append_pod(out, static_cast<std::uint32_t>(in.image_hw.size()));
  for (const auto& hw : in.image_hw) {
    append_pod(out, static_cast<std::int32_t>(hw[0]));
    append_pod(out, static_cast<std::int32_t>(hw[1]));
  }
  if (data_bytes > 0) {
    const std::size_t at = out.size();
    out.resize(at + data_bytes);
    std::memcpy(out.data() + at, in.rows.data(), data_bytes);
  }
  return out;
}

bool unpack_ref_images_blob(std::span<const std::byte> blob, int expected_channels, std::size_t expected_ref_count,
                            RefImagesBlob& out) {
  if (expected_channels <= 0) return false;
  std::size_t off = 0;
  std::array<std::uint8_t, 4> magic{};
  std::uint32_t ver = 0;
  std::int32_t ch = 0;
  std::uint32_t count = 0;
  if (!read_pod(blob, off, magic) || magic != k_magic_refs) return false;
  if (!read_pod(blob, off, ver) || ver != k_encode_blob_version) return false;
  if (!read_pod(blob, off, ch) || !read_pod(blob, off, count)) return false;
  if (ch != expected_channels || static_cast<std::size_t>(count) != expected_ref_count) return false;
  if (static_cast<std::uint64_t>(count) > (blob.size() - off) / 8u) return false;

  RefImagesBlob staged{};
  staged.channels = ch;
  staged.image_hw.resize(count);
  constexpr std::uint64_t k_max_floats = k_max_blob_payload_bytes / sizeof(float);
  const std::uint64_t uch = static_cast<std::uint64_t>(ch);
  if (uch > k_max_floats) return false;
  const std::uint64_t max_rows = k_max_floats / uch;
  std::uint64_t total_rows = 0;
  for (std::uint32_t i = 0; i < count; ++i) {
    std::int32_t rh = 0, rw = 0;
    if (!read_pod(blob, off, rh) || !read_pod(blob, off, rw) || rh <= 0 || rw <= 0) return false;
    staged.image_hw[i] = {rh, rw};
    const std::uint64_t urh = static_cast<std::uint64_t>(rh);
    const std::uint64_t urw = static_cast<std::uint64_t>(rw);
    if (urh > max_rows || urw > max_rows / urh) return false;
    const std::uint64_t hw = urh * urw;
    if (total_rows > max_rows - hw) return false;
    total_rows += hw;
  }
  const std::uint64_t elems_u64 = total_rows * uch;
  const std::size_t data_bytes = static_cast<std::size_t>(elems_u64) * sizeof(float);
  if (blob.size() - off != data_bytes) return false;

  staged.rows.resize(static_cast<std::size_t>(elems_u64));
  if (data_bytes > 0) std::memcpy(staged.rows.data(), blob.data() + off, data_bytes);
  out = std::move(staged);
  return true;
}

}  // namespace tela::models::magi2
