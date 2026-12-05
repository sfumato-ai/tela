#pragma once

#include "models/common/fit.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace h3::vae {

enum class EncodePrecision : std::uint8_t {
  fp16,
  int8_levels01,
};

struct EncodeTap {
  std::string name;
  int c = 0, t = 0, h = 0, w = 0;
  std::vector<__half> values;
};

class Encoder {
 public:
  explicit Encoder(const std::filesystem::path& checkpoint,
                   EncodePrecision precision = EncodePrecision::fp16);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  static int latent_frames(int frames);
  void set_vram_budget(std::size_t bytes);
  std::size_t scratch_bytes(int frames, int height, int width) const;

  std::vector<float> encode_sheet(const std::uint8_t* rgb, int height, int width,
                                  void* scratch, std::size_t scratch_bytes, cudaStream_t stream) const;

  std::vector<float> encode_guide(const std::uint8_t* frames, int count, int height, int width,
                                  void* scratch, std::size_t scratch_bytes, cudaStream_t stream,
                                  std::vector<EncodeTap>* taps = nullptr) const;

  std::vector<float> encode_model_in(const __half* model_in, int count, int height, int width,
                                     void* scratch, std::size_t scratch_bytes, cudaStream_t stream,
                                     std::vector<EncodeTap>* taps = nullptr) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct DecodeTap {
  std::vector<float> blocks;
  std::vector<float> pixels;
};

enum class DecodePrecision : std::uint8_t {
  int8,
  int4,
};

class Decoder {
 public:
  explicit Decoder(const std::filesystem::path& checkpoint, DecodePrecision precision = DecodePrecision::int8);
  ~Decoder();
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;

  static int output_frames(int latent_t);
  static std::size_t host_bytes(DecodePrecision precision = DecodePrecision::int8) noexcept;
  static std::size_t scratch_bytes(int t, int h, int w, DecodePrecision precision, std::size_t vram_budget = 0,
                                   bool tileshare = false);
  static std::unique_ptr<Decoder> load_host(const std::filesystem::path& checkpoint,
                                            DecodePrecision precision = DecodePrecision::int8, int threads = 4,
                                            const std::atomic<bool>* cancel = nullptr);

  void set_vram_budget(std::size_t bytes);
  void set_tileshare(bool enabled) noexcept;
  void release_gpu() const noexcept;
  std::size_t scratch_bytes(int t, int h, int w) const;

  std::vector<std::uint8_t> decode(const float* latent, int t, int h, int w,
                                   void* scratch, std::size_t scratch_bytes, cudaStream_t stream,
                                   std::vector<float>* frames_f32 = nullptr) const;

  DecodeTap decode_tile(const float* post_quant_z, int t, int h, int w,
                        void* scratch, std::size_t scratch_bytes, cudaStream_t stream) const;

 private:
  struct Impl;
  explicit Decoder(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

}
