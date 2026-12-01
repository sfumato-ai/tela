#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace h3::vae {

class ImageDecoder {
 public:

  static bool is_image_vae_file(const std::filesystem::path& path);

  explicit ImageDecoder(const std::filesystem::path& checkpoint);
  ~ImageDecoder();
  ImageDecoder(const ImageDecoder&) = delete;
  ImageDecoder& operator=(const ImageDecoder&) = delete;

  int num_layers() const;
  int dim() const;

  void set_vram_budget(std::size_t bytes);
  std::size_t scratch_bytes(int h_lat, int w_lat) const;

  std::vector<std::uint8_t> decode(const float* latent, int h_lat, int w_lat,
                                   void* scratch, std::size_t scratch_bytes, cudaStream_t stream) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
