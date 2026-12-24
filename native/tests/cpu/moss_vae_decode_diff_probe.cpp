// VAE decode external-truth differential against real HF AutoencoderKLFlux2 output.
// Purpose: verify the final unsampled leg end-to-end using an external source-of-truth before declaring
// DiT clean and moving blame to accumulation or VAE internals. Uses the same production-domain packed
// latent as dumped by the Python fixture script (.scratch/T2C-FIX/vae_gt/z_packed_chw_fp32.npy).
#include "check.h"
#include "core/safetensors.h"
#include "models/moss/kernels/vae_ops.h"
#include "models/moss/vae.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace tela;
namespace moss = tela::models::moss;
namespace vo = moss::vae_ops;
namespace fs = std::filesystem;

#define CUDA_OK(call)                                                                              \
  do {                                                                                             \
    cudaError_t err__ = (call);                                                                    \
    check::require(err__ == cudaSuccess, std::string("CUDA: ") + #call + " -> " +                  \
                                                             cudaGetErrorString(err__));           \
  } while (0)

static std::size_t data_size(const std::vector<std::int64_t>& shape) {
  std::size_t n = 1;
  for (const auto s : shape) n *= std::size_t(s);
  return n;
}

bool read_npy_f32_or_u8(const fs::path& p, std::vector<std::int64_t>& shape_out, std::vector<float>& float_data_out,
                       std::vector<uint8_t>& u8_data_out) {
  std::ifstream f(p, std::ios::binary);
  if (!f) return false;
  char magic[6];
  f.read(magic, 6);
  if (!f || std::memcmp(magic, "\x93NUMPY", 6) != 0) return false;
  char version[2];
  f.read(version, 2);
  if (!f) return false;
  std::uint32_t header_len = 0;
  if (version[0] == 1) {
    char len_bytes[2];
    f.read(len_bytes, 2);
    if (!f) return false;
    header_len = static_cast<unsigned char>(len_bytes[0]) | (static_cast<unsigned char>(len_bytes[1]) << 8);
  } else {
    char len_bytes[4];
    f.read(len_bytes, 4);
    if (!f) return false;
    header_len = static_cast<unsigned char>(len_bytes[0]) | (static_cast<unsigned char>(len_bytes[1]) << 8) |
                 (static_cast<unsigned char>(len_bytes[2]) << 16) |
                 (static_cast<unsigned char>(len_bytes[3]) << 24);
  }
  std::string header(header_len, '\0');
  f.read(header.data(), std::streamsize(header_len));
  if (!f) return false;
  
  // Detect dtype from descr field.
  bool is_float32 = header.find("'descr': '<f4'") != std::string::npos || header.find("'descr':'<f4'") != std::string::npos;
  
  const std::size_t open = header.find('(');
  check::require(open != std::string::npos, p.string() + ": npy header missing '(' character");
  const std::size_t close = header.find(')', open + 1);
  check::require(close != std::string::npos, p.string() + ": unclosed ')' after '('");
  const std::string inner = header.substr(open + 1, close - open - 1);
  std::stringstream ss(inner);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    size_t i = 0, j = tok.size();
    while (i < j && isspace(static_cast<unsigned char>(tok[i]))) ++i;
    while (j > i && isspace(static_cast<unsigned char>(tok[j - 1]))) --j;
    if (j > i) shape_out.push_back(std::stoll(tok.substr(i, j - i)));
  }
  check::require(!shape_out.empty(), p.string() + ": parsed zero dimensions from shape tuple");
  const std::size_t n = data_size(shape_out);
  if (is_float32) {
    float_data_out.resize(n);
    f.read(reinterpret_cast<char*>(float_data_out.data()), std::streamsize(n * sizeof(float)));
  } else {
    u8_data_out.resize(n);
    f.read(reinterpret_cast<char*>(u8_data_out.data()), std::streamsize(n));
  }
  if (!f) throw std::runtime_error(p.string() + ": truncated payload");
  return true;
}

struct PixelDiffStats {
  double mse = 0.0;          // mean squared error per pixel across all channels
  double max_abs_err = 0.0;
  int worst_channel_idx = -1;
};

PixelDiffStats diff_rgb_u8(const std::vector<uint8_t>& native, const std::vector<uint8_t>& gt,
                            const std::vector<std::int64_t>& shape) {
  // C4389 fix: cast the int64 product to size_t before comparing against vector sizes.
  const std::size_t expect_bytes = static_cast<std::size_t>(shape[0] * shape[1] * shape[2]);
  check::require(native.size() == gt.size() && native.size() == expect_bytes,
                 "RGB geometry mismatch vs GT");
  PixelDiffStats s;
  long total_sq_err = 0;
  long max_val = 0;
  const long pix_count = static_cast<long>(shape[0] * shape[1]);
  for (std::size_t ch = 0; ch < 3; ++ch) {
    long this_ch_max = 0;
    for (long px = 0; px < pix_count; ++px) {
      const std::size_t idx = static_cast<std::size_t>(px)*3 + ch;
      const long d = std::abs(int(native[idx]) - int(gt[idx]));
      total_sq_err += long(d)*d;
      if (d > this_ch_max) { this_ch_max = d; s.worst_channel_idx = static_cast<int>(ch); }
      if (d > max_val) max_val = d;
    }
  }
  s.mse = double(total_sq_err) / (double(shape[0]*shape[1])*3.0);
  s.max_abs_err = double(max_val);
  return s;
}

}  // namespace

int main() {
  return check::run("moss_vae_decode_diff_probe", [] {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};
    
    const fs::path gt_dir = check::repo(".scratch/T2C-FIX/vae_gt");
    if (!fs::is_directory(gt_dir)) throw check::Skip{"missing VAE GT fixtures " + gt_dir.string()};
    
    // Load packed latent fixture [B=1,C=128,H=8,W=8] CHW fp32.
    std::vector<std::int64_t> z_shape;
    std::vector<float> z_packed_f32;
    std::vector<uint8_t> dummy;
    const fs::path z_path = gt_dir / "z_packed_chw_fp32.npy";
    check::require(fs::exists(z_path), "missing packed latent fixture");
    read_npy_f32_or_u8(z_path, z_shape, z_packed_f32, dummy);
    check::require(z_shape.size()==4 && z_shape[1]==128 && z_shape[2]==8 && z_shape[3]==8, "packed latent geometry unexpected");
    
    // Load HF decode ground truth uint8 RGB HWC [H,W,C]=[128,128,3].
    std::vector<std::int64_t> rgb_shape;
    std::vector<float> rgb_dummy;
    std::vector<uint8_t> hf_rgb_u8;
    const fs::path rgb_path = gt_dir / "hf_decoded_rgb_u8.npy";
    check::require(fs::exists(rgb_path), "missing decoded RGB fixture");
    read_npy_f32_or_u8(rgb_path, rgb_shape, rgb_dummy, hf_rgb_u8);
    check::require(rgb_shape.size()==3 && rgb_shape[0]==128 && rgb_shape[1]==128 && rgb_shape[2]==3, 
                   "decoded RGB geometry unexpected");
    std::printf("[vae-gt] loaded z_packed shape=(%lld,%lld,%lld,%lld) hf_rgb shape=(%lld,%lld,%lld)\n",
                static_cast<long long>(z_shape[0]), static_cast<long long>(z_shape[1]),
                static_cast<long long>(z_shape[2]), static_cast<long long>(z_shape[3]),
                static_cast<long long>(rgb_shape[0]), static_cast<long long>(rgb_shape[1]),
                static_cast<long long>(rgb_shape[2]));
    std::fflush(stdout);

    cudaStream_t stream;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    try {
      const fs::path vae_file = check::repo(".scratch/T2A/moss/vae/diffusion_pytorch_model.safetensors");
      if (!fs::exists(vae_file)) throw check::Skip{"VAE weights missing: " + vae_file.string()};

      auto st_vae = std::make_shared<Safetensors>(vae_file);
      moss::Flux2VaeDecoder vae;
      vae.load(*st_vae, stream);
      check::require(vae.loaded() && vae.packed_channels() == 128, "VAE load/geometry unexpected");

      // Upload the fixture packed latent to DEVICE memory first: decode_flux2_rgb reads its input
      // through device kernels (contract per vae.h "z_packed_chw_dev ... CHW fp32 on device").
      void* z_dev = nullptr;
      CUDA_OK(cudaMalloc(&z_dev, z_packed_f32.size() * sizeof(float)));
      CUDA_OK(cudaMemcpyAsync(z_dev, z_packed_f32.data(), z_packed_f32.size() * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
      CUDA_OK(cudaStreamSynchronize(stream));

      // Scratch management is INTERNAL to decode_flux2_rgb (process-wide pool, two-phase measure).
      auto z_native = moss::decode_flux2_rgb(vae, static_cast<const float*>(z_dev), 8, 8, 128, stream);
      CUDA_OK(cudaFree(z_dev));
      check::require(z_native.size() == hf_rgb_u8.size(), "native vs GT byte count mismatch");
      
      PixelDiffStats s = diff_rgb_u8(z_native, hf_rgb_u8, {rgb_shape[0], rgb_shape[1], 3});
      std::printf("[vae-gt result] mse=%.4f max_abs_err=%d worst_channel=%d\n", s.mse, int(s.max_abs_err), s.worst_channel_idx);
      std::fflush(stdout);
      
      check::require(s.max_abs_err <= 2.0, "pixel-level divergence exceeds tolerance (max<=2 expected for bf16/fp32 accumulation)");
      
      std::printf("moss_vae_decode_diff_probe ok\n");
      cudaStreamDestroy(stream);
      return 0;
    } catch (...) {
      cudaStreamDestroy(stream);
      throw;
    }
  });
}
