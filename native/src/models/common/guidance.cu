#include "models/common/guidance.h"

#include "core/check.h"
#include "core/checked.h"
#include "core/math.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tela::model::guidance {
namespace {

constexpr int k_threads = 256;
static_assert((k_threads & (k_threads - 1)) == 0);

// WAR: smem is reused by the next call, so read then re-sync.
__device__ double block_sum_f64(double val, double* smem) {
  const int tid = threadIdx.x;
  smem[tid] = val;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) smem[tid] += smem[tid + stride];
    __syncthreads();
  }
  const double res = smem[0];
  __syncthreads();
  return res;
}

__global__ void tcfg_reduce_kernel(const float* __restrict__ x, const float* __restrict__ cond,
                                   const float* __restrict__ uncond, std::size_t count, double* __restrict__ out) {
  __shared__ double smem[k_threads];
  double uu = 0.0, cc = 0.0, uc = 0.0;
  for (std::size_t i = threadIdx.x; i < count; i += blockDim.x) {
    const double u = double(x[i]) - double(uncond[i]);
    const double c = double(x[i]) - double(cond[i]);
    uu += u * u;
    cc += c * c;
    uc += u * c;
  }
  const double s_uu = block_sum_f64(uu, smem);
  const double s_cc = block_sum_f64(cc, smem);
  const double s_uc = block_sum_f64(uc, smem);
  if (threadIdx.x == 0) {
    const double tr = s_uu + s_cc;
    const double diff = s_uu - s_cc;
    const double disc = sqrt(diff * diff + 4.0 * s_uc * s_uc);
    const double lam1 = 0.5 * (tr + disc);
    double a = 0.0, b = 0.0;
    if (fabs(s_uc) > 1e-12) {
      a = lam1 - s_cc;
      b = s_uc;
    } else if (s_uu >= s_cc) {
      a = 1.0;
      b = 0.0;
    } else {
      a = 0.0;
      b = 1.0;
    }
    const double v_norm2 = a * a * s_uu + 2.0 * a * b * s_uc + b * b * s_cc;
    if (v_norm2 > 1e-24) {
      const double proj_over_norm2 = (a * s_uu + b * s_uc) / v_norm2;
      out[0] = proj_over_norm2 * a;
      out[1] = proj_over_norm2 * b;
    } else {
      out[0] = 1.0;
      out[1] = 0.0;
    }
  }
}

__global__ void tcfg_apply_kernel(const float* __restrict__ x, const float* __restrict__ cond,
                                  float* __restrict__ uncond, std::size_t count, const double* __restrict__ coeffs) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= count) return;
  const double ku = coeffs[0], kc = coeffs[1];
  const double xi = double(x[i]);
  const double u = xi - double(uncond[i]);
  const double c = xi - double(cond[i]);
  uncond[i] = float(xi - (ku * u + kc * c));
}

__global__ void zero_star_reduce_kernel(const float* __restrict__ x, const float* __restrict__ cond,
                                        const float* __restrict__ uncond, std::size_t count,
                                        double* __restrict__ out) {
  __shared__ double smem[k_threads];
  double dot = 0.0, denom = 0.0;
  for (std::size_t i = threadIdx.x; i < count; i += blockDim.x) {
    const double vc = double(x[i]) - double(cond[i]);
    const double vu = double(x[i]) - double(uncond[i]);
    dot += vc * vu;
    denom += vu * vu;
  }
  const double s_dot = block_sum_f64(dot, smem);
  const double s_den = block_sum_f64(denom, smem);
  if (threadIdx.x == 0) out[0] = s_dot / (s_den + 1e-8);
}

__global__ void zero_star_apply_kernel(const float* __restrict__ x, float* __restrict__ cond,
                                       const float* __restrict__ uncond, float cfg_scale, std::size_t count,
                                       const double* __restrict__ alpha_ptr) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= count) return;
  const double alpha = alpha_ptr[0];
  const double s = double(cfg_scale);
  cond[i] = float(s * double(cond[i]) + (1.0 - s) * (alpha * double(uncond[i]) + (1.0 - alpha) * double(x[i])));
}

__global__ void apg_momentum_kernel(const float* __restrict__ cond, const float* __restrict__ uncond,
                                    float* __restrict__ mom_buf, float momentum, bool has_momentum, std::size_t count) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= count) return;
  const float d = cond[i] - uncond[i];
  mom_buf[i] = has_momentum ? (d + momentum * mom_buf[i]) : d;
}

__global__ void apg_reduce_kernel(const float* __restrict__ cond, const float* __restrict__ uncond,
                                  const float* __restrict__ mom_buf, std::size_t count, float norm_threshold,
                                  double* __restrict__ out) {
  __shared__ double smem[k_threads];
  double dd = 0.0, dc = 0.0, cc = 0.0;
  for (std::size_t i = threadIdx.x; i < count; i += blockDim.x) {
    const double c = double(cond[i]);
    const double d = mom_buf ? double(mom_buf[i]) : (c - double(uncond[i]));
    dd += d * d;
    dc += d * c;
    cc += c * c;
  }
  const double s_dd = block_sum_f64(dd, smem);
  const double s_dc = block_sum_f64(dc, smem);
  const double s_cc = block_sum_f64(cc, smem);
  if (threadIdx.x == 0) {
    const double norm_d = sqrt(s_dd);
    const double scale =
        (norm_threshold > 0.f && norm_d > double(norm_threshold)) ? (double(norm_threshold) / (norm_d + 1e-8)) : 1.0;
    const double par_coeff = (s_cc > 0.0) ? ((scale * s_dc) / (s_cc + 1e-8)) : 0.0;
    out[0] = scale;
    out[1] = par_coeff;
  }
}

__global__ void apg_apply_kernel(float* __restrict__ cond, const float* __restrict__ uncond,
                                 const float* __restrict__ mom_buf, float cfg_scale, float eta, std::size_t count,
                                 const double* __restrict__ coeffs) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= count) return;
  const double scale = coeffs[0];
  const double par_coeff = coeffs[1];
  const double c = double(cond[i]);
  const double d = scale * (mom_buf ? double(mom_buf[i]) : (c - double(uncond[i])));
  const double p_par = par_coeff * c;
  const double p_orth = d - p_par;
  cond[i] = float(c + (double(cfg_scale) - 1.0) * (double(eta) * p_par + p_orth));
}

template <bool ChannelsLast>
__global__ void cfg_norm_kernel(const float* __restrict__ cond, float* __restrict__ out, float strength, bool pre_cfg,
                                int channels, std::size_t spatial) {
  const std::size_t pos = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (pos >= spatial) return;
  double nc2 = 0.0, no2 = 0.0;
  for (int c = 0; c < channels; ++c) {
    const std::size_t idx =
        ChannelsLast ? (pos * std::size_t(channels) + std::size_t(c)) : (std::size_t(c) * spatial + pos);
    const double vc = double(cond[idx]);
    const double vo = double(out[idx]);
    nc2 += vc * vc;
    no2 += vo * vo;
  }
  const double nc = sqrt(nc2);
  const double no = sqrt(no2);
  double mult = 1.0;
  if (pre_cfg) {
    const double rescale = nc / fmax(no, 1e-12);
    mult = double(strength) * rescale + (1.0 - double(strength));
  } else {
    const double ratio = fmin(1.0, nc / (no + 1e-8));
    mult = ratio * double(strength);
  }
  for (int c = 0; c < channels; ++c) {
    const std::size_t idx =
        ChannelsLast ? (pos * std::size_t(channels) + std::size_t(c)) : (std::size_t(c) * spatial + pos);
    out[idx] = float(double(out[idx]) * mult);
  }
}

__global__ void slg_add_kernel(const float* __restrict__ cond, const float* __restrict__ slg,
                               float* __restrict__ out, float slg_scale, std::size_t count) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= count) return;
  out[i] = float(double(out[i]) + (double(cond[i]) - double(slg[i])) * double(slg_scale));
}

__global__ void slg_std_reduce_kernel(const float* __restrict__ cond, const float* __restrict__ out,
                                      std::size_t count, float slg_rescale, double* __restrict__ scratch) {
  __shared__ double smem[k_threads];
  double sc = 0.0, sc2 = 0.0, so = 0.0, so2 = 0.0;
  for (std::size_t i = threadIdx.x; i < count; i += blockDim.x) {
    const double vc = double(cond[i]);
    const double vo = double(out[i]);
    sc += vc;
    sc2 += vc * vc;
    so += vo;
    so2 += vo * vo;
  }
  const double sum_c = block_sum_f64(sc, smem);
  const double sum_c2 = block_sum_f64(sc2, smem);
  const double sum_o = block_sum_f64(so, smem);
  const double sum_o2 = block_sum_f64(so2, smem);
  if (threadIdx.x == 0) {
    const double inv_n = 1.0 / double(count);
    const double mc = sum_c * inv_n;
    const double mo = sum_o * inv_n;
    const double std_c = sqrt(fmax(0.0, sum_c2 * inv_n - mc * mc));
    const double std_o = sqrt(fmax(0.0, sum_o2 * inv_n - mo * mo));
    const double ratio = std_c / fmax(std_o, 1e-8);
    scratch[0] = double(slg_rescale) * ratio + (1.0 - double(slg_rescale));
  }
}

__global__ void scale_inplace_kernel(float* __restrict__ out, std::size_t count, const double* __restrict__ factor) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= count) return;
  out[i] = float(double(out[i]) * factor[0]);
}

__global__ void audio_cfg_std_reduce_kernel(const float* __restrict__ x, const float* cond_ref,
                                            const float* __restrict__ uncond, const float* out_base,
                                            float audio_cfg_scale, float rescale, std::size_t count,
                                            double* __restrict__ scratch) {
  __shared__ double smem[k_threads];
  const double delta_w = double(audio_cfg_scale) - 1.0;
  double sc = 0.0, sc2 = 0.0, sg = 0.0, sg2 = 0.0;
  for (std::size_t i = threadIdx.x; i < count; i += blockDim.x) {
    const double xi = double(x[i]);
    const double db = xi - double(out_base[i]);
    const double dc = cond_ref ? (xi - double(cond_ref[i])) : db;
    const double du = xi - double(uncond[i]);
    const double dg = db + delta_w * (dc - du);
    sc += dc;
    sc2 += dc * dc;
    sg += dg;
    sg2 += dg * dg;
  }
  const double sum_c = block_sum_f64(sc, smem);
  const double sum_c2 = block_sum_f64(sc2, smem);
  const double sum_g = block_sum_f64(sg, smem);
  const double sum_g2 = block_sum_f64(sg2, smem);
  if (threadIdx.x == 0) {
    const double n = double(count);
    const double denom = count > 1 ? double(count - 1) : 1.0;
    const double mc = sum_c / n;
    const double mg = sum_g / n;
    const double std_c = sqrt(fmax(0.0, (sum_c2 - n * mc * mc) / denom));
    const double std_g = fmax(sqrt(fmax(0.0, (sum_g2 - n * mg * mg) / denom)), 1e-6);
    scratch[0] = double(rescale) * (std_c / std_g) + (1.0 - double(rescale));
  }
}

__global__ void audio_cfg_apply_kernel(const float* __restrict__ x, const float* cond_ref,
                                       const float* __restrict__ uncond, float* out_io,
                                       float audio_cfg_scale, std::size_t count, const double* __restrict__ factor) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= count) return;
  const double xi = double(x[i]);
  const double db = xi - double(out_io[i]);
  const double dc = cond_ref ? (xi - double(cond_ref[i])) : db;
  const double du = xi - double(uncond[i]);
  const double dg = db + (double(audio_cfg_scale) - 1.0) * (dc - du);
  const double f = factor ? factor[0] : 1.0;
  out_io[i] = float(xi - dg * f);
}

}

void tcfg_pre(const float* x, const float* cond, float* uncond_io, std::size_t offset, std::size_t count,
              double* scratch, cudaStream_t stream) {
  if (count == 0) return;
  if (!x || !cond || !uncond_io || !scratch) throw std::runtime_error("guidance::tcfg_pre: null buffer");
  tcfg_reduce_kernel<<<1, k_threads, 0, stream>>>(x + offset, cond + offset, uncond_io + offset, count, scratch);
  CUDA_CHECK(cudaGetLastError());
  tcfg_apply_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(
      x + offset, cond + offset, uncond_io + offset, count, scratch);
  CUDA_CHECK(cudaGetLastError());
}

void cfg_zero_star(const float* x, float* cond_io, const float* uncond, float cfg_scale, bool init_zero,
                   bool first_eval, std::size_t offset, std::size_t count, double* scratch, cudaStream_t stream) {
  if (count == 0) return;
  if (!x || !cond_io || !uncond || !scratch) throw std::runtime_error("guidance::cfg_zero_star: null buffer");
  if (init_zero && first_eval) {
    CUDA_CHECK(cudaMemcpyAsync(cond_io + offset, x + offset, count * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    return;
  }
  zero_star_reduce_kernel<<<1, k_threads, 0, stream>>>(x + offset, cond_io + offset, uncond + offset, count, scratch);
  CUDA_CHECK(cudaGetLastError());
  zero_star_apply_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(
      x + offset, cond_io + offset, uncond + offset, cfg_scale, count, scratch);
  CUDA_CHECK(cudaGetLastError());
}

void apg_combine(float* cond_io, const float* uncond, float cfg_scale, float eta, float norm_threshold, float momentum,
                 float* momentum_buf, bool has_momentum, std::size_t offset, std::size_t count, double* scratch,
                 cudaStream_t stream) {
  if (count == 0) return;
  if (!cond_io || !uncond || !scratch) throw std::runtime_error("guidance::apg_combine: null buffer");
  if (momentum != 0.f && momentum_buf == nullptr)
    throw std::runtime_error("guidance::apg_combine: momentum requires momentum_buf");
  float* mom_slice = momentum != 0.f ? (momentum_buf + offset) : nullptr;
  if (mom_slice) {
    apg_momentum_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(
        cond_io + offset, uncond + offset, mom_slice, momentum, has_momentum, count);
    CUDA_CHECK(cudaGetLastError());
  }
  apg_reduce_kernel<<<1, k_threads, 0, stream>>>(cond_io + offset, uncond + offset, mom_slice, count, norm_threshold,
                                                 scratch);
  CUDA_CHECK(cudaGetLastError());
  apg_apply_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(
      cond_io + offset, uncond + offset, mom_slice, cfg_scale, eta, count, scratch);
  CUDA_CHECK(cudaGetLastError());
}

void cfg_norm(const float* cond, float* out_io, float strength, bool pre_cfg, std::size_t offset, int channels,
              std::size_t spatial, cudaStream_t stream, bool channels_last) {
  if (channels <= 0 || spatial == 0 || strength <= 0.f) return;
  (void)checked::mul(static_cast<std::size_t>(channels), spatial);
  if (!cond || !out_io) throw std::runtime_error("guidance::cfg_norm: null buffer");
  if (channels_last) {
    cfg_norm_kernel<true><<<blocks_for(spatial, k_threads), k_threads, 0, stream>>>(
        cond + offset, out_io + offset, strength, pre_cfg, channels, spatial);
  } else {
    cfg_norm_kernel<false><<<blocks_for(spatial, k_threads), k_threads, 0, stream>>>(
        cond + offset, out_io + offset, strength, pre_cfg, channels, spatial);
  }
  CUDA_CHECK(cudaGetLastError());
}

void slg_combine(const float* cond, const float* slg, float* out_io, float slg_scale, float slg_rescale,
                 std::size_t offset, std::size_t count, double* scratch, cudaStream_t stream) {
  if (count == 0 || slg_scale <= 0.f) return;
  if (!cond || !slg || !out_io) throw std::runtime_error("guidance::slg_combine: null buffer");
  slg_add_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(
      cond + offset, slg + offset, out_io + offset, slg_scale, count);
  CUDA_CHECK(cudaGetLastError());
  if (slg_rescale > 0.f) {
    if (!scratch) throw std::runtime_error("guidance::slg_combine: null scratch for rescale");
    slg_std_reduce_kernel<<<1, k_threads, 0, stream>>>(cond + offset, out_io + offset, count, slg_rescale, scratch);
    CUDA_CHECK(cudaGetLastError());
    scale_inplace_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(out_io + offset, count, scratch);
    CUDA_CHECK(cudaGetLastError());
  }
}

void audio_cfg_combine(const float* x, const float* cond_ref, const float* uncond, float* out_io,
                       float audio_cfg_scale, float rescale, std::size_t offset, std::size_t count, double* scratch,
                       cudaStream_t stream) {
  if (count == 0 || std::fabs(audio_cfg_scale - 1.f) <= 1e-6f) return;
  if (!x || !cond_ref || !uncond || !out_io) throw std::runtime_error("guidance::audio_cfg_combine: null buffer");
  const float* cond_arg = (cond_ref == out_io) ? nullptr : (cond_ref + offset);
  const double* factor_ptr = nullptr;
  if (rescale > 0.f) {
    if (!scratch) throw std::runtime_error("guidance::audio_cfg_combine: null scratch for rescale");
    audio_cfg_std_reduce_kernel<<<1, k_threads, 0, stream>>>(x + offset, cond_arg, uncond + offset,
                                                             out_io + offset, audio_cfg_scale, rescale, count, scratch);
    CUDA_CHECK(cudaGetLastError());
    factor_ptr = scratch;
  }
  audio_cfg_apply_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(
      x + offset, cond_arg, uncond + offset, out_io + offset, audio_cfg_scale, count, factor_ptr);
  CUDA_CHECK(cudaGetLastError());
}

void apply_cfg_pipeline(const GuidanceConfig& cfg, const float* x, float* cond_io, float* uncond_io,
                        float* saved_cond_out, float cfg_scale, bool first_eval, std::span<const StreamLayout> streams,
                        Workspace& ws, cudaStream_t stream) {
  bool any_active = false;
  for (const StreamLayout& s : streams) {
    if (s.count == 0) continue;
    if (s.channels < 0) throw std::runtime_error("guidance::apply_cfg_pipeline: negative channel count");
    if (s.channels > 0 || s.spatial > 0) {
      const std::size_t expected = checked::mul(static_cast<std::size_t>(s.channels), s.spatial);
      if (s.count != expected)
        throw std::runtime_error("guidance::apply_cfg_pipeline: stream count != channels * spatial");
    }
    any_active = true;
  }
  if (!any_active) return;
  if (!cond_io || !uncond_io) throw std::runtime_error("guidance::apply_cfg_pipeline: null buffer");
  if (saved_cond_out == cond_io) throw std::runtime_error("guidance::apply_cfg_pipeline: saved_cond_out aliases cond_io");

  const bool needs_saved = cfg.cfg_norm_strength > 0.f;
  if (needs_saved && saved_cond_out == nullptr)
    throw std::runtime_error("guidance::apply_cfg_pipeline: cfg_norm needs a saved cond buffer");
  if (saved_cond_out != nullptr) {
    for (const StreamLayout& s : streams) {
      if (s.count == 0) continue;
      CUDA_CHECK(cudaMemcpyAsync(saved_cond_out + s.offset, cond_io + s.offset, s.count * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
    }
  }

  if (cfg.tcfg) {
    for (const StreamLayout& s : streams)
      tcfg_pre(x, cond_io, uncond_io, s.offset, s.count, ws.scratch, stream);
  }

  switch (cfg.mode) {
    case CfgMode::linear:
      for (const StreamLayout& s : streams)
        steps::cfg_combine(cond_io + s.offset, uncond_io + s.offset, cfg_scale, s.count, stream);
      break;
    case CfgMode::zero_star:
      for (const StreamLayout& s : streams)
        cfg_zero_star(x, cond_io, uncond_io, cfg_scale, cfg.zero_star_init_zero, first_eval, s.offset, s.count,
                      ws.scratch, stream);
      break;
    case CfgMode::apg:
      for (const StreamLayout& s : streams)
        apg_combine(cond_io, uncond_io, cfg_scale, cfg.apg_eta, cfg.apg_norm_threshold, cfg.apg_momentum,
                    ws.apg_momentum, ws.has_momentum, s.offset, s.count, ws.scratch, stream);
      if (cfg.apg_momentum != 0.f && ws.apg_momentum != nullptr) ws.has_momentum = true;
      break;
  }

  if (needs_saved) {
    for (const StreamLayout& s : streams)
      cfg_norm(saved_cond_out, cond_io, cfg.cfg_norm_strength, cfg.cfg_norm_pre, s.offset, s.channels, s.spatial,
               stream, s.channels_last);
  }
}

}
