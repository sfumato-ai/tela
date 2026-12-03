# Development Guide

`tela` is a native C++20/CUDA inference engine built around an acyclic five-layer stack. Model code reads top-to-bottom like PyTorch while compiling down to fused INT8, INT4, and NVFP4 Tensor Core kernels with zero heap allocations on the hot path.

## Architecture

Dependencies flow strictly downward: `core/ -> kernels/ -> lora/ -> nn/ -> models/{common,<family>}/ -> engine/`.

```text
native/src/
├── core/              # OS abstraction, CUDA RAII, Arena/Bump/Heap/Ring, Safetensors, PinnedUploader
├── layout/            # Token layouts and regrouping
├── kernels/           # CUDA/PTX kernels (linear/, flash/, attn/, norm/, conv/, embed/)
├── gpu/               # Device facts and precision/path selection
├── plan/              # Attention scheduling and Spark reblock cache
├── lora/              # LoRA folding and :branch fusion kernels
├── nn/                # Composable primitives: tensor.h, ctx.h, norm, linear, mlp, flash.h
├── models/
│   ├── common/        # Model-agnostic runtime (graph, sampler, quantize, hessian, tokenizer, fit, tile, resample)
│   ├── h3/            # MiniMax-H3 family (dit*, dwd_head, video_vae*, image_vae, audio_vae*, kernels/)
│   └── qwen3vl/       # Qwen3-VL 32B family (qwen3vl*, kernels/)
└── engine/            # Pipeline orchestration, codecs, CLI options, cache, and C ABI
```

Rules of thumb:
- Put one primitive per file pair in `nn/`.
- Keep `models/common/` free of model-specific tensor names, layer counts, or filenames.
- Put every model family in its own self-contained `models/<family>/` folder with family-only CUDA kernels under `models/<family>/kernels/`.
- See [`docs/CODING_STYLE.md`](CODING_STYLE.md) for naming, RAII, and comment hygiene.

## Adding a New Model (`models/<family>/`)

1. **Create `native/src/models/<family>/`** with a single header/source pair per model component (weights, forward pass, and any model-only kernels under `kernels/`).
2. **Use `nn::Ctx` for single-source-of-truth scratch sizing and execution.** Run the exact same forward function once with `nn::Ctx::measure()` to compute peak bytes, allocate once in an `Arena`, and replay with `nn::Ctx::over(ptr, bytes, stream)`:

```cpp
void run_block(nn::Ctx& c, const Block& blk, const nn::AdaNorm& norm1,
               const nn::AdaNorm& norm2, const nn::Gate& attn_gate,
               const nn::Gate& mlp_gate, nn::Tensor<__nv_bfloat16> h) {
  {
    auto s = c.scope();
    auto qkv = blk.qkv(c, norm1, h);
    auto attn_out = c.alloc<__nv_bfloat16>(h.rows, blk.out.in_features());
    nn::attend(c, make_flash_args(qkv, attn_out));
    blk.out.add_to(c, attn_out, attn_gate);
  }
  blk.mlp.add_to(c, norm2, mlp_gate);
}

// Measure once, allocate once, run inside a Ring::lease() loop:
nn::Ctx mc = nn::Ctx::measure();
run_block(mc, dummy_blk, ada1, ada2, gate1, gate2, {nullptr, rows, hidden});
arena.resize(mc.total_bytes());

for (int i = 0; i < num_blocks; ++i) {
  auto lease = ring.lease(i);
  const Block blk = carve_block(lease.ptr);
  nn::Ctx ctx = nn::Ctx::over(arena.at(0), arena.capacity(), stream);
  run_block(ctx, blk, ada1, ada2, gate1, gate2, h);
}
```

3. **Reuse `models/common/`** for CUDA Graph capture (`GraphCache`, `capture_or_replay`), quantization cache keys and activation scale resolution (`quant::*`), Hessian capture (`hessian::Capture`), tiling (`fit.h`, `tile.cpp`), and samplers (`sampler.h`).
4. **Register sources in `native/CMakeLists.txt`** and add an L0 parity test in `native/tests/l0/`.

## Build & Verification Commands

```bash
# Configure and build Release
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Static performance lint (must exit 0 with 0 violations)
python3 scripts/perf_lint.py --strict

# Test tiers: CPU-only, L0 GPU kernels/primitives, L1 full-model weights
ctest --test-dir build --output-on-failure -L cpu
ctest --test-dir build --output-on-failure -L l0
ctest --test-dir build --output-on-failure -L l1

# Verify 0 register spills on a touched CUDA kernel
nvcc -O3 --ptxas-options=-v -std=c++20 -arch=sm_89 -Inative/src -c native/src/kernels/norm/norm.cu -o /tmp/norm.o

# Memory and leak check on GPU tests
compute-sanitizer --tool memcheck --leak-check full ./build/test_nn_primitives
```
