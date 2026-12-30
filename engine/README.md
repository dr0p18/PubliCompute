# Stage engine source

Pinned upstream `llama.cpp` revision plus `patches/*.patch` for loading and running half-open layer ranges (`head`, `middle`, `tail`). Patches and upstream source are [MIT licensed](LICENSE).

## Long quantized caches on CUDA

With `PUBLICOMPUTE_FA_FAST=1`, flash attention converts K and V to `f16` once instead of dequantizing per query head when caches are long and many query heads share a K/V head. Unset or any other value keeps upstream kernel selection.

The node agent sets `PUBLICOMPUTE_FA_FAST=1` whenever a stage uses `q4_0` K and V caches, unless overridden. All other cache types never receive it, even if inherited by the agent.

To disable on an installed node (`sudo systemctl edit publicompute-agent.service`):

```ini
[Service]
Environment=PUBLICOMPUTE_FA_FAST=0
```

Then run `sudo systemctl restart publicompute-agent.service`.

## Three-tier MoE expert caching (`VRAM -> RAM -> NVMe`)

Patches `0019-shared-moe-cache.patch` and `0022-moe-cache-ssd-tier.patch` distribute routed MoE experts (`blk.*.ffn_*_exps`) across three tiers:

- **Tier 1 (VRAM)**: `--moe-cache-mib` allocates a dynamic VRAM cache shared across context groups via `ctx_other` (no per-group duplication). `--moe-cache-cpu-share` sets `[0.0, 1.0]` misses run on CPU instead of PCIe upload.
- **Tier 2 (RAM)**: `--ssd-streaming` + `--ram-expert-cache-mib` replaces static layer pinning with a bounded host-RAM `ClassLRU` expert cache to avoid OS page-cache thrashing.
- **Tier 3 (NVMe)**: `--ssd-streaming` reads cold experts with `O_DIRECT` into pinned slots via raw Linux `io_uring` syscalls, falling back to a `pread` pool on `ENOSYS`/`EPERM`. Recomposed stage slices use 4096-byte alignment.

Flag constraints: `--moe-cache-mib` requires `--offload-experts-cpu` or `--offload-experts-cpu-layers`. `--ssd-streaming` requires positive `--moe-cache-mib` and `--ram-expert-cache-mib`.

## Reconstruct the source

`BASE` pins upstream URL, commit, and expected post-patch Git tree. Run `engine/source.sh DEST` to fetch, apply `patches/*.patch` in order, and verify the tree (override mirror via `PUBLICOMPUTE_UPSTREAM`). The destination is replaced only after verification passes.

## Build the CPU test tool

Create the destination's parent directory outside this repo first:

```sh
engine/source.sh ~/publicompute-llama/fork
cd ~/publicompute-llama/fork
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_VULKAN=OFF \
      -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF
nice -n 19 cmake --build build --target llama-publicompute-stage-test -j 4
```

Validates full/split execution, batching, state removal/reuse, cache rollback, memory usage, and rejected assignments. Keep token-routed expert layers in the head. Use `llama_model_n_embd_stage` for multi-stream boundary widths.

## Maintain the patch series

1. Apply patches in order on the pinned upstream commit (one change per commit).
2. Regenerate each patch with `git diff --full-index COMMIT^ COMMIT` in order (rebase onto new upstream first if updating).
3. Update `HEAD^{tree}` in `BASE`. Tree hashes include source comments.
4. Reconstruct into a fresh directory and run single-stage and split-stage parity checks.
