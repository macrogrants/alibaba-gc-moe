"""
Multi-GPU decode benchmark for routed-only ECO GC MoE.

Decode captures one operator call in an outer CUDA graph and replays it
inner_iters times per event window. A zero graph cutoff selects eager timing.
The GC operator uses an internal multi-node graph in both modes. Event times
include any CPU submission gaps; no launch-overhead subtraction is applied.
Inputs are staged once before timing. All operators use the same warmup,
L2 flush, rank barriers and iteration counts.

The default sweep compares plain GC and online ECO on synthetic routing.
Use `--routing-trace` and `--mode` for recorded routes. `--check` compares
every sampled call with its plain reference.

Usage: /opt/conda310/bin/python -m torch.distributed.run --nproc_per_node=4 \
    benchmarks/sm100/benchmark_gc_moe_eco.py
"""

import argparse
from contextlib import contextmanager
import ctypes
from functools import lru_cache
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Callable, Dict, List, Optional

_REPO_ROOT = os.path.realpath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.distributed as dist

# Host configuration printing inside an eager timing window adds I/O latency.
os.environ["DG_PRINT_CONFIGS"] = "0"
try:
    import deep_gemm
    from deep_gemm.utils import per_token_cast_to_fp4, per_token_cast_to_fp8
except ImportError:
    deep_gemm = None
    per_token_cast_to_fp4 = per_token_cast_to_fp8 = None
import gc_moe
assert Path(gc_moe.__file__).resolve().is_relative_to(Path(_REPO_ROOT).resolve()), gc_moe.__file__


DEFAULT_TOKENS_PER_RANK: List[int] = [
    1, 2, 4, 8, 16, 32, 64, 128, 256,
]

_L2_FLUSH_BUF: Optional[torch.Tensor] = None


def _flush_l2(device: torch.device) -> None:
    global _L2_FLUSH_BUF
    if _L2_FLUSH_BUF is None or _L2_FLUSH_BUF.device != device:
        l2_bytes = torch.cuda.get_device_properties(device).L2_cache_size
        _L2_FLUSH_BUF = torch.empty(max(l2_bytes * 2, 256 * 1024 * 1024),
                                    dtype=torch.int8, device=device)
    _L2_FLUSH_BUF.zero_()


def _bench_gpu_time_ms(
    fn: Callable[[], None],
    *,
    warmup: int,
    iters: int,
    inner_iters: int,
    device: torch.device,
    barrier_fn: Optional[Callable[[], None]] = None,
    inter_iter_sleep_s: float = 0.005,
) -> Dict[str, float]:
    """Event-window latency per eager call, including CPU submission gaps."""
    if inner_iters < 1:
        raise ValueError("inner_iters must be >= 1")

    for _ in range(warmup):
        if barrier_fn is not None:
            barrier_fn()
        _flush_l2(device)
        torch.cuda.synchronize(device)
        time.sleep(inter_iter_sleep_s)
        for _ in range(inner_iters):
            fn()
    torch.cuda.synchronize(device)

    tp_out = os.environ.get('GC_TP')
    if tp_out:
        import torch.profiler as tprof
        with tprof.profile(activities=[tprof.ProfilerActivity.CPU, tprof.ProfilerActivity.CUDA]) as prof:
            if os.environ.get('GC_TP_EAGER') == '1':
                fn()
            else:
                g.replay()
            torch.cuda.synchronize(device)
        if dist.get_rank() < int(os.environ.get('GC_TP_NRANK', '4')):
            prof.export_chrome_trace(f"{tp_out}_rank{dist.get_rank()}.json.gz")
        if barrier_fn is not None:
            barrier_fn()

    times = []
    for _ in range(iters):
        if barrier_fn is not None:
            barrier_fn()
        _flush_l2(device)
        torch.cuda.synchronize(device)
        time.sleep(inter_iter_sleep_s)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(inner_iters):
            fn()
        end.record()
        torch.cuda.synchronize(device)
        times.append(start.elapsed_time(end) / inner_iters)

    arr = np.asarray(times, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "windows_ms": arr.tolist(),
    }


def _bench_cuda_graph_ms(
    fn: Callable[[], None],
    *,
    warmup: int,
    iters: int,
    inner_iters: int,
    device: torch.device,
    barrier_fn: Optional[Callable[[], None]] = None,
    inter_iter_sleep_s: float = 0.005,
    window_fn: Optional[Callable[[int], None]] = None,
) -> Dict[str, float]:
    """Capture one call, time inner_iters replays, and divide the event time."""
    if inner_iters < 1:
        raise ValueError("inner_iters must be >= 1")

    # JIT-warm the kernel before capture; stream capture forbids any
    # host-side work (NVRTC compile, allocator growth, ...).
    for _ in range(3):
        fn()
    torch.cuda.synchronize(device)

    capture_stream = torch.cuda.Stream(device=device)
    capture_stream.wait_stream(torch.cuda.current_stream(device))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(capture_stream):
        with torch.cuda.graph(g, stream=capture_stream):
            fn()
    torch.cuda.current_stream(device).wait_stream(capture_stream)
    torch.cuda.synchronize(device)

    for _ in range(warmup):
        if barrier_fn is not None:
            barrier_fn()
        _flush_l2(device)
        torch.cuda.synchronize(device)
        time.sleep(inter_iter_sleep_s)
        for _ in range(inner_iters):
            g.replay()
    torch.cuda.synchronize(device)

    tp_out = os.environ.get('GC_TP')
    if tp_out:
        import torch.profiler as tprof
        with tprof.profile(activities=[tprof.ProfilerActivity.CPU, tprof.ProfilerActivity.CUDA]) as prof:
            if os.environ.get('GC_TP_EAGER') == '1':
                fn()
            else:
                g.replay()
            torch.cuda.synchronize(device)
        if dist.get_rank() < int(os.environ.get('GC_TP_NRANK', '4')):
            prof.export_chrome_trace(f"{tp_out}_rank{dist.get_rank()}.json.gz")
        if barrier_fn is not None:
            barrier_fn()

    times = []
    for _ in range(iters):
        if barrier_fn is not None:
            barrier_fn()
        _flush_l2(device)
        torch.cuda.synchronize(device)
        time.sleep(inter_iter_sleep_s)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(inner_iters):
            g.replay()
        end.record()
        torch.cuda.synchronize(device)
        times.append(start.elapsed_time(end) / inner_iters)
        if window_fn is not None:
            window_fn(len(times) - 1)

    # Release the captured graph before the next sweep point reuses the
    # backing buffers.
    del g
    arr = np.asarray(times, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "windows_ms": arr.tolist(),
    }


# Trace / multi-algorithm benchmark helpers (`--routing-trace` + `--mode`)
# ---------------------------------------------------------------------------

_EPLB_MAP_CUDA_SRC = r"""
#include <cstdint>

extern "C" __global__ void eplb_map_ids_kernel(
    const int64_t* __restrict__ raw_topk,
    const int32_t* __restrict__ log2phy,
    const int32_t* __restrict__ counts,
    int64_t* __restrict__ out_topk,
    uint32_t numel,
    uint32_t rank,
    uint32_t stride,
    uint32_t num_logical)
{
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < numel;
         idx += gridDim.x * blockDim.x) {
        const int64_t e = raw_topk[idx];
        int64_t phy = e;
        if (e >= 0 && static_cast<uint64_t>(e) < num_logical) {
            const uint32_t cnt = static_cast<uint32_t>(counts[e]);
            const uint32_t rep = (idx + rank) % cnt;
            phy = static_cast<int64_t>(log2phy[static_cast<uint32_t>(e) * stride + rep]);
        }
        out_topk[idx] = phy;
    }
}
"""


@lru_cache(maxsize=8)
def _get_eplb_map_kernel(arch: str):
    from cuda.bindings import driver as cu
    nvcc = next((c for c in (
        os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "nvcc"),
        shutil.which("nvcc"),
    ) if c and os.path.isfile(c)), None)
    if nvcc is None:
        raise RuntimeError("nvcc not found")
    cache_dir = os.path.join(
        os.environ.get("GC_MOE_ECO_CACHE_DIR", os.path.expanduser("~/.cache/gc_moe/eco")),
        "eplb_map",
    )
    os.makedirs(cache_dir, exist_ok=True)
    digest = hashlib.sha256((_EPLB_MAP_CUDA_SRC + "|" + arch).encode()).hexdigest()[:16]
    cubin_path = os.path.join(cache_dir, f"eplb_map_{arch}_{digest}.cubin")
    if not os.path.exists(cubin_path):
        fd_cu, cu_path = tempfile.mkstemp(suffix=".cu", dir=cache_dir)
        os.close(fd_cu)
        fd_cb, tmp_cb = tempfile.mkstemp(suffix=".cubin", dir=cache_dir)
        os.close(fd_cb)
        try:
            with open(cu_path, "w") as f:
                f.write(_EPLB_MAP_CUDA_SRC)
            res = subprocess.run(
                [nvcc, "-cubin", "-std=c++17", "-O3", f"-arch={arch}", cu_path, "-o", tmp_cb],
                capture_output=True, text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"eplb_map_ids_kernel nvcc failed:\n{res.stderr}")
            os.replace(tmp_cb, cubin_path)
        finally:
            for p in (cu_path, tmp_cb):
                if os.path.exists(p):
                    os.remove(p)
    cubin = open(cubin_path, "rb").read()
    err, lib = cu.cuLibraryLoadData(cubin, None, None, 0, None, None, 0)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuLibraryLoadData failed: {err}")
    err, kfn = cu.cuLibraryGetKernel(lib, b"eplb_map_ids_kernel")
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuLibraryGetKernel failed: {err}")
    return lib, kfn


class _EplbOnlineMapper:
    """Graph-safe online `log2phy` mapper for standalone operators (e.g. `fp8_fp4_mega_moe`)."""

    def __init__(self, phy2log_layers: np.ndarray, num_logical: int, device: torch.device):
        phy2log_layers = np.asarray(phy2log_layers, dtype=np.int64)
        if phy2log_layers.ndim == 1:
            phy2log_layers = phy2log_layers[None, :]
        self.phy2log_np = phy2log_layers
        self.num_logical = int(num_logical)
        self.device = device
        cc = torch.cuda.get_device_capability(device)
        arch = f"sm_{cc[0] * 10 + cc[1]}a" if cc[0] >= 9 else f"sm_{cc[0] * 10 + cc[1]}"
        self._lib, self._kfn = _get_eplb_map_kernel(arch)
        max_c = 1
        per_layer = []
        for p2l in phy2log_layers:
            copies = [np.nonzero(p2l == e)[0] for e in range(num_logical)]
            max_c = max(max_c, max(len(c) for c in copies))
            per_layer.append(copies)
        self.stride = int(((max_c + 3) // 4) * 4)
        self.log2phy, self.counts = [], []
        for copies in per_layer:
            tab = np.full((num_logical, self.stride), -1, dtype=np.int32)
            cnt = np.empty(num_logical, dtype=np.int32)
            for e, c in enumerate(copies):
                cnt[e] = len(c)
                tab[e, :len(c)] = c.astype(np.int32)
            self.log2phy.append(torch.from_numpy(tab.reshape(-1)).to(device))
            self.counts.append(torch.from_numpy(cnt).to(device))

    def launch(self, raw_topk: torch.Tensor, out_topk: torch.Tensor, rank: int, layer: int) -> None:
        from cuda.bindings import driver as cu
        numel = int(raw_topk.numel())
        l2p = self.log2phy[layer % len(self.log2phy)]
        cnt = self.counts[layer % len(self.counts)]
        c_args = (
            ctypes.c_void_p(int(raw_topk.data_ptr())),
            ctypes.c_void_p(int(l2p.data_ptr())),
            ctypes.c_void_p(int(cnt.data_ptr())),
            ctypes.c_void_p(int(out_topk.data_ptr())),
            ctypes.c_uint32(numel),
            ctypes.c_uint32(int(rank)),
            ctypes.c_uint32(self.stride),
            ctypes.c_uint32(self.num_logical),
        )
        ptrs = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(x) for x in c_args])
        threads = 256
        blocks = max(1, (numel + threads - 1) // threads)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        err = cu.cuLaunchKernel(self._kfn, blocks, 1, 1, threads, 1, 1, 0, stream, ptrs, 0)[0]
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"eplb_map_ids_kernel launch failed: {err}")


def _build_slot_expert_weights(logical_ids, hidden: int, inter: int, device: torch.device,
                               mega: bool = False, eco: bool = False):
    """Deterministic FP4 W1/W2 per physical slot; replicas of the same logical expert share identical weights."""
    def cast(n: int, k: int, salt: int):
        w = torch.empty((len(logical_ids), n, k // 2), device=device, dtype=torch.int8)
        w_sf = torch.empty((len(logical_ids), n, k // 32), device=device, dtype=torch.float)
        for idx, e in enumerate(logical_ids):
            gen = torch.Generator(device=device).manual_seed(7 + 2 * int(e) + salt)
            bf16 = torch.randn((n, k), device=device, dtype=torch.bfloat16, generator=gen) * 0.05
            w[idx], w_sf[idx] = per_token_cast_to_fp4(bf16, use_ue8m0=True, gran_k=32)
        return w, deep_gemm.transform_sf_into_required_layout(w_sf, n, k, (1, 32), len(logical_ids))
    xfm = (deep_gemm.transform_weights_for_mega_moe if mega else
           gc_moe.transform_weights_for_gc_moe_eco if eco else gc_moe.transform_weights_for_gc_moe)
    return xfm(cast(2 * inter, hidden, 0), cast(hidden, inter, 1), activation="swiglu")


def _build_shared_weights(n_shared: int, gran_k: int, hidden: int, inter: int, device: torch.device,
                          mega: bool = False, eco: bool = False):
    """Fused Shared-Expert FP8 weights (`gran_k` in `{32, 128}`)."""
    from deep_gemm.utils import per_block_cast_to_fp8
    si = inter * n_shared
    gen = torch.Generator(device=device).manual_seed(11)
    raw = (torch.randn((2 * si, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.05,
           torch.randn((hidden, si), dtype=torch.bfloat16, device=device, generator=gen) * 0.05)
    out = []
    for w in raw:
        n, k = w.shape
        if gran_k == 128:
            q, sf = per_block_cast_to_fp8(w, use_ue8m0=True, gran_k=128)
            sfe = sf.repeat_interleave(128, dim=0)[:n].float()
            if sfe.size(-1) % 4:
                sfe = torch.nn.functional.pad(sfe, (0, (4 - sfe.size(-1) % 4) % 4), value=0.0)
            pk = ((sfe.view(torch.int32) >> 23) & 0xFF).to(torch.uint8).contiguous().view(torch.int32)
            mn_al = (n + 3) // 4 * 4
            sf_out = torch.zeros((pk.size(-1), mn_al), dtype=torch.int32, device=w.device)
            sf_out[:, :n] = pk.transpose(0, 1)
            out.append((q, sf_out.transpose(0, 1)[:n, :]))
        else:
            q, sf = per_block_cast_to_fp8(w, use_ue8m0=True, gran_k=32)
            sf = sf.repeat_interleave(32, dim=0)[:n]
            out.append((q, deep_gemm.transform_sf_into_required_layout(sf, n, k, (1, 32), num_groups=None)))
    xfm = (deep_gemm.transform_weights_for_mega_moe if mega else
           gc_moe.transform_weights_for_gc_moe_eco if eco else gc_moe.transform_weights_for_gc_moe)
    return xfm(*out, activation="swiglu")


def _stage_shared_input_sf(x_sf: torch.Tensor, like: torch.Tensor, shared_bm: int) -> torch.Tensor:
    dst = torch.zeros_like(like)
    t = torch.arange(x_sf.size(0), dtype=torch.long, device=x_sf.device)
    w = t % shared_bm
    dst[t // shared_bm * ((shared_bm + 127) // 128 * 128) + (w // 128) * 128 + (w % 32) * 4 + (w % 128) // 32] = x_sf
    return dst


def _load_eco_metas(path: str, num_logical: int, num_physical: int, num_ranks: int,
                    device: torch.device):
    from gc_moe.eco.meta import (
        ECO_META_COPY_WORDS, ECO_META_HEADER_WORDS, ECO_META_LEGACY_MAGIC, ECO_META_MAGIC,
    )

    rows = np.atleast_2d(np.load(path))
    if rows.shape[1] == num_physical:
        phy2log = rows
    else:
        phy_start = ECO_META_HEADER_WORDS + num_logical * ECO_META_COPY_WORDS
        if (rows.shape[1] < phy_start + num_physical or
                not np.all(np.isin(rows[:, 0], (ECO_META_MAGIC, ECO_META_LEGACY_MAGIC))) or
                not np.all(rows[:, 1:4] == (num_logical, num_physical, num_ranks))):
            raise ValueError('legacy EcoMeta header disagrees with the trace geometry')
        phy2log = rows[:, phy_start:phy_start + num_physical]
    return [gc_moe.build_eco_meta(row, num_ranks, num_logical, device) for row in phy2log], phy2log


@contextmanager
def _align_first_launch():
    import gc_moe.jit_kernels.impls.sm100_fp8_fp4_gc_moe_eco as jit_impl

    def launch(config, y, l1, l2, sym_buffer, s1, s2, stats, **kw):
        context = jit_impl.get_context(num_ranks=sym_buffer.group.size())
        binaries, arguments = jit_impl.prepare_role_binaries(config, y, l1, l2, sym_buffer, s1, s2, stats, context, **kw)
        if not getattr(sym_buffer._launch_cache, "_aligned_once", False) and not torch.cuda.is_current_stream_capturing():
            sym_buffer._launch_cache._aligned_once = True
            torch.cuda.synchronize()
            dist.barrier()
        context.launch(binaries, arguments, cache=sym_buffer._launch_cache)

    original = jit_impl.launch_gc_moe
    jit_impl.launch_gc_moe = launch
    try:
        yield
    finally:
        jit_impl.launch_gc_moe = original


def _compute_slot_metrics(q_slots, R: int, P: int, bm: int, wb: int = 260, wa: int = 111) -> dict:
    S = P // R
    qr = np.asarray(q_slots, dtype=np.int64).reshape(R, S)
    br = ((qr + bm - 1) // bm).sum(1)
    ar = (qr > 0).sum(1)
    tr = qr.sum(1)
    bn = int(np.argmax(wb * br + wa * ar + tr))
    return dict(
        blk_pk=int(br.max()),
        blk_mean=float(br.mean()),
        bn_blk=int(br[bn]),
        crit_act=int(ar[bn]),
        max_act=int(ar.max()),
        mean_act=float(ar.mean()),
        sum_act=int(ar.sum()),
        blk_imb=float(br.max() / max(br.mean(), 1e-9)),
        tok_imb=float(tr.max() / max(tr.mean(), 1e-9)),
    )


def _parse_mode_spec(spec: str):
    tags = set()
    if "@" in spec:
        spec, tag_str = spec.split("@", 1)
        tags = set(tag_str.split(","))
    parts = spec.split(":")
    name, kind, P = parts[0], parts[1], int(parts[2])
    file_path = parts[3] if len(parts) > 3 and parts[3] else None
    p2l_path = parts[4] if len(parts) > 4 and parts[4] else None
    return name, kind, P, file_path, p2l_path, tags


def _run_trace_modes(args, device: torch.device, rank: int, R: int, *,
                     off: np.ndarray, placement: Optional[np.ndarray] = None) -> dict:
    """Evaluate routing modes on real or synthetic traces."""
    from gc_moe.eco.meta import build_eplb_metas
    from gc_moe.runtime.gc_moe import get_context

    HIDDEN, INTER, TOPK, E, NS = (
        args.hidden, args.intermediate_hidden, args.num_topk, args.num_experts, args.num_shared_experts
    )
    if placement is None:
        modes = [_parse_mode_spec(s) for s in args.mode]
    else:
        modes = [("plain", "plain", E, None, None, set()),
                 ("eco", "eco", placement.size, None, None, set())]
    has_gc = any(not k.startswith("mega_") for _, k, _, _, _, _ in modes)
    has_mega = any(k.startswith("mega_") for _, k, _, _, _, _ in modes)
    sh_recipe = (1, 128, 128) if args.shared_weight_gran_k == 128 else (1, 1, 32)
    shared = _build_shared_weights(NS, args.shared_weight_gran_k, HIDDEN, INTER, device, mega=False, eco=True) if (NS and has_gc) else None
    shared_kw = dict(shared_l1_weights=shared[0], shared_l2_weights=shared[1], shared_recipe=sh_recipe) if shared else {}
    mega_shared = _build_shared_weights(NS, args.shared_weight_gran_k, HIDDEN, INTER, device, mega=True) if (NS and has_mega) else None
    mega_shared_kw = dict(shared_l1_weights=mega_shared[0], shared_l2_weights=mega_shared[1], shared_recipe=sh_recipe) if mega_shared else {}

    calls_total, r_ranks, T, topk = off.shape
    if r_ranks != R or topk != TOPK:
        raise ValueError(f"routing trace shape {off.shape} disagrees with world_size={R}, topk={TOPK}")

    n_calls = min([calls_total] + [np.load(f, mmap_mode="r").shape[0]
                                   for _, k, _, f, _, _ in modes if k in ("eplb", "mega_eplb", "ora")])
    call_ids = sorted({int(round(j * (n_calls - 1) / max(args.calls - 1, 1))) for j in range(args.calls)})
    use_graph = placement is None or T <= args.cuda_graph_max_tokens_per_rank
    bench_time = _bench_cuda_graph_ms if use_graph else _bench_gpu_time_ms

    gen = torch.Generator(device=device).manual_seed(1234 + rank)
    x = torch.randn((T, HIDDEN), device=device, dtype=torch.bfloat16, generator=gen) * 0.5
    x_fp8, x_sf = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    topk_w = torch.rand((T, TOPK), device=device, generator=gen).softmax(-1)
    _flush_l2(device)
    flush = _L2_FLUSH_BUF

    orig_sr = os.environ.get("GC_MOE_SELF_ROUTE")
    from gc_moe.runtime.gc_moe_eco import get_context as get_eco_context
    compute_sms = get_eco_context(num_ranks=R).compute_sms if has_gc else 0
    compute_clusters = max(1, compute_sms // 2) if compute_sms else 1
    max_sh_clusters = max((2 * INTER * max(1, NS)) // 256, HIDDEN // 256) if NS else 0

    results, outputs = {}, {}
    if rank == 0:
        print(f"=== GC-MoE Trace Benchmark: R={R} GPUs ({torch.cuda.get_device_name(device)}), "
              f"T={T}/rank, E={E}, topk={TOPK}, H={HIDDEN}, I={INTER}, shared={NS} (gran_k={args.shared_weight_gran_k}), "
              f"bm={args.block_m or 'auto'}, sh_bm={args.shared_block_m or ('single_wave' if args.shared_single_wave else 'auto')}, "
              f"cold_l2={args.cold_l2}, calls={len(call_ids)} ===", flush=True)

    for name, kind, P, path, p2l_override, tags in modes:
        # ECO is single-switch self-route by default; non-ECO modes honor @sr0 / @sr1 tags.
        if kind != "eco":
            os.environ["GC_MOE_SELF_ROUTE"] = "0" if "sr0" in tags else ("1" if "sr1" in tags else (orig_sr or "0"))
        elif orig_sr is None:
            os.environ.pop("GC_MOE_SELF_ROUTE", None)
        else:
            os.environ["GC_MOE_SELF_ROUTE"] = orig_sr
        skew_us = 0.0
        empty_quarter = "tr0" in tags
        dp_imb = "dpimb" in tags
        bm_tag = 0
        use_eco_bm = (kind == "eco") or ("ecobm" in tags)
        for tg in tags:
            if tg.startswith("skew="):
                skew_us = float(tg.split("=", 1)[1])
            elif tg.startswith("bm="):
                bm_tag = int(tg.split("=", 1)[1])
        eff_sw = False if "nosw" in tags else args.shared_single_wave

        L = P // R
        is_mega = kind.startswith("mega_")
        metas = phy2log = eplb_metas = mega_mapper = None
        routing = off
        if kind == "eco":
            if placement is None:
                metas, phy2log = _load_eco_metas(path, E, P, R, device)
            else:
                phy2log = placement[None, :]
                metas = [gc_moe.build_eco_meta(placement, R, E, device)]
        elif kind == "eplb_e2e":
            eplb_metas, phy2log = build_eplb_metas(np.load(path), E, device)
        elif kind == "mega_eplb_e2e":
            mega_mapper = _EplbOnlineMapper(np.load(path), E, device)
            phy2log = mega_mapper.phy2log_np
        elif kind in ("eplb", "mega_eplb", "ora"):
            routing = np.load(path, mmap_mode="r")
            p2l_file = p2l_override or (args.phy2log.format(P=P) if args.phy2log else "")
            if p2l_file:
                phy2log = np.load(p2l_file)
                if phy2log.ndim == 1:
                    phy2log = phy2log[None, :]
        elif kind not in ("plain", "mega_plain"):
            raise ValueError(f"unknown mode kind: {kind}")

        cur_ids = np.arange(rank * L, (rank + 1) * L) if phy2log is None else phy2log[0][rank * L:(rank + 1) * L]
        eco_chain = not is_mega
        weights = _build_slot_expert_weights(cur_ids, HIDDEN, INTER, device, mega=is_mega, eco=eco_chain)
        if is_mega:
            buf = deep_gemm.get_symm_buffer_for_mega_moe(
                dist.group.WORLD, P, T, TOPK, HIDDEN, INTER,
                num_shared_experts=NS, mma_type="fp8xfp4", activation="swiglu")
            bm = deep_gemm.get_block_m_for_mega_moe(R, P, buf.num_max_tokens_per_rank, T, TOPK, "fp8xfp4")
            sbm = bm
            ring_buf_bytes = int(getattr(buf, "buffer", torch.empty(0)).nbytes)
            sym_buf_bytes = ring_buf_bytes
        else:
            buf = gc_moe.get_symm_buffer_for_gc_moe_eco(
                dist.group.WORLD, P, T, TOPK, HIDDEN, INTER, num_shared_experts=NS)
            block_query = (R, P, buf.num_max_tokens_per_rank, T, TOPK)
            bm = gc_moe.get_block_m_for_gc_moe_eco(
                *block_query, block_m=bm_tag or args.block_m,
                logical_experts=E if use_eco_bm else 0)
            sbm = gc_moe.get_block_m_for_gc_moe_eco(
                *block_query,
                shared=True, hidden=HIDDEN, intermediate=INTER, num_shared_experts=NS,
                block_m=bm, shared_block_m=args.shared_block_m,
                shared_single_wave=eff_sw, compute_sms=compute_sms)
            sym_buf_bytes = int(buf.buffer.nbytes)
            ring_buf_bytes = int(sum(buf.layout.views[vn].nbytes for vn in ("l1_acts", "l1_acts_sf", "l2_acts", "l2_acts_sf")))
        def _rank_t_local(r_s: int) -> int:
            if empty_quarter and (r_s % 4 == 0):
                return 0
            if dp_imb:
                return (max(1, T // 2), max(1, (3 * T) // 4), max(1, (7 * T) // 8), T)[r_s % 4]
            return T

        T_local = _rank_t_local(rank)
        shared_sf = _stage_shared_input_sf(x_sf[:T_local], buf.shared_l1_acts_sf, sbm) if (NS and T_local > 0) else None
        y = torch.empty((T_local, HIDDEN), device=device, dtype=torch.bfloat16)
        sh_m_blocks = ((T + sbm - 1) // sbm) if NS else 0
        sh_waves = ((sh_m_blocks * max_sh_clusters + compute_clusters - 1) // compute_clusters) if NS else 0

        per_call, load_metrics = [], []
        for i in call_ids:
            layer = 0 if phy2log is None else (i % len(phy2log))
            if args.check and phy2log is not None:
                want_ids = phy2log[layer][rank * L:(rank + 1) * L]
                if not np.array_equal(want_ids, cur_ids):
                    if not is_mega:
                        buf.release_cached_launches()
                    del weights
                    cur_ids = want_ids
                    weights = _build_slot_expert_weights(cur_ids, HIDDEN, INTER, device, mega=is_mega, eco=eco_chain)
            if T_local > 0:
                buf.x[:T_local].copy_(x_fp8[:T_local])
                buf.x_sf[:T_local].copy_(x_sf[:T_local])
                _rt = np.asarray(routing[i, rank, :T_local])
                raw_rt_dev = torch.from_numpy(_rt.astype(np.int64)).to(device)
                buf.topk_idx[:T_local].copy_(raw_rt_dev)
                buf.topk_weights[:T_local].copy_(topk_w[:T_local])
                if shared_sf is not None:
                    buf.shared_l1_acts_sf.copy_(shared_sf)
            else:
                raw_rt_dev = torch.empty((0, TOPK), dtype=torch.int64, device=device)
            torch.cuda.synchronize()
            dist.barrier()

            extra = (
                dict(eco_meta=metas[layer])
                if kind == "eco" else
                (dict(eplb_meta=eplb_metas[layer], eplb_logical_experts=E) if kind == "eplb_e2e" else {})
            )

            def call():
                if skew_us > 0.0 and rank < (R // 2):
                    torch.cuda._sleep(int(round(skew_us * 1980.0)))
                if is_mega:
                    if kind == "mega_eplb_e2e":
                        mega_mapper.launch(raw_rt_dev, buf.topk_idx[:T_local], rank, layer)
                    deep_gemm.fp8_fp4_mega_moe(
                        y, *weights, buf, recipe=(1, 1, 32), activation=args.activation,
                        activation_clamp=args.activation_clamp, activation_alpha=args.activation_alpha,
                        fast_math=bool(args.fast_math), **mega_shared_kw)
                else:
                    gc_moe.fp8_fp4_gc_moe_eco(
                        y, *weights, buf, recipe=(1, 1, 32), activation=args.activation,
                        activation_clamp=args.activation_clamp, activation_alpha=args.activation_alpha,
                        fast_math=bool(args.fast_math), block_m=bm, shared_block_m=sbm,
                        **shared_kw, **extra)

            if args.check or kind == "eco":
                call()
                torch.cuda.synchronize()
                if args.check:
                    outputs[name, i] = y.cpu()

            if kind == "eco":
                sig_i32 = buf.buffer.view(torch.int32)
                from gc_moe.layout.gc_moe_eco import ECO_SIGNAL_OFFSETS, SIGNAL_OFFSETS
                ep = int(sig_i32[SIGNAL_OFFSETS["recv_parity"] // 4].item())
                last_qb = (ep - 1) & 1
                qb_slots = P if 2 * P <= 2048 else 0
                q_off = (buf.layout.eco_base + ECO_SIGNAL_OFFSETS["eco_quota"]) // 4 + last_qb * qb_slots
                q_rep = sig_i32[q_off:q_off + P].cpu().numpy().astype(np.int64)
                if rank == 0:
                    p2l_row = phy2log[layer]
                    if empty_quarter or dp_imb:
                        valid_rows = [np.asarray(off[i, r_s, :_rank_t_local(r_s)]).ravel()
                                      for r_s in range(R) if _rank_t_local(r_s) > 0]
                        cnt_e = np.bincount(np.concatenate(valid_rows) if valid_rows else np.empty(0, dtype=np.int64), minlength=E)[:E]
                    else:
                        cnt_e = np.bincount(np.asarray(off[i]).ravel(), minlength=E)[:E]
                    ecnt = np.bincount(p2l_row, minlength=E)
                    q_full = np.array([cnt_e[int(p2l_row[s])] if ecnt[int(p2l_row[s])] == 1 else q_rep[s] for s in range(P)], dtype=np.int64)
                    load_metrics.append(_compute_slot_metrics(q_full, R, P, bm))
            elif rank == 0:
                if kind in ("eplb_e2e", "mega_eplb_e2e"):
                    p2l_row = phy2log[layer]
                    copies_e = [np.nonzero(p2l_row == e)[0] for e in range(E)]
                    q_full = np.zeros(P, dtype=np.int64)
                    for r_src in range(R):
                        tl_src = _rank_t_local(r_src)
                        if tl_src <= 0:
                            continue
                        flat_e = np.asarray(off[i, r_src, :tl_src]).ravel()
                        for idx_f, e_val in enumerate(flat_e):
                            if 0 <= e_val < E:
                                cs = copies_e[int(e_val)]
                                q_full[int(cs[(idx_f + r_src) % len(cs)])] += 1
                else:
                    if empty_quarter or dp_imb:
                        valid_rows = [np.asarray(routing[i, r_s, :_rank_t_local(r_s)]).ravel()
                                      for r_s in range(R) if _rank_t_local(r_s) > 0]
                        q_full = np.bincount(np.concatenate(valid_rows) if valid_rows else np.empty(0, dtype=np.int64), minlength=P)[:P]
                    else:
                        q_full = np.bincount(np.asarray(routing[i]).ravel(), minlength=P)[:P]
                load_metrics.append(_compute_slot_metrics(q_full, R, P, bm))

            fn = (lambda: (flush.zero_(), call())) if args.cold_l2 else call
            m = bench_time(fn, warmup=args.warmup, iters=args.iters, inner_iters=args.inner_iters,
                           device=device, barrier_fn=dist.barrier)
            med = m["median_ms"] * 1e3
            if args.cold_l2:
                f_cost = bench_time(lambda: flush.zero_(), warmup=args.warmup, iters=args.iters,
                                    inner_iters=args.inner_iters, device=device, barrier_fn=dist.barrier)
                med -= f_cost["median_ms"] * 1e3
            per_rank = [None] * R
            dist.all_gather_object(per_rank, med)
            per_call.append(dict(call=i, slowest_rank_median_us=max(per_rank), per_rank_median_us=per_rank))

        if args.profile_calls and args.profile_dir:
            import torch.profiler as tprof
            profile_dir = args.profile_dir if placement is None else os.path.join(args.profile_dir, f"t{T}")
            mode_pdir = os.path.join(profile_dir, name)
            os.makedirs(mode_pdir, exist_ok=True)
            cs = torch.cuda.Stream(device=device)
            cs.wait_stream(torch.cuda.current_stream(device))
            tg = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cs):
                with torch.cuda.graph(tg, stream=cs):
                    call()
            torch.cuda.current_stream(device).wait_stream(cs)
            torch.cuda.synchronize()
            with tprof.profile(activities=[tprof.ProfilerActivity.CUDA]) as prof:
                dist.barrier()
                for _ in range(args.profile_calls):
                    tg.replay()
                    torch.cuda.synchronize()
            prof.export_chrome_trace(os.path.join(mode_pdir, f"rank{rank}.json"))
            del tg

        s = [c["slowest_rank_median_us"] for c in per_call]
        agg_load = {}
        eff_sr = 1 if (kind == "eco" or is_mega) else int(os.environ.get("GC_MOE_SELF_ROUTE", "0"))
        if rank == 0 and load_metrics:
            agg_load = {
                k: float(np.mean([row[k] for row in load_metrics]))
                for k in ("blk_pk", "blk_mean", "bn_blk", "crit_act", "max_act", "mean_act", "sum_act", "blk_imb", "tok_imb")
            }
            agg_load["blk_pk_max"] = int(max(row["blk_pk"] for row in load_metrics))
            agg_load["max_act_peak"] = int(max(row["max_act"] for row in load_metrics))
            print(f"== {name:<18s} (P={P}, bm={bm}, sh_bm={sbm}[w{sh_waves}], sr={eff_sr}): "
                  f"mean {np.mean(s):7.2f} us (med {np.median(s):7.2f}, p90 {np.percentile(s, 90):7.2f}) | "
                  f"blk {agg_load['blk_pk']:5.2f} (pk {agg_load['blk_pk_max']:2d}) | "
                  f"act {agg_load['crit_act']:5.2f} (max {agg_load['max_act']:5.2f}, pk {agg_load['max_act_peak']:2d}) | "
                  f"imb blk {agg_load['blk_imb']:.3f} / tok {agg_load['tok_imb']:.3f}", flush=True)
        push_bytes_per_rank = (16 + ((T * TOPK + 1) // 2) * 4) if eff_sr else (T * TOPK * 12)
        results[name] = dict(
            kind=kind, P=P, block_m=bm, shared_block_m=sbm,
            shared_m_blocks=sh_m_blocks, shared_waves=sh_waves,
            self_route=eff_sr, tags=sorted(tags),
            mean_us=float(np.mean(s)), median_us=float(np.median(s)),
            p10_us=float(np.percentile(s, 10)),
            p50_us=float(np.median(s)),
            p90_us=float(np.percentile(s, 90)),
            p99_us=float(np.percentile(s, 99)),
            min_us=float(np.min(s)), max_us=float(np.max(s)),
            blk_max=float(agg_load.get("blk_pk", 0.0)),
            blk_mean=float(agg_load.get("blk_mean", 0.0)),
            act_experts=float(agg_load.get("mean_act", 0.0)),
            ring_buf_bytes=ring_buf_bytes,
            sym_buf_bytes=sym_buf_bytes,
            push_bytes_per_rank=int(push_bytes_per_rank),
            load_metrics=agg_load, per_call=per_call,
        )
        if not is_mega:
            buf.release_cached_launches()
        try:
            buf.destroy()
        except Exception as exc:
            print(f"teardown warning (rank {rank}): {exc}", flush=True)
        del buf, weights
        gc.collect()
        torch.cuda.empty_cache()
        dist.barrier()

    if orig_sr is None:
        os.environ.pop("GC_MOE_SELF_ROUTE", None)
    else:
        os.environ["GC_MOE_SELF_ROUTE"] = orig_sr

    check = {}
    if args.check:
        gc_ref = next((n for n, k, *_, tgs in modes if k == "plain" and ("tr0" not in tgs) and ("dpimb" not in tgs)), None)
        gc_ref_tr0 = next((n for n, k, *_, tgs in modes if k == "plain" and ("tr0" in tgs)), None)
        gc_ref_dpimb = next((n for n, k, *_, tgs in modes if k == "plain" and ("dpimb" in tgs)), None)
        mega_ref = next((n for n, k, *_ in modes if k == "mega_plain"), None)
        ref_names = {gc_ref, gc_ref_tr0, gc_ref_dpimb, mega_ref}
        for name, kind, _, _, p2l_ov, tgs in modes:
            if name in ref_names:
                results[name]["max_abs_diff"] = 0.0
                continue
            ref = mega_ref if kind.startswith("mega_") else (
                gc_ref_tr0 if ("tr0" in tgs) else (gc_ref_dpimb if ("dpimb" in tgs) else gc_ref)
            )
            if ref is not None and (kind in ("plain", "ora", "eco", "eplb_e2e", "mega_plain", "mega_eplb_e2e")
                                    or (kind in ("eplb", "mega_eplb") and p2l_ov)):
                max_diff = 0.0
                for call_id in call_ids:
                    diff = (outputs[name, call_id].float() - outputs[ref, call_id].float()).abs()
                    max_diff = max(max_diff, (torch.nan_to_num(diff.max(), nan=float("inf")).item()
                                              if diff.numel() > 0 else 0.0))
                d = torch.tensor(max_diff, device=device)
                dist.all_reduce(d, op=dist.ReduceOp.MAX)
                check[name] = float(d.item())
                results[name]["max_abs_diff"] = float(d.item())
        if rank == 0:
            print("check max|diff| vs plain:", check, flush=True)

    return dict(
        gpu=torch.cuda.get_device_name(device), ranks=R, tokens_per_rank=T,
        hidden=HIDDEN, intermediate=INTER, num_logical_experts=E, topk=TOPK,
        num_shared_experts=NS, shared_weight_gran_k=args.shared_weight_gran_k,
        block_m=args.block_m, shared_block_m=args.shared_block_m,
        shared_single_wave=bool(args.shared_single_wave),
        cold_l2=args.cold_l2, calls=call_ids, results=results, check=check,
    )


def _check_trace_result(result: dict) -> None:
    mismatches = {name: diff for name, diff in result["check"].items() if diff != 0}
    if mismatches:
        raise AssertionError(f'trace outputs differ from the plain reference: {mismatches}')


def _run_synthetic_eco(args, device: torch.device, rank: int, ranks: int, sweep: List[int]) -> dict:
    from gc_moe.eco.meta import eco_rebalance_place, validate_eco_geometry

    experts, topk = args.num_experts, args.num_topk
    physical = experts + 2 * ranks
    validate_eco_geometry(experts, physical, ranks)
    if ranks < 2 or experts % ranks or not 1 <= topk <= experts:
        raise ValueError("synthetic ECO requires at least two ranks, evenly sharded experts and a valid topk")
    if min(sweep) < 1 or (args.num_max_tokens_per_rank and max(sweep) > args.num_max_tokens_per_rank):
        raise ValueError("synthetic ECO token counts must be positive and within the requested capacity")

    popularity = (np.arange(experts) + 1.0) ** -0.8
    placement = eco_rebalance_place(popularity, ranks, physical)
    log_popularity = np.log(popularity)
    results = []
    for tokens in sweep:
        rng = np.random.default_rng(43 + tokens)
        routes = np.empty((args.calls, ranks, tokens, topk), dtype=np.int64)
        # Gumbel top-k produces weighted samples without duplicate experts per token.
        for route_batch in routes:
            scores = rng.gumbel(size=(ranks, tokens, experts)) + log_popularity
            route_batch[:] = np.argpartition(scores, -topk, axis=-1)[..., -topk:]
        results.append(_run_trace_modes(args, device, rank, ranks, off=routes, placement=placement))
    return dict(workload="synthetic_eco", results=results)


def _make_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--hidden", type=int, default=6144)
    parser.add_argument("--intermediate-hidden", "--intermediate", dest="intermediate_hidden", type=int, default=2048)
    parser.add_argument("--num-experts", type=int, default=256)
    parser.add_argument("--num-topk", "--topk", dest="num_topk", type=int, default=8)
    parser.add_argument("--block-m", type=int, default=0, help="Pin ECO routed block M (0: environment or heuristic).")
    parser.add_argument("--routing-trace", "--off", dest="routing_trace", type=str, default="",
                        help="Optional trace .npy [calls, ranks, T, topk] for multi-mode evaluation (`--mode`).")
    parser.add_argument("--mode", action="append", default=[],
                        help="Trace mode spec NAME:KIND:P[:FILE[:PHY2LOG]][@sr0|@sr1], repeatable.")
    # The default now runs the same sweep as the former explicit switch.
    parser.add_argument("--synthetic-eco", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--phy2log", type=str, default="", help="Fallback phy2log path pattern with {P}.")
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--cold-l2", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--profile-calls", type=int, default=0)
    parser.add_argument("--profile-dir", type=str, default="")
    parser.add_argument("--num-tokens-per-rank-list", type=str, default="")
    parser.add_argument("--num-max-tokens-per-rank", type=int, default=0)
    parser.add_argument("--activation", choices=("swiglu",), default="swiglu")
    parser.add_argument("--activation-alpha", type=float, default=1.0)
    parser.add_argument("--activation-clamp", type=float, default=10.0)
    parser.add_argument("--fast-math", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument(
        "--inner-iters", type=int, default=100,
        help="Kernel calls per timed window; amortizes per-call launch "
             "overhead by pipelining launches behind GPU execution.",
    )
    parser.add_argument(
        "--cuda-graph-max-tokens-per-rank", type=int, default=256,
        help="Use CUDA Graph timing up to this many tokens per rank (default: 256). "
             "Set 0 to use eager timing for all points.",
    )
    parser.add_argument("--output-json", type=str, default="results/_performance_results_gc_eco.json")
    parser.set_defaults(num_shared_experts=0, shared_weight_gran_k=128,
                        shared_block_m=0, shared_single_wave=None)
    return parser


def _run_benchmark(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if bool(args.mode) != bool(args.routing_trace):
        parser.error("--mode and --routing-trace (or --off) must be supplied together")

    sweep = DEFAULT_TOKENS_PER_RANK if not args.num_tokens_per_rank_list else \
        [int(t) for t in args.num_tokens_per_rank_list.split(",") if t.strip()]
    if args.calls < 1 or (not args.mode and not sweep):
        parser.error("the ECO benchmark requires positive --calls and a nonempty synthetic token sweep")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", device_id=device)
    try:
        rank, ranks = dist.get_rank(), dist.get_world_size()
        with _align_first_launch():
            if args.mode:
                off = np.load(args.routing_trace, mmap_mode="r")
                summary = _run_trace_modes(args, device, rank, ranks, off=off)
                trace_results = [summary]
            else:
                summary = _run_synthetic_eco(args, device, rank, ranks, sweep)
                trace_results = summary["results"]
        if rank == 0 and args.output_json:
            os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
            with open(args.output_json, "w") as f:
                json.dump(summary, f, indent=2)
            print(f"\nWrote {args.output_json}")
        dist.barrier()
        for result in trace_results:
            _check_trace_result(result)
    finally:
        dist.destroy_process_group()


def main() -> None:
    parser = _make_parser("Routed-only ECO GC MoE decode benchmark.")
    parser.add_argument("--num-shared-experts", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.num_shared_experts != 0:
        parser.error("use benchmark_gc_moe_eco_se.py for fused shared experts")
    _run_benchmark(parser, args)


if __name__ == "__main__":
    main()
