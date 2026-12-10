"""Checked host contract and launch configuration for the GC MoE worker graph."""

from __future__ import annotations

from ctypes import c_float
from dataclasses import dataclass
from math import inf
from operator import index
import os
from typing import TYPE_CHECKING, Optional

import torch

from ..jit_kernels.heuristics.gc_moe_eco import (
    BLOCK_M_CANDIDATES,
    get_block_m_for_gc_moe_eco,
    parse_eco_block_m_table,
)
from ..layout.gc_moe_eco import GCBufferLayout

if TYPE_CHECKING:
    from ..gc_eco import GCECOSymmBuffer


@dataclass(frozen=True)
class ValidatedCall:
    tokens: int
    block_m: int
    shared_block_m: int
    hidden: int
    intermediate: int
    local_experts: int
    shared_experts: int
    shared_weight_gran_k: int
    clamp: float
    alpha: float
    fast_math: bool
    auto_block_m: bool = False
    eco_min_block_m: int = 0


def _activation_scalars(activation_clamp: Optional[float],
                        activation_alpha: Optional[float]) -> tuple[float, float]:
    """Mirror pybind optional<float> conversion before the C++ host checks."""
    clamp = c_float(inf if activation_clamp is None else float(activation_clamp)).value
    alpha = c_float(1.0 if activation_alpha is None else float(activation_alpha)).value
    if not (clamp >= 0 and alpha > 0):
        raise ValueError('activation clamp must be nonnegative and alpha positive')
    return clamp, alpha



def _check_weight(w: torch.Tensor, expected: tuple[int, ...], dtype: torch.dtype,
                  name: str) -> None:
    if w.dtype != dtype or not w.is_cuda:
        raise ValueError(f"{name} needs dtype {dtype} and CUDA storage")
    if tuple(w.shape) != expected:
        raise ValueError(f'{name} needs K128 packed shape {expected}; call transform_weights_for_gc_moe_eco first')
    if not w.is_contiguous():
        raise ValueError(f'{name} packed storage must be contiguous')
    if w.data_ptr() % 16:
        raise ValueError(f"{name} must be 16-byte aligned for TMA")
    if any(w.stride(axis) * w.element_size() % 16 for axis in range(w.ndim - 1)):
        raise ValueError(f"{name} TMA strides must be 16-byte aligned")


def _check_sf(sf: torch.Tensor, expected: tuple[int, ...], name: str) -> None:
    if sf.dtype != torch.int32 or tuple(sf.shape) != expected or not sf.is_cuda:
        raise ValueError(f"{name} needs packed int32 scale shape {expected}")
    rows = expected[-2]
    if sf.stride(-2) != 1 or sf.stride(-1) < rows or sf.stride(-1) % 4:
        raise ValueError(f"{name} must have MN-major, 4-aligned TMA scale stride")
    if len(expected) == 3 and sf.stride(0) != sf.stride(-1) * expected[-1]:
        raise ValueError(f"{name} has invalid expert stride")
    if sf.data_ptr() % 16:
        raise ValueError(f"{name} must be 16-byte aligned")


def validate_call(y: torch.Tensor, l1_weights: tuple[torch.Tensor, torch.Tensor],
                  l2_weights: tuple[torch.Tensor, torch.Tensor], sym_buffer: GCECOSymmBuffer,
                  shared_l1_weights: Optional[tuple[torch.Tensor, torch.Tensor]],
                  shared_l2_weights: Optional[tuple[torch.Tensor, torch.Tensor]],
                  cumulative_local_expert_recv_stats: Optional[torch.Tensor],
                  recipe: tuple[int, int, int], activation: str,
                  activation_clamp: Optional[float], fast_math: bool,
                  shared_recipe: Optional[tuple[int, int, int]],
                  activation_alpha: Optional[float],
                  block_m: int = 0,
                  shared_block_m: int = 0,
                  shared_single_wave: Optional[bool] = None,
                  logical_experts: int = 0,
                  eco: bool = False,
                  routed_tokens_hint: Optional[int] = None,
                  eco_min_block_m: int = 0) -> ValidatedCall:
    weights = (l1_weights, l2_weights, *(weight for weight in
               (shared_l1_weights, shared_l2_weights) if weight is not None))
    if any(not isinstance(pair, (tuple, list)) or len(pair) != 2 or
           any(not isinstance(t, torch.Tensor) for t in pair) for pair in weights):
        raise ValueError('ECO GC MoE needs packed pairs from transform_weights_for_gc_moe_eco')
    if sym_buffer.buffer is None or sym_buffer.handle is None:
        raise ValueError('symmetric buffer has been destroyed')
    if recipe != (1, 1, 32) or activation != 'swiglu':
        raise ValueError('routed GC MoE requires recipe (1,1,32) and swiglu')
    if shared_recipe is None:
        shared_recipe = recipe
    if shared_recipe not in ((1, 1, 32), (1, 128, 128)):
        raise ValueError('shared recipe must be K32 or K128')
    clamp, alpha = _activation_scalars(activation_clamp, activation_alpha)
    if (shared_l1_weights is None) != (shared_l2_weights is None):
        raise ValueError('shared weight pairs must be supplied together')
    tokens = y.shape[0]
    h, i = sym_buffer.hidden, sym_buffer.intermediate_hidden
    max_tokens = getattr(sym_buffer, 'max_tokens_per_rank', sym_buffer.num_max_tokens_per_rank)
    if (y.dtype != torch.bfloat16 or not y.is_cuda or not y.is_contiguous() or
            tuple(y.shape) != (tokens, h) or tokens > max_tokens):
        raise ValueError('y must be contiguous CUDA BF16 [T,H] within capacity')
    ranks = sym_buffer.group.size()
    if sym_buffer.num_experts % ranks:
        raise ValueError('expert count must divide rank count')
    local_e = sym_buffer.num_experts // ranks
    _check_weight(l1_weights[0], (local_e,h//128,2*i,64), torch.int8, 'routed W1')
    _check_weight(l2_weights[0], (local_e,i//128,h,64), torch.int8, 'routed W2')
    _check_sf(l1_weights[1], (local_e,2*i,h//128), 'routed W1 SF')
    _check_sf(l2_weights[1], (local_e,h,i//128), 'routed W2 SF')
    shared_experts = 0
    if shared_l1_weights is not None:
        if shared_l2_weights[0].ndim != 3:
            raise ValueError('shared W2 needs K128 packed shape; call transform_weights_for_gc_moe_eco first')
        shared_i = shared_l2_weights[0].shape[0]*128
        if shared_i <= 0 or shared_i % i:
            raise ValueError('shared W2 K must contain whole shared experts')
        shared_experts = shared_i // i
        gran_k = shared_recipe[2]
        packed_gran_k = gran_k * 4
        _check_weight(shared_l1_weights[0], (h//128,2*shared_i,128), torch.float8_e4m3fn, 'shared W1')
        _check_weight(shared_l2_weights[0], (shared_i//128,h,128), torch.float8_e4m3fn, 'shared W2')
        _check_sf(shared_l1_weights[1], (2*shared_i,(h+packed_gran_k-1)//packed_gran_k), 'shared W1 SF')
        _check_sf(shared_l2_weights[1], (h,(shared_i+packed_gran_k-1)//packed_gran_k), 'shared W2 SF')
    if cumulative_local_expert_recv_stats is not None:
        stats = cumulative_local_expert_recv_stats
        if stats.dtype != torch.int32 or stats.numel() != local_e or \
                not stats.is_cuda or not stats.is_contiguous():
            raise ValueError('stats must be contiguous CUDA int32 [local_experts]')
    if eco_min_block_m != 0 and (isinstance(eco_min_block_m, bool) or
                                 not isinstance(eco_min_block_m, int) or
                                 eco_min_block_m not in BLOCK_M_CANDIDATES):
        raise ValueError(f'eco_min_block_m must be one of {BLOCK_M_CANDIDATES}')
    if routed_tokens_hint is not None:
        if isinstance(routed_tokens_hint, bool) or not isinstance(routed_tokens_hint, int) or \
                not 0 <= routed_tokens_hint <= max_tokens:
            raise ValueError('routed_tokens_hint must be an integer within [0, capacity]')
    pinned_bm = bool(block_m or int(os.environ.get('GC_MOE_BLOCK_M', '0') or 0))
    is_eco = bool(eco or logical_experts > 0)
    if routed_tokens_hint is not None:
        routed_tokens = routed_tokens_hint
    elif is_eco and tokens == 0 and not parse_eco_block_m_table():
        # Empty DP ranks still receive inbound routed work from active peers; avoid 16-row straggler tiles.
        routed_tokens = min(max_tokens, 128)
    else:
        routed_tokens = tokens
    bm = get_block_m_for_gc_moe_eco(
        ranks, sym_buffer.num_experts, sym_buffer.num_max_tokens_per_rank,
        routed_tokens, sym_buffer.num_topk,
        block_m=block_m, logical_experts=logical_experts,
        eco=is_eco, eco_min_block_m=eco_min_block_m if is_eco else 0)
    sbm = get_block_m_for_gc_moe_eco(
        ranks, sym_buffer.num_experts, sym_buffer.num_max_tokens_per_rank,
        tokens, sym_buffer.num_topk,
        shared=True, hidden=h, intermediate=i, num_shared_experts=shared_experts,
        block_m=bm, shared_block_m=shared_block_m,
        shared_single_wave=shared_single_wave,
        eco=is_eco)
    call_layout = GCBufferLayout(
        ranks, sym_buffer.num_experts, sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_topk, h, i,
        sym_buffer.layout.ring_tokens, sym_buffer.layout.sf_ring_tokens,
        shared_experts)
    if call_layout.nbytes > sym_buffer.buffer.nbytes:
        raise ValueError("symmetric buffer is too small for call's shared experts")
    eff_min_bm = 0
    if is_eco and not pinned_bm and not parse_eco_block_m_table():
        eff_min_bm = eco_min_block_m or int(os.environ.get('GC_MOE_ECO_MIN_BLOCK_M', '0') or 0)
    return ValidatedCall(tokens, bm, sbm, h, i, local_e, shared_experts,
                         shared_recipe[2], clamp, alpha, bool(fast_math),
                         not pinned_bm, eff_min_bm)


def fp8_fp4_gc_moe_eco(y: torch.Tensor,
                        l1_weights: tuple[torch.Tensor, torch.Tensor],
                        l2_weights: tuple[torch.Tensor, torch.Tensor],
                        sym_buffer: GCECOSymmBuffer,
                        shared_l1_weights: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
                        shared_l2_weights: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
                        cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                        recipe: tuple[int, int, int] = (1, 1, 32),
                        activation: str = 'swiglu', activation_clamp: Optional[float] = None,
                        fast_math: bool = True,
                        shared_recipe: Optional[tuple[int, int, int]] = None,
                        activation_alpha: Optional[float] = None,
                        eco_meta: Optional[torch.Tensor] = None,
                        eco_logical_experts: int = 0,
                        eplb_meta: Optional[torch.Tensor] = None,
                        eplb_logical_experts: int = 0,
                        block_m: int = 0,
                        shared_block_m: int = 0,
                        shared_single_wave: Optional[bool] = None,
                        routed_tokens_hint: Optional[int] = None,
                        eco_min_block_m: int = 0) -> None:
    """Launch the standalone ECO GC-MoE operator in plain, fused-EPLB, or online ECO mode.

    With online ECO (`eco_meta`), all ranks must supply cluster-uniform values for nonzero
    `block_m`, `eco_min_block_m`, `GC_MOE_BLOCK_M`, `GC_MOE_ECO_MIN_BLOCK_M`, and
    `GC_MOE_ECO_BLOCK_M_TABLE` (`y.shape[0]` and `routed_tokens_hint` may vary per rank).
    Treat `eco_meta` as immutable across launches. Retire the old outer graphs,
    call `sym_buffer.release_cached_launches()`, then rebuild placement metadata with
    `build_eco_meta`.
    """
    eff_logical = eco_logical_experts
    if eco_meta is not None and not eff_logical and not block_m and isinstance(eco_meta, torch.Tensor):
        from ..jit_kernels.impls.sm100_fp8_fp4_gc_moe_eco import cached_eco_logical_experts
        eff_logical = cached_eco_logical_experts(sym_buffer._launch_cache.dispatch_metas, eco_meta)
        if (not eff_logical and not torch.cuda.is_current_stream_capturing() and
                eco_meta.dtype == torch.int32 and eco_meta.ndim == 1 and eco_meta.numel() >= 2):
            cand = int(eco_meta[1].item())
            eff_logical = cand if cand > 0 else 0
    config = validate_call(y, l1_weights, l2_weights, sym_buffer,
                           shared_l1_weights, shared_l2_weights,
                           cumulative_local_expert_recv_stats, recipe, activation,
                           activation_clamp, fast_math, shared_recipe,
                           activation_alpha, block_m=block_m,
                           shared_block_m=shared_block_m,
                           shared_single_wave=shared_single_wave,
                           logical_experts=eff_logical if eco_meta is not None else 0,
                           eco=eco_meta is not None,
                           routed_tokens_hint=routed_tokens_hint,
                           eco_min_block_m=eco_min_block_m)
    call_buffer = sym_buffer._for_call(config.shared_experts)
    from ..jit_kernels.impls.sm100_fp8_fp4_gc_moe_eco import launch_gc_moe
    launch_gc_moe(config, y, l1_weights, l2_weights, call_buffer,
                  shared_l1_weights, shared_l2_weights,
                  cumulative_local_expert_recv_stats,
                  eco_meta=eco_meta, eco_logical_experts=eco_logical_experts,
                  eplb_meta=eplb_meta, eplb_logical_experts=eplb_logical_experts)
