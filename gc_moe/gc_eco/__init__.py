"""Public allocation, weight preparation and launch for SM100 ECO GC MoE."""

from __future__ import annotations

from typing import Optional, Tuple
import types

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from ..eco.meta import build_eco_meta, validate_eco_meta
from ..jit_kernels.heuristics.gc_moe_eco import get_block_m_for_gc_moe_eco, get_ring_tokens
from ..layout.gc_moe_eco import GCBufferLayout, TOKEN_ALIGNMENT, align


class _LaunchCache:
    def __init__(self, device):
        self.device = device
        self.prepared = {}
        self.dispatch_metas = {}
        self.peer_table = None
        self.contexts = set()


class GCECOSymmBuffer:
    """ECO-owned symmetric workspace; serialize calls sharing one allocation.

    Each token routes to distinct experts. Stage logical IDs in `topk_idx`
    for online ECO or EPLB and physical IDs for plain mode. Serialize launches
    across aliases. Finish GPU work and retire graphs before destroying the
    workspace. Use release_cached_launches() to release the separate cache.
    """

    _views = ('x', 'x_sf', 'topk_idx', 'topk_weights', 'shared_l1_acts',
              'shared_l1_acts_sf', 'shared_l2_acts', 'shared_l2_acts_sf',
              'l1_acts', 'l1_acts_sf', 'l2_acts', 'l2_acts_sf')

    def __init__(self, group: dist.ProcessGroup, num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int, hidden: int,
                 intermediate_hidden: int, num_shared_experts: int = 0,
                 mma_type: str = 'fp8xfp4', activation: str = 'swiglu', base=None):
        if mma_type != 'fp8xfp4' or activation != 'swiglu':
            raise ValueError('GC MoE requires fp8xfp4/swiglu')
        if base is not None and not isinstance(base, GCECOSymmBuffer):
            raise ValueError('base must be a GCECOSymmBuffer')
        self.group = group
        self.rank_idx = dist.get_rank(group=group)
        self.num_experts = num_experts
        if num_max_tokens_per_rank <= 0:
            raise ValueError('num_max_tokens_per_rank must be positive')
        self.max_tokens_per_rank = int(num_max_tokens_per_rank)
        self.num_max_tokens_per_rank = align(num_max_tokens_per_rank, TOKEN_ALIGNMENT)
        self.num_topk = num_topk
        self.hidden, self.intermediate_hidden = hidden, intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.mma_type, self.activation = mma_type, activation
        num_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        ring_tokens, sf_ring_tokens = get_ring_tokens(
            group.size(), num_experts, self.num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden, num_sms)
        self.layout = GCBufferLayout(group.size(), num_experts,
                                     self.num_max_tokens_per_rank, num_topk,
                                     hidden, intermediate_hidden, ring_tokens,
                                     sf_ring_tokens, num_shared_experts, eco=True)
        if base is None:
            allocator = torch if group.size() == 1 else symm_mem
            self.buffer = allocator.empty(self.layout.nbytes, dtype=torch.int8, device='cuda')
            self.handle = (types.SimpleNamespace(buffer_ptrs=[self.buffer.data_ptr()])
                           if group.size() == 1 else symm_mem.rendezvous(self.buffer, group=group))
            peer_addresses = tuple(int(ptr) for ptr in self.handle.buffer_ptrs)
            if (len(peer_addresses) != group.size() or
                    any(ptr <= 0 or ptr % 16 for ptr in peer_addresses) or
                    peer_addresses[self.rank_idx] != self.buffer.data_ptr()):
                raise RuntimeError('symmetric rendezvous returned invalid peer addresses')
            self.peer_addresses = peer_addresses
            self.buffer.zero_()
            group.barrier().wait()
            torch.cuda.synchronize()
        else:
            if base.buffer is None or base.handle is None or base.group is not group:
                raise ValueError('base must be a live allocation in the same group')
            for name in ('num_experts', 'max_tokens_per_rank', 'num_max_tokens_per_rank', 'num_topk',
                         'hidden', 'intermediate_hidden', 'num_shared_experts', 'mma_type', 'activation'):
                if getattr(base, name) != getattr(self, name):
                    raise ValueError(f"incompatible base: {name}")
            if self.layout != base.layout:
                raise ValueError('incompatible base: GC workspace layout')
            if self.layout.nbytes > base.buffer.nbytes:
                raise ValueError('base allocation too small')
            self.buffer, self.handle = base.buffer, base.handle
            peer_addresses = tuple(int(ptr) for ptr in self.handle.buffer_ptrs)
            if (len(peer_addresses) != group.size() or
                    any(ptr <= 0 or ptr % 16 for ptr in peer_addresses) or
                    peer_addresses[self.rank_idx] != self.buffer.data_ptr()):
                raise RuntimeError('base rendezvous returned invalid peer addresses')
            self.peer_addresses = peer_addresses
        self._launch_cache = _LaunchCache(self.buffer.device)
        for name in self._views:
            spec = self.layout.views[name]
            if spec.nbytes == 0:
                view = None
            elif name == 'shared_l1_acts':
                view = self.x
            else:
                dtype = getattr(torch, spec.dtype)
                elem_size = torch.empty((), dtype=dtype).element_size()
                raw = self.buffer.narrow(0, spec.offset, spec.nbytes).view(dtype)
                view = raw.as_strided(spec.shape, spec.stride) if spec.stride else raw.view(spec.shape)
                if spec.nbytes % elem_size:
                    raise AssertionError(f"unaligned view {name}")
            setattr(self, name, view)

    def _for_call(self, num_shared_experts: int):
        """Re-slice the raw allocation for the shared count of this call."""
        if self.buffer is None or self.handle is None:
            raise ValueError('symmetric buffer has been destroyed')
        if num_shared_experts == self.num_shared_experts:
            return self
        layout = GCBufferLayout(
            self.group.size(), self.num_experts,
            self.num_max_tokens_per_rank, self.num_topk,
            self.hidden, self.intermediate_hidden,
            self.layout.ring_tokens, self.layout.sf_ring_tokens,
            num_shared_experts, eco=True)
        if layout.nbytes > self.buffer.nbytes:
            raise ValueError("symmetric buffer is too small for call's shared experts")
        return _CallGCECOSymmBuffer(self, layout)

    def release_cached_launches(self) -> None:
        """Release prepared weights, metadata and child graphs for this workspace wrapper.

        Retire outer CUDA graphs captured through this wrapper first, and
        serialize this call with launches and replays that use the allocation.
        Use this before changing placements or when disposing of the workspace.
        After destroy(), this still releases the cache for the retired workspace.
        """
        cache = self._launch_cache
        if not (cache.prepared or cache.dispatch_metas or cache.contexts or cache.peer_table is not None):
            return
        with torch.cuda.device(cache.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('release ECO cached launches outside CUDA Graph capture')
            torch.cuda.synchronize(cache.device)
            for context in cache.contexts:
                context.release_cached_graphs(cache)
        cache.contexts.clear()
        cache.prepared.clear()
        cache.dispatch_metas.clear()
        cache.peer_table = None

    def destroy(self) -> None:
        """Detach the wrapper after all ranks have finished using it."""
        for name in self._views:
            setattr(self, name, None)
        self.peer_addresses = self.handle = self.buffer = self.group = None


class _CallGCECOSymmBuffer:
    """Call-time views over the caller-owned symmetric allocation."""

    def __init__(self, base: GCECOSymmBuffer, layout: GCBufferLayout):
        self._base = base
        self.layout = layout
        self.num_shared_experts = layout.num_shared_experts
        for name in base._views:
            spec = layout.views[name]
            if spec.nbytes == 0:
                view = None
            elif name == 'shared_l1_acts':
                view = self.x
            else:
                dtype = getattr(torch, spec.dtype)
                elem_size = torch.empty((), dtype=dtype).element_size()
                raw = base.buffer.narrow(0, spec.offset, spec.nbytes).view(dtype)
                view = raw.as_strided(spec.shape, spec.stride) if spec.stride else raw.view(spec.shape)
                if spec.nbytes % elem_size:
                    raise AssertionError(f"unaligned call view {name}")
            setattr(self, name, view)

    def __getattr__(self, name):
        return getattr(self._base, name)


def get_symm_buffer_for_gc_moe_eco(group: dist.ProcessGroup, num_experts: int,
                                   num_max_tokens_per_rank: int, num_topk: int,
                                   hidden: int, intermediate_hidden: int,
                                   num_shared_experts: int = 0,
                                   mma_type: str = 'fp8xfp4',
                                   activation: str = 'swiglu') -> GCECOSymmBuffer:
    """Allocate staging, rings and the online planner's symmetric workspace."""
    return GCECOSymmBuffer(group, num_experts, num_max_tokens_per_rank, num_topk,
                           hidden, intermediate_hidden, num_shared_experts, mma_type, activation)


def transform_weights_for_gc_moe_eco(
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    activation: str = 'swiglu',
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Pack routed FP4 or shared FP8 weights and scales for ECO K128 TensorMaps.

    Pass int32 packed scales with one row per output channel, including for
    shared K128 weights. The returned scales use MN-major storage. Prepare
    weights outside CUDA Graph capture.
    """
    from ..jit_kernels.impls.runtime_utils import repack_fp4_weights, repack_fp8_weights

    if activation != 'swiglu':
        raise ValueError('ECO GC MoE requires swiglu')
    pairs = (l1_weights, l2_weights)
    if any(not isinstance(pair, (tuple, list)) or len(pair) != 2 or
           any(not isinstance(t, torch.Tensor) for t in pair) for pair in pairs):
        raise ValueError('transform needs two quantized (payload, SF) pairs')
    if any(not t.is_cuda or t.device.index != torch.cuda.current_device()
           for pair in pairs for t in pair):
        raise ValueError('transform inputs must use the current CUDA device')
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('transform weights outside CUDA Graph capture')
    stream = torch.cuda.current_stream()
    for pair in pairs:
        for tensor in pair:
            tensor.record_stream(stream)
    source_storage = {pair[0].untyped_storage().data_ptr() for pair in pairs}
    repack = repack_fp4_weights if l1_weights[0].dtype == torch.int8 else repack_fp8_weights
    payloads = [repack(_interleave_rows(l1_weights[0])), repack(l2_weights[0])]
    payloads = [t.clone() if t.untyped_storage().data_ptr() in source_storage else t for t in payloads]
    return ((payloads[0], _transpose_scales(_interleave_rows(l1_weights[1]))),
            (payloads[1], _transpose_scales(l2_weights[1])))


def _interleave_rows(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim not in (2, 3) or tensor.shape[-2] % 16:
        raise ValueError('W1 rows must be a multiple of 16')
    grouped = tensor if tensor.ndim == 3 else tensor.unsqueeze(0)
    groups, rows, columns = grouped.shape
    gate, up = grouped.chunk(2, dim=1)
    gate = gate.reshape(groups, rows // 16, 8, columns)
    up = up.reshape_as(gate)
    packed = torch.empty_like(grouped).copy_(torch.stack((gate, up), dim=2).reshape_as(grouped))
    return packed if tensor.ndim == 3 else packed.squeeze(0)


def _transpose_scales(scales: torch.Tensor) -> torch.Tensor:
    if scales.dtype != torch.int32 or scales.ndim not in (2, 3) or scales.shape[-2] % 128:
        raise ValueError('SF must be packed int32 with 128-aligned rows')
    grouped = scales if scales.ndim == 3 else scales.unsqueeze(0)
    groups, rows, packs = grouped.shape
    packed = grouped.reshape(groups, -1, 4, 32, packs).transpose(2, 3)
    result = torch.empty_strided(grouped.shape, (rows * packs, 1, rows),
                                 dtype=scales.dtype, device=scales.device)
    result.copy_(packed.reshape_as(grouped))
    return result if scales.ndim == 3 else result.squeeze(0)


def fp8_fp4_gc_moe_eco(y: torch.Tensor,
                       l1_weights: Tuple[torch.Tensor, torch.Tensor],
                       l2_weights: Tuple[torch.Tensor, torch.Tensor],
                       sym_buffer: GCECOSymmBuffer,
                       shared_l1_weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                       shared_l2_weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                       cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                       recipe: Tuple[int, int, int] = (1, 1, 32),
                       activation: str = 'swiglu', activation_clamp: Optional[float] = None,
                       fast_math: bool = True,
                       shared_recipe: Optional[Tuple[int, int, int]] = None,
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
    """Run plain, fused EPLB, or online ECO with this operator's workspace.

    For online ECO, create `eco_meta` with `build_eco_meta` and warm up outside
    CUDA Graph capture. Keep metadata immutable for the lifetime of captured
    graphs. For a new placement, build a new table and recapture.

    For unequal local token counts across ranks, each rank simply passes its
    own ``y`` rows (`0..capacity`); active TMA push exchanges per-rank counts
    in-band with no host metadata argument.
    """
    if not isinstance(sym_buffer, GCECOSymmBuffer):
        raise TypeError('ECO GC MoE requires a GCECOSymmBuffer')
    if (sym_buffer.num_shared_experts > 0) != (shared_l1_weights is not None):
        raise ValueError('shared weights and the workspace must agree on shared experts')
    from ..apis.gc_moe_eco import fp8_fp4_gc_moe_eco as launch
    launch(y, l1_weights, l2_weights, sym_buffer, shared_l1_weights,
           shared_l2_weights, cumulative_local_expert_recv_stats, recipe,
           activation, activation_clamp, fast_math, shared_recipe, activation_alpha,
           eco_meta=eco_meta, eco_logical_experts=eco_logical_experts,
           eplb_meta=eplb_meta, eplb_logical_experts=eplb_logical_experts,
           block_m=block_m, shared_block_m=shared_block_m,
           shared_single_wave=shared_single_wave,
           routed_tokens_hint=routed_tokens_hint,
           eco_min_block_m=eco_min_block_m)
