"""CuTe DSL source for three persistent GC MoE roles and four worker phases."""

from __future__ import annotations

import math
import os
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Uint8, Uint16, Uint32, Uint64

from ..comm.gc_eco_barrier import (
    DEFAULT_NVLINK_BARRIER_TIMEOUT_SECS,
    grid_sync,
    nvlink_barrier,
    wait_sys_u64_eq,
)
from ..common.math import (
    bf16x2_high_f32_bits,
    bf16x2_max,
    bf16x2_min,
    bits_float,
    f32_to_bf16_bits,
    f32x2_to_bf16x2_bits,
    fast_exp_neg_f32,
    fast_rcp,
    abs_f32,
    f32x2_to_e4m3x2_bits,
    fmax_f32,
    pack_bf16_pair,
    ue8m0_fp8_inv,
    ue8m0_fp8_scale_exp,
    warp_group4_max,
    warp_inclusive_sum,
)
from ..common.tma_copy import load_mixed_k128_tma, use_small_tile_path
from ..layout.gc_moe_eco import (
    ECO_SIGNAL_OFFSETS,
    ECO_PLAN_WARPS,
    ACCUM_BARRIER_STAGES,
    COMBINE_WARPS,
    FINALIZE_THREADS,
    GCBufferLayout,
    MAX_RANKS,
    SIGNAL_OFFSETS,
    align,
    eco_count_pack3,
    eco_count_row_words,
    eco_dyn_copymask_offset,
    eco_recv_counts_offset,
)
from ..layout.sym_buffer import mapped_peer_base
from ..mma.sm100 import (
    MixedMmaTile,
    blockscaled_instr_desc_hi,
    issue_mixed_k128,
    kmajor_smem_desc,
    kmajor_smem_desc_from_start,
    select_weight_format,
)
from ..ptx.ld_st import (
    ld_global_cg_u32,
    ld_global_nc_u32,
    ld_global_u64x2,
    st_volatile_u32,
    warp_ld_tag_u32x4,
    st_release_u32,
    warp_light_wait_eq_u32,
    EVICT_FIRST,
    EVICT_NORMAL,
    atom_add_u64,
    atom_acq_rel_gpu_add_u64,
    atom_release_gpu_add_u64,
    red_gpu_add_u64,
    red_release_gpu_add_u64,
    atom_shared_add_u32,
    atom_shared_or_u32,
    match_any_sync_u32,
    atom_sys_add_u32,
    atom_sys_add_u64,
    bar_warp_sync,
    bulk_zero_shared,
    compiler_sched_barrier,
    ld_acquire_gpu_u32,
    ld_acquire_gpu_u64,
    ld_acquire_sys_u64,
    ld_global_u16,
    ld_global_u32,
    ld_global_u32x3,
    ld_global_u32x4,
    ld_global_u64,
    ld_shared_u32x4,
    ld_shared_u64,
    ld_volatile_u32,
    ld_volatile_u64,
    nanosleep_u32,
    red_gpu_add_s32,
    red_gpu_add_u32,
    red_release_gpu_add_u32,
    red_release_gpu_xor_u64,
    red_release_sys_add_u32,
    red_release_sys_add_u64,
    st_global_u32,
    st_global_u32x4,
    st_global_u64,
    st_release_gpu_u32,
    st_release_sys_u64,
    st_shared_u64,
    st_shared_u32x4,
    stmatrix_bf16x8_trans,
    stmatrix_fp8x4_trans_late,
)
from ..ptx.tcgen05 import (
    tcgen05_after_thread_sync,
    tcgen05_before_thread_sync,
    tmem_free_2cta,
    tmem_load_16dp256b4,
)
from ..ptx.tma import (
    bulk_g2s_1d,
    bulk_s2g_1d,
    generic_tensormap_ptr,
    global_async_proxy_fence,
    prefetch_tensormap,
    tile_s2g_2d,
    tma_store_arrive,
    tma_store_fence,
    tma_store_wait_0,
    tma_store_wait_1,
    tma_store_wait_read_0,
)
from ..eco.plan import EcoPlanKernel
from ..ptx.utils import (
    accumulate_bf16_into_f32,
    assume_u32_lt,
    device_trap,
    elect_one_sync,
    fence_acq_rel_sys,
    fence_gpu,
    read_clock64,
    prefetch_global_l2,
    sync_aligned,
    sync_unaligned,
    undefined_u32,
    warp_first_set_bit,
    warp_nth_set_bit,
    warpgroup_reg_alloc,
    warpgroup_reg_dealloc,
)
from ..scheduler.gc_moe_eco import (
    GCBlockPhase,
    TASK_EMPTY_CONSUMERS,
    advance_expert,
    cached_num_tokens,
    claim_task,
    eco_wait_plan,
    release_task_info,
    schedule_tasks,
)


# A fixed small-decode floor, independent of the local expert count: 64 CTAs
# provide up to 512 combine warps before clamping to the compute SM budget.
SMALL_DECODE_FINALIZE_SMS = 64


@cute.jit
def _swiglu_pair(gate0_accum: Float32, gate1_accum: Float32,
                up0_accum: Float32, up1_accum: Float32,
                weight0: Float32, weight1: Float32,
                clamp_value: Float32, alpha: Float32,
                clamp_enabled: cutlass.Constexpr,
                oai_enabled: cutlass.Constexpr,
                fast_math: cutlass.Constexpr):
    """Reference W1 float2 SwiGLU, preserving the BF16x2 and FP32 order."""
    gate_bits = f32x2_to_bf16x2_bits(gate0_accum, gate1_accum)
    up_bits = f32x2_to_bf16x2_bits(up0_accum, up1_accum)
    if cutlass.const_expr(clamp_enabled):
        bound = Uint32(f32_to_bf16_bits(clamp_value))
        bound_pair = bound | (bound << Uint32(16))
        gate_bits = bf16x2_min(gate_bits, bound_pair)
        up_bits = bf16x2_max(up_bits, bound_pair ^ Uint32(0x80008000))
        up_bits = bf16x2_min(up_bits, bound_pair)
    gate0 = bits_float((gate_bits & Uint32(0xFFFF)) << Uint32(16))
    gate1 = bits_float(bf16x2_high_f32_bits(gate_bits))
    sigmoid0, sigmoid1 = gate0, gate1
    if cutlass.const_expr(oai_enabled):
        sigmoid0, sigmoid1 = cute.arch.mul_packed_f32x2(
            (gate0, gate1), (alpha, alpha), rnd='rn', ftz=False)
    if cutlass.const_expr(fast_math):
        exp0 = fast_exp_neg_f32(sigmoid0)
        exp1 = fast_exp_neg_f32(sigmoid1)
    else:
        exp0 = cute.math.exp(-sigmoid0, fastmath=False)
        exp1 = cute.math.exp(-sigmoid1, fastmath=False)
    denom0, denom1 = cute.arch.add_packed_f32x2(
        (Float32(1), Float32(1)), (exp0, exp1), rnd='rn', ftz=False)
    if cutlass.const_expr(fast_math):
        gate0, gate1 = cute.arch.mul_packed_f32x2(
            (gate0, gate1), (fast_rcp(denom0), fast_rcp(denom1)), rnd='rn', ftz=False)
    else:
        gate0 = cute.math.div(
            gate0, denom0, fastmath=False, ftz=False,
            rounding=cute.math.RoundingMode.NEAREST_EVEN)
        gate1 = cute.math.div(
            gate1, denom1, fastmath=False, ftz=False,
            rounding=cute.math.RoundingMode.NEAREST_EVEN)
    up0 = bits_float((up_bits & Uint32(0xFFFF)) << Uint32(16))
    up1 = bits_float(bf16x2_high_f32_bits(up_bits))
    if cutlass.const_expr(oai_enabled):
        up0, up1 = cute.arch.add_packed_f32x2(
            (up0, up1), (Float32(1), Float32(1)), rnd='rn', ftz=False)
    activation0, activation1 = cute.arch.mul_packed_f32x2(
        (gate0, gate1), (up0, up1), rnd='rn', ftz=False)
    return cute.arch.mul_packed_f32x2(
        (activation0, activation1), (weight0, weight1), rnd='rn', ftz=False)


@cute.jit
def sync_epilogue_warpgroup(warpgroup: Uint32) -> None:
    """Reference WG-local barrier ID 3 + warpgroup, with 128 callers."""
    sync_aligned(128, Uint32(3) + warpgroup)


@cute.jit
def _load_w2_atom(raw_values: cute.Tensor, buffer: cutlass.Constexpr,
                  atom: cutlass.Constexpr, address: Uint32) -> None:
    """Keep both 16dp halves of one 8-row W2 atom in registers."""
    first = tmem_load_16dp256b4(address)
    second = tmem_load_16dp256b4(address | Uint32(0x00100000))
    for register in cutlass.range_constexpr(4):
        raw_values[buffer, atom, register] = first[register]
        raw_values[buffer, atom, register + 4] = second[register]


@cute.jit
def _release_w2_tmem(accum_empty: cute.Pointer, stage: Uint32) -> None:
    tcgen05_before_thread_sync()
    cute.arch.mbarrier_arrive(accum_empty + stage, peer_cta_rank_in_cluster=0)


@cute.jit
def _load_w1_atom(raw_values: cute.Tensor, buffer: cutlass.Constexpr,
                  atom: cutlass.Constexpr, address: Uint32) -> None:
    """Source-contract 16dp W1 atom: gate/up for two post channels."""
    first = tmem_load_16dp256b4(address)
    second = tmem_load_16dp256b4(address | Uint32(0x00100000))
    for register in cutlass.range_constexpr(4):
        raw_values[buffer, atom, register] = first[register]
        raw_values[buffer, atom, register + 4] = second[register]


@cute.jit
def _release_w1_tmem(accum_empty: cute.Pointer, stage: Uint32) -> None:
    tcgen05_before_thread_sync()
    cute.arch.mbarrier_arrive(accum_empty + stage, peer_cta_rank_in_cluster=0)


@cute.jit
def _w1_pack_fp8x4(a: Float32, b: Float32,
                    c: Float32, d: Float32) -> Uint32:
    """Pack reference channel0/token0, channel0/token1, channel1/token0/1."""
    ab = f32x2_to_e4m3x2_bits(a, b)
    cd = f32x2_to_e4m3x2_bits(c, d)
    return Uint32(ab) | (Uint32(cd) << Uint32(16))


@cute.jit
def _load_w2_source_metadata(base: cute.Pointer, row_in_block: Uint32,
                              valid_m: Uint32, pool_token: Uint32,
                              rank_idx: Uint32, is_shared,
                              topk: cutlass.Constexpr,
                              has_shared: cutlass.Constexpr):
    """Read valid rows with fresh undefined values for inactive rows."""
    src_rank = undefined_u32()
    src_token = undefined_u32()
    topk_slot = undefined_u32()
    if row_in_block < valid_m:
        if cutlass.const_expr(has_shared):
            src_rank = rank_idx
            src_token = pool_token
            topk_slot = Uint32(topk)
            if not is_shared:
                src_rank, src_token, topk_slot = ld_global_u32x3(
                    base + pool_token * Uint32(3))
        else:
            src_rank, src_token, topk_slot = ld_global_u32x3(
                base + pool_token * Uint32(3))
    return src_rank, src_token, topk_slot


@cute.jit
def _initialize_private_combine_bar(bar: cute.Pointer) -> None:
    """Publish one warp-owned barrier before that warp's first use."""
    if elect_one_sync():
        cute.arch.mbarrier_init(bar, 1)
        cute.arch.mbarrier_init_fence()
    cute.arch.sync_warp()


class GCMoERoleKernel:
    """Keep the role on the Python object so CuTe erases other role paths."""

    def __init__(self, role: int, dispatch_sms: int = 1, compute_sms: int = 2,
                 block_m: int = 16, hidden: int = 256,
                 intermediate: int = 128, num_tokens: int = 16,
                 num_ranks: int = 1, local_experts: int = 1,
                 shared_experts: int = 0, capacity: int = 1920,
                 shared_weight_gran_k: int = 32,
                 finalize_output: bool = False,
                 ring_tokens: int = 1920,
                 sf_ring_tokens: int = 30720,
                 topk: int = 1,
                 activation_clamp: float = math.inf,
                 fast_math: bool = True,
                 has_stats: bool = False,
                 nvlink_timeout_secs: int = DEFAULT_NVLINK_BARRIER_TIMEOUT_SECS,
                 *, role_config, combine_geometry: tuple[int, int, int] | None = None,
                 routed_weight_linger: bool = False,
                 eco_logical_experts: int = 0,
                 eplb_logical_experts: int = 0,
                 eco_fused_plan: bool = False,
                 use_pull_pipeline: bool = False,
                 self_route: bool | None = None,
                 shared_block_m: int | None = None,
                 cta_base: int = 0,
                 skip_initial_griddep_wait: bool = False,
                 eco_local_rep: bool = True,
                 eco_plan_config=None,
                 route_capacity: int = 0):
        shared_block_m = block_m if shared_block_m is None else shared_block_m
        storage_block_m = max(block_m, shared_block_m) if role == 2 else block_m
        if role_config.role != role or role_config.block_m != storage_block_m:
            raise ValueError('kernel role/block M differs from its host configuration')
        math_stages = role_config.num_stages
        if role not in (1, 2, 3):
            raise ValueError('role must be dispatch, compute or finalize')
        if local_experts < 1 or local_experts > 512 or \
                num_ranks * local_experts > 2048 or topk < 1 or \
                topk + bool(shared_experts) > 32:
            raise NotImplementedError('device scheduler requires 1..512 local experts, <=2048 global experts, topk>=1 and topk+shared slot<=32')
        if num_ranks < 1 or num_ranks > MAX_RANKS or not 0 <= num_tokens <= capacity:
            raise NotImplementedError('dispatch routing requires 1..72 ranks within capacity')
        if math_stages < 2 or math_stages > 32:
            raise ValueError('GC math pipeline needs 2..32 TMA stages')
        if not 0 < nvlink_timeout_secs <= 2_147_483_647:
            raise ValueError('NVLink barrier timeout must fit positive INT_MAX seconds')
        self.role = role
        # ECO online split: `topk_idx` holds logical experts, every one of the `num_ranks * local_experts`
        # physical slots serves one logical expert (EcoMeta), single-copy slots go first on every rank and
        # replica slots take the quotas of the plan role (role 4)
        self.eco = eco_logical_experts > 0
        self.eplb = eplb_logical_experts > 0
        self.eplb_logical = eplb_logical_experts
        self.eplb_words = (eplb_logical_experts + (num_ranks * local_experts + 1) // 2) if self.eplb else 0
        # Quota and start rows occupy separate banks for the two call parities.
        self.eco_qbank = 2 * num_ranks * local_experts <= 2048
        self.eco_qbank_slots = (num_ranks * local_experts) if self.eco_qbank else 0
        self.eco_logical = eco_logical_experts
        if self.eco and (eco_logical_experts % 8 or (num_ranks * local_experts) % 8 or
                         eco_logical_experts >= num_ranks * local_experts):
            raise ValueError('ECO needs logical and physical expert counts in multiples of 8, with replicas')
        self.route_experts = eco_logical_experts if self.eco else num_ranks * local_experts
        # Compact hot-head EcoMeta int32 offsets (~4-8 KB contiguous for Role 1 + CTA 15 + Role 3):
        #   [header:16 | canon_pk16:E/2 | phy2log:P | num_fixed:R | fixed_mask:R*EmW |
        #    rank_rep:R+P | copymask:(R<=32?E:2E) | pad4 | lean_table:(R<=32?128:224) | csr_table]
        _p = num_ranks * local_experts
        _em_w = (local_experts + 31) // 32
        _cm_words = eco_logical_experts if num_ranks <= 32 else 2 * eco_logical_experts
        _lean_words = 128 if num_ranks <= 32 else 224
        _max_g = max(0, _p - eco_logical_experts)
        _max_k = min(_max_g, eco_logical_experts) if _max_g > 0 else 1
        _max_u = min(2 * _max_g, _p) if _max_g > 0 else 1
        _csr_words = (
            ((((_max_k + 1) // 2) + 3) & ~3) +
            ((((_max_k + 2) // 2) + 3) & ~3) +
            (((_max_k * (1 if num_ranks <= 32 else 2)) + 3) & ~3) +
            ((_max_u + 3) & ~3) +
            ((((num_ranks + 2) // 2) + 3) & ~3) +
            ((_max_u + 3) & ~3)
        )
        self.eco_em_words = _em_w
        self.eco_canon_pk16_words = 16
        self.eco_phy2log_words = 16 + eco_logical_experts // 2
        self.eco_num_fixed_words = self.eco_phy2log_words + _p
        self.eco_fixed_mask_words = self.eco_num_fixed_words + num_ranks
        self.eco_rank_rep_words = self.eco_fixed_mask_words + num_ranks * _em_w
        self.eco_copymask_words = self.eco_rank_rep_words + num_ranks + _p
        self.eco_lean_words = (self.eco_copymask_words + _cm_words + 3) // 4 * 4
        self.eco_csr_words = self.eco_lean_words + _lean_words
        self.eco_hot_words = self.eco_csr_words + _csr_words
        self.eco_copies_words = self.eco_hot_words
        self.eco_slot_info_words = self.eco_copies_words + eco_logical_experts * 16
        self.eco_repid_words = self.eco_slot_info_words + _p
        self.eco_unit_words = (self.eco_repid_words + eco_logical_experts + 1 + 3) // 4 * 4
        self.route_capacity = route_capacity or capacity
        self.eco_pack3 = eco_count_pack3(self.route_capacity)
        self.eco_count_row_words = eco_count_row_words(eco_logical_experts, self.route_capacity) if self.eco else 4
        self.dispatch_sms = dispatch_sms
        self.compute_sms = compute_sms
        self.cta_base = cta_base
        self.block_m = block_m
        self.shared_block_m = shared_block_m
        self.storage_block_m = storage_block_m
        self.routed_sf_block_m = (block_m + 127) // 128 * 128
        self.shared_sf_block_m = (shared_block_m + 127) // 128 * 128
        tok_bkt = (16 if num_tokens <= 16 else
                   (32 if num_tokens <= 32 else
                    (64 if num_tokens <= 64 else
                     (128 if num_tokens <= 128 else
                      ((num_tokens + 127) // 128) * 128))))
        self.num_tokens = tok_bkt
        self.hidden = hidden
        self.intermediate = intermediate
        # Base grid; only role3 with finalize_output overrides it below.
        self.finalize_sms = (min(compute_sms, SMALL_DECODE_FINALIZE_SMS)
                             if tok_bkt <= 128 else compute_sms)
        self.num_ranks = num_ranks
        self.local_experts = local_experts
        self.topk = topk
        self.has_activation_clamp = not math.isinf(activation_clamp)
        self.activation_clamp = activation_clamp if self.has_activation_clamp else 0.0
        self.fast_math = fast_math
        self.has_stats = has_stats
        self.shared_experts = shared_experts
        self.use_small_tile_path = use_small_tile_path(shared_experts, block_m)
        self.capacity = capacity
        self.finalize_output = finalize_output
        self.shared_weight_gran_k = shared_weight_gran_k
        # Use FIRST for shared weights/SFs with larger decode tiles and
        # at most one routed block per expert on average. Keep BM16 NORMAL.
        self.shared_weight_cache_hint = (
            EVICT_FIRST if shared_block_m >= 32 and
            tok_bkt * topk <= block_m * local_experts
            else EVICT_NORMAL)
        self.math_stages = math_stages
        self.nvlink_timeout_secs = nvlink_timeout_secs
        self.routed_weight_linger = routed_weight_linger
        # Block configuration and the shared C/D storage union.
        self.store_m_l1 = role_config.store_m_l1
        self.store_m_l2 = role_config.store_m_l2
        self.cd_l1_bytes = 2 * 2 * self.store_m_l1 * 64
        self.cd_l2_bytes = 2 * self.store_m_l2 * 128 * 2
        self.cd_bytes = max(self.cd_l1_bytes, self.cd_l2_bytes)
        # float2[kNumEpilogueWarps][STORE_BLOCK_M_L1 / 2].
        self.amax_float_count = 8 * self.store_m_l1
        self.non_epi_registers = 40 if local_experts <= 64 else 72
        self.epi_registers = 208 if local_experts <= 64 else 168
        tile = MixedMmaTile(storage_block_m, hidden, intermediate)
        self.l1_clusters = tile.l1_clusters
        self.l2_clusters = tile.l2_clusters
        self.l1_full_mask = (1 << tile.l1_n_blocks) - 1
        self.tmem_cols = tile.tmem_cols
        self.accum_stages = tile.epilogue_stages
        if self.accum_stages > ACCUM_BARRIER_STAGES:
            raise ValueError('epilogue stages exceed the reserved accumulator barriers')
        self.sf_block_m = role_config.sf_block_m
        self.sfa_tmem_cols = tile.sfa_tmem_cols
        self.dispatch_warps = role_config.routing_warps
        # The double-buffered pull pipeline keeps one token's resolved state
        # live across the next token's remote transfer; grant its warps a
        # deeper register budget.
        dispatch_registers = (64 if role_config.pull_stages == 2 else 48) \
            if local_experts <= 64 else 96
        self.dispatch_registers = dispatch_registers
        role_registers = (
            self.dispatch_warps * 32 * dispatch_registers if role == 1 else
            128 * self.non_epi_registers + 256 * self.epi_registers if role == 2 else
            128 * dispatch_registers + (COMBINE_WARPS * 32) * self.epi_registers)
        if role_registers > 64512:
            raise ValueError('role register allocation exceeds the SM budget')
        self.pull_bytes = role_config.pull_bytes
        self.pull_stages = role_config.pull_stages
        self.pull_chunks = hidden // self.pull_bytes
        self.use_pull_pipeline = use_pull_pipeline
        if role == 3 and finalize_output:
            if combine_geometry is None:
                raise ValueError('finalize requires host combine geometry')
            (self.combine_chunks, self.combine_chunk_bytes,
             self.combine_uint4_per_lane) = combine_geometry
            # Size fused output work independently of the expert-cleanup grid.
            self.finalize_sms = min(
                compute_sms,
                max(SMALL_DECODE_FINALIZE_SMS if tok_bkt <= 128 else
                    min(compute_sms, local_experts + 1),
                    (tok_bkt * self.combine_chunks + (COMBINE_WARPS - 1)) //
                    COMBINE_WARPS))
        self.shared_layout = role_config.shared_layout
        layout = GCBufferLayout(num_ranks, num_ranks * local_experts, capacity, topk,
                                hidden, intermediate, ring_tokens, sf_ring_tokens,
                                shared_experts, eco=self.eco)
        # ECO region of the buffer (`GCBufferLayout.eco_base`, eco layouts only): signals and the count table
        self.eco_base = layout.eco_base if self.eco else 0
        self.eco_counts_bytes = self.eco_base + ECO_SIGNAL_OFFSETS['eco_counts'] if self.eco else 0
        self.eco_recv_count_base = (
            self.eco_base + eco_recv_counts_offset(num_ranks, num_ranks * local_experts, capacity)
            if self.eco else 0)
        self.eco_interleave = self.eco
        self.topk_offset_words = layout.views['topk_idx'].offset // 4
        self.peer_routes_in_offset = layout.views['peer_routes_in'].offset
        self.peer_route_row_bytes = layout.peer_route_row_bytes
        self.peer_route_row_words = self.peer_route_row_bytes // 4
        self.eco_owner_gate = self.eco
        self.eco_light_wait = self.eco
        self.eco_modular_pull = self.eco
        self.eco_r3_eager_tma = bool(self.eco)
        self.eco_fast_r3 = bool(self.eco)
        self.skip_initial_griddep_wait = bool(skip_initial_griddep_wait)
        self.gate_gpuacq = True
        self.input_x_words = layout.views['x'].offset // 4
        self.input_sf_words = layout.views['x_sf'].offset // 4
        self.input_weight_words = layout.views['topk_weights'].offset // 4
        self.l1_x_words = layout.views['l1_acts'].offset // 4
        self.l1_sf_words = layout.views['l1_acts_sf'].offset // 4
        self.l1_weight_words = layout.views['l1_topk_weights'].offset // 4
        self.l2_x_words = layout.views['l2_acts'].offset // 4
        self.l2_sf_words = layout.views['l2_acts_sf'].offset // 4
        self.shared_l2_x_words = layout.views['shared_l2_acts'].offset // 4
        self.shared_l2_sf_words = layout.views['shared_l2_acts_sf'].offset // 4
        self.shared_sf_tokens = ((capacity + 7) // 8) * 128
        self.combine_words = layout.views['combine_tokens'].offset // 4
        self.metadata_words = layout.workspace_offsets['token_src_metadata'] // 4
        self.fused_dispatch = bool(
            not self.eco and
            __import__('os').environ.get('GC_MOE_FUSED_DISPATCH', '1') != '0')
        self.scan_nogs = True
        self.shared_dynamic = False
        self.self_route_waves = (num_ranks + self.dispatch_sms - 1) // self.dispatch_sms
        self.push_fast_bytes = ((16 + ((tok_bkt * topk + 1) // 2) * 4 + 63) // 64) * 64
        self.push_fast_words = self.push_fast_bytes // 4
        self.wave_stage_bytes = max(16, ((self.route_capacity * topk * 2 + 15) // 16) * 16)
        self.wave_stage_words = self.wave_stage_bytes // 4
        self.total_scan_stage_bytes = self.push_fast_bytes + self.self_route_waves * self.wave_stage_bytes
        self.total_scan_stage_words = self.total_scan_stage_bytes // 4
        pull_region_bytes = max(
            self.dispatch_warps * self.pull_stages * self.pull_bytes,
            max(0, self.shared_layout.cd - self.shared_layout.pull))
        _sr_want = (True if self.eco else
                    (self_route if self_route is not None else
                     (os.environ.get('GC_MOE_SELF_ROUTE', '0') == '1')))
        self.self_route = (bool(_sr_want) if role != 1 else
                           (_sr_want and
                            self.self_route_waves <= self.dispatch_warps and
                            self.total_scan_stage_bytes <= pull_region_bytes))
        self.eco_local_rep_idx = bool(
            self.eco and self.self_route and num_ranks <= 64 and eco_local_rep)
        if self.eco_local_rep_idx:
            self.eco_owner_gate = False
        self.eco_rank_major_rep = bool(self.eco and self.eco_local_rep_idx and num_ranks <= 64)
        self.eco_peel_bs = bool(self.eco and self.self_route and not self.eco_rank_major_rep)
        self.eco_dyn_copymask = bool(self.eco_rank_major_rep)
        self.eco_dyn_copymask_words = (
            (self.eco_base + eco_dyn_copymask_offset(num_ranks, num_ranks * local_experts, capacity)) // 4
            if self.eco_dyn_copymask else 0)
        self.eco_r3_owner_gate_guard = bool(
            self.eco_dyn_copymask and self.role == 3 and not eco_local_rep)
        self.eco_plan_warps = ECO_PLAN_WARPS if self.eco_local_rep_idx else ECO_PLAN_WARPS + 1
        self.eco_fused_plan = bool(
            role == 1 and self.eco and self.self_route and
            eco_fused_plan and self.dispatch_sms >= 2 and
            self.dispatch_warps >= self.eco_plan_warps and
            pull_region_bytes >= 69632)
        self.eco_plan_kernel = None
        _plan_smem_cap = 0
        if self.eco_fused_plan:
            if eco_plan_config is None:
                raise ValueError('fused ECO plan requires a planner configuration')
            _plan_smem_cap = align(eco_plan_config.smem_bytes, 1024)
            if _plan_smem_cap > pull_region_bytes:
                raise ValueError('ECO planner scratch exceeds the available dispatch staging')
            self.eco_plan_kernel = EcoPlanKernel(eco_plan_config)
        self.eco_cta15_pull = bool(
            self.eco_fused_plan and
            self.dispatch_warps > self.eco_plan_warps and
            self.eco_plan_warps * self.pull_stages * self.pull_bytes >= _plan_smem_cap)
        self.pull_sms = self.dispatch_sms - 1 if self.eco_fused_plan else self.dispatch_sms
        self.scan_sms = self.dispatch_sms
        self.pull_meta = layout.pull_meta if (
            not self.eco and self.self_route and self.use_pull_pipeline) else 0
        self.pull_meta_w_words = layout.views['pull_meta_w'].offset // 4 if self.pull_meta else 0
        self.pull_meta_sf_words = layout.views['pull_meta_sf'].offset // 4 if self.pull_meta >= 2 else 0
        self.meta_w_rank_words = capacity * topk
        self.meta_sf_rank_words = capacity * (hidden // 128)
        _meta_w_max_bytes = ((capacity * topk * 4 + 15) // 16) * 16
        _meta_sf_max_bytes = ((capacity * (hidden // 128) * 4 + 15) // 16) * 16 if self.pull_meta >= 2 else 0
        _meta_stage_max_bytes = _meta_w_max_bytes + _meta_sf_max_bytes
        self.meta_stage_words = _meta_stage_max_bytes // 4
        if self.pull_meta:
            _meta_smem = self.total_scan_stage_bytes + self.self_route_waves * _meta_stage_max_bytes
            if _meta_smem > pull_region_bytes:
                self.pull_meta = 0
        # Warp-specialized CTA 15 early planner launch: Warps 0..eco_plan_warps-1 enter `eco_plan_in_role1`
        # using `pull[0 .. _plan_smem_cap)` while Warps eco_plan_warps..23 concurrently push/scan CTA 15's
        # peer ranks into `pull[_plan_smem_cap .. _plan_smem_cap + _ws_scan_need_bytes)`.
        _ws_plan_off_bytes = _plan_smem_cap
        _ws_scan_need_bytes = self.total_scan_stage_bytes
        self.eco_ws_plan = bool(
            self.pull_sms >= self.num_ranks and
            self.eco_cta15_pull and self.pull_meta == 0 and
            self.num_tokens * self.topk <= 512 and
            self.dispatch_warps >= max(self.eco_plan_warps + 6,
                                       self.eco_plan_warps + self.self_route_waves) and
            _ws_plan_off_bytes + _ws_scan_need_bytes <= pull_region_bytes)
        self.eco_ws_scan_off_words = _ws_plan_off_bytes // 4
        self.empty_contrib = 2 * (self.l1_clusters + self.l2_clusters)
        self.ring_tokens = layout.ring_tokens
        self.sf_ring_tokens = layout.sf_ring_tokens
        self.ring_blocks = layout.ring_tokens // block_m
        routed_sf_m = self.routed_sf_block_m
        sf_row_max = max((t & ~127) + (t & 31) * 4 + ((t >> 5) & 3)
                         for t in range(block_m))
        sf_even_row_max = max((t & ~127) + (t & 31) * 4 + ((t >> 5) & 3)
                              for t in range(0, block_m, 2))
        last_ring_sf_row = (self.ring_blocks - 1) * routed_sf_m
        l1_sf_local_max = ((hidden // 128 - 1) * self.sf_ring_tokens +
                           last_ring_sf_row + sf_row_max)
        routed_w1_sf_local_max = 4 * (
            (intermediate // 128 - 1) * self.sf_ring_tokens +
            last_ring_sf_row + sf_even_row_max) + 19
        self.wide_l1_sf = (l1_sf_local_max > 0xffffffff or
                           self.l1_sf_words + l1_sf_local_max > 0xffffffff)
        self.wide_routed_w1_sf = routed_w1_sf_local_max > 0xffffffff
        self.wide_shared_w1_sf = False
        if shared_experts > 0:
            sh_even_row_max = max((t & ~127) + (t & 31) * 4 + ((t >> 5) & 3)
                                  for t in range(0, shared_block_m, 2))
            last_shared_sf_row = ((capacity + shared_block_m - 1) // shared_block_m - 1) * self.shared_sf_block_m
            shared_w1_sf_local_max = 4 * (
                (shared_experts * intermediate // 128 - 1) *
                self.shared_sf_tokens + last_shared_sf_row + sh_even_row_max) + 19
            self.wide_shared_w1_sf = shared_w1_sf_local_max > 0xffffffff

    @cute.jit
    def _initialize_shared_storage(self, slab: cute.Pointer,
                                    physical_warp: Uint32, lane: Uint32,
                                    signals: cute.Tensor) -> None:
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()
        if physical_warp == 0:
            if elect_one_sync():
                if cutlass.const_expr(self.role == 1):
                    bulk_zero_shared(
                        slab + self.shared_layout.expert_counts,
                        Uint32(((self.num_ranks * self.local_experts * 4 + 1023) //
                                1024) * 1024))
        elif physical_warp == 1:
            if cutlass.const_expr(self.role == 1):
                bars = cute.recast_ptr(slab + self.shared_layout.dispatch_bars, dtype=Uint64)
                for index in cutlass.range(
                        Int32(lane), Int32(self.dispatch_warps * self.pull_stages),
                        Int32(32), unroll_full=True):
                    cute.arch.mbarrier_init(bars + index, 1)
            cute.arch.mbarrier_init_fence()
        elif physical_warp == 2:
            # CuTe 4.8.1's single-thread-per-CTA docstring is conservative
            # for disjoint barriers; the wrapper does not elect a lane.
            # Each object below has exactly one initializer. Every such
            # lane executes the init fence before the cluster rendezvous
            # publishes initialization to consumers. The constructor's
            # math_stages <= 32 bound keeps all stages within one warp.
            if cutlass.const_expr(self.role == 2):
                cta_rank, _, _ = cute.arch.block_in_cluster_idx()
                data_full = cute.recast_ptr(slab + self.shared_layout.data_full, dtype=Uint64)
                data_empty = cute.recast_ptr(slab + self.shared_layout.data_empty, dtype=Uint64)
                if lane < self.math_stages:
                    if cta_rank == 0:
                        cute.arch.mbarrier_init(data_full + lane, 4)
                    cute.arch.mbarrier_init(data_empty + lane, 1)
                accum_full = cute.recast_ptr(slab + self.shared_layout.accum_full, dtype=Uint64)
                accum_empty = cute.recast_ptr(slab + self.shared_layout.accum_empty, dtype=Uint64)
                if lane < self.accum_stages:
                    cute.arch.mbarrier_init(accum_full + lane, 1)
                    if cta_rank == 0:
                        cute.arch.mbarrier_init(accum_empty + lane, TASK_EMPTY_CONSUMERS)
                full = cute.recast_ptr(slab + self.shared_layout.task_full, dtype=Uint64)
                empty = cute.recast_ptr(slab + self.shared_layout.task_empty, dtype=Uint64)
                if lane < 2:
                    cute.arch.mbarrier_init(full + lane, 1)
                    if cta_rank == 0:
                        cute.arch.mbarrier_init(empty + lane, TASK_EMPTY_CONSUMERS)
            elif cutlass.const_expr(self.role == 3):
                combine = cute.recast_ptr(slab + self.shared_layout.combine_bars, dtype=Uint64)
                if lane < COMBINE_WARPS:
                    cute.arch.mbarrier_init(combine + lane, 1)
            cute.arch.mbarrier_init_fence()
        elif physical_warp == 3:
            if cutlass.const_expr(self.role == 2):
                tptr = cute.recast_ptr(slab + self.shared_layout.tmem_ptr, dtype=Uint32)
                cute.arch.alloc_tmem(self.tmem_cols, tptr, is_two_cta=True)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if cutlass.const_expr(not self.skip_initial_griddep_wait):
            cute.arch.griddepcontrol_wait()

    @cute.jit
    def _shared_cache_hint(self):
        return Uint64(self.shared_weight_cache_hint)









    @cute.jit
    def _eco_slot_total(self, signals: cute.Tensor, rank_idx: Uint32, slot_idx: Uint32,
                        eco_fixed_slots: Uint64, recv_ptr: cute.Pointer,
                        spec_epoch: Uint32 = None) -> Uint32:
        """Finalize's slot total: native receive sum for a single-copy slot, quota for a replica/passive."""
        total = Uint32(0)
        is_fix = False
        if cutlass.const_expr(self.local_experts <= 64):
            is_fix = ((eco_fixed_slots >> Uint64(slot_idx)) & Uint64(1)) != Uint64(0)
        else:
            m_ptr = cute.make_ptr(
                Uint32, eco_fixed_slots + Uint64((slot_idx >> Uint32(5)) * Uint32(4)),
                cute.AddressSpace.gmem)
            is_fix = ((ld_global_nc_u32(m_ptr) >> (slot_idx & Uint32(31))) & Uint32(1)) != Uint32(0)
        if is_fix:
            # volatile: remote atomics update the counter out-of-band; a cached L1 line could go stale
            total = Uint32(ld_volatile_u64(recv_ptr + slot_idx * Uint32(2)))
        else:
            qbank = spec_epoch & Uint32(1)
            total = Uint32(signals[(self.eco_base + ECO_SIGNAL_OFFSETS['eco_quota']) // 4 +
                                   qbank * Uint32(self.eco_qbank_slots) +
                                   rank_idx * Uint32(self.local_experts) + slot_idx])
        return total

    @cute.jit
    def _eco_load_plan(self, signals: cute.Tensor, rank_idx: Uint32, epoch: Uint32,
                       fixed_mask_t: cute.Tensor, expert_counts: cute.Tensor, lane: Uint32,
                       expert_starts: cute.Tensor = None) -> None:
        """ECO: wait for the plan role of this call, then cache non-fixed slots' quotas
        (and, when `expert_starts` is given, their canonical-order starts)."""
        eco_wait_plan(signals.iterator, epoch, self.eco_base, self.eco_light_wait)
        if cutlass.const_expr(self.eco_owner_gate):
            rep_ready = signals.iterator + (self.eco_base + ECO_SIGNAL_OFFSETS['eco_reps_ready']) // 4
            if cutlass.const_expr(self.eco_light_wait):
                warp_light_wait_eq_u32(rep_ready, epoch + Uint32(1))
            else:
                while ld_volatile_u32(rep_ready) != epoch + Uint32(1):
                    pass
                ld_acquire_gpu_u32(rep_ready)
        qbank = epoch & Uint32(1)
        for wave in cutlass.range_constexpr((self.local_experts + 31) // 32):
            slot_idx = Uint32(wave * 32) + lane
            is_fix = ((fixed_mask_t[wave] >> lane) & Uint32(1)) != Uint32(0)
            if (not is_fix) and slot_idx < Uint32(self.local_experts):
                expert_counts[wave] = Uint32(signals[(self.eco_base + ECO_SIGNAL_OFFSETS['eco_quota']) // 4 +
                                                     qbank * Uint32(self.eco_qbank_slots) +
                                                     rank_idx * Uint32(self.local_experts) + slot_idx])
                if expert_starts is not None:
                    expert_starts[wave] = Uint32(
                        signals[(self.eco_base + ECO_SIGNAL_OFFSETS['eco_quota_start']) // 4 +
                                qbank * Uint32(self.eco_qbank_slots) +
                                rank_idx * Uint32(self.local_experts) + slot_idx])
        cute.arch.sync_warp()

    @cute.jit
    def _pull_drain(self, signals: cute.Tensor, warp_pull: cute.Pointer,
                    warp_bar: cute.Pointer, pull_phase: Uint32, pull_phase2: Uint32,
                    pend: Uint32, pend_issued: Uint32, pend_par: Uint32,
                    pend_tidx: Uint32, pend_pull: Uint32, pend_pool: Uint32,
                    pend_ring: Uint32, pend_src_rank: Uint32, pend_src_base: Uint64,
                    pend_src_token: Uint32, pend_topk_slot: Uint32,
                    pend_full_inc: Uint32, pend_empty: Uint32,
                    eco_fixed_tokens: Uint32, lane: Uint32):
        """Drain one in-flight whole-chunk pull: remote SF/weight fetch + L1
        stores, barrier wait, S2G store, metadata publish and the M-block
        progress release. A deferred pull (ring slot still occupied) does its
        empty-wait and issues serially here instead."""
        if pend != Uint32(0):
            if cutlass.const_expr(self.pull_meta == 2):
                # Staged: every peer's live SF table sits in this rank's own
                # buffer (the self-route wave bulk-copied it before the rank
                # barrier), so the row read is local and contiguous.
                sf_ptr = signals.iterator + Uint32(self.pull_meta_sf_words) + \
                    pend_src_rank * Uint32(self.meta_sf_rank_words) + \
                    pend_src_token * Uint32(self.hidden // 128)
            else:
                sf_ptr = cute.make_ptr(
                    Uint32, pend_src_base + Uint64(self.input_sf_words * 4) +
                    Uint64(pend_src_token) * Uint64(self.hidden // 128 * 4),
                    cute.AddressSpace.gmem)
            token_topk = pend_src_token * Uint32(self.topk) + pend_topk_slot
            if cutlass.const_expr(1 <= self.pull_meta <= 2):
                weight = (signals.iterator + Uint32(self.pull_meta_w_words) +
                          pend_src_rank * Uint32(self.meta_w_rank_words) +
                          token_topk)[0]
            else:
                remote_weight = cute.make_ptr(
                    Uint32, pend_src_base + Uint64(self.input_weight_words * 4) +
                    Uint64(token_topk) * Uint64(4), cute.AddressSpace.gmem)
                weight = remote_weight[0]
            sf_row = pend_ring * ((self.block_m + 127) // 128 * 128) + \
                ((pend_pull % self.block_m) & ~127) + \
                ((pend_pull % self.block_m) & 31) * 4 + \
                (((pend_pull % self.block_m) >> 5) & 3)
            if pend_issued == Uint32(0):
                empty_ptr = signals.iterator + \
                    SIGNAL_OFFSETS['l1_empty_count'] // 4 + pend_ring
                while ld_acquire_gpu_u32(empty_ptr) < pend_empty:
                    pass
            if cutlass.const_expr((self.hidden // 128) % 4 == 0):
                sf_vectors = self.hidden // 512
                for q_round in cutlass.range(
                        (sf_vectors + 31) // 32, unroll_full=True):
                    q = q_round * 32 + lane
                    if q < sf_vectors:
                        values = ld_global_u32x4(sf_ptr + q * Uint32(4))
                        for component in cutlass.range_constexpr(4):
                            sf_col = q * 4 + component
                            if cutlass.const_expr(self.wide_l1_sf):
                                l1_sf_bytes = cute.recast_ptr(
                                    signals.iterator, dtype=Uint8) + \
                                    Uint64(self.l1_sf_words) * Uint64(4)
                                sf_word = Uint64(sf_col) * \
                                    Uint64(self.sf_ring_tokens) + Uint64(sf_row)
                                cute.recast_ptr(
                                    l1_sf_bytes + sf_word * Uint64(4),
                                    dtype=Uint32)[0] = values[component]
                            else:
                                signals[self.l1_sf_words +
                                        sf_col * self.sf_ring_tokens + sf_row] = \
                                    values[component]
            else:
                for sf_round in cutlass.range(
                        (self.hidden // 128 + 31) // 32, unroll_full=True):
                    sf_col = sf_round * 32 + lane
                    if sf_col < self.hidden // 128:
                        remote_word = sf_ptr + sf_col
                        if cutlass.const_expr(self.wide_l1_sf):
                            l1_sf_bytes = cute.recast_ptr(
                                signals.iterator, dtype=Uint8) + \
                                Uint64(self.l1_sf_words) * Uint64(4)
                            sf_word = Uint64(sf_col) * \
                                Uint64(self.sf_ring_tokens) + Uint64(sf_row)
                            cute.recast_ptr(
                                l1_sf_bytes + sf_word * Uint64(4),
                                dtype=Uint32)[0] = remote_word[0]
                        else:
                            signals[self.l1_sf_words +
                                    sf_col * self.sf_ring_tokens + sf_row] = \
                                remote_word[0]
            cute.arch.sync_warp()
            if elect_one_sync():
                warp_pull_p = warp_pull + pend_par * Uint32(self.pull_bytes // 4)
                warp_bar_p = warp_bar + pend_par
                if pend_issued == Uint32(0):
                    bulk_g2s_1d(
                        warp_pull_p,
                        cute.make_ptr(
                            Uint32, pend_src_base +
                            Uint64(self.input_x_words * 4) +
                            Uint64(pend_src_token) * Uint64(self.hidden),
                            cute.AddressSpace.gmem, assumed_align=16),
                        Uint32(self.pull_bytes), warp_bar_p)
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        warp_bar_p, self.pull_bytes)
                if pend_par == Uint32(0):
                    cute.arch.mbarrier_wait(warp_bar_p, pull_phase)
                    pull_phase ^= Uint32(1)
                else:
                    cute.arch.mbarrier_wait(warp_bar_p, pull_phase2)
                    pull_phase2 ^= Uint32(1)
                dst_x = cute.recast_ptr(
                    cute.recast_ptr(signals.iterator, dtype=Uint8) +
                    Uint64(self.l1_x_words) * Uint64(4) +
                    Uint64(pend_pool % self.ring_tokens) * Uint64(self.hidden),
                    dtype=Uint32)
                bulk_s2g_1d(dst_x, warp_pull_p, Uint32(self.pull_bytes))
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0)
                signals[self.l1_weight_words +
                        pend_pool % self.ring_tokens] = weight
                signals[self.metadata_words + pend_pool * 3] = pend_src_rank
                signals[self.metadata_words + pend_pool * 3 + 1] = pend_src_token
                signals[self.metadata_words + pend_pool * 3 + 2] = pend_topk_slot
                red_release_gpu_add_u32(
                    signals.iterator + SIGNAL_OFFSETS['l1_full_count'] // 4 +
                    pend_ring, Uint32(pend_full_inc))
            cute.arch.sync_warp()
        return pull_phase, pull_phase2

    @cute.jit
    def _pull_pipeline(self, signals: cute.Tensor, peer_ptrs: cute.Tensor,
                       source_idx: cute.Tensor, tensor_maps: cute.Tensor,
                       pull: cute.Pointer, pull_bar: cute.Pointer,
                       rank_idx: Uint32, lane: Uint32, gen: Uint32,
                       physical_warp: Int32, token_idx: Uint32,
                       current_expert: Int32, expert_start: Uint32,
                       expert_end: Uint32, pool_block_offset: Uint32,
                       stored_rank_count: cute.Tensor, expert_counts: cute.Tensor,
                       expert_starts: cute.Tensor, eco_canons: cute.Tensor,
                       eco_fixed_tokens: Uint32, eco_fixed_m_blocks: Uint32,
                       fixed_mask_t: cute.Tensor, eco_n_rep: Uint32,
                       eco_epoch: Uint32, eco_plan_loaded: Uint32) -> None:
        """Pipelined pull: each iteration resolves the next token and issues
        its remote load into the idle staging buffer before draining the
        in-flight one, so the remote flight hides resolution + SF work."""
        rank_waves = (self.num_ranks + 31) // 32
        cached_rank_expert = Int32(-1)
        cur_expert = Uint32(0)
        eco_peel_start = Uint32(0)
        eco_canon_rank = rank_idx
        eco_canon_slot = Uint32(0)
        pull_phase = Uint32(0)
        pull_phase2 = Uint32(0)
        parity = Uint32(0)
        pend = Uint32(0)
        pend_issued = Uint32(0)
        pend_par = Uint32(0)
        pend_tidx = Uint32(0)
        pend_pull = Uint32(0)
        pend_pool = Uint32(0)
        pend_ring = Uint32(0)
        pend_src_rank = Uint32(0)
        pend_src_base = Uint64(0)
        pend_src_token = Uint32(0)
        pend_topk_slot = Uint32(0)
        pend_full_inc = Uint32(0)
        pend_empty = Uint32(0)
        pc_off = Uint32(0)
        pc_res = Uint32(0)
        pc_abs = Uint32(0)
        rep_pfx0 = Uint32(0)
        rep_tot0 = Uint32(0)
        rep_pfx1 = Uint32(0)
        pull_words = self.pull_bytes // 4
        warp_pull = pull + Uint32(physical_warp * 2) * Uint32(pull_words)
        warp_bar = pull_bar + Uint32(physical_warp * 2)
        eco_idx_ptr = source_idx.iterator
        il_early = Uint32(0)
        il_tok = Uint32(0)
        il_exp = Int32(0)
        il_es = Uint32(0)
        il_ee = Uint32(0)
        il_pbo = Uint32(0)
        token_stride = Uint32(self.pull_sms * self.dispatch_warps)
        for eco_phase in cutlass.range_constexpr((3 if self.eco_interleave else 2) if self.eco else 1):
            phase_bound = Int32(self.local_experts)
            if cutlass.const_expr(self.eco and eco_phase == 2):
                current_expert = Int32(self.local_experts)
                if il_early != Uint32(0):
                    token_idx = il_tok
                    current_expert = il_exp
                    expert_start = il_es
                    expert_end = il_ee
                    pool_block_offset = il_pbo
                cached_rank_expert = Int32(-1)
            if cutlass.const_expr(self.eco and eco_phase == 1):
                if cutlass.const_expr(self.eco_interleave):
                    if il_early != Uint32(0):
                        token_idx = token_idx + (eco_fixed_tokens - token_idx + token_stride - Uint32(1)) // \
                            token_stride * token_stride
                if eco_plan_loaded == Uint32(0) and eco_n_rep > Uint32(0):
                    self._eco_load_plan(signals, rank_idx, eco_epoch,
                                        fixed_mask_t, expert_counts, lane,
                                        expert_starts)
                    eco_plan_loaded = Uint32(1)
                current_expert = Int32(-1)
                expert_start = eco_fixed_tokens
                expert_end = eco_fixed_tokens
                pool_block_offset = eco_fixed_m_blocks
                cached_rank_expert = Int32(-1)
                if eco_n_rep > Uint32(0):
                    current_expert, expert_start, expert_end, pool_block_offset = \
                        advance_expert(
                            expert_counts, token_idx, current_expert,
                            expert_start, expert_end, pool_block_offset, lane,
                            self.local_experts, self.block_m,
                            True, fixed_mask_t, Uint32(0))
                else:
                    current_expert = Int32(self.local_experts)
            while current_expert < phase_bound:
                if cached_rank_expert != current_expert:
                    cached_rank_expert = current_expert
                    cur_expert = Uint32(current_expert)
                    pc_off = pc_res = pc_abs = Uint32(0)
                    if cutlass.const_expr(self.eco):
                        eco_peel_start = Uint32(0)
                        eco_canon_rank = rank_idx
                        eco_canon_slot = Uint32(current_expert)
                        if cutlass.const_expr(eco_phase == 1):
                            eco_peel_start = cached_num_tokens(
                                expert_starts, current_expert, lane,
                                self.local_experts)
                            if cutlass.const_expr(not self.eco_local_rep_idx):
                                _pk = cached_num_tokens(
                                    eco_canons, current_expert, lane,
                                    self.local_experts)
                                _gs = _pk & Uint32(0xffff)
                                eco_canon_rank = _gs // Uint32(self.local_experts)
                                eco_canon_slot = _gs % Uint32(self.local_experts)
                                eco_idx_ptr = cute.make_ptr(
                                    Uint32,
                                    mapped_peer_base(peer_ptrs, eco_canon_rank,
                                                     self.num_ranks) +
                                    Uint64(SIGNAL_OFFSETS['size']) +
                                    Uint64(eco_canon_slot) *
                                    Uint64(self.num_ranks * self.capacity * 4),
                                    cute.AddressSpace.gmem)
                    for wave in cutlass.range_constexpr(rank_waves):
                        source_rank = Uint32(wave * 32) + lane
                        stored_rank_count[wave] = Uint32(0)
                        if source_rank < Uint32(self.num_ranks):
                            if cutlass.const_expr(self.eco and eco_phase == 1):
                                eco_ptr = signals.iterator + \
                                    self.eco_recv_count_base // 4 + \
                                    gen * Uint32(self.num_ranks * self.local_experts) + \
                                    Uint32(current_expert) * Uint32(self.num_ranks) + source_rank
                                stored_rank_count[wave] = ld_global_u32(eco_ptr)
                            else:
                                count_ptr = signals.iterator + \
                                    SIGNAL_OFFSETS['expert_recv_count'] // 4 + \
                                    gen * Uint32(self.num_ranks *
                                                 self.local_experts * 2) + \
                                    (source_rank * Uint32(self.local_experts) +
                                     cur_expert) * Uint32(2)
                                stored_rank_count[wave] = Uint32(
                                    ld_global_u64(count_ptr))
                    if cutlass.const_expr(self.eco_rank_major_rep and eco_phase == 1):
                        rep_pfx0 = warp_inclusive_sum(stored_rank_count[0], lane)
                        if cutlass.const_expr(self.num_ranks > 32):
                            rep_tot0 = cute.arch.shuffle_sync(rep_pfx0, Uint32(31))
                            rep_pfx1 = rep_tot0 + warp_inclusive_sum(stored_rank_count[1], lane)
                    pf_slot = cur_expert
                    if cutlass.const_expr(self.eco and eco_phase == 1 and not self.eco_local_rep_idx):
                        pf_slot = Uint32(self.local_experts)
                        if eco_canon_rank == rank_idx:
                            pf_slot = eco_canon_slot
                    for wave in cutlass.range_constexpr(rank_waves):
                        pf_src = Uint32(wave * 32) + lane
                        if pf_src < Uint32(self.num_ranks) and \
                                pf_slot < Uint32(self.local_experts):
                            idx_row = (pf_slot *
                                       Uint32(self.num_ranks) + pf_src) * \
                                Uint32(self.capacity)
                            prefetch_global_l2(source_idx.iterator + idx_row)
                            prefetch_global_l2(source_idx.iterator +
                                               idx_row + Uint32(32))
                received = expert_end - expert_start
                pull_token = token_idx - expert_start
                pool_block = pool_block_offset + pull_token // self.block_m
                pool_token = pool_block * Uint32(self.block_m) + \
                    pull_token % Uint32(self.block_m)
                ring_block = pool_block % self.ring_blocks
                generation = pool_block // self.ring_blocks

                peel_abs = Uint32(pull_token) + eco_peel_start
                peel_offset = pc_off
                peel_slot = pc_res + (peel_abs - pc_abs)
                selected = False
                src_rank = Uint32(0)
                src_slot = Uint32(0)
                if cutlass.const_expr(self.eco_rank_major_rep and eco_phase == 1):
                    if cutlass.const_expr(self.num_ranks <= 32):
                        _pm = Uint32(cute.arch.vote_ballot_sync(rep_pfx0 > peel_abs))
                        src_rank = warp_first_set_bit(_pm)
                        _prev_pfx = cute.arch.shuffle_sync(rep_pfx0 - stored_rank_count[0], src_rank)
                        src_slot = peel_abs - _prev_pfx
                    else:
                        if peel_abs < rep_tot0:
                            _pm = Uint32(cute.arch.vote_ballot_sync(rep_pfx0 > peel_abs))
                            src_rank = warp_first_set_bit(_pm)
                            _prev_pfx = cute.arch.shuffle_sync(rep_pfx0 - stored_rank_count[0], src_rank)
                            src_slot = peel_abs - _prev_pfx
                        else:
                            _pm = Uint32(cute.arch.vote_ballot_sync(rep_pfx1 > peel_abs))
                            _r1 = warp_first_set_bit(_pm)
                            src_rank = Uint32(32) + _r1
                            _prev_pfx = cute.arch.shuffle_sync(rep_pfx1 - stored_rank_count[1], _r1)
                            src_slot = peel_abs - _prev_pfx
                    selected = True
                while not selected:
                    lane_active = Uint32(0)
                    lane_minimum = Uint32(0xffffffff)
                    for wave in cutlass.range_constexpr(rank_waves):
                        count = stored_rank_count[wave] - min(stored_rank_count[wave],
                                                              peel_offset)
                        lane_active += Uint32(1) if count > Uint32(0) else Uint32(0)
                        if count > Uint32(0):
                            lane_minimum = min(lane_minimum, count)
                    active = cute.arch.warp_redux_sync(lane_active, 'add')
                    minimum = cute.arch.warp_redux_sync(lane_minimum, 'min')
                    round_tokens = active * minimum
                    if peel_slot < round_tokens:
                        position = peel_slot % active
                        seen = Uint32(0)
                        for wave in cutlass.range_constexpr(rank_waves):
                            mask = Uint32(cute.arch.vote_ballot_sync(
                                stored_rank_count[wave] > peel_offset))
                            wave_active = Uint32(cute.arch.popc(mask))
                            if position >= seen and position < seen + wave_active:
                                src_rank = Uint32(wave * 32) + warp_nth_set_bit(
                                    mask, position - seen + Uint32(1))
                            seen += wave_active
                        src_slot = peel_offset + peel_slot // active
                        selected = True
                    else:
                        peel_slot -= round_tokens
                        peel_offset += minimum
                pc_off = peel_offset
                pc_res = peel_slot
                pc_abs = peel_abs
                if cutlass.const_expr(self.eco and eco_phase == 1 and not self.eco_local_rep_idx):
                    token_topk = Uint32(eco_idx_ptr[
                        Uint32(src_rank) * Uint32(self.capacity) + src_slot])
                else:
                    token_topk = source_idx[(cur_expert *
                                             Uint32(self.num_ranks) +
                                             src_rank) * Uint32(self.capacity) +
                                            src_slot]
                src_token = token_topk // Uint32(self.topk)
                topk_slot = token_topk % Uint32(self.topk)
                is_last_token = token_idx == expert_end - Uint32(1)
                full_increment = Uint32(self.block_m) - (pull_token % self.block_m) \
                    if is_last_token else Uint32(1)
                src_base = mapped_peer_base(peer_ptrs, src_rank, self.num_ranks)
                src_x = cute.make_ptr(
                    Uint32, src_base + Uint64(self.input_x_words * 4) +
                    Uint64(src_token) * Uint64(self.hidden),
                    cute.AddressSpace.gmem, assumed_align=16)
                empty_target = Uint32(0)
                if generation > Uint32(0):
                    empty_target = generation * Uint32(2 * self.intermediate // 128)
                this_issued = Uint32(0)
                if empty_target == Uint32(0):
                    if elect_one_sync():
                        bulk_g2s_1d(warp_pull + parity * Uint32(pull_words), src_x,
                                     Uint32(self.pull_bytes), warp_bar + parity)
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            warp_bar + parity, self.pull_bytes)
                    this_issued = Uint32(1)
                cute.arch.sync_warp()
                pull_phase, pull_phase2 = self._pull_drain(
                    signals, warp_pull, warp_bar, pull_phase, pull_phase2,
                    pend, pend_issued, pend_par, pend_tidx, pend_pull, pend_pool,
                    pend_ring, pend_src_rank, pend_src_base, pend_src_token,
                    pend_topk_slot, pend_full_inc, pend_empty, eco_fixed_tokens,
                    lane)
                pend = Uint32(1)
                pend_issued = this_issued
                pend_par = parity
                pend_tidx = token_idx
                pend_pull = pull_token
                pend_pool = pool_token
                pend_ring = ring_block
                pend_src_rank = src_rank
                pend_src_base = src_base
                pend_src_token = src_token
                pend_topk_slot = topk_slot
                pend_full_inc = full_increment
                pend_empty = empty_target
                parity ^= Uint32(1)
                token_idx += token_stride
                current_expert, expert_start, expert_end, pool_block_offset = \
                    advance_expert(
                        expert_counts, token_idx, current_expert,
                        expert_start, expert_end, pool_block_offset,
                        lane, self.local_experts, self.block_m,
                        self.eco, fixed_mask_t,
                        Uint32(0) if (self.eco and eco_phase == 1) else Uint32(1))
                if cutlass.const_expr(self.eco_interleave and eco_phase == 0):
                    if current_expert < phase_bound and eco_n_rep > Uint32(0):
                        plan_ready = signals.iterator + (self.eco_base + ECO_SIGNAL_OFFSETS['eco_plan_ready']) // 4
                        if ld_acquire_gpu_u32(plan_ready) == eco_epoch + Uint32(1):
                            pool_blocks = ld_global_u32(signals.iterator + SIGNAL_OFFSETS['routed_pool_blocks'] // 4)
                            if pool_blocks <= Uint32(self.ring_blocks):
                                il_early = Uint32(1)
                                il_tok = token_idx
                                il_exp = current_expert
                                il_es = expert_start
                                il_ee = expert_end
                                il_pbo = pool_block_offset
                                current_expert = Int32(self.local_experts)
        pull_phase, pull_phase2 = self._pull_drain(
            signals, warp_pull, warp_bar, pull_phase, pull_phase2,
            pend, pend_issued, pend_par, pend_tidx, pend_pull, pend_pool,
            pend_ring, pend_src_rank, pend_src_base, pend_src_token,
            pend_topk_slot, pend_full_inc, pend_empty, eco_fixed_tokens, lane)

    @cute.jit
    def _role3_dispatch(self, signals: cute.Tensor, peer_ptrs: cute.Tensor,
                        rank_idx: Uint32, tid: Uint32, lane: Uint32,
                        block: Uint32, recv_ptr: cute.Pointer, stats: cute.Tensor,
                        ready_epoch: Uint64, eco_fixed_slots: Uint64 = None,
                        tensor_maps: cute.Tensor = None) -> None:
        if block == 0 and tid < self.num_ranks:
            dst = cute.make_ptr(
                Uint64, mapped_peer_base(peer_ptrs, Uint32(tid), self.num_ranks) +
                Uint64(SIGNAL_OFFSETS['combine_ready_grid_idx']) +
                Uint64(rank_idx * 8), cute.AddressSpace.gmem,
                assumed_align=8)
            st_release_sys_u64(dst, ready_epoch)
        gen = Uint32(ready_epoch - Uint64(1)) & Uint32(1)
        recv_ptr = recv_ptr + gen * Uint32(self.local_experts * 2)
        pool_blocks = Uint32(signals[SIGNAL_OFFSETS['routed_pool_blocks'] // 4])
        if cutlass.const_expr(self.eco and not self.eco_fast_r3):
            eco_lane_blocks = Uint32(0)
            for eco_wave in cutlass.range_constexpr((self.local_experts + 31) // 32):
                eco_slot = Uint32(eco_wave * 32) + lane
                if eco_slot < Uint32(self.local_experts):
                    eco_lane_blocks += (self._eco_slot_total(
                        signals, rank_idx, eco_slot, eco_fixed_slots, recv_ptr,
                        Uint32(ready_epoch - Uint64(1))) + Uint32(self.block_m - 1)) // Uint32(self.block_m)
            pool_blocks = cute.arch.warp_redux_sync(eco_lane_blocks, 'add')
        if block == Uint32(0) and tid == Uint32(0):
            red_gpu_add_u32(
                signals.iterator + SIGNAL_OFFSETS['recv_parity'] // 4,
                Uint32(1))
        warpgroup_reg_dealloc(48 if self.local_experts <= 64 else 96)

        if block == 0:
            send_off = SIGNAL_OFFSETS['expert_send_count'] // 4
            for expert_iter in cutlass.range(
                    Uint32(tid), Uint32(self.num_ranks * self.local_experts),
                    128, unroll_full=True):
                expert_idx = Uint32(expert_iter)
                st_global_u64(signals.iterator + send_off + expert_idx * Uint32(2),
                              Uint64(0))
            if tid // Uint32(32) == Uint32(0):
                if elect_one_sync():
                    for locality in cutlass.range(2, unroll_full=True):
                        signals[SIGNAL_OFFSETS['l1_task_count'] // 4 + locality] = Uint32(0)
                        signals[SIGNAL_OFFSETS['l2_task_count'] // 4 + locality] = Uint32(0)
                        signals[SIGNAL_OFFSETS['shared_l1_task_count'] // 4 + locality] = Uint32(0)
                        signals[SIGNAL_OFFSETS['shared_l2_task_count'] // 4 + locality] = Uint32(0)
            cute.arch.sync_warp()
            shared_block = Uint32(tid)
            while shared_block < Uint32((self.capacity + 7) // 8):
                signals[SIGNAL_OFFSETS['shared_l2_full_count'] // 4 +
                        shared_block] = Uint32(0)
                shared_block += Uint32(128)
            cute.arch.sync_warp()
        if cutlass.const_expr(self.has_stats):
            local_expert = block * Uint32(128) + tid
            while local_expert < Uint32(self.local_experts):
                received = Uint32(ld_global_u64(recv_ptr + local_expert * Uint32(2)))
                if cutlass.const_expr(self.eco):
                    received = self._eco_slot_total(signals, rank_idx, local_expert, eco_fixed_slots,
                                                    recv_ptr, Uint32(ready_epoch - Uint64(1)))
                red_gpu_add_s32(stats.iterator + local_expert, Int32(received))
                local_expert += Uint32(self.finalize_sms * 128)

        ring_block = block * Uint32(128) + tid
        while ring_block < min(pool_blocks, Uint32(self.ring_blocks)):
            signals[SIGNAL_OFFSETS['l1_full_count'] // 4 + ring_block] = Uint32(0)
            signals[SIGNAL_OFFSETS['l1_empty_count'] // 4 + ring_block] = Uint32(0)
            st_global_u64(
                signals.iterator + SIGNAL_OFFSETS['l2_full_mask'] // 4 +
                ring_block * Uint32(2), Uint64(0))
            signals[SIGNAL_OFFSETS['l2_empty_count'] // 4 + ring_block] = Uint32(0)
            ring_block += Uint32(self.finalize_sms * 128)
        if cutlass.const_expr(self.self_route):
            clr_src = block * Uint32(4) + Uint32(tid // 32)
            while clr_src < Uint32(self.num_ranks):
                if clr_src != rank_idx:
                    clr_row = signals.iterator + Uint32(self.peer_routes_in_offset // 4) + \
                        (gen * Uint32(self.num_ranks) + clr_src) * Uint32(self.peer_route_row_words)
                    clr_hdr = ld_global_u32(clr_row)
                    if clr_hdr != Uint32(0):
                        clr_tok = clr_hdr & Uint32(0x00ffffff)
                        clr_pairs = (clr_tok * Uint32(self.topk) + Uint32(1)) // Uint32(2)
                        clr_nvec4 = Uint32(1) + (clr_pairs + Uint32(3)) // Uint32(4)
                        clr_v = lane
                        while clr_v < clr_nvec4:
                            st_global_u32x4(
                                cute.make_ptr(
                                    Uint32,
                                    (clr_row + clr_v * Uint32(4)).toint(),
                                    cute.AddressSpace.gmem, assumed_align=16),
                                Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                            clr_v += Uint32(32)
                clr_src += Uint32(self.finalize_sms * 4)

        if cutlass.const_expr(self.eco_r3_owner_gate_guard):
            if block == Uint32(0) and tid // Uint32(32) == Uint32(1):
                cr_lo = Uint32(0)
                cr_hi = Uint32(0)
                for _cw in cutlass.range_constexpr((self.local_experts + 31) // 32):
                    _cs = Uint32(_cw * 32) + lane
                    if _cs < Uint32(self.local_experts):
                        _ce = ld_global_nc_u32(
                            tensor_maps.iterator + Uint32(self.eco_phy2log_words) +
                            rank_idx * Uint32(self.local_experts) + _cs)
                        _pkw = ld_global_nc_u32(
                            tensor_maps.iterator + Uint32(self.eco_canon_pk16_words) + (_ce >> Uint32(1)))
                        _pk16 = (_pkw >> ((_ce & Uint32(1)) * Uint32(16))) & Uint32(0xffff)
                        _is_canon = ((_pk16 & Uint32(0x8000)) != Uint32(0)) and (
                            (_pk16 & Uint32(0x7fff)) == rank_idx * Uint32(self.local_experts) + _cs)
                        if cutlass.const_expr(self.num_ranks <= 32):
                            if _is_canon:
                                cr_lo |= ld_global_nc_u32(
                                    tensor_maps.iterator + Uint32(self.eco_copymask_words) + _ce)
                        else:
                            if _is_canon:
                                cr_lo |= ld_global_nc_u32(
                                    tensor_maps.iterator + Uint32(self.eco_copymask_words) + _ce * Uint32(2))
                                cr_hi |= ld_global_nc_u32(
                                    tensor_maps.iterator + Uint32(self.eco_copymask_words) + _ce * Uint32(2) + Uint32(1))
                need_cr_lo = cute.arch.warp_redux_sync(cr_lo, 'or')
                need_cr_hi = Uint32(0)
                if cutlass.const_expr(self.num_ranks <= 32):
                    need_cr_lo &= ~(Uint32(1) << rank_idx)
                else:
                    need_cr_hi = cute.arch.warp_redux_sync(cr_hi, 'or')
                    if rank_idx < Uint32(32):
                        need_cr_lo &= ~(Uint32(1) << rank_idx)
                    else:
                        need_cr_hi &= ~(Uint32(1) << (rank_idx - Uint32(32)))
                if need_cr_lo != Uint32(0) or (need_cr_hi != Uint32(0) if self.num_ranks > 32 else False):
                    cr_ready = signals.iterator + SIGNAL_OFFSETS['combine_ready_grid_idx'] // 4
                    cr_seen_lo = Uint32(0)
                    cr_seen_hi = Uint32(0)
                    cr_start = read_clock64()
                    while ((need_cr_lo & ~cr_seen_lo) != Uint32(0)) or (
                            (need_cr_hi & ~cr_seen_hi) != Uint32(0) if self.num_ranks > 32 else False):
                        if (need_cr_lo & ~cr_seen_lo) != Uint32(0):
                            _co = False
                            if (((need_cr_lo & ~cr_seen_lo) >> lane) & Uint32(1)) != Uint32(0) and lane < Uint32(self.num_ranks):
                                _co = ld_acquire_sys_u64(cr_ready + lane * Uint32(2)) >= ready_epoch
                            cr_seen_lo |= Uint32(cute.arch.vote_ballot_sync(_co))
                        if cutlass.const_expr(self.num_ranks > 32):
                            if (need_cr_hi & ~cr_seen_hi) != Uint32(0):
                                _coh = False
                                if (((need_cr_hi & ~cr_seen_hi) >> lane) & Uint32(1)) != Uint32(0) and (lane + Uint32(32)) < Uint32(self.num_ranks):
                                    _coh = ld_acquire_sys_u64(cr_ready + (lane + Uint32(32)) * Uint32(2)) >= ready_epoch
                                cr_seen_hi |= Uint32(cute.arch.vote_ballot_sync(_coh))
                        if Uint64(read_clock64() - cr_start) >= Uint64(60 * 2000000000):
                            if lane == Uint32(0):
                                cute.printf('GC eco canon-reader timeout rank={} need_lo={} seen_lo={}',
                                            rank_idx, need_cr_lo, cr_seen_lo)
                            device_trap()

    @cute.jit
    def _role3_combine(self, signals: cute.Tensor, rank_idx: Uint32,
                       num_tokens: Uint32, y_out: cute.Tensor,
                       block, physical_warp, lane,
                       combine_smem: cute.Pointer,
                       combine_bars: cute.Pointer, ready_epoch: Uint64,
                       tensor_maps: cute.Tensor = None) -> None:
        combine_chunks = self.combine_chunks
        chunk_bytes = self.combine_chunk_bytes
        u4_per_lane = self.combine_uint4_per_lane
        warpgroup_reg_alloc(self.epi_registers)
        epi_warp = Uint32(physical_warp - 4)
        ready = signals.iterator + SIGNAL_OFFSETS['combine_ready_grid_idx'] // 4
        if cutlass.const_expr(not self.finalize_output):
            peer = epi_warp
            while peer < Uint32(self.num_ranks):
                wait_sys_u64_eq(ready + peer * 2, ready_epoch, rank_idx, peer)
                peer += Uint32(COMBINE_WARPS)
            sync_aligned(COMBINE_WARPS * 32, 2)
        if cutlass.const_expr(self.finalize_output):
            combine = cute.recast_ptr(
                signals.iterator, dtype=Uint8) + \
                Uint64(self.combine_words) * Uint64(4)
            output = cute.recast_ptr(y_out.iterator, dtype=Uint8)
            routes = cute.recast_ptr(
                signals.iterator + self.topk_offset_words, dtype=Uint64)
            combine_slots = self.topk + (1 if self.shared_experts > 0 else 0)
            slot_of = ([self.topk] if self.shared_experts > 0 else []) + \
                list(range(self.topk))
            store_smem = combine_smem + Uint32(epi_warp * chunk_bytes)
            store_words = cute.recast_ptr(store_smem, dtype=Uint32)
            bar = combine_bars + epi_warp
            phase = Uint32(0)
            token_chunk = epi_warp * Uint32(self.finalize_sms) + block
            if cutlass.const_expr(self.shared_experts > 0):
                if token_chunk < num_tokens * Uint32(combine_chunks):
                    _initialize_private_combine_bar(bar)
            ready_cache = Uint32(0)
            ready_cache_hi = Uint32(0)
            dyn_cm_base = Uint32(0)
            if cutlass.const_expr(self.eco_dyn_copymask):
                dyn_gen = Uint32(ready_epoch - Uint64(1)) & Uint32(1)
                dyn_stride = Uint32(self.eco_logical * (2 if self.num_ranks > 32 else 1))
                dyn_cm_base = Uint32(self.eco_dyn_copymask_words) + dyn_gen * dyn_stride
            while token_chunk < num_tokens * Uint32(combine_chunks):
                token = token_chunk // Uint32(combine_chunks)
                chunk = token_chunk % Uint32(combine_chunks)
                chunk_offset = chunk * Uint32(chunk_bytes)
                mask = Uint32(0)
                if cutlass.const_expr(self.eco_r3_eager_tma):
                    lane_valid = False
                    peer_mask = Uint32(0)
                    peer_mask_hi = Uint32(0)
                    if lane < self.topk:
                        routed_expert = routes[token * Uint32(self.topk) + lane]
                        lane_valid = routed_expert < Uint64(self.eco_logical if self.eco else self.num_ranks * self.local_experts)
                        if lane_valid:
                            if cutlass.const_expr(self.eco_dyn_copymask):
                                if cutlass.const_expr(self.num_ranks > 32):
                                    cm_base = dyn_cm_base + Uint32(routed_expert) * Uint32(2)
                                    peer_mask = ld_global_u32(signals.iterator + cm_base)
                                    peer_mask_hi = ld_global_u32(signals.iterator + cm_base + Uint32(1))
                                else:
                                    peer_mask = ld_global_u32(
                                        signals.iterator + dyn_cm_base + Uint32(routed_expert))
                            elif cutlass.const_expr(self.num_ranks > 32):
                                cm_base = self.eco_copymask_words + Uint32(routed_expert) * Uint32(2)
                                peer_mask = ld_global_nc_u32(tensor_maps.iterator + cm_base)
                                peer_mask_hi = ld_global_nc_u32(tensor_maps.iterator + cm_base + Uint32(1))
                            else:
                                peer_mask = ld_global_nc_u32(
                                    tensor_maps.iterator + self.eco_copymask_words + Uint32(routed_expert))
                    if cutlass.const_expr(self.shared_experts > 0):
                        if lane == self.topk:
                            lane_valid = True
                            peer_mask = Uint32(0)
                            peer_mask_hi = Uint32(0)
                    mask = Uint32(cute.arch.vote_ballot_sync(lane_valid))
                    tma_store_wait_0()
                    cute.arch.sync_warp()
                    need_all = cute.arch.warp_redux_sync(peer_mask if lane_valid else Uint32(0), 'or')
                    need_all_hi = Uint32(0)
                    if cutlass.const_expr(self.num_ranks > 32):
                        need_all_hi = cute.arch.warp_redux_sync(peer_mask_hi if lane_valid else Uint32(0), 'or')
                    if (need_all & ~ready_cache) != Uint32(0):
                        obs0 = False
                        if ((ready_cache >> lane) & Uint32(1)) == Uint32(0) and lane < Uint32(self.num_ranks):
                            obs0 = ld_acquire_sys_u64(ready + lane * Uint32(2)) >= ready_epoch
                        ready_cache |= Uint32(cute.arch.vote_ballot_sync(obs0))
                    if cutlass.const_expr(self.num_ranks > 32):
                        if (need_all_hi & ~ready_cache_hi) != Uint32(0):
                            obs0_hi = False
                            if ((ready_cache_hi >> lane) & Uint32(1)) == Uint32(0) and (lane + Uint32(32)) < Uint32(self.num_ranks):
                                obs0_hi = ld_acquire_sys_u64(ready + (lane + Uint32(32)) * Uint32(2)) >= ready_epoch
                            ready_cache_hi |= Uint32(cute.arch.vote_ballot_sync(obs0_hi))
                    slot_rdy0 = lane_valid and ((peer_mask & ~ready_cache) == Uint32(0))
                    if cutlass.const_expr(self.num_ranks > 32):
                        slot_rdy0 = slot_rdy0 and ((peer_mask_hi & ~ready_cache_hi) == Uint32(0))
                    eager_mask = Uint32(cute.arch.vote_ballot_sync(slot_rdy0)) & mask
                    late_mask = mask & ~eager_mask
                    if mask != Uint32(0):
                        if elect_one_sync():
                            expect = Uint32(cute.arch.popc(mask)) * Uint32(chunk_bytes)
                            cute.arch.mbarrier_arrive_and_expect_tx(bar, expect)
                            for g in cutlass.range_constexpr(combine_slots):
                                if ((eager_mask >> Uint32(slot_of[g])) & Uint32(1)) != Uint32(0):
                                    src = combine + (Uint64(slot_of[g]) * Uint64(self.capacity) + Uint64(token)) * Uint64(self.hidden * 2) + Uint64(chunk_offset)
                                    bulk_g2s_1d(
                                        combine_smem + (Uint32(slot_of[g]) * Uint32(COMBINE_WARPS) + epi_warp) * Uint32(chunk_bytes),
                                        src, Uint32(chunk_bytes), bar)
                    wait_start = read_clock64()
                    if late_mask != Uint32(0):
                        while ((need_all & ~ready_cache) != Uint32(0)) or (
                                (need_all_hi & ~ready_cache_hi) != Uint32(0) if self.num_ranks > 32 else False):
                            if (need_all & ~ready_cache) != Uint32(0):
                                obs_w = False
                                if ((ready_cache >> lane) & Uint32(1)) == Uint32(0) and lane < Uint32(self.num_ranks):
                                    obs_w = ld_acquire_sys_u64(ready + lane * Uint32(2)) >= ready_epoch
                                ready_cache |= Uint32(cute.arch.vote_ballot_sync(obs_w))
                            if cutlass.const_expr(self.num_ranks > 32):
                                if (need_all_hi & ~ready_cache_hi) != Uint32(0):
                                    obs_wh = False
                                    if ((ready_cache_hi >> lane) & Uint32(1)) == Uint32(0) and (lane + Uint32(32)) < Uint32(self.num_ranks):
                                        obs_wh = ld_acquire_sys_u64(ready + (lane + Uint32(32)) * Uint32(2)) >= ready_epoch
                                    ready_cache_hi |= Uint32(cute.arch.vote_ballot_sync(obs_wh))
                            if Uint64(read_clock64() - wait_start) >= Uint64(60 * 2000000000):
                                device_trap()
                        cute.arch.sync_warp()
                        if elect_one_sync():
                            for g in cutlass.range_constexpr(combine_slots):
                                if ((late_mask >> Uint32(slot_of[g])) & Uint32(1)) != Uint32(0):
                                    src = combine + (Uint64(slot_of[g]) * Uint64(self.capacity) + Uint64(token)) * Uint64(self.hidden * 2) + Uint64(chunk_offset)
                                    bulk_g2s_1d(
                                        combine_smem + (Uint32(slot_of[g]) * Uint32(COMBINE_WARPS) + epi_warp) * Uint32(chunk_bytes),
                                        src, Uint32(chunk_bytes), bar)
                    if mask != Uint32(0):
                        cute.arch.sync_warp()
                        cute.arch.mbarrier_wait(bar, phase)
                        phase ^= Uint32(1)
                else:
                    lane_valid = False
                    routed_peer = Uint32(0)
                    if lane < self.topk:
                        routed_expert = Uint64(routes[token * Uint32(self.topk) + lane])
                        if cutlass.const_expr(self.eplb):
                            if routed_expert < Uint64(self.eplb_logical):
                                _tt = token * Uint32(self.topk) + lane
                                _hc = ld_global_nc_u32(tensor_maps.iterator + Uint32(routed_expert))
                                _ik = (_hc & Uint32(0xffff)) + ((_tt + rank_idx) % (_hc >> Uint32(16)))
                                _pw = ld_global_nc_u32(
                                    tensor_maps.iterator + Uint32(self.eplb_logical) + (_ik >> Uint32(1)))
                                routed_expert = Uint64((_pw >> ((_ik & Uint32(1)) * Uint32(16))) & Uint32(0xffff))
                        lane_valid = routed_expert < \
                            Uint64(self.num_ranks * self.local_experts)
                        if lane_valid:
                            routed_peer = Uint32(routed_expert) // Uint32(self.local_experts)
                    peer_ready = not lane_valid
                    wait_start = read_clock64()
                    while cute.arch.vote_ballot_sync(peer_ready) != Uint32(0xffffffff):
                        if lane_valid and not peer_ready:
                            peer_ready = ld_acquire_sys_u64(
                                ready + routed_peer * Uint32(2)) >= ready_epoch
                        if Uint64(read_clock64() - wait_start) >= Uint64(60 * 2000000000):
                            if not peer_ready:
                                cute.printf('GC token readiness timeout rank={} peer={}',
                                            rank_idx, routed_peer)
                                device_trap()
                    cute.arch.sync_warp()
                    if cutlass.const_expr(self.shared_experts > 0):
                        if lane == self.topk:
                            lane_valid = True
                    mask = Uint32(cute.arch.vote_ballot_sync(lane_valid))
                if cutlass.const_expr(not self.eco_r3_eager_tma):
                    # Retire the previous chunk's output before any fetch plane
                    # reuses the aliased slot-0 region, also when this chunk has
                    # no valid route and only writes zeros. The wait is per-thread
                    # and only the elected lane issued the store, so converge the
                    # warp before any lane touches the plane.
                    tma_store_wait_0()
                    cute.arch.sync_warp()
                    if mask != Uint32(0):
                        if elect_one_sync():
                            expect = Uint32(0)
                            for g in cutlass.range_constexpr(combine_slots):
                                if ((mask >> Uint32(slot_of[g])) & Uint32(1)) != Uint32(0):
                                    expect += Uint32(chunk_bytes)
                            cute.arch.mbarrier_arrive_and_expect_tx(bar, expect)
                            for g in cutlass.range_constexpr(combine_slots):
                                if ((mask >> Uint32(slot_of[g])) & Uint32(1)) != Uint32(0):
                                    src = combine + \
                                        (Uint64(slot_of[g]) * Uint64(self.capacity) +
                                         Uint64(token)) * Uint64(self.hidden * 2) + \
                                        Uint64(chunk_offset)
                                    bulk_g2s_1d(
                                        combine_smem +
                                        (Uint32(slot_of[g]) * Uint32(COMBINE_WARPS) + epi_warp) *
                                        Uint32(chunk_bytes), src,
                                        Uint32(chunk_bytes), bar)
                        cute.arch.sync_warp()
                        cute.arch.mbarrier_wait(bar, phase)
                        phase ^= Uint32(1)
                reduced = cute.make_rmem_tensor((u4_per_lane * 8,), Float32)
                for index in cutlass.range_constexpr(u4_per_lane * 8):
                    reduced[index] = Float32(0)
                for g in cutlass.range_constexpr(combine_slots):
                    if ((mask >> Uint32(slot_of[g])) & Uint32(1)) != Uint32(0):
                        load_words = cute.recast_ptr(
                            combine_smem + (Uint32(slot_of[g]) * Uint32(COMBINE_WARPS) + epi_warp) *
                            Uint32(chunk_bytes), dtype=Uint32)
                        for j in cutlass.range_constexpr(u4_per_lane):
                            words = ld_shared_u32x4(
                                load_words + (j * 32 + lane) * 4)
                            for q in cutlass.range_constexpr(4):
                                packed = words[q]
                                reduced[j * 8 + q * 2] = \
                                    accumulate_bf16_into_f32(
                                        reduced[j * 8 + q * 2],
                                        Uint16(packed & Uint32(0xffff)))
                                reduced[j * 8 + q * 2 + 1] = \
                                    accumulate_bf16_into_f32(
                                        reduced[j * 8 + q * 2 + 1],
                                        Uint16(packed >> Uint32(16)))
                cute.arch.fence_view_async_shared()

                for j in cutlass.range_constexpr(u4_per_lane):
                    packed_words = cute.make_rmem_tensor((4,), Uint32)
                    for q in cutlass.range_constexpr(4):
                        packed_words[q] = pack_bf16_pair(
                            reduced[j * 8 + q * 2],
                            reduced[j * 8 + q * 2 + 1])
                    st_shared_u32x4(
                        store_words + (j * 32 + lane) * 4,
                        packed_words[0], packed_words[1],
                        packed_words[2], packed_words[3])
                cute.arch.sync_warp()
                if elect_one_sync():
                    tma_store_fence()
                    dst = output + Uint64(token) * \
                        Uint64(self.hidden * 2) + Uint64(chunk_offset)
                    bulk_s2g_1d(dst, store_smem, Uint32(chunk_bytes))
                    tma_store_arrive()
                cute.arch.sync_warp()
                token_chunk += Uint32(self.finalize_sms * COMBINE_WARPS)


    @cute.kernel
    def kernel(self, signals: cute.Tensor, peer_ptrs: cute.Tensor,
               rank_idx: Uint32, num_tokens: Uint32,
               tensor_maps=None, y_out=None, stats=None,
               activation_clamp=None, activation_alpha=None,
               tensor_map_1=None, tensor_map_2=None, tensor_map_3=None,
               tensor_map_4=None, tensor_map_5=None, tensor_map_6=None,
               tensor_map_7=None, tensor_map_8=None, tensor_map_9=None,
               tensor_map_10=None, tensor_map_11=None, tensor_map_12=None,
               tensor_map_13=None, tensor_map_14=None, tensor_map_15=None,
               tensor_map_16=None, tensor_map_17=None,
               tensor_map_18=None, tensor_map_19=None,
               tensor_map_20=None, tensor_map_21=None, eco_fixed_slots=None):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        physical_warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tid % 32

        if cutlass.const_expr(self.role == 1):
            # Count local routes and reserve distinct source-index spans. ECO overlaps count publication with
            # source-index writes; the grid and rank barriers join both before activation pulls.
            # Route each global expert to its owner rank and local expert.
            # Each local expert has an independent receive count and a padded
            # pool-block prefix; ring slots remain shared by all experts.
            dispatch_smem = cutlass.utils.SmemAllocator()
            slab = cute.recast_ptr(
                dispatch_smem.allocate(self.shared_layout.field_end, 1024), dtype=Uint8)
            expert_token_count = cute.recast_ptr(
                slab + self.shared_layout.expert_counts, dtype=Uint32)
            if cutlass.const_expr(self.eco):
                # ECO: per logical expert's canonical copy slot + local `phy2log` + `fixed_mask` + `rank_rep` in SMEM.
                s_p2l_off = self.route_experts
                s_fmask_off = s_p2l_off + self.local_experts
                s_nrep_off = s_fmask_off + self.eco_em_words
                s_reps_off = s_nrep_off + 1
                copies_pk = cute.recast_ptr(
                    dispatch_smem.allocate(
                        (self.route_experts + 2 * max(16, self.local_experts) + self.eco_em_words + 8) * 4, 16),
                    dtype=Uint32)
            if cutlass.const_expr(self.eco and not self.self_route):
                for pk_i in cutlass.range(
                        Uint32(tid), Uint32(self.route_experts // 2),
                        self.dispatch_warps * 32, unroll_full=True):
                    pk_pair = ld_global_nc_u32(
                        tensor_maps.iterator + self.eco_canon_pk16_words + Uint32(pk_i))
                    pk0 = pk_pair & Uint32(0xffff)
                    pk1 = (pk_pair >> Uint32(16)) & Uint32(0xffff)
                    copies_pk[Uint32(pk_i) * Uint32(2)] = (pk0 & Uint32(0x7fff)) | ((pk0 & Uint32(0x8000)) << Uint32(16))
                    copies_pk[Uint32(pk_i) * Uint32(2) + Uint32(1)] = (pk1 & Uint32(0x7fff)) | ((pk1 & Uint32(0x8000)) << Uint32(16))
                for loc_i in cutlass.range(
                        Uint32(tid), Uint32(self.local_experts),
                        self.dispatch_warps * 32, unroll_full=True):
                    copies_pk[Uint32(s_p2l_off) + Uint32(loc_i)] = ld_global_nc_u32(
                        tensor_maps.iterator + Uint32(self.eco_phy2log_words) +
                        rank_idx * Uint32(self.local_experts) + Uint32(loc_i))
                cute.arch.sync_threads()
            if cutlass.const_expr(self.eplb and not self.self_route):
                s_eplb = cute.recast_ptr(
                    dispatch_smem.allocate(self.eplb_words * 4, 16), dtype=Uint32)
                for ep_i in cutlass.range(
                        Uint32(tid), Uint32(self.eplb_words),
                        self.dispatch_warps * 32, unroll_full=True):
                    s_eplb[Uint32(ep_i)] = ld_global_nc_u32(
                        tensor_maps.iterator + Uint32(ep_i))
                cute.arch.sync_threads()
            pull = cute.recast_ptr(slab + self.shared_layout.pull, dtype=Uint32)
            pull_bar = cute.recast_ptr(slab + self.shared_layout.dispatch_bars, dtype=Uint64)
            if cutlass.const_expr(not self.self_route):
                self._initialize_shared_storage(slab, Uint32(physical_warp), Uint32(lane), signals)
            else:
                if cutlass.const_expr(not self.skip_initial_griddep_wait):
                    cute.arch.griddepcontrol_wait()
            if not self.eco_fused_plan or Uint32(block) < Uint32(self.pull_sms):
                warpgroup_reg_dealloc(self.dispatch_registers)
            # Dual-buffered receive signals: replay N publishes and reads
            # generation parity & 1; role 3 flips the persistent parity
            # word after consuming each replay, and the replay that retires
            # a generation clears it here, so no cross-rank tail barrier is
            # needed.  Role 3 reads the epoch published below instead of a
            # grid barrier.
            parity = ld_volatile_u32(
                signals.iterator + SIGNAL_OFFSETS['recv_parity'] // 4)
            retired = (parity + Uint32(1)) & Uint32(1)
            gen = parity & Uint32(1)
            if cutlass.const_expr(not self.self_route):
                if block == Uint32(0):
                    if tid == Uint32(0):
                        signals[SIGNAL_OFFSETS['role3_epoch'] // 4] = parity + Uint32(1)
                    retired_sum = signals.iterator + \
                        SIGNAL_OFFSETS['expert_recv_count_sum'] // 4 + \
                        retired * Uint32(self.local_experts * 2)
                    for retired_iter in cutlass.range(
                            Uint32(tid), Uint32(self.local_experts),
                            self.dispatch_warps * 32, unroll_full=True):
                        st_global_u64(
                            retired_sum + Uint32(retired_iter) * Uint32(2), Uint64(0))
                    retired_recv = signals.iterator + \
                        SIGNAL_OFFSETS['expert_recv_count'] // 4 + \
                        retired * Uint32(self.num_ranks * self.local_experts * 2)
                    for retired_iter in cutlass.range(
                            Uint32(tid), Uint32(self.num_ranks * self.local_experts),
                            self.dispatch_warps * 32, unroll_full=True):
                        st_global_u64(
                            retired_recv + Uint32(retired_iter) * Uint32(2), Uint64(0))
            recv_epoch = parity
            eco_n_rep = Uint32(0)
            fixed_mask_t = cute.make_rmem_tensor(
                ((self.local_experts + 31) // 32,), Uint32)
            for _fmw in cutlass.range_constexpr((self.local_experts + 31) // 32):
                fixed_mask_t[_fmw] = Uint32(0)
            if cutlass.const_expr(self.eco and not self.self_route):
                for _fmw in cutlass.range_constexpr((self.local_experts + 31) // 32):
                    fixed_mask_t[_fmw] = Uint32(tensor_maps[
                        self.eco_fixed_mask_words + rank_idx * Uint32(self.eco_em_words) + Uint32(_fmw)])
                eco_n_rep = Uint32(tensor_maps[self.eco_rank_rep_words + rank_idx])
                # Each publishing thread preloads its static slot words before counting/routing. They survive
                # in registers until publication, which then needs only the logical expert's send-count load.
                eco_slot_info = cute.make_rmem_tensor(
                    ((self.num_ranks * self.local_experts + self.dispatch_warps * 32 - 1) //
                     (self.dispatch_warps * 32),), Uint32)
                for wave in cutlass.range_constexpr(cute.size(eco_slot_info)):
                    slot_idx = Uint32(tid) + Uint32(wave * self.dispatch_warps * 32)
                    info = Uint32(0)
                    if block == self.dispatch_sms - 1 and slot_idx < Uint32(self.num_ranks * self.local_experts):
                        info = Uint32(tensor_maps[self.eco_slot_info_words + slot_idx])
                    eco_slot_info[wave] = info
            recv_ptr = signals.iterator + SIGNAL_OFFSETS['expert_recv_count_sum'] // 4 + \
                gen * Uint32(self.local_experts * 2)
            send_ptr = signals.iterator + SIGNAL_OFFSETS['expert_send_count'] // 4
            routes_u64 = cute.recast_ptr(signals.iterator + self.topk_offset_words, dtype=Uint64)
            routes = cute.make_tensor(
                routes_u64,
                cute.make_layout((self.capacity * self.topk,)))
            source_idx = cute.make_tensor(
                cute.recast_ptr(signals.iterator + SIGNAL_OFFSETS['size'] // 4,
                                dtype=Uint32),
                cute.make_layout((self.num_ranks * self.local_experts * self.capacity,)))
            if cutlass.const_expr(self.self_route):
                # Push-First 0.5 RTT Active TMA Push: pack routes + issue fire-and-forget bulk_s2g_1d
                # immediately at kernel entry (~0.18 us), overlapping EcoMeta/eplb preloads, SMEM bulk zero,
                # mbarrier_init, and CTA 0 retired-bank clearing underneath the ~0.8 us MNNVL wire flight.
                scan_bar = cute.recast_ptr(dispatch_smem.allocate(64 * 8, 16), dtype=Uint64)
                scan_ctrl = cute.recast_ptr(scan_bar, dtype=Uint32)
                if cutlass.const_expr(self.eco):
                    scan_lcnt_words = self.self_route_waves * self.route_experts
                    scan_lcnt = cute.recast_ptr(
                        dispatch_smem.allocate(scan_lcnt_words * 4, 16), dtype=Uint32)
                if cutlass.const_expr(self.eplb):
                    s_eplb = cute.recast_ptr(
                        dispatch_smem.allocate(self.eplb_words * 4, 16), dtype=Uint32)
                scan_cnt = expert_token_count
                scan_rows = signals.iterator + \
                    SIGNAL_OFFSETS['expert_recv_count'] // 4 + \
                    gen * Uint32(self.num_ranks * self.local_experts * 2)
                scan_sum = signals.iterator + \
                    SIGNAL_OFFSETS['expert_recv_count_sum'] // 4 + \
                    gen * Uint32(self.local_experts * 2)
                scan_block = (Uint32(block) + rank_idx) % Uint32(self.scan_sms)
                scan_owned = Uint32(0)
                if scan_block < Uint32(self.num_ranks):
                    scan_owned = (Uint32(self.num_ranks) - Uint32(1) - scan_block) // \
                        Uint32(self.scan_sms) + Uint32(1)
                ws_is_plan_cta = bool(self.eco_ws_plan) and (Uint32(block) == Uint32(self.pull_sms))
                ws_plan_thread = ws_is_plan_cta and (Uint32(physical_warp) < Uint32(self.eco_plan_warps))
                ws_scan_off = Uint32(self.eco_ws_scan_off_words) if ws_is_plan_cta else Uint32(0)
                ws_scan_pull = pull + ws_scan_off
                push_smem = ws_scan_pull
                wave_smem_base = ws_scan_pull + Uint32(self.push_fast_words)
                meta_stage = pull + Uint32(self.total_scan_stage_words)
                meta_stage_words = Uint32(self.meta_stage_words)
                meta_bar = scan_bar + Uint32(16)
                scan_warps_norm = self.dispatch_warps
                scan_warps_plan = self.dispatch_warps - self.eco_plan_warps
                scan_warps = Uint32(scan_warps_plan) if ws_is_plan_cta else Uint32(scan_warps_norm)
                rel_warp = (Uint32(physical_warp) - Uint32(self.eco_plan_warps)) if ws_is_plan_cta else Uint32(physical_warp)
                tag8 = ((recv_epoch // Uint32(2)) % Uint32(255)) + Uint32(1)
                tag_shifted = tag8 << Uint32(24)
                own_routes = num_tokens * Uint32(self.topk)
                own_pairs = (own_routes + Uint32(1)) // Uint32(2)
                own_vec4 = (own_pairs + Uint32(3)) // Uint32(4)
                own_payload_words = own_vec4 * Uint32(4)
                if Uint32(block) < Uint32(self.num_ranks):
                    if Uint32(tid) < Uint32(4):
                        push_smem[Uint32(tid)] = (
                            (tag_shifted | num_tokens) if Uint32(tid) == Uint32(0) else Uint32(0))
                    if own_routes > Uint32(0):
                        self_wave_smem = wave_smem_base + (
                            rank_idx // Uint32(self.scan_sms)) * Uint32(self.wave_stage_words)
                        pk_w = Uint32(tid)
                        while pk_w < own_payload_words:
                            r0 = pk_w * Uint32(2)
                            r1 = r0 + Uint32(1)
                            v0 = Uint32(0xfff)
                            v1 = Uint32(0xfff)
                            if cutlass.const_expr((self.topk_offset_words % 4) == 0):
                                if r1 < own_routes:
                                    e0, e1 = ld_global_u64x2(routes_u64 + r0)
                                    if e0 < Uint64(self.route_experts):
                                        v0 = Uint32(e0)
                                    if e1 < Uint64(self.route_experts):
                                        v1 = Uint32(e1)
                                elif r0 < own_routes:
                                    e0s = Uint64(routes[r0])
                                    if e0s < Uint64(self.route_experts):
                                        v0 = Uint32(e0s)
                            else:
                                if r0 < own_routes:
                                    e0s = Uint64(routes[r0])
                                    if e0s < Uint64(self.route_experts):
                                        v0 = Uint32(e0s)
                                if r1 < own_routes:
                                    e1s = Uint64(routes[r1])
                                    if e1s < Uint64(self.route_experts):
                                        v1 = Uint32(e1s)
                            push_smem[Uint32(4) + pk_w] = tag_shifted | v0 | (v1 << Uint32(12))
                            if cutlass.const_expr(self.eco):
                                if Uint32(block) == Uint32(0):
                                    self_wave_smem[pk_w] = v0 | (v1 << Uint32(16))
                            pk_w += Uint32(self.dispatch_warps * 32)
                    cute.arch.sync_threads()

                    # Sub-phase A: Fire-and-forget 0.5 RTT self-tagging TMA Push across rel_warp < self_route_waves
                    if (not ws_plan_thread) and rel_warp < Uint32(self.self_route_waves):
                        idx_k = Uint32(block) + rel_warp * Uint32(self.scan_sms)
                        if idx_k > Uint32(0) and idx_k < Uint32(self.num_ranks):
                            tma_store_fence()
                            dst_k = (rank_idx + idx_k) % Uint32(self.num_ranks)
                            dst_base = mapped_peer_base(peer_ptrs, dst_k, self.num_ranks)
                            dst_ptr = cute.make_ptr(
                                Uint8,
                                dst_base + Uint64(self.peer_routes_in_offset) +
                                Uint64(gen * Uint32(self.num_ranks) + rank_idx) * Uint64(self.peer_route_row_bytes),
                                cute.AddressSpace.gmem, assumed_align=16)
                            if elect_one_sync():
                                bulk_s2g_1d(dst_ptr, cute.recast_ptr(push_smem, dtype=Uint8), Uint32(16) + own_payload_words * Uint32(4))
                                tma_store_arrive()
                            bar_warp_sync()

                # Overlapped local initialization hidden underneath outbound TMA wire flight
                if physical_warp == 0:
                    if elect_one_sync():
                        bulk_zero_shared(
                            slab + self.shared_layout.expert_counts,
                            Uint32(((self.num_ranks * self.local_experts * 4 + 1023) // 1024) * 1024))
                elif physical_warp == 1:
                    for index in cutlass.range(
                            Int32(lane), Int32(self.dispatch_warps * self.pull_stages),
                            Int32(32), unroll_full=True):
                        cute.arch.mbarrier_init(pull_bar + index, 1)
                    if cutlass.const_expr(0 < self.pull_meta < 3):
                        for meta_k in cutlass.range(
                                Uint32(lane), Uint32(self.self_route_waves),
                                Uint32(32), unroll_full=True):
                            cute.arch.mbarrier_init(scan_bar + Uint32(16) + meta_k, 1)
                    cute.arch.mbarrier_init_fence()
                elif physical_warp == 2:
                    if cutlass.const_expr(self.eco):
                        if elect_one_sync():
                            bulk_zero_shared(
                                scan_lcnt, Uint32(self.self_route_waves * self.route_experts * 4))
                if Uint32(tid) < Uint32(2 * self.self_route_waves):
                    scan_ctrl[Uint32(4) + Uint32(tid)] = Uint32(0)
                if cutlass.const_expr(self.eco):
                    for pk_i in cutlass.range(
                            Uint32(tid), Uint32(self.route_experts // 2),
                            self.dispatch_warps * 32, unroll_full=True):
                        pk_pair = ld_global_nc_u32(
                            tensor_maps.iterator + self.eco_canon_pk16_words + Uint32(pk_i))
                        pk0 = pk_pair & Uint32(0xffff)
                        pk1 = (pk_pair >> Uint32(16)) & Uint32(0xffff)
                        copies_pk[Uint32(pk_i) * Uint32(2)] = (pk0 & Uint32(0x7fff)) | ((pk0 & Uint32(0x8000)) << Uint32(16))
                        copies_pk[Uint32(pk_i) * Uint32(2) + Uint32(1)] = (pk1 & Uint32(0x7fff)) | ((pk1 & Uint32(0x8000)) << Uint32(16))
                    for loc_i in cutlass.range(
                            Uint32(tid), Uint32(self.local_experts),
                            self.dispatch_warps * 32, unroll_full=True):
                        if cutlass.const_expr(not self.eco_local_rep_idx):
                            copies_pk[Uint32(s_p2l_off) + Uint32(loc_i)] = ld_global_nc_u32(
                                tensor_maps.iterator + Uint32(self.eco_phy2log_words) +
                                rank_idx * Uint32(self.local_experts) + Uint32(loc_i))
                        copies_pk[Uint32(s_reps_off) + Uint32(loc_i)] = ld_global_nc_u32(
                            tensor_maps.iterator + Uint32(self.eco_rank_rep_words + self.num_ranks) +
                            rank_idx * Uint32(self.local_experts) + Uint32(loc_i))
                    if Uint32(tid) < Uint32(self.eco_em_words):
                        copies_pk[Uint32(s_fmask_off) + Uint32(tid)] = ld_global_nc_u32(
                            tensor_maps.iterator + Uint32(self.eco_fixed_mask_words) +
                            rank_idx * Uint32(self.eco_em_words) + Uint32(tid))
                    elif Uint32(tid) == Uint32(self.eco_em_words):
                        copies_pk[Uint32(s_nrep_off)] = ld_global_nc_u32(
                            tensor_maps.iterator + Uint32(self.eco_rank_rep_words) + rank_idx)
                    if self.eco_fused_plan and Uint32(block) == Uint32(self.dispatch_sms - 1):
                        for pf_i in cutlass.range(
                                Uint32(tid), Uint32((self.eco_hot_words + 31) // 32),
                                self.dispatch_warps * 32, unroll_full=True):
                            prefetch_global_l2(tensor_maps.iterator + Uint32(pf_i) * Uint32(32))
                    if cutlass.const_expr(self.eco_ws_plan and not self.eco_local_rep_idx):
                        if Uint32(block) == Uint32(self.pull_sms) and Uint32(tid) < Uint32(self.num_ranks):
                            peers_smem_ws = cute.recast_ptr(pull, dtype=Uint64)
                            st_shared_u64(
                                peers_smem_ws + Uint32(tid),
                                mapped_peer_base(peer_ptrs, Uint32(tid), self.num_ranks))
                if cutlass.const_expr(self.eplb):
                    for ep_i in cutlass.range(
                            Uint32(tid), Uint32(self.eplb_words),
                            self.dispatch_warps * 32, unroll_full=True):
                        s_eplb[Uint32(ep_i)] = ld_global_nc_u32(
                            tensor_maps.iterator + Uint32(ep_i))
                if block == Uint32(0):
                    if tid == Uint32(0):
                        signals[SIGNAL_OFFSETS['role3_epoch'] // 4] = parity + Uint32(1)
                    retired_sum = signals.iterator + \
                        SIGNAL_OFFSETS['expert_recv_count_sum'] // 4 + \
                        retired * Uint32(self.local_experts * 2)
                    for retired_iter in cutlass.range(
                            Uint32(tid), Uint32(self.local_experts),
                            self.dispatch_warps * 32, unroll_full=True):
                        st_global_u64(
                            retired_sum + Uint32(retired_iter) * Uint32(2), Uint64(0))
                    retired_recv = signals.iterator + \
                        SIGNAL_OFFSETS['expert_recv_count'] // 4 + \
                        retired * Uint32(self.num_ranks * self.local_experts * 2)
                    for retired_iter in cutlass.range(
                            Uint32(tid), Uint32(self.num_ranks * self.local_experts),
                            self.dispatch_warps * 32, unroll_full=True):
                        st_global_u64(
                            retired_recv + Uint32(retired_iter) * Uint32(2), Uint64(0))
                cute.arch.sync_threads()
                if cutlass.const_expr(self.eco):
                    for _fmw in cutlass.range_constexpr((self.local_experts + 31) // 32):
                        fixed_mask_t[_fmw] = copies_pk[Uint32(s_fmask_off) + Uint32(_fmw)]
                    eco_n_rep = copies_pk[Uint32(s_nrep_off)]
                if cutlass.const_expr(self.eco_ws_plan):
                    if ws_plan_thread:
                        self.eco_plan_kernel.eco_plan_in_role1(
                            cute.recast_ptr(pull, dtype=Uint8),
                            tensor_maps.iterator, signals.iterator, rank_idx)

                # Sub-phase B & C: Out-of-order self-tagging inbound scan using all non-planner warps
                if not ws_plan_thread:
                    done_mask = Uint32(0)
                    inbox_bank_base = signals.iterator + Uint32(self.peer_routes_in_offset // 4) + \
                        gen * Uint32(self.num_ranks * self.peer_route_row_words)
                    scan_tot_acc = Uint32(0)
                    for step in cutlass.range_constexpr(self.self_route_waves):
                        if (scan_block + Uint32(step * self.scan_sms)) < Uint32(self.num_ranks):
                            if rel_warp == Uint32(0):
                                cand_src = scan_block + lane * Uint32(self.scan_sms)
                                want = (lane < Uint32(self.self_route_waves)) and (cand_src < Uint32(self.num_ranks)) and (
                                    ((done_mask >> lane) & Uint32(1)) == Uint32(0))
                                cand_inbox_hdr = inbox_bank_base + cand_src * Uint32(self.peer_route_row_words)
                                hit_mask = Uint32(0)
                                spin_cnt = Uint32(0)
                                wait_start = read_clock64()
                                obs_hdr = Uint32(0)
                                while hit_mask == Uint32(0):
                                    hit = False
                                    if want:
                                        if cand_src == rank_idx:
                                            obs_hdr = tag_shifted | num_tokens
                                            hit = True
                                        else:
                                            obs_hdr = ld_volatile_u32(cand_inbox_hdr)
                                            hit = (obs_hdr & Uint32(0xff000000)) == tag_shifted
                                    hit_mask = Uint32(cute.arch.vote_ballot_sync(hit))
                                    if hit_mask == Uint32(0):
                                        if spin_cnt >= Uint32(256):
                                            nanosleep_u32(Uint32(32))
                                        else:
                                            spin_cnt += Uint32(1)
                                        if Uint64(read_clock64() - wait_start) >= Uint64(self.nvlink_timeout_secs * 2000000000):
                                            if lane == Uint32(0):
                                                cute.printf(
                                                    'GC self-route push timeout rank={} block={} step={} epoch={} done_mask={}',
                                                    rank_idx, Uint32(block), Uint32(step), recv_epoch, done_mask)
                                            device_trap()
                                win_k = warp_first_set_bit(hit_mask)
                                done_mask |= (Uint32(1) << win_k)
                                if lane == win_k:
                                    win_tok = obs_hdr & Uint32(0x00ffffff)
                                    scan_ctrl[0] = win_k
                                    scan_ctrl[1] = win_tok
                                    scan_ctrl[Uint32(4) + win_k] = win_tok * Uint32(self.topk)
                                    scan_ctrl[Uint32(4 + self.self_route_waves) + win_k] = win_tok
                            if ws_is_plan_cta:
                                sync_aligned(scan_warps_plan * 32, 8)
                            else:
                                sync_aligned(scan_warps_norm * 32, 8)
                            cur_k = scan_ctrl[0]
                            src_tok = scan_ctrl[1]
                            scan_src = scan_block + cur_k * Uint32(self.scan_sms)
                            scan_valid = src_tok * Uint32(self.topk)
                            is_self_fast = scan_src == rank_idx
                            if cutlass.const_expr(0 < self.pull_meta < 3):
                                if src_tok > Uint32(0) and rel_warp == Uint32(0) and elect_one_sync():
                                    meta_peer = mapped_peer_base(peer_ptrs, scan_src, self.num_ranks)
                                    meta_w_b = ((src_tok * Uint32(self.topk) * Uint32(4) + Uint32(15)) // Uint32(16)) * Uint32(16)
                                    meta_sf_b = ((src_tok * Uint32(self.hidden // 128) * Uint32(4) + Uint32(15)) // Uint32(16)) * Uint32(16) \
                                        if self.pull_meta >= 2 else Uint32(0)
                                    if cutlass.const_expr(self.pull_meta >= 2):
                                        bulk_g2s_1d(
                                            meta_stage + cur_k * meta_stage_words,
                                            cute.make_ptr(
                                                Uint8,
                                                meta_peer + Uint64(self.input_sf_words) * 4,
                                                cute.AddressSpace.gmem, assumed_align=16),
                                            meta_sf_b, meta_bar + cur_k)
                                    bulk_g2s_1d(
                                        meta_stage + cur_k * meta_stage_words + (meta_sf_b // Uint32(4)),
                                        cute.make_ptr(
                                            Uint8,
                                            meta_peer + Uint64(self.input_weight_words) * 4,
                                            cute.AddressSpace.gmem, assumed_align=16),
                                        meta_w_b, meta_bar + cur_k)
                                    cute.arch.mbarrier_arrive_and_expect_tx(meta_bar + cur_k, meta_w_b + meta_sf_b)
                            inbox_u32 = inbox_bank_base + scan_src * Uint32(self.peer_route_row_words)
                            if cutlass.const_expr(self.eco):
                                wave_smem_u32 = wave_smem_base + cur_k * Uint32(self.wave_stage_words)
                                if (not is_self_fast) and scan_valid > Uint32(0):
                                    n_pairs = (scan_valid + Uint32(1)) // Uint32(2)
                                    n_vec4 = (n_pairs + Uint32(3)) // Uint32(4)
                                    v_base = rel_warp * Uint32(32)
                                    while v_base < n_vec4:
                                        v_idx = v_base + lane
                                        v_act = Uint32(1) if v_idx < n_vec4 else Uint32(0)
                                        w0, w1, w2, w3 = warp_ld_tag_u32x4(
                                            inbox_u32 + Uint32(4) + v_idx * Uint32(4),
                                            v_act, tag_shifted)
                                        if v_idx < n_vec4:
                                            u0 = (w0 & Uint32(0xfff)) | ((w0 << Uint32(4)) & Uint32(0x0fff0000))
                                            u1 = (w1 & Uint32(0xfff)) | ((w1 << Uint32(4)) & Uint32(0x0fff0000))
                                            u2 = (w2 & Uint32(0xfff)) | ((w2 << Uint32(4)) & Uint32(0x0fff0000))
                                            u3 = (w3 & Uint32(0xfff)) | ((w3 << Uint32(4)) & Uint32(0x0fff0000))
                                            st_shared_u32x4(
                                                wave_smem_u32 + v_idx * Uint32(4),
                                                u0, u1, u2, u3)
                                        v_base += scan_warps * Uint32(32)
                                    if ws_is_plan_cta:
                                        sync_aligned(scan_warps_plan * 32, 8)
                                    else:
                                        sync_aligned(scan_warps_norm * 32, 8)
                                smem_u16 = cute.recast_ptr(wave_smem_u32, dtype=Uint16)
                                if scan_valid > Uint32(0):
                                    scan_wchunks = (scan_valid + Uint32(31)) // Uint32(32)
                                    scan_cnt_row = scan_cnt + scan_src * Uint32(self.local_experts)
                                    scan_lcnt_k = scan_lcnt + cur_k * Uint32(self.route_experts)
                                    my_slot_lo = rank_idx * Uint32(self.local_experts)
                                    lane_lt_m = (Uint32(1) << lane) - Uint32(1)
                                    scan_out = rel_warp
                                    while scan_out < scan_wchunks:
                                        scan_flat = scan_out * Uint32(32) + lane
                                        scan_expert = Uint32(0xffffffff)
                                        if scan_flat < scan_valid:
                                            scan_expert = Uint32(smem_u16[scan_flat])
                                        scan_valid_e = scan_flat < scan_valid and scan_expert < Uint32(self.route_experts)
                                        scan_mkey = scan_expert if scan_valid_e else Uint32(0xffffffff)
                                        scan_grp = match_any_sync_u32(scan_mkey)
                                        if scan_valid_e:
                                            if (scan_grp & lane_lt_m) == Uint32(0):
                                                atom_shared_add_u32(
                                                    scan_lcnt_k + scan_expert,
                                                    Uint32(cute.arch.popc(scan_grp)))
                                            scan_pk = copies_pk[scan_expert]
                                            if cutlass.const_expr(self.eco_local_rep_idx):
                                                scan_cslot = scan_pk - my_slot_lo
                                                if scan_cslot < Uint32(self.local_experts):
                                                    scan_slot = atom_shared_add_u32(
                                                        scan_cnt_row + scan_cslot, Uint32(1))
                                                    source_idx[(scan_cslot * Uint32(self.num_ranks) + scan_src) *
                                                               Uint32(self.capacity) + scan_slot] = scan_flat
                                            else:
                                                scan_cslot = (scan_pk & Uint32(0x7fff)) - my_slot_lo
                                                if scan_cslot < Uint32(self.local_experts):
                                                    scan_slot = atom_shared_add_u32(
                                                        scan_cnt_row + scan_cslot, Uint32(1))
                                                    source_idx[(scan_cslot * Uint32(self.num_ranks) + scan_src) *
                                                               Uint32(self.capacity) + scan_slot] = scan_flat
                                        scan_out += scan_warps
                            else:
                                scan_cnt_row = scan_cnt + scan_src * Uint32(self.local_experts)
                                scan_first = rank_idx * Uint32(self.local_experts)
                                n_pairs = (scan_valid + Uint32(1)) // Uint32(2)
                                n_vec4 = (n_pairs + Uint32(3)) // Uint32(4)
                                v_base = rel_warp * Uint32(32)
                                while v_base < n_vec4:
                                    v_idx = v_base + lane
                                    v_act = Uint32(1) if v_idx < n_vec4 else Uint32(0)
                                    w0 = Uint32(0)
                                    w1 = Uint32(0)
                                    w2 = Uint32(0)
                                    w3 = Uint32(0)
                                    if is_self_fast:
                                        if v_idx < n_vec4:
                                            w0, w1, w2, w3 = ld_shared_u32x4(
                                                push_smem + Uint32(4) + v_idx * Uint32(4))
                                    else:
                                        w0, w1, w2, w3 = warp_ld_tag_u32x4(
                                            inbox_u32 + Uint32(4) + v_idx * Uint32(4),
                                            v_act, tag_shifted)
                                    if v_idx < n_vec4:
                                        vec_words = (w0, w1, w2, w3)
                                        for wi in cutlass.range_constexpr(4):
                                            pw = vec_words[wi]
                                            for sub in cutlass.range_constexpr(2):
                                                scan_pos = (v_idx * Uint32(4) + Uint32(wi)) * Uint32(2) + Uint32(sub)
                                                if scan_pos < scan_valid:
                                                    scan_expert = (pw >> Uint32(sub * 12)) & Uint32(0xfff)
                                                    if cutlass.const_expr(self.eplb):
                                                        if scan_expert < Uint32(self.eplb_logical):
                                                            _ehc = Uint32(s_eplb[scan_expert])
                                                            _eik = (_ehc & Uint32(0xffff)) + (
                                                                (scan_pos + scan_src) % (_ehc >> Uint32(16)))
                                                            _epw = Uint32(s_eplb[Uint32(self.eplb_logical) + (_eik >> Uint32(1))])
                                                            scan_expert = (_epw >> ((_eik & Uint32(1)) * Uint32(16))) & Uint32(0xffff)
                                                    if scan_first <= scan_expert and \
                                                            scan_expert < scan_first + Uint32(self.local_experts):
                                                        scan_e = scan_expert - scan_first
                                                        scan_slot = atom_shared_add_u32(
                                                            scan_cnt_row + scan_e, Uint32(1))
                                                        source_idx[(scan_e * Uint32(self.num_ranks) + scan_src) *
                                                                   Uint32(self.capacity) + scan_slot] = scan_pos
                                    v_base += scan_warps * Uint32(32)
                            if ws_is_plan_cta:
                                sync_aligned(scan_warps_plan * 32, 8)
                            else:
                                sync_aligned(scan_warps_norm * 32, 8)
                            if cutlass.const_expr(self.eco):
                                if rel_warp == Uint32(1):
                                    scan_lcnt_k = scan_lcnt + cur_k * Uint32(self.route_experts)
                                    scan_taghi = ((recv_epoch // Uint32(2)) % Uint32(3) + Uint32(1)) << Uint32(30)
                                    scan_row_words = Uint32(self.eco_count_row_words)
                                    scan_ctab = signals.iterator + self.eco_counts_bytes // 4 + \
                                        gen * Uint32(self.num_ranks) * scan_row_words + \
                                        scan_src * scan_row_words
                                    scan_lim = Uint32(self.route_experts - 1)
                                    k_vecs = self.eco_count_row_words // 4
                                    for cv_w in cutlass.range_constexpr((k_vecs + 31) // 32):
                                        cv = Uint32(cv_w * 32) + lane
                                        if cv < Uint32(k_vecs):
                                            if cutlass.const_expr(self.eco_pack3):
                                                scan_f = cv * Uint32(12)
                                                scan_w0 = scan_taghi | min(scan_lcnt_k[min(scan_f, scan_lim)], Uint32(1023)) | \
                                                    (min(scan_lcnt_k[min(scan_f + Uint32(1), scan_lim)], Uint32(1023)) << Uint32(10)) | \
                                                    (min(scan_lcnt_k[min(scan_f + Uint32(2), scan_lim)], Uint32(1023)) << Uint32(20))
                                                scan_w1 = scan_taghi | min(scan_lcnt_k[min(scan_f + Uint32(3), scan_lim)], Uint32(1023)) | \
                                                    (min(scan_lcnt_k[min(scan_f + Uint32(4), scan_lim)], Uint32(1023)) << Uint32(10)) | \
                                                    (min(scan_lcnt_k[min(scan_f + Uint32(5), scan_lim)], Uint32(1023)) << Uint32(20))
                                                scan_w2 = scan_taghi | min(scan_lcnt_k[min(scan_f + Uint32(6), scan_lim)], Uint32(1023)) | \
                                                    (min(scan_lcnt_k[min(scan_f + Uint32(7), scan_lim)], Uint32(1023)) << Uint32(10)) | \
                                                    (min(scan_lcnt_k[min(scan_f + Uint32(8), scan_lim)], Uint32(1023)) << Uint32(20))
                                                scan_w3 = scan_taghi | min(scan_lcnt_k[min(scan_f + Uint32(9), scan_lim)], Uint32(1023)) | \
                                                    (min(scan_lcnt_k[min(scan_f + Uint32(10), scan_lim)], Uint32(1023)) << Uint32(10)) | \
                                                    (min(scan_lcnt_k[min(scan_f + Uint32(11), scan_lim)], Uint32(1023)) << Uint32(20))
                                            else:
                                                scan_f = cv * Uint32(8)
                                                scan_w0 = scan_taghi | min(scan_lcnt_k[min(scan_f, scan_lim)], Uint32(32767)) | \
                                                    (min(scan_lcnt_k[min(scan_f + Uint32(1), scan_lim)], Uint32(32767)) << Uint32(15))
                                                scan_w1 = scan_taghi | min(scan_lcnt_k[min(scan_f + Uint32(2), scan_lim)], Uint32(32767)) | \
                                                    (min(scan_lcnt_k[min(scan_f + Uint32(3), scan_lim)], Uint32(32767)) << Uint32(15))
                                                scan_w2 = scan_taghi | min(scan_lcnt_k[min(scan_f + Uint32(4), scan_lim)], Uint32(32767)) | \
                                                    (min(scan_lcnt_k[min(scan_f + Uint32(5), scan_lim)], Uint32(32767)) << Uint32(15))
                                                scan_w3 = scan_taghi | min(scan_lcnt_k[min(scan_f + Uint32(6), scan_lim)], Uint32(32767)) | \
                                                    (min(scan_lcnt_k[min(scan_f + Uint32(7), scan_lim)], Uint32(32767)) << Uint32(15))
                                            st_global_u32x4(
                                                cute.make_ptr(
                                                    Uint32,
                                                    (scan_ctab + cv * Uint32(4)).toint(),
                                                    cute.AddressSpace.gmem, assumed_align=16),
                                                scan_w0, scan_w1, scan_w2, scan_w3)
                                    if cutlass.const_expr(not self.eco_local_rep_idx):
                                        for _rw in cutlass.range_constexpr((self.local_experts + 31) // 32):
                                            _rslot = Uint32(_rw * 32) + lane
                                            _is_fx = ((fixed_mask_t[_rw] >> lane) & Uint32(1)) != Uint32(0)
                                            if (not _is_fx) and _rslot < Uint32(self.local_experts):
                                                scan_rlog = copies_pk[Uint32(s_p2l_off) + _rslot]
                                                scan_rrow32 = signals.iterator + self.eco_recv_count_base // 4 + \
                                                    gen * Uint32(self.num_ranks * self.local_experts) + \
                                                    _rslot * Uint32(self.num_ranks) + scan_src
                                                st_global_u32(scan_rrow32, scan_lcnt_k[scan_rlog])
                            if rel_warp == Uint32(0):
                                for scan_wave in cutlass.range_constexpr(
                                        (self.local_experts + 31) // 32):
                                    scan_e = Uint32(scan_wave * 32) + lane
                                    scan_pub_ok = scan_e < Uint32(self.local_experts)
                                    if cutlass.const_expr(self.eco and self.eco_local_rep_idx):
                                        scan_pub_ok = scan_pub_ok and (
                                            ((fixed_mask_t[scan_wave] >> lane) & Uint32(1)) != Uint32(0))
                                    if scan_pub_ok:
                                        scan_c = scan_cnt[scan_src *
                                                          Uint32(self.local_experts) + scan_e]
                                        st_global_u64(
                                            scan_rows + (scan_src *
                                                         Uint32(self.local_experts) + scan_e) *
                                            Uint32(2),
                                            Uint64(scan_c))
                                        scan_tot_acc += scan_c
                                if cutlass.const_expr(not self.eco):
                                    fence_gpu()
                                    for scan_wave in cutlass.range_constexpr(
                                            (self.local_experts + 31) // 32):
                                        scan_e = Uint32(scan_wave * 32) + lane
                                        if scan_e < Uint32(self.local_experts):
                                            scan_c = scan_cnt[scan_src *
                                                              Uint32(self.local_experts) + scan_e]
                                            red_gpu_add_u64(
                                                scan_sum + scan_e * Uint32(2),
                                                (Uint64(self.dispatch_sms) << Uint64(32)) | Uint64(scan_c))

                    # Post-wave pipelined `meta_bar` S2G drain (overlaps wave k+1 TMA G2S underneath wave k scan)
                    if cutlass.const_expr(0 < self.pull_meta < 3):
                        if rel_warp == Uint32(0):
                            any_meta_s2g = False
                            for drain_k in cutlass.range_constexpr(self.self_route_waves):
                                drain_src = scan_block + Uint32(drain_k * self.scan_sms)
                                drain_tok = scan_ctrl[Uint32(4 + self.self_route_waves + drain_k)]
                                if drain_src < Uint32(self.num_ranks) and drain_tok > Uint32(0):
                                    cute.arch.mbarrier_wait(meta_bar + drain_k, Uint32(0))
                                    if elect_one_sync():
                                        meta_w_b = ((drain_tok * Uint32(self.topk) * Uint32(4) + Uint32(15)) // Uint32(16)) * Uint32(16)
                                        meta_sf_b = ((drain_tok * Uint32(self.hidden // 128) * Uint32(4) + Uint32(15)) // Uint32(16)) * Uint32(16) \
                                            if self.pull_meta >= 2 else Uint32(0)
                                        if cutlass.const_expr(self.pull_meta >= 2):
                                            bulk_s2g_1d(
                                                signals.iterator + Uint32(self.pull_meta_sf_words) +
                                                drain_src * Uint32(self.meta_sf_rank_words),
                                                meta_stage + Uint32(drain_k) * meta_stage_words,
                                                meta_sf_b)
                                        bulk_s2g_1d(
                                            signals.iterator + Uint32(self.pull_meta_w_words) +
                                            drain_src * Uint32(self.meta_w_rank_words),
                                            meta_stage + Uint32(drain_k) * meta_stage_words + (meta_sf_b // Uint32(4)),
                                            meta_w_b)
                                    any_meta_s2g = True
                            if any_meta_s2g and elect_one_sync():
                                cute.arch.cp_async_bulk_commit_group()
                                cute.arch.cp_async_bulk_wait_group(0)
                            bar_warp_sync()

                    # Sub-phase C: Post-wave parallel local replica `source_idx` builder (`Pass 2`) + single unified `fence_gpu()`
                    if cutlass.const_expr(self.eco):
                        if scan_owned > Uint32(0):
                            if cutlass.const_expr(self.eco_local_rep_idx):
                                n_rep_slots = eco_n_rep
                                if n_rep_slots > Uint32(0):
                                    total_rep_pairs = scan_owned * n_rep_slots
                                    pair_idx = rel_warp
                                    while pair_idx < total_rep_pairs:
                                        rep_k = pair_idx // n_rep_slots
                                        rep_pack = copies_pk[Uint32(s_reps_off) + (pair_idx - rep_k * n_rep_slots)]
                                        slot_ri = rep_pack >> Uint32(16)
                                        rep_src = scan_block + rep_k * Uint32(self.scan_sms)
                                        rep_e = rep_pack & Uint32(0xffff)
                                        rep_cnt = scan_lcnt[rep_k * Uint32(self.route_experts) + rep_e]
                                        rep_valid = scan_ctrl[Uint32(4) + rep_k]
                                        if rep_cnt > Uint32(0) and rep_valid > Uint32(0):
                                            rep_cursor = Uint32(0)
                                            rep_smem_u64 = cute.recast_ptr(
                                                wave_smem_base + rep_k * Uint32(self.wave_stage_words),
                                                dtype=Uint64)
                                            lane_lt2 = (Uint32(1) << lane) - Uint32(1)
                                            rep_idx_base = (slot_ri * Uint32(self.num_ranks) + rep_src) * Uint32(self.capacity)
                                            rep_base = Uint32(0)
                                            while rep_base < rep_valid and rep_cursor < rep_cnt:
                                                rep_pos0 = rep_base + lane * Uint32(4)
                                                w64 = (ld_shared_u64(rep_smem_u64 + (rep_base >> Uint32(2)) + lane)
                                                       if rep_pos0 < rep_valid else Uint64(0xffffffffffffffff))
                                                h0 = (rep_pos0 < rep_valid) and (Uint32(w64 & Uint64(0xffff)) == rep_e)
                                                h1 = (rep_pos0 + Uint32(1) < rep_valid) and (Uint32((w64 >> Uint64(16)) & Uint64(0xffff)) == rep_e)
                                                h2 = (rep_pos0 + Uint32(2) < rep_valid) and (Uint32((w64 >> Uint64(32)) & Uint64(0xffff)) == rep_e)
                                                h3 = (rep_pos0 + Uint32(3) < rep_valid) and (Uint32(w64 >> Uint64(48)) == rep_e)
                                                m0 = Uint32(cute.arch.vote_ballot_sync(h0))
                                                m1 = Uint32(cute.arch.vote_ballot_sync(h1))
                                                m2 = Uint32(cute.arch.vote_ballot_sync(h2))
                                                m3 = Uint32(cute.arch.vote_ballot_sync(h3))
                                                off_l = rep_cursor + (
                                                    Uint32(cute.arch.popc(m0 & lane_lt2)) +
                                                    Uint32(cute.arch.popc(m1 & lane_lt2)) +
                                                    Uint32(cute.arch.popc(m2 & lane_lt2)) +
                                                    Uint32(cute.arch.popc(m3 & lane_lt2)))
                                                if h0:
                                                    source_idx[rep_idx_base + off_l] = rep_pos0
                                                    off_l += Uint32(1)
                                                if h1:
                                                    source_idx[rep_idx_base + off_l] = rep_pos0 + Uint32(1)
                                                    off_l += Uint32(1)
                                                if h2:
                                                    source_idx[rep_idx_base + off_l] = rep_pos0 + Uint32(2)
                                                    off_l += Uint32(1)
                                                if h3:
                                                    source_idx[rep_idx_base + off_l] = rep_pos0 + Uint32(3)
                                                rep_cursor += (
                                                    Uint32(cute.arch.popc(m0)) + Uint32(cute.arch.popc(m1)) +
                                                    Uint32(cute.arch.popc(m2)) + Uint32(cute.arch.popc(m3)))
                                                rep_base += Uint32(128)
                                        if lane == Uint32(0):
                                            scan_rrow32 = signals.iterator + self.eco_recv_count_base // 4 + \
                                                gen * Uint32(self.num_ranks * self.local_experts) + \
                                                slot_ri * Uint32(self.num_ranks) + rep_src
                                            st_global_u32(scan_rrow32, rep_cnt)
                                        pair_idx += scan_warps
                            fence_gpu()
                            if ws_is_plan_cta:
                                sync_aligned(scan_warps_plan * 32, 8)
                            else:
                                sync_aligned(scan_warps_norm * 32, 8)
                            if rel_warp == Uint32(0):
                                for scan_wave2 in cutlass.range_constexpr((self.local_experts + 31) // 32):
                                    scan_e2 = Uint32(scan_wave2 * 32) + lane
                                    scan_pub_ok2 = scan_e2 < Uint32(self.local_experts)
                                    if cutlass.const_expr(self.eco_local_rep_idx):
                                        scan_pub_ok2 = scan_pub_ok2 and (
                                            ((fixed_mask_t[scan_wave2] >> lane) & Uint32(1)) != Uint32(0))
                                    if scan_pub_ok2:
                                        fix_tot_cta = Uint32(0)
                                        for scan_k2 in cutlass.range_constexpr(self.self_route_waves):
                                            scan_src_k2 = scan_block + Uint32(scan_k2 * self.scan_sms)
                                            if scan_src_k2 < Uint32(self.num_ranks):
                                                fix_tot_cta += scan_cnt[scan_src_k2 * Uint32(self.local_experts) + scan_e2]
                                        red_gpu_add_u64(
                                            scan_sum + scan_e2 * Uint32(2),
                                            (Uint64(scan_owned * Uint32(self.dispatch_sms)) << Uint64(32)) | Uint64(fix_tot_cta))
                            elif cutlass.const_expr(self.eco_local_rep_idx):
                                _rep_ws2 = scan_warps - Uint32(1)
                                n_rep_slots2 = eco_n_rep
                                if n_rep_slots2 > Uint32(0) and lane == Uint32(0):
                                    total_rep_pairs2 = scan_owned * n_rep_slots2
                                    pair_idx2 = rel_warp - Uint32(1)
                                    while pair_idx2 < total_rep_pairs2:
                                        rep_k2 = pair_idx2 // n_rep_slots2
                                        rep_pack2 = copies_pk[Uint32(s_reps_off) + (pair_idx2 - rep_k2 * n_rep_slots2)]
                                        slot_ri2 = rep_pack2 >> Uint32(16)
                                        rep_e2 = rep_pack2 & Uint32(0xffff)
                                        rep_cnt2 = scan_lcnt[rep_k2 * Uint32(self.route_experts) + rep_e2]
                                        red_gpu_add_u64(
                                            scan_sum + slot_ri2 * Uint32(2),
                                            (Uint64(self.dispatch_sms) << Uint64(32)) | Uint64(rep_cnt2))
                                        pair_idx2 += _rep_ws2
                if (not ws_plan_thread) and rel_warp < Uint32(self.self_route_waves):
                    tma_store_wait_read_0()
                if not ws_is_plan_cta:
                    cute.arch.sync_threads()
                elif not ws_plan_thread:
                    sync_aligned((self.dispatch_warps - self.eco_plan_warps) * 32, 6)
                # Only the arrival-gate contribution is published here: the rows
                # already went out per wave, and the tagged sum must be added
                # exactly once per (rank, local expert) after the last wave.
            # Reference read_topk_idx: adjacent lanes own adjacent topk
            # entries, so one warp processes floor(32 / topk) tokens per
            # iteration. Lanes past that whole-token group stay inactive.
            # Two tokens per warp iteration: at T=128 the old 32//topk=5
            # chunk left warps 26..63 (CTAs 3..7) idle and piled every
            # emission on ~3 CTAs; 2-token chunks give one chunk per warp.
            tokens_per_warp = max(1, min(32 // self.topk, 2))
            active_route_lanes = tokens_per_warp * self.topk
            route_base = Uint32((block * self.dispatch_warps + physical_warp) *
                                tokens_per_warp)
            route_stride = self.dispatch_sms * self.dispatch_warps * tokens_per_warp
            if cutlass.const_expr(self.eco and not self.self_route):
                # ECO: each logical expert's lowest copy (the canonical row holder; the
                # globally lowest copy is never passive) in smem. The plan role fans the
                # canonical row out to the other replica rows after the rank barrier, so
                # the routing loop below stores once per token.
                for pk_iter in cutlass.range(
                        Uint32(tid), Uint32(self.route_experts),
                        self.dispatch_warps * 32, unroll_full=True):
                    copies_pk[Uint32(pk_iter)] = Uint32(tensor_maps[
                        self.eco_copies_words + Uint32(pk_iter) * Uint32(16)]) & Uint32(0xffff)
            # self-route derives the routes locally, so the source emits none.
            route_end = Uint32(0) if self.self_route else num_tokens
            if cutlass.const_expr(not self.self_route):
                if cutlass.const_expr(self.fused_dispatch):
                    # Fused: one pass does slot allocation + remote index write.
                    # atom_add on the call-cleared send_count word returns the
                    # slot and leaves the running total = this src's count.
                    for route_iter in cutlass.range(
                            route_base, route_end, route_stride, unroll_full=True):
                        route_base = Uint32(route_iter)
                        route_token = route_base + Uint32(lane // self.topk)
                        token_topk = route_base * Uint32(self.topk) + Uint32(lane)
                        if lane < active_route_lanes and route_token < num_tokens:
                            expert = Uint64(routes[token_topk])
                            if cutlass.const_expr(self.eplb):
                                if expert < Uint64(self.eplb_logical):
                                    _ehc = Uint32(s_eplb[Uint32(expert)])
                                    _eik = (_ehc & Uint32(0xffff)) + (
                                        (token_topk + rank_idx) % (_ehc >> Uint32(16)))
                                    _epw = Uint32(s_eplb[Uint32(self.eplb_logical) + (_eik >> Uint32(1))])
                                    expert = Uint64((_epw >> ((_eik & Uint32(1)) * Uint32(16))) & Uint32(0xffff))
                            if expert < Uint64(self.num_ranks * self.local_experts):
                                e32 = Uint32(expert)
                                slot = Uint32(atom_add_u64(
                                    send_ptr + e32 * Uint32(2), Uint64(1)))
                                dst_rank = e32 // Uint32(self.local_experts)
                                dst_local = e32 % Uint32(self.local_experts)
                                dst_base = mapped_peer_base(
                                    peer_ptrs, dst_rank, self.num_ranks)
                                dst_index = cute.make_ptr(
                                    Uint32,
                                    dst_base + Uint64(SIGNAL_OFFSETS['size']) +
                                    Uint64(((dst_local * Uint32(self.num_ranks) +
                                             rank_idx) * Uint32(self.capacity) +
                                            slot) * Uint32(4)),
                                    cute.AddressSpace.gmem)
                                dst_index[0] = token_topk
                        cute.arch.sync_warp()
                else:
                    for route_iter in cutlass.range(
                            route_base, route_end, route_stride, unroll_full=True):
                        route_base = Uint32(route_iter)
                        route_token = route_base + Uint32(lane // self.topk)
                        token_topk = route_base * Uint32(self.topk) + Uint32(lane)
                        if lane < active_route_lanes and route_token < num_tokens:
                            expert = Uint64(routes[token_topk])
                            if cutlass.const_expr(self.eplb):
                                if expert < Uint64(self.eplb_logical):
                                    _ehc = Uint32(s_eplb[Uint32(expert)])
                                    _eik = (_ehc & Uint32(0xffff)) + (
                                        (token_topk + rank_idx) % (_ehc >> Uint32(16)))
                                    _epw = Uint32(s_eplb[Uint32(self.eplb_logical) + (_eik >> Uint32(1))])
                                    expert = Uint64((_epw >> ((_eik & Uint32(1)) * Uint32(16))) & Uint32(0xffff))
                            if expert < Uint64(self.route_experts):
                                atom_shared_add_u32(expert_token_count + Uint32(expert),
                                                    Uint32(1))
                        cute.arch.sync_warp()
            if cutlass.const_expr(not self.self_route):
                cute.arch.sync_threads()
            if cutlass.const_expr(not self.fused_dispatch and not self.self_route):
                # ECO: counts and source-slot spans are per logical expert
                for expert_iter in cutlass.range(
                        Uint32(tid), Uint32(self.route_experts),
                        self.dispatch_warps * 32, unroll_full=True):
                    expert_idx = Uint32(expert_iter)
                    old_send = atom_add_u64(
                        send_ptr + expert_idx * Uint32(2),
                        (Uint64(1) << 32) |
                        Uint64(expert_token_count[expert_idx]))
                    expert_token_count[expert_idx] = Uint32(old_send)
            if cutlass.const_expr(not self.self_route):
                cute.arch.sync_threads()
            route_base = Uint32((block * self.dispatch_warps + physical_warp) *
                                tokens_per_warp)
            pass2_end = route_base if (self.fused_dispatch or
                                       self.self_route) else num_tokens
            for route_iter in cutlass.range(
                    route_base, pass2_end, route_stride, unroll_full=True):
                route_base = Uint32(route_iter)
                route_token = route_base + Uint32(lane // self.topk)
                token_topk = route_base * Uint32(self.topk) + Uint32(lane)
                if lane < active_route_lanes and route_token < num_tokens:
                    expert = Uint64(routes[token_topk])
                    if cutlass.const_expr(self.eplb):
                        if expert < Uint64(self.eplb_logical):
                            _ehc = Uint32(s_eplb[Uint32(expert)])
                            _eik = (_ehc & Uint32(0xffff)) + (
                                (token_topk + rank_idx) % (_ehc >> Uint32(16)))
                            _epw = Uint32(s_eplb[Uint32(self.eplb_logical) + (_eik >> Uint32(1))])
                            expert = Uint64((_epw >> ((_eik & Uint32(1)) * Uint32(16))) & Uint32(0xffff))
                    if cutlass.const_expr(self.eco):
                        # ECO: the source index goes to the logical expert's lowest copy's row
                        # only — the canonical row. The plan role replicates it into the
                        # other copies' rows after the rank barrier (verbatim: every copy
                        # later pulls its quota span of the same canonical order).
                        if expert < Uint64(self.route_experts):
                            slot = atom_shared_add_u32(
                                expert_token_count + Uint32(expert), Uint32(1))
                            raw = copies_pk[Uint32(expert)]
                            dst_rank = raw // Uint32(self.local_experts)
                            dst_local = raw % Uint32(self.local_experts)
                            dst_base = mapped_peer_base(peer_ptrs, dst_rank, self.num_ranks)
                            dst_index = cute.make_ptr(
                                Uint32, dst_base + Uint64(SIGNAL_OFFSETS['size']) +
                                Uint64(((dst_local * Uint32(self.num_ranks) + rank_idx) *
                                        Uint32(self.capacity) + slot) * Uint32(4)),
                                cute.AddressSpace.gmem)
                            dst_index[0] = token_topk
                    elif expert < Uint64(self.num_ranks * self.local_experts):
                        dst_rank = Uint32(expert) // Uint32(self.local_experts)
                        dst_local = Uint32(expert) % Uint32(self.local_experts)
                        slot = atom_shared_add_u32(
                            expert_token_count + Uint32(expert), Uint32(1))
                        dst_base = mapped_peer_base(peer_ptrs, dst_rank, self.num_ranks)
                        dst_index = cute.make_ptr(
                            Uint32, dst_base + Uint64(SIGNAL_OFFSETS['size']) +
                            Uint64(((dst_local * Uint32(self.num_ranks) + rank_idx) *
                                    Uint32(self.capacity) +
                                    slot) *
                                   Uint32(4)), cute.AddressSpace.gmem)
                        dst_index[0] = token_topk
                cute.arch.sync_warp()
            if cutlass.const_expr(self.eco and not self.self_route):
                # Histograms are complete before each CTA writes source indices. The last CTA (typically
                # without source tokens at decode sizes) can publish fixed counts while the other CTAs route.
                # Wait on the histograms' existing arrival tags, not on source-index completion. The existing
                # grid + NVLink barrier below orders BOTH kinds of remote writes before any activation pull.
                if block == self.dispatch_sms - 1:
                    for wave in cutlass.range_constexpr(cute.size(eco_slot_info)):
                        slot_idx = Uint32(tid) + Uint32(wave * self.dispatch_warps * 32)
                        slot_info = eco_slot_info[wave]
                        if (slot_info >> Uint32(31)) != Uint32(0):
                            dst_rank = slot_idx // Uint32(self.local_experts)
                            dst_local = slot_idx % Uint32(self.local_experts)
                            dst_base = mapped_peer_base(peer_ptrs, dst_rank, self.num_ranks)
                            count_ptr = signals.iterator + SIGNAL_OFFSETS['expert_send_count'] // 4 + \
                                (slot_info & Uint32(0x7fffffff)) * Uint32(2)
                            status = ld_volatile_u64(count_ptr)
                            while Uint32(status >> 32) != Uint32(self.dispatch_sms):
                                status = ld_volatile_u64(count_ptr)
                            remote_count = cute.make_ptr(
                                Uint64, dst_base + Uint64(SIGNAL_OFFSETS['expert_recv_count']) +
                                Uint64(gen * Uint32(self.num_ranks * self.local_experts * 8)) +
                                Uint64((rank_idx * Uint32(self.local_experts) + dst_local) *
                                       Uint32(8)), cute.AddressSpace.gmem,
                                assumed_align=8)
                            st_global_u64(remote_count, status & Uint64(0xffffffff))
                            remote_sum = cute.make_ptr(
                                Uint64, dst_base + Uint64(SIGNAL_OFFSETS['expert_recv_count_sum']) +
                                Uint64(gen * Uint32(self.local_experts * 8)) +
                                Uint64(dst_local * Uint32(8)),
                                cute.AddressSpace.gmem, assumed_align=8)
                            atom_sys_add_u64(remote_sum, status)
            if cutlass.const_expr(not (self.scan_nogs and self.self_route)):
                grid_sync(signals, Uint32(block), Uint32(tid), self.dispatch_sms, 0)
            if cutlass.const_expr(not self.eco and not self.self_route):
                # Spread the per-(source, expert) count publish over all
                # dispatch CTAs: CTA b owns a contiguous expert chunk, so the
                # remote count stores/reductions leave block0's warps.
                pub_chunk = (self.num_ranks * self.local_experts +
                             self.dispatch_sms - 1) // self.dispatch_sms
                pub_base = Uint32(block) * Uint32(pub_chunk)
                pub_total = Uint32(self.num_ranks * self.local_experts)
                for expert_iter in cutlass.range(
                        Uint32(tid), Uint32(pub_chunk),
                        self.dispatch_warps * 32, unroll_full=True):
                    pos = pub_base + Uint32(expert_iter)
                    if pos < pub_total:
                        expert_idx = pos
                        dst_rank = expert_idx // Uint32(self.local_experts)
                        dst_local = expert_idx % Uint32(self.local_experts)
                        dst_base = mapped_peer_base(peer_ptrs, dst_rank, self.num_ranks)
                        status = ld_global_u64(
                            signals.iterator + SIGNAL_OFFSETS['expert_send_count'] // 4 +
                            expert_idx * Uint32(2))
                        remote_count = cute.make_ptr(
                            Uint64, dst_base + Uint64(SIGNAL_OFFSETS['expert_recv_count']) +
                            Uint64(gen * Uint32(self.num_ranks * self.local_experts * 8)) +
                            Uint64((rank_idx * Uint32(self.local_experts) + dst_local) *
                                   Uint32(8)), cute.AddressSpace.gmem,
                            assumed_align=8)
                        st_global_u64(remote_count, status & Uint64(0xffffffff))
                # The grid acquire carries all route writes. Each thread's
                # release-scoped reduction orders its own count store first.
                cute.arch.sync_threads()
                for expert_iter in cutlass.range(
                        Uint32(tid), Uint32(pub_chunk),
                        self.dispatch_warps * 32, unroll_full=True):
                    pos = pub_base + Uint32(expert_iter)
                    if pos < pub_total:
                        expert_idx = pos
                        dst_rank = expert_idx // Uint32(self.local_experts)
                        dst_local = expert_idx % Uint32(self.local_experts)
                        dst_base = mapped_peer_base(peer_ptrs, dst_rank, self.num_ranks)
                        status = ld_global_u64(
                            signals.iterator + SIGNAL_OFFSETS['expert_send_count'] // 4 +
                            expert_idx * Uint32(2))
                        remote_sum = cute.make_ptr(
                            Uint64, dst_base + Uint64(SIGNAL_OFFSETS['expert_recv_count_sum']) +
                            Uint64(gen * Uint32(self.local_experts * 8)) +
                            Uint64(dst_local * Uint32(8)),
                            cute.AddressSpace.gmem, assumed_align=8)
                        if cutlass.const_expr(self.fused_dispatch):
                            # Fused counters hold the raw per-src count in the
                            # low word; restate the dispatch_sms arrival tag the
                            # two-pass merge used to accumulate.
                            status = (Uint64(self.dispatch_sms) << Uint64(32)) | \
                                (status & Uint64(0xffffffff))
                        red_release_sys_add_u64(remote_sum, status)
                cute.arch.sync_threads()
            # Each per-expert acquire below imports every rank's route/count
            # stores, replacing the dispatch rank barrier. Include zero-token
            # experts: this join orders prior combine reads before new FC2
            # stores, and generation N's clear before N+2 can publish.
            if cutlass.const_expr(self.eco):
                if block == 0 and tid == 0:
                    pass
            if cutlass.const_expr(self.eco):
                # Replica pulls read canonical source-index rows on the owner rank unless
                # self-route has copied them into their own slots below.
                # All source-index writes precede the first rank barrier. The
                # signed signal and high-bit grid epoch persist between calls.
                if cutlass.const_expr(not self.self_route):
                    nvlink_barrier(signals, peer_ptrs, Uint32(block), Uint32(tid),
                                   self.num_ranks, self.dispatch_sms, self.self_route, True,
                                   rank_idx, 1, self.nvlink_timeout_secs)
            # GCMoEScheduler::fetch_expert_recv_count: each lane caches
            # expert wave*32+lane, including zero for padded lanes.
            if cutlass.const_expr(self.eco_fused_plan and not self.eco_ws_plan):
                if Uint32(block) == Uint32(self.pull_sms):
                    if cutlass.const_expr(not self.eco_local_rep_idx):
                        cute.arch.sync_threads()
                        peers_smem = cute.recast_ptr(pull, dtype=Uint64)
                        if Uint32(tid) < Uint32(self.num_ranks):
                            st_shared_u64(
                                peers_smem + Uint32(tid),
                                mapped_peer_base(peer_ptrs, Uint32(tid), self.num_ranks))
                        cute.arch.sync_threads()
                    if cutlass.const_expr(self.eco_cta15_pull):
                        if Uint32(tid) < Uint32(self.eco_plan_warps * 32):
                            self.eco_plan_kernel.eco_plan_in_role1(
                                cute.recast_ptr(pull, dtype=Uint8),
                                tensor_maps.iterator, signals.iterator, rank_idx)
                    else:
                        self.eco_plan_kernel.eco_plan_in_role1(
                            cute.recast_ptr(pull, dtype=Uint8),
                            tensor_maps.iterator, signals.iterator, rank_idx)
                        cute.arch.sync_threads()
            expert_counts = cute.make_rmem_tensor(
                ((self.local_experts + 31) // 32,), Uint32)
            # ECO: single-copy slot totals from the count table (complete after the barrier), replica slots
            # stay zero until the plan role publishes their quotas
            eco_epoch = Uint32(0)
            eco_fixed_tokens = Uint32(0)
            eco_fixed_m_blocks = Uint32(0)
            eco_plan_loaded = Uint32(0)
            if cutlass.const_expr(self.eco):
                eco_epoch = ld_volatile_u32(signals.iterator + SIGNAL_OFFSETS['recv_parity'] // 4)
                lane_tokens = Uint32(0)
                lane_m_blocks = Uint32(0)
                for wave in cutlass.range_constexpr(
                        (self.local_experts + 31) // 32):
                    slot_idx = Uint32(wave * 32) + lane
                    is_fix_slot = (((fixed_mask_t[wave] >> lane) & Uint32(1)) != Uint32(0)) and (
                        slot_idx < Uint32(self.local_experts))
                    observed = Uint64(0)
                    if is_fix_slot:
                        if cutlass.const_expr(self.self_route and self.gate_gpuacq):
                            while Uint32(observed >> 32) != Uint32(self.dispatch_sms * self.num_ranks):
                                observed = ld_acquire_gpu_u64(recv_ptr + slot_idx * Uint32(2))
                        else:
                            while Uint32(observed >> 32) != Uint32(self.dispatch_sms * self.num_ranks):
                                observed = ld_volatile_u64(recv_ptr + slot_idx * Uint32(2))
                    total = Uint32(0)
                    if is_fix_slot:
                        total = Uint32(observed)
                    expert_counts[wave] = total
                    lane_tokens += total
                    lane_m_blocks += (total + Uint32(self.block_m - 1)) // Uint32(self.block_m)
                eco_fixed_tokens = cute.arch.warp_redux_sync(lane_tokens, 'add')
                eco_fixed_m_blocks = cute.arch.warp_redux_sync(lane_m_blocks, 'add')
            else:
                for wave in cutlass.range_constexpr(
                        (self.local_experts + 31) // 32):
                    expert_idx = Uint32(wave * 32) + lane
                    observed = Uint64(0)
                    if expert_idx < Uint32(self.local_experts):
                        poll_expert = expert_idx
                        wait_start = read_clock64()
                        while Uint32(observed >> 32) != Uint32(
                                self.dispatch_sms * self.num_ranks):
                            observed = ld_volatile_u64(
                                recv_ptr + poll_expert * Uint32(2))
                            if Uint64(read_clock64() - wait_start) >= Uint64(
                                    self.nvlink_timeout_secs * 2000000000):
                                if block == Uint32(0):
                                    cute.printf(
                                        'GC recv-count timeout role=1 rank={} expert={} gen={} observed_hi={} expected={}',
                                        rank_idx, poll_expert, gen, Uint32(observed >> 32),
                                        self.dispatch_sms * self.num_ranks)
                                device_trap()
                        if cutlass.const_expr(self.self_route and self.gate_gpuacq):
                            observed = ld_acquire_gpu_u64(
                                recv_ptr + poll_expert * Uint32(2))
                        else:
                            observed = ld_acquire_sys_u64(
                                recv_ptr + poll_expert * Uint32(2))
                    expert_counts[wave] = Uint32(observed)
            cute.arch.sync_warp()

            if cutlass.const_expr(not (self.eco and self.eco_fast_r3)):
                if block == Uint32(0) and physical_warp == Uint32(0):
                    own_pool_blocks = Uint32(0)
                    for wave in cutlass.range_constexpr(
                            (self.local_experts + 31) // 32):
                        own_pool_blocks += (expert_counts[wave] +
                                            Uint32(self.block_m - 1)) // Uint32(self.block_m)
                    total_pool_blocks = cute.arch.warp_redux_sync(own_pool_blocks, 'add')
                    if lane == Uint32(0):
                        signals[SIGNAL_OFFSETS['routed_pool_blocks'] // 4] = total_pool_blocks

            # One global warp cursor traverses concatenated, unpadded expert
            # tokens; the pool-block prefix advances by each expert's padded
            # M-block count. Only the TMA and final L1 release elect a lane.
            token_idx = Uint32(block) * Uint32(self.dispatch_warps) + Uint32(physical_warp)
            current_expert = Int32(-1)
            cached_rank_expert = Int32(-1)
            # x-order pool: the cursor walks hot positions; cur_expert is the
            # real dst-local expert id used for count/index row lookups.
            cur_expert = Uint32(0)
            expert_start = Uint32(0)
            expert_end = Uint32(0)
            pool_block_offset = Uint32(0)
            pull_phase = Uint32(0)
            rank_waves = (self.num_ranks + 31) // 32
            stored_rank_count = cute.make_rmem_tensor((rank_waves,), Uint32)
            # ECO: replica slots' canonical-order starts, cached with the quotas.
            expert_starts = cute.make_rmem_tensor(
                ((self.local_experts + 31) // 32,), Uint32)
            for wave in cutlass.range_constexpr(cute.size(expert_starts)):
                expert_starts[wave] = Uint32(0)
            # ECO: replica slots' canonical copy as (logical_expert<<16 |
            # global_slot) — static placement data, resolved once here instead
            # of per slot boundary on the pull path.
            eco_canons = cute.make_rmem_tensor(
                ((self.local_experts + 31) // 32,), Uint32)
            for wave in cutlass.range_constexpr(cute.size(eco_canons)):
                eco_canons[wave] = Uint32(0)
            if cutlass.const_expr(self.eco and not self.eco_local_rep_idx):
                for wave in cutlass.range_constexpr(cute.size(eco_canons)):
                    slot_idx = Uint32(wave * 32) + lane
                    is_fix_c = ((fixed_mask_t[wave] >> lane) & Uint32(1)) != Uint32(0)
                    if (not is_fix_c) and \
                            slot_idx < Uint32(self.local_experts):
                        _le = Uint32(copies_pk[Uint32(s_p2l_off) + slot_idx]) & Uint32(0xffff)
                        _gs = Uint32(copies_pk[_le]) & Uint32(0xffff)
                        eco_canons[wave] = (_le << Uint32(16)) | _gs
            # ECO: the cursor enters the replica slots (after every single-copy token) only with the plan
            fixed_pull_warps = (
                self.pull_sms * self.dispatch_warps + (self.dispatch_warps - self.eco_plan_warps)
                if self.eco_cta15_pull else self.pull_sms * self.dispatch_warps)
            # High-CTA striped replica warp bijection (`0 .. dispatch_sms*dispatch_warps - 1`) for `eco_fused_plan`:
            # Spreads replica tokens across idle high CTAs (`hi_base .. pull_sms-1`) FIRST
            # (11 SMs at T<=16, 9 SMs at T<=32, 8 SMs at T>32), then CTA 15 (planner), then fixed-pull CTAs.
            _rep_hi_base = (min(4, self.pull_sms // 2) if self.num_tokens <= 16 else
                            (min(6, self.pull_sms // 2) if self.num_tokens <= 32 else self.pull_sms // 2))
            _rep_hi_cnt = self.pull_sms - _rep_hi_base
            _eco_rwid = Uint32(0)
            if cutlass.const_expr(self.eco_fused_plan and self.eco_modular_pull and self.pull_sms >= 4):
                if eco_fixed_tokens > Uint32(fixed_pull_warps):
                    if cutlass.const_expr(self.eco_cta15_pull):
                        if Uint32(block) == Uint32(self.pull_sms):
                            if Uint32(physical_warp) < Uint32(self.eco_plan_warps):
                                _eco_rwid = Uint32(physical_warp)
                            else:
                                _eco_rwid = Uint32(self.eco_plan_warps + self.pull_sms * self.dispatch_warps) + (
                                    Uint32(physical_warp) - Uint32(self.eco_plan_warps))
                        else:
                            _eco_rwid = Uint32(self.eco_plan_warps) + \
                                Uint32(physical_warp) * Uint32(self.pull_sms) + (Uint32(self.pull_sms - 1) - Uint32(block))
                    else:
                        if Uint32(block) == Uint32(self.pull_sms):
                            _eco_rwid = Uint32(physical_warp)
                        else:
                            _eco_rwid = Uint32(self.dispatch_warps) + \
                                Uint32(physical_warp) * Uint32(self.pull_sms) + (Uint32(self.pull_sms - 1) - Uint32(block))
                elif Uint32(block) == Uint32(self.pull_sms):
                    _eco_rwid = Uint32(self.pull_sms * self.dispatch_warps) + Uint32(physical_warp)
                elif self.num_tokens >= 64 and eco_fixed_tokens <= Uint32((self.pull_sms - 2) * self.dispatch_warps):
                    _eco_rwid = Uint32(physical_warp) * Uint32(self.pull_sms) + (Uint32(self.pull_sms - 1) - Uint32(block))
                elif Uint32(block) >= Uint32(_rep_hi_base):
                    _eco_rwid = Uint32(physical_warp) * Uint32(_rep_hi_cnt) + (Uint32(self.pull_sms - 1) - Uint32(block))
                else:
                    _eco_rwid = Uint32(_rep_hi_cnt * self.dispatch_warps) + \
                        Uint32(physical_warp) * Uint32(_rep_hi_base) + (Uint32(_rep_hi_base - 1) - Uint32(block))
            else:
                _eco_rwid = Uint32(block) * Uint32(self.dispatch_warps) + Uint32(physical_warp)
                if cutlass.const_expr(self.eco_modular_pull):
                    _eco_rwid = Uint32(self.dispatch_sms * self.dispatch_warps - 1) - _eco_rwid
            in_rep_pull = Uint32(0)
            # The pipeline visits a single strided stream and excludes the
            # planner CTA. Reassigning its starting cursors to the scalar
            # replica stripe duplicates some residues and drops others.
            if cutlass.const_expr(self.eco_cta15_pull and not self.use_pull_pipeline):
                if Uint32(block) == Uint32(self.pull_sms):
                    if Uint32(physical_warp) >= Uint32(self.eco_plan_warps):
                        token_idx = Uint32(self.pull_sms * self.dispatch_warps - self.eco_plan_warps) + Uint32(physical_warp)
                    else:
                        token_idx = eco_fixed_tokens + _eco_rwid
                        in_rep_pull = Uint32(1)
                if token_idx >= eco_fixed_tokens and in_rep_pull == Uint32(0):
                    token_idx = eco_fixed_tokens + _eco_rwid
                    in_rep_pull = Uint32(1)
            elif cutlass.const_expr(self.eco_fused_plan and not self.use_pull_pipeline):
                if Uint32(block) >= Uint32(self.pull_sms) or token_idx >= eco_fixed_tokens:
                    token_idx = eco_fixed_tokens + _eco_rwid
                    in_rep_pull = Uint32(1)
            elif cutlass.const_expr(self.eco and not self.use_pull_pipeline):
                if token_idx >= eco_fixed_tokens:
                    in_rep_pull = Uint32(1)
            if cutlass.const_expr(self.eco and not self.use_pull_pipeline):
                if in_rep_pull != Uint32(0):
                    if eco_n_rep > Uint32(0):
                        if eco_plan_loaded == Uint32(0):
                            self._eco_load_plan(signals, rank_idx, eco_epoch,
                                                fixed_mask_t, expert_counts, lane,
                                                expert_starts)
                            eco_plan_loaded = Uint32(1)
                        expert_start = eco_fixed_tokens
                        expert_end = eco_fixed_tokens
                        pool_block_offset = eco_fixed_m_blocks
                        current_expert, expert_start, expert_end, pool_block_offset = \
                            advance_expert(
                                expert_counts, token_idx, current_expert, expert_start,
                                expert_end, pool_block_offset, lane, self.local_experts,
                                self.block_m, True, fixed_mask_t, Uint32(0))
                    else:
                        current_expert = Int32(self.local_experts)
                else:
                    current_expert, expert_start, expert_end, pool_block_offset = \
                        advance_expert(
                            expert_counts, token_idx, current_expert, expert_start,
                            expert_end, pool_block_offset, lane, self.local_experts,
                            self.block_m, True, fixed_mask_t, Uint32(1))
            else:
                current_expert, expert_start, expert_end, pool_block_offset = \
                    advance_expert(
                        expert_counts, token_idx, current_expert, expert_start,
                        expert_end, pool_block_offset, lane, self.local_experts,
                        self.block_m, self.eco, fixed_mask_t, Uint32(1))
            eco_peel_start = Uint32(0)
            eco_canon_rank = rank_idx
            eco_canon_slot = Uint32(0)
            eco_idx_ptr = source_idx.iterator
            slot_total = Uint32(0)
            rep_pfx = Uint32(0)
            rep_tot0 = Uint32(0)
            rep_pfx1 = Uint32(0)
            pc_off = Uint32(0)
            pc_res = Uint32(0)
            pc_abs = Uint32(0)
            if cutlass.const_expr(self.use_pull_pipeline):
                if not self.eco_fused_plan or Uint32(block) < Uint32(self.pull_sms):
                    self._pull_pipeline(
                        signals, peer_ptrs, source_idx, tensor_maps, pull, pull_bar,
                        rank_idx, lane, gen, physical_warp, token_idx,
                        current_expert, expert_start, expert_end, pool_block_offset,
                        stored_rank_count, expert_counts, expert_starts, eco_canons,
                        eco_fixed_tokens, eco_fixed_m_blocks,
                        fixed_mask_t, eco_n_rep, eco_epoch, eco_plan_loaded)
                current_expert = Int32(self.local_experts)
            while current_expert < Int32(self.local_experts):
                if cached_rank_expert != current_expert:
                    cached_rank_expert = current_expert
                    cur_expert = Uint32(current_expert)
                    pc_off = Uint32(0)
                    pc_res = Uint32(0)
                    pc_abs = Uint32(0)
                    if cutlass.const_expr(self.eco):
                        # The plan kernel materializes replica slots' per-source counts into the
                        # native receive-count rows, so every slot reads counts identically.
                        # Replica slots read their source indices from the logical expert's
                        # canonical (lowest) copy's rows on that copy's rank, not their own.
                        eco_peel_start = Uint32(0)
                        eco_slot_expert = Uint32(current_expert)
                        eco_canon_rank = rank_idx
                        eco_canon_slot = Uint32(current_expert)
                        # Per-slot index-row base: own slot's rows for fixed
                        # slots, the canonical owner's rows for replicas.
                        eco_idx_ptr = source_idx.iterator + \
                            Uint32(current_expert) * \
                            Uint32(self.num_ranks * self.capacity)
                        if in_rep_pull != Uint32(0):
                            eco_peel_start = cached_num_tokens(
                                expert_starts, current_expert, lane,
                                self.local_experts)
                            if cutlass.const_expr(not self.eco_local_rep_idx):
                                _pk = cached_num_tokens(
                                    eco_canons, current_expert, lane,
                                    self.local_experts)
                                _le = _pk >> Uint32(16)
                                _gs = _pk & Uint32(0xffff)
                                eco_canon_rank = _gs // Uint32(self.local_experts)
                                eco_canon_slot = _gs % Uint32(self.local_experts)
                                eco_idx_ptr = cute.make_ptr(
                                    Uint32,
                                    mapped_peer_base(peer_ptrs, eco_canon_rank,
                                                     self.num_ranks) +
                                    Uint64(SIGNAL_OFFSETS['size']) +
                                    Uint64(eco_canon_slot) *
                                    Uint64(self.num_ranks * self.capacity * 4),
                                    cute.AddressSpace.gmem)
                                if cutlass.const_expr(not self.eco_owner_gate):
                                    eco_csum_ptr = cute.make_ptr(
                                        Uint64,
                                        mapped_peer_base(peer_ptrs, eco_canon_rank,
                                                         self.num_ranks) +
                                        Uint64(SIGNAL_OFFSETS['expert_recv_count_sum']) +
                                        Uint64(gen * Uint32(self.local_experts) +
                                               eco_canon_slot) * Uint64(8),
                                        cute.AddressSpace.gmem, assumed_align=8)
                                    eco_csum = Uint64(0)
                                    while Uint32(eco_csum >> Uint64(32)) != Uint32(self.dispatch_sms * self.num_ranks):
                                        eco_csum = ld_volatile_u64(eco_csum_ptr)
                                    ld_acquire_sys_u64(eco_csum_ptr)
                    for wave in cutlass.range_constexpr(rank_waves):
                        source_rank = Uint32(wave * 32) + lane
                        stored_rank_count[wave] = Uint32(0)
                        if source_rank < Uint32(self.num_ranks):
                            count_ptr = signals.iterator + \
                                SIGNAL_OFFSETS['expert_recv_count'] // 4 + \
                                gen * Uint32(self.num_ranks * self.local_experts * 2) + \
                                (source_rank * Uint32(self.local_experts) +
                                 cur_expert) * Uint32(2)
                            if cutlass.const_expr(self.eco):
                                if in_rep_pull != Uint32(0):
                                    eco_ptr = signals.iterator + \
                                        self.eco_recv_count_base // 4 + \
                                        gen * Uint32(self.num_ranks * self.local_experts) + \
                                        Uint32(current_expert) * Uint32(self.num_ranks) + source_rank
                                    stored_rank_count[wave] = ld_global_u32(eco_ptr)
                                else:
                                    stored_rank_count[wave] = Uint32(
                                        ld_global_u64(count_ptr))
                            else:
                                stored_rank_count[wave] = Uint32(
                                    ld_global_u64(count_ptr))
                    if cutlass.const_expr(self.eco_rank_major_rep):
                        if in_rep_pull != Uint32(0):
                            rep_pfx = warp_inclusive_sum(stored_rank_count[0], lane)
                            if cutlass.const_expr(self.num_ranks > 32):
                                rep_tot0 = cute.arch.shuffle_sync(rep_pfx, Uint32(31))
                                rep_pfx1 = rep_tot0 + warp_inclusive_sum(stored_rank_count[1], lane)
                received = expert_end - expert_start
                pull_token = token_idx - expert_start
                pool_block = pool_block_offset + pull_token // self.block_m
                pool_token = pool_block * Uint32(self.block_m) + pull_token % Uint32(self.block_m)
                ring_block = pool_block % self.ring_blocks
                generation = pool_block // self.ring_blocks

                peel_abs = Uint32(pull_token) + eco_peel_start
                peel_offset = pc_off
                peel_slot = pc_res + (peel_abs - pc_abs)
                selected = False
                src_rank = Uint32(0)
                src_slot = Uint32(0)
                if cutlass.const_expr(self.eco_rank_major_rep):
                    if in_rep_pull != Uint32(0):
                        # O(1) rank-major contiguous prefix-sum lookup for ECO replica slots:
                        # eliminates peel iterations and keeps each rank's tokens in one contiguous slice.
                        if cutlass.const_expr(self.num_ranks <= 32):
                            _pm = Uint32(cute.arch.vote_ballot_sync(rep_pfx > peel_abs))
                            src_rank = warp_first_set_bit(_pm)
                            _prev_pfx = cute.arch.shuffle_sync(rep_pfx - stored_rank_count[0], src_rank)
                            src_slot = peel_abs - _prev_pfx
                        else:
                            if peel_abs < rep_tot0:
                                _pm = Uint32(cute.arch.vote_ballot_sync(rep_pfx > peel_abs))
                                src_rank = warp_first_set_bit(_pm)
                                _prev_pfx = cute.arch.shuffle_sync(rep_pfx - stored_rank_count[0], src_rank)
                                src_slot = peel_abs - _prev_pfx
                            else:
                                _pm = Uint32(cute.arch.vote_ballot_sync(rep_pfx1 > peel_abs))
                                _r1 = warp_first_set_bit(_pm)
                                src_rank = Uint32(32) + _r1
                                _prev_pfx = cute.arch.shuffle_sync(rep_pfx1 - stored_rank_count[1], _r1)
                                src_slot = peel_abs - _prev_pfx
                        selected = True
                elif cutlass.const_expr(self.eco_peel_bs):
                    if in_rep_pull != Uint32(0):
                        # O(log T) level-major binary search fallback when local_rep is disabled.
                        lane_max = Uint32(0)
                        for wave in cutlass.range_constexpr(rank_waves):
                            lane_max = max(lane_max, stored_rank_count[wave])
                        bs_hi = cute.arch.warp_redux_sync(lane_max, 'max')
                        bs_lo = Uint32(0)
                        bs_nlo = Uint32(0)
                        while bs_lo < bs_hi:
                            bs_mid = (bs_lo + bs_hi + Uint32(1)) // Uint32(2)
                            lane_n = Uint32(0)
                            for wave in cutlass.range_constexpr(rank_waves):
                                lane_n += min(stored_rank_count[wave], bs_mid)
                            bs_n = cute.arch.warp_redux_sync(lane_n, 'add')
                            if bs_n <= peel_abs:
                                bs_lo = bs_mid
                                bs_nlo = bs_n
                            else:
                                bs_hi = bs_mid - Uint32(1)
                        bs_pos = peel_abs - bs_nlo
                        bs_seen = Uint32(0)
                        for wave in cutlass.range_constexpr(rank_waves):
                            bs_mask = Uint32(cute.arch.vote_ballot_sync(
                                stored_rank_count[wave] > bs_lo))
                            bs_act = Uint32(cute.arch.popc(bs_mask))
                            if bs_pos >= bs_seen and bs_pos < bs_seen + bs_act:
                                src_rank = Uint32(wave * 32) + warp_nth_set_bit(
                                    bs_mask, bs_pos - bs_seen + Uint32(1))
                            bs_seen += bs_act
                        src_slot = bs_lo
                        selected = True
                while not selected:
                    lane_active = Uint32(0)
                    lane_minimum = Uint32(0xffffffff)
                    for wave in cutlass.range_constexpr(rank_waves):
                        count = stored_rank_count[wave] - min(stored_rank_count[wave], peel_offset)
                        lane_active += Uint32(1) if count > Uint32(0) else Uint32(0)
                        if count > Uint32(0):
                            lane_minimum = min(lane_minimum, count)
                    active = cute.arch.warp_redux_sync(lane_active, 'add')
                    minimum = cute.arch.warp_redux_sync(lane_minimum, 'min')
                    round_tokens = active * minimum
                    if peel_slot < round_tokens:
                        position = peel_slot % active
                        seen = Uint32(0)
                        for wave in cutlass.range_constexpr(rank_waves):
                            mask = Uint32(cute.arch.vote_ballot_sync(
                                stored_rank_count[wave] > peel_offset))
                            wave_active = Uint32(cute.arch.popc(mask))
                            if position >= seen and position < seen + wave_active:
                                src_rank = Uint32(wave * 32) + warp_nth_set_bit(
                                    mask, position - seen + Uint32(1))
                            seen += wave_active
                        src_slot = peel_offset + peel_slot // active
                        selected = True
                    else:
                        peel_slot -= round_tokens
                        peel_offset += minimum
                pc_off = peel_offset
                pc_res = peel_slot
                pc_abs = peel_abs
                token_topk = Uint32(0)
                if cutlass.const_expr(self.eco and not self.eco_local_rep_idx):
                    # Fixed slots resolve to their own rows, replica slots to
                    # the canonical copy's rows — both via the per-slot base.
                    token_topk = Uint32(eco_idx_ptr[
                        Uint32(src_rank) * Uint32(self.capacity) + src_slot])
                else:
                    token_topk = source_idx[(cur_expert * Uint32(self.num_ranks) +
                                             src_rank) * Uint32(self.capacity) + src_slot]
                src_token = token_topk // Uint32(self.topk)
                topk_slot = token_topk % Uint32(self.topk)
                if generation > 0:
                    empty_ptr = signals.iterator + \
                        SIGNAL_OFFSETS['l1_empty_count'] // 4 + ring_block
                    target = generation * (2 * self.intermediate // 128)
                    while ld_acquire_gpu_u32(empty_ptr) < target:
                        pass
                src_base = mapped_peer_base(peer_ptrs, src_rank, self.num_ranks)
                src_x = cute.make_ptr(
                    Uint32, src_base + Uint64(self.input_x_words * 4) +
                    Uint64(src_token) * Uint64(self.hidden),
                    cute.AddressSpace.gmem, assumed_align=16)
                dst_x = cute.recast_ptr(
                    cute.recast_ptr(signals.iterator, dtype=Uint8) +
                    Uint64(self.l1_x_words) * Uint64(4) +
                    Uint64(pool_token % self.ring_tokens) * Uint64(self.hidden),
                    dtype=Uint32)
                warp_pull = pull + physical_warp * self.pull_stages * \
                    (self.pull_bytes // 4)
                warp_bar = pull_bar + physical_warp * self.pull_stages
                if elect_one_sync():
                    for chunk in cutlass.range_constexpr(self.pull_chunks):
                        byte_words = chunk * (self.pull_bytes // 4)
                        bulk_g2s_1d(warp_pull, src_x + byte_words,
                                     Uint32(self.pull_bytes), warp_bar)
                        cute.arch.mbarrier_arrive_and_expect_tx(warp_bar, self.pull_bytes)
                        if chunk + 1 < self.pull_chunks:
                            cute.arch.mbarrier_wait(warp_bar, pull_phase)
                            pull_phase ^= Uint32(1)
                            bulk_s2g_1d(dst_x + byte_words, warp_pull,
                                         Uint32(self.pull_bytes))
                            cute.arch.cp_async_bulk_commit_group()
                            cute.arch.cp_async_bulk_wait_group(0)
                cute.arch.sync_warp()

                sf_row = ring_block * ((self.block_m + 127) // 128 * 128) + \
                    ((pull_token % self.block_m) & ~127) + \
                    ((pull_token % self.block_m) & 31) * 4 + \
                    (((pull_token % self.block_m) >> 5) & 3)
                remote_sf_base = src_base + Uint64(self.input_sf_words * 4) + \
                    Uint64(src_token) * Uint64(self.hidden // 128 * 4)
                remote_weight = cute.make_ptr(
                    Uint32, src_base + Uint64(self.input_weight_words * 4) +
                    Uint64(token_topk) * Uint64(4), cute.AddressSpace.gmem)
                weight = remote_weight[0]
                if cutlass.const_expr((self.hidden // 128) % 4 == 0):
                    sf_vectors = self.hidden // 512
                    for q_round in cutlass.range(
                            (sf_vectors + 31) // 32, unroll_full=True):
                        q = q_round * 32 + lane
                        if q < sf_vectors:
                            remote_vec = cute.make_ptr(
                                Uint32, remote_sf_base + Uint64(q * Uint32(16)),
                                cute.AddressSpace.gmem, assumed_align=16)
                            values = ld_global_u32x4(remote_vec)
                            for component in cutlass.range_constexpr(4):
                                sf_col = q * 4 + component
                                if cutlass.const_expr(self.wide_l1_sf):
                                    l1_sf_bytes = cute.recast_ptr(
                                        signals.iterator, dtype=Uint8) + \
                                        Uint64(self.l1_sf_words) * Uint64(4)
                                    sf_word = Uint64(sf_col) * \
                                        Uint64(self.sf_ring_tokens) + Uint64(sf_row)
                                    cute.recast_ptr(
                                        l1_sf_bytes + sf_word * Uint64(4),
                                        dtype=Uint32)[0] = values[component]
                                else:
                                    signals[self.l1_sf_words +
                                            sf_col * self.sf_ring_tokens + sf_row] = \
                                        values[component]
                else:
                    for sf_round in cutlass.range(
                            (self.hidden // 128 + 31) // 32, unroll_full=True):
                        sf_col = sf_round * 32 + lane
                        if sf_col < self.hidden // 128:
                            remote_word = cute.make_ptr(
                                Uint32, remote_sf_base + Uint64(sf_col * Uint32(4)),
                                cute.AddressSpace.gmem, assumed_align=4)
                            if cutlass.const_expr(self.wide_l1_sf):
                                l1_sf_bytes = cute.recast_ptr(
                                    signals.iterator, dtype=Uint8) + \
                                    Uint64(self.l1_sf_words) * Uint64(4)
                                sf_word = Uint64(sf_col) * \
                                    Uint64(self.sf_ring_tokens) + Uint64(sf_row)
                                cute.recast_ptr(
                                    l1_sf_bytes + sf_word * Uint64(4),
                                    dtype=Uint32)[0] = remote_word[0]
                            else:
                                signals[self.l1_sf_words +
                                        sf_col * self.sf_ring_tokens + sf_row] = \
                                    remote_word[0]
                cute.arch.sync_warp()
                if elect_one_sync():
                    signals[self.l1_weight_words + pool_token % self.ring_tokens] = weight
                    signals[self.metadata_words + pool_token * 3] = src_rank
                    signals[self.metadata_words + pool_token * 3 + 1] = src_token
                    signals[self.metadata_words + pool_token * 3 + 2] = topk_slot
                    # The last remote G2S overlapped weight/SF work. Drain
                    # it, store the chunk, then publish W1 after S2G finishes.
                    cute.arch.mbarrier_wait(warp_bar, pull_phase)
                    pull_phase ^= Uint32(1)
                    final_byte_words = (self.pull_chunks - 1) * (self.pull_bytes // 4)
                    bulk_s2g_1d(dst_x + final_byte_words, warp_pull,
                                 Uint32(self.pull_bytes))
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0)
                    is_last_token = token_idx == expert_end - Uint32(1)
                    full_increment = Uint32(self.block_m) - (pull_token % self.block_m) \
                        if is_last_token else Uint32(1)
                    red_release_gpu_add_u32(
                        signals.iterator + SIGNAL_OFFSETS['l1_full_count'] // 4 + ring_block,
                        Uint32(full_increment))
                cute.arch.sync_warp()
                if cutlass.const_expr(self.eco_fused_plan):
                    if in_rep_pull == Uint32(0):
                        token_idx += Uint32(fixed_pull_warps)
                    else:
                        token_idx += Uint32(self.dispatch_sms * self.dispatch_warps)
                else:
                    token_idx += Uint32(self.pull_sms * self.dispatch_warps)
                if cutlass.const_expr(self.eco):
                    if in_rep_pull == Uint32(0) and token_idx >= eco_fixed_tokens:
                        if cutlass.const_expr(self.eco_fused_plan):
                            token_idx = eco_fixed_tokens + _eco_rwid
                        in_rep_pull = Uint32(1)
                        cached_rank_expert = Int32(-1)
                        if eco_n_rep > Uint32(0):
                            if eco_plan_loaded == Uint32(0):
                                self._eco_load_plan(signals, rank_idx, eco_epoch,
                                                    fixed_mask_t, expert_counts, lane,
                                                    expert_starts)
                                eco_plan_loaded = Uint32(1)
                            current_expert = Int32(-1)
                            expert_start = eco_fixed_tokens
                            expert_end = eco_fixed_tokens
                            pool_block_offset = eco_fixed_m_blocks
                        else:
                            current_expert = Int32(self.local_experts)
                    if not (in_rep_pull != Uint32(0) and eco_n_rep == Uint32(0)):
                        current_expert, expert_start, expert_end, pool_block_offset = \
                            advance_expert(
                                expert_counts, token_idx, current_expert, expert_start,
                                expert_end, pool_block_offset, lane, self.local_experts,
                                self.block_m, True, fixed_mask_t, Uint32(1) - in_rep_pull)
                else:
                    current_expert, expert_start, expert_end, pool_block_offset = \
                        advance_expert(
                            expert_counts, token_idx, current_expert, expert_start,
                            expert_end, pool_block_offset, lane, self.local_experts,
                            self.block_m)
        elif cutlass.const_expr(self.role == 2):
            if physical_warp == 0:
                # Each descriptor has its own aligned by-value kernel
                # parameter, in the configuration's map order.
                prefetch_tensormap(tensor_maps.iterator)
                prefetch_tensormap(tensor_map_1.iterator)
                prefetch_tensormap(tensor_map_2.iterator)
                prefetch_tensormap(tensor_map_3.iterator)
                prefetch_tensormap(tensor_map_4.iterator)
                prefetch_tensormap(tensor_map_5.iterator)
                prefetch_tensormap(tensor_map_6.iterator)
                prefetch_tensormap(tensor_map_7.iterator)
                prefetch_tensormap(tensor_map_8.iterator)
                prefetch_tensormap(tensor_map_9.iterator)
                prefetch_tensormap(tensor_map_10.iterator)
                prefetch_tensormap(tensor_map_11.iterator)
                prefetch_tensormap(tensor_map_12.iterator)
                prefetch_tensormap(tensor_map_13.iterator)
                prefetch_tensormap(tensor_map_14.iterator)
                prefetch_tensormap(tensor_map_15.iterator)
                prefetch_tensormap(tensor_map_16.iterator)
                prefetch_tensormap(tensor_map_17.iterator)
                if cutlass.const_expr(self.use_small_tile_path):
                    prefetch_tensormap(tensor_map_18.iterator)
                    prefetch_tensormap(tensor_map_19.iterator)
                    prefetch_tensormap(tensor_map_20.iterator)
                    prefetch_tensormap(tensor_map_21.iterator)
            smem = cutlass.utils.SmemAllocator()
            slab = cute.recast_ptr(
                smem.allocate(self.shared_layout.field_end, 1024), dtype=Uint8)
            full = cute.recast_ptr(slab + self.shared_layout.task_full, dtype=Uint64)
            empty = cute.recast_ptr(slab + self.shared_layout.task_empty, dtype=Uint64)
            task = cute.recast_ptr(slab + self.shared_layout.tasks, dtype=Uint32)
            cd_smem = slab + self.shared_layout.cd
            data_a = slab + self.shared_layout.data_a
            data_b = slab + self.shared_layout.data_b
            data_sfa = cute.recast_ptr(slab + self.shared_layout.data_sfa, dtype=Uint32)
            data_sfb = cute.recast_ptr(slab + self.shared_layout.data_sfb, dtype=Uint32)
            epi_amax = cute.recast_ptr(slab + self.shared_layout.amax, dtype=Float32)
            data_full = cute.recast_ptr(slab + self.shared_layout.data_full, dtype=Uint64)
            data_empty = cute.recast_ptr(slab + self.shared_layout.data_empty, dtype=Uint64)
            accum_full = cute.recast_ptr(slab + self.shared_layout.accum_full, dtype=Uint64)
            accum_empty = cute.recast_ptr(slab + self.shared_layout.accum_empty, dtype=Uint64)
            tptr = cute.recast_ptr(slab + self.shared_layout.tmem_ptr, dtype=Uint32)
            cta_rank, _, _ = cute.arch.block_in_cluster_idx()
            self._initialize_shared_storage(slab, Uint32(physical_warp), Uint32(lane), signals)
            # Warpgroup-uniform deallocation/allocation. The first WG
            # runs load/MMA/scheduler; the other two run epilogue.
            if physical_warp < 4:
                warpgroup_reg_dealloc(self.non_epi_registers)
            else:
                warpgroup_reg_alloc(self.epi_registers)
            iteration = Uint32(0)
            # Dual-buffered receive sums: poll the generation selected by
            # the persistent parity word (volatile read, fresh from L2).
            gen = ld_volatile_u32(
                signals.iterator + SIGNAL_OFFSETS['recv_parity'] // 4) & Uint32(1)
            recv_ptr = signals.iterator + SIGNAL_OFFSETS['expert_recv_count_sum'] // 4 + \
                gen * Uint32(self.local_experts * 2)
            l1_count_ptr = signals.iterator + SIGNAL_OFFSETS['l1_task_count'] // 4
            l2_count_ptr = signals.iterator + SIGNAL_OFFSETS['l2_task_count'] // 4
            shared_l1_count_ptr = signals.iterator + SIGNAL_OFFSETS['shared_l1_task_count'] // 4
            shared_l2_count_ptr = signals.iterator + SIGNAL_OFFSETS['shared_l2_task_count'] // 4
            expert_counts = cute.make_rmem_tensor(
                ((self.local_experts + 31) // 32,), Uint32)
            if cta_rank == 0 and physical_warp == 3:
                schedule_tasks(
                    task, full, empty, recv_ptr, l1_count_ptr, l2_count_ptr,
                    shared_l1_count_ptr, shared_l2_count_ptr, expert_counts,
                    iteration, Int32(lane), Int32(block + self.cta_base), num_tokens,
                    self.block_m, self.compute_sms, self.dispatch_sms,
                    self.hidden, self.intermediate, self.l1_clusters, self.l2_clusters,
                    self.local_experts, self.num_ranks, self.shared_experts,
                    self.eco, signals.iterator, rank_idx, self.eco_base, eco_fixed_slots,
                    self.eco_light_wait, self.shared_dynamic,
                    self.self_route and self.gate_gpuacq,
                    self.shared_block_m,
                )
            # The same two-slot task stream drives both TMA producer warps
            # and the leader MMA warp. All three consume every valid phase.
            if physical_warp == 0:
                task_words = cute.make_tensor(task, cute.make_layout((16,)))
                dw_t0 = Uint64(0)     # K-block data-wait start (shared tasks only)
                task_iter = Uint32(0)
                data_stage = Uint32(0)
                data_phase = Uint32(0)
                running = True
                while running:
                    task_stage = task_iter % Uint32(2)
                    cute.arch.mbarrier_wait(full + task_stage,
                                            (task_iter // Uint32(2)) % Uint32(2))
                    task_phase = task_words[task_stage * 8]
                    running = task_phase != Uint32(GCBlockPhase.None_)
                    if running:
                        pool_block = Uint32(task_words[task_stage * 8 + 4])
                        valid_m = Uint32(task_words[task_stage * 8 + 5])
                        m_block = Uint32(task_words[task_stage * 8 + 2])
                        shape_k = Uint32(task_words[task_stage * 8 + 7])
                        n_cluster = Uint32(task_words[task_stage * 8 + 3])
                        local_expert = Uint32(task_words[task_stage * 8 + 1])
                        is_shared = Uint32(0)
                        if cutlass.const_expr(self.shared_experts > 0):
                            is_shared = Uint32(1) if task_phase >= \
                                Uint32(GCBlockPhase.SharedLinear1) else Uint32(0)
                        block_idx = pool_block % Uint32(self.ring_blocks)

                        if cutlass.const_expr(self.shared_experts > 0):
                            if is_shared != Uint32(0):
                                block_idx = pool_block
                        activation_map = tensor_maps.iterator
                        activation_sf_map = tensor_map_1.iterator
                        weight_map = tensor_map_2.iterator
                        weight_sf_map = tensor_map_3.iterator
                        if task_phase == Uint32(GCBlockPhase.Linear2):
                            activation_map = tensor_map_5.iterator
                            activation_sf_map = tensor_map_6.iterator
                            weight_map = tensor_map_7.iterator
                            weight_sf_map = tensor_map_8.iterator
                        if cutlass.const_expr(self.shared_experts > 0):
                            if task_phase == Uint32(GCBlockPhase.SharedLinear1):
                                activation_map = tensor_map_9.iterator
                                activation_sf_map = tensor_map_10.iterator
                                weight_map = tensor_map_11.iterator
                                weight_sf_map = tensor_map_12.iterator
                            elif task_phase == Uint32(GCBlockPhase.SharedLinear2):
                                activation_map = tensor_map_14.iterator
                                activation_sf_map = tensor_map_15.iterator
                                weight_map = tensor_map_16.iterator
                                weight_sf_map = tensor_map_17.iterator
                        # The MMA B operand consumes N/2 rows from each CTA.
                        # Keep the original stage pitch and full shared/fallback maps.
                        activation_rows = Uint32(self.block_m // 2)
                        if cutlass.const_expr(self.shared_experts > 0 and self.shared_block_m != self.block_m):
                            if is_shared != Uint32(0):
                                activation_rows = Uint32(self.shared_block_m // 2)
                        if cutlass.const_expr(self.use_small_tile_path):
                            if is_shared == Uint32(0) and valid_m <= Uint32(32):
                                activation_rows = Uint32(16)
                                activation_map = tensor_map_18.iterator
                                if task_phase == Uint32(GCBlockPhase.Linear2):
                                    activation_map = tensor_map_19.iterator
                        if cutlass.const_expr(self.use_small_tile_path and self.block_m > 48):
                            if is_shared == Uint32(0) and valid_m > Uint32(32) and valid_m <= Uint32(48):
                                activation_rows = Uint32(24)
                                activation_map = tensor_map_20.iterator
                                if task_phase == Uint32(GCBlockPhase.Linear2):
                                    activation_map = tensor_map_21.iterator
                        # Keep this pair generic for the entire K loop.
                        # The conversion is full-warp, before elected TMA.
                        activation_map = generic_tensormap_ptr(activation_map)
                        activation_sf_map = generic_tensormap_ptr(activation_sf_map)
                        if task_phase == Uint32(GCBlockPhase.Linear1):
                            l1_full_ptr = signals.iterator + \
                                SIGNAL_OFFSETS['l1_full_count'] // 4 + block_idx
                            required = self.block_m * \
                                (pool_block // Uint32(self.ring_blocks) + Uint32(1))
                            while ld_acquire_gpu_u32(l1_full_ptr) != required:
                                pass
                        if cutlass.const_expr(self.shared_experts > 0):
                            if task_phase == Uint32(GCBlockPhase.SharedLinear2):
                                shared_full_ptr = signals.iterator + \
                                    SIGNAL_OFFSETS['shared_l2_full_count'] // 4 + block_idx
                                while ld_acquire_gpu_u32(shared_full_ptr) != \
                                        self.l1_clusters * self.shared_experts * 2:
                                    pass
                        # GCL2KBlockDependency belongs to this task, so
                        # the observed XOR-normalized mask survives all
                        # K128 waits and is reset for the next task.
                        mask_ptr = signals.iterator + \
                            SIGNAL_OFFSETS['l2_full_mask'] // 4 + \
                            (pool_block % Uint32(self.ring_blocks)) * 2
                        generation = pool_block // Uint32(self.ring_blocks)
                        expected = Uint64(0) if (generation & Uint32(1)) != Uint32(0) \
                            else Uint64(self.l1_full_mask)
                        pending = Uint64(self.l1_full_mask)
                        k_block = Uint32(0)
                        while k_block < shape_k // Uint32(128):
                            if task_phase == Uint32(GCBlockPhase.Linear2):
                                required_mask = Uint64(3) << (k_block * Uint32(2))
                                while (pending & required_mask) != Uint64(0):
                                    pending = ld_acquire_gpu_u64(mask_ptr) ^ expected
                            load_mixed_k128_tma(
                                activation_map, activation_sf_map,
                                weight_map, weight_sf_map,
                                data_a + data_stage * (self.storage_block_m // 2 * 128),
                                data_sfa + data_stage * self.sf_block_m,
                                data_b + data_stage * (128 * 128),
                                data_sfb + data_stage * 128,
                                data_full + data_stage, data_empty + data_stage,
                                k_block, data_phase, block_idx,
                                n_cluster * Uint32(2) + cta_rank,
                                local_expert, valid_m, activation_rows, shape_k,
                                is_shared, cta_rank, 0,
                                self.block_m, self.routed_sf_block_m,
                                self.shared_weight_gran_k,
                                self.shared_experts > 0,
                                self._shared_cache_hint(),
                                self.routed_weight_linger,
                                self.shared_block_m,
                                self.shared_sf_block_m)
                            data_stage = Uint32(0) if data_stage == \
                                Uint32(self.math_stages - 1) else data_stage + Uint32(1)
                            data_phase ^= Uint32(data_stage == Uint32(0))
                            k_block += Uint32(1)
                    task_iter += Uint32(1)
            elif physical_warp == 1:
                task_words = cute.make_tensor(task, cute.make_layout((16,)))
                dw_t0 = Uint64(0)     # K-block data-wait start (shared tasks only)
                task_iter = Uint32(0)
                data_stage = Uint32(0)
                data_phase = Uint32(0)
                running = True
                while running:
                    task_stage = task_iter % Uint32(2)
                    cute.arch.mbarrier_wait(full + task_stage,
                                            (task_iter // Uint32(2)) % Uint32(2))
                    task_phase = task_words[task_stage * 8]
                    running = task_phase != Uint32(GCBlockPhase.None_)
                    if running:
                        pool_block = Uint32(task_words[task_stage * 8 + 4])
                        valid_m = Uint32(task_words[task_stage * 8 + 5])
                        m_block = Uint32(task_words[task_stage * 8 + 2])
                        shape_k = Uint32(task_words[task_stage * 8 + 7])
                        n_cluster = Uint32(task_words[task_stage * 8 + 3])
                        local_expert = Uint32(task_words[task_stage * 8 + 1])
                        is_shared = Uint32(0)
                        if cutlass.const_expr(self.shared_experts > 0):
                            is_shared = Uint32(1) if task_phase >= \
                                Uint32(GCBlockPhase.SharedLinear1) else Uint32(0)
                        block_idx = pool_block % Uint32(self.ring_blocks)

                        if cutlass.const_expr(self.shared_experts > 0):
                            if is_shared != Uint32(0):
                                block_idx = pool_block
                        activation_map = tensor_maps.iterator
                        activation_sf_map = tensor_map_1.iterator
                        weight_map = tensor_map_2.iterator
                        weight_sf_map = tensor_map_3.iterator
                        if task_phase == Uint32(GCBlockPhase.Linear2):
                            activation_map = tensor_map_5.iterator
                            activation_sf_map = tensor_map_6.iterator
                            weight_map = tensor_map_7.iterator
                            weight_sf_map = tensor_map_8.iterator
                        if cutlass.const_expr(self.shared_experts > 0):
                            if task_phase == Uint32(GCBlockPhase.SharedLinear1):
                                activation_map = tensor_map_9.iterator
                                activation_sf_map = tensor_map_10.iterator
                                weight_map = tensor_map_11.iterator
                                weight_sf_map = tensor_map_12.iterator
                            elif task_phase == Uint32(GCBlockPhase.SharedLinear2):
                                activation_map = tensor_map_14.iterator
                                activation_sf_map = tensor_map_15.iterator
                                weight_map = tensor_map_16.iterator
                                weight_sf_map = tensor_map_17.iterator
                        weight_map = generic_tensormap_ptr(weight_map)
                        weight_sf_map = generic_tensormap_ptr(weight_sf_map)
                        k_block = Uint32(0)
                        while k_block < shape_k // Uint32(128):
                            # The weight loader ignores the activation geometry.
                            load_mixed_k128_tma(
                                activation_map, activation_sf_map,
                                weight_map, weight_sf_map,
                                data_a + data_stage * (self.storage_block_m // 2 * 128),
                                data_sfa + data_stage * self.sf_block_m,
                                data_b + data_stage * (128 * 128),
                                data_sfb + data_stage * 128,
                                data_full + data_stage, data_empty + data_stage,
                                k_block, data_phase, block_idx,
                                n_cluster * Uint32(2) + cta_rank,
                                local_expert, valid_m, Uint32(0), shape_k,
                                is_shared, cta_rank, 1,
                                self.block_m, self.routed_sf_block_m,
                                self.shared_weight_gran_k,
                                self.shared_experts > 0,
                                self._shared_cache_hint(),
                                self.routed_weight_linger,
                                self.shared_block_m,
                                self.shared_sf_block_m)
                            data_stage = Uint32(0) if data_stage == \
                                Uint32(self.math_stages - 1) else data_stage + Uint32(1)
                            data_phase ^= Uint32(data_stage == Uint32(0))
                            k_block += Uint32(1)
                    task_iter += Uint32(1)
            if cta_rank == 0 and physical_warp == 2:
                task_words = cute.make_tensor(task, cute.make_layout((16,)))
                # Create the two swapped K-major data descriptor bases
                # once for the persistent leader MMA warp.
                weight_desc_base = kmajor_smem_desc(
                    data_b, Uint32(1024), True, Uint32(0))
                activation_desc_base = kmajor_smem_desc(
                    data_a, Uint32(1024), True, Uint32(0))
                data_desc_hi = (weight_desc_base >> Uint64(32)) << Uint64(32)
                sf_desc_hi = kmajor_smem_desc_from_start(
                    Uint32(0), Uint32(128), False)
                dw_t0 = Uint64(0)     # K-block data-wait start (shared tasks only)
                task_iter = Uint32(0)
                data_stage = Uint32(0)
                data_phase = Uint32(0)
                running = True
                while running:
                    task_stage = task_iter % Uint32(2)
                    cute.arch.mbarrier_wait(full + task_stage,
                                            (task_iter // Uint32(2)) % Uint32(2))
                    task_phase = task_words[task_stage * 8]
                    running = task_phase != Uint32(GCBlockPhase.None_)
                    if running:
                        valid_m = Uint32(task_words[task_stage * 8 + 5])
                        m_block = Uint32(task_words[task_stage * 8 + 2])
                        shape_k = Uint32(task_words[task_stage * 8 + 7])
                        is_shared = Uint32(0)
                        if cutlass.const_expr(self.shared_experts > 0):
                            is_shared = Uint32(1) if task_phase >= \
                                Uint32(GCBlockPhase.SharedLinear1) else Uint32(0)
                        num_k_blocks = shape_k // Uint32(128)
                        weight_format = Uint32(5)
                        if cutlass.const_expr(self.shared_experts > 0):
                            weight_format = select_weight_format(is_shared)
                        aligned_n = (valid_m + Uint32(15)) & Uint32(~15)
                        instr_desc_base = blockscaled_instr_desc_hi(
                            aligned_n, weight_format, Uint32(0), Uint32(0))
                        accum_stage = task_iter % Uint32(self.accum_stages)
                        accum_phase = (task_iter // Uint32(self.accum_stages)) % Uint32(2)
                        cute.arch.mbarrier_wait(accum_empty + accum_stage,
                                                accum_phase ^ Uint32(1))
                        tcgen05_after_thread_sync()
                        # Unroll K128 MMA stages by the configured group size.
                        for k_iter in cutlass.range(
                                Int32(0), Int32(num_k_blocks),
                                Int32(1), unroll=4):
                            k_block = Uint32(k_iter)
                            cute.arch.mbarrier_wait(data_full + data_stage,
                                                    data_phase)
                            # Keep descriptor layout bits fixed and
                            # advance only the 16-byte SMEM address field.
                            weight_desc_start = Uint32(
                                Uint32(weight_desc_base) + data_stage * Uint32(1024))
                            activation_desc_start = Uint32(
                                Uint32(activation_desc_base) + data_stage *
                                Uint32((self.storage_block_m // 2 * 128) // 16))
                            issue_mixed_k128(
                                weight_desc_start, activation_desc_start,
                                data_sfb, data_sfa, data_stage,
                                data_desc_hi, sf_desc_hi,
                                accum_stage * Uint32(self.storage_block_m),
                                Uint32(self.accum_stages * self.storage_block_m +
                                       self.sfa_tmem_cols),
                                Uint32(self.accum_stages * self.storage_block_m),
                                data_empty + data_stage, accum_full + accum_stage,
                                instr_desc_base, k_block,
                                Uint32(k_block == num_k_blocks - Uint32(1)),
                                is_shared, self.routed_sf_block_m,
                                self.shared_weight_gran_k,
                                self.shared_experts > 0,
                                self.use_small_tile_path,
                                shared_sf_block_m=self.shared_sf_block_m)
                            data_stage = Uint32(0) if data_stage == \
                                Uint32(self.math_stages - 1) else data_stage + Uint32(1)
                            data_phase ^= Uint32(data_stage == Uint32(0))
                    task_iter += Uint32(1)
                # The terminal None task increments task_iter once. Drain
                # the final valid accumulator stage before leaving the
                # producer warp, as the reference does after its loop.
                if task_iter > Uint32(1):
                    last_valid_iter = task_iter - Uint32(2)
                    last_stage = last_valid_iter % Uint32(self.accum_stages)
                    last_phase = (last_valid_iter // Uint32(self.accum_stages)) % Uint32(2)
                    cute.arch.mbarrier_wait(accum_empty + last_stage,
                                            last_phase)
            if physical_warp >= 4:
                if tptr[0] != Uint32(0):
                    device_trap()
                task_words = cute.make_tensor(task, cute.make_layout((16,)))
                iteration = Uint32(0)
                running = True
                while running:
                    stage = iteration % 2
                    generation_phase = (iteration // 2) % 2
                    cute.arch.mbarrier_wait(full + stage, generation_phase)
                    task_phase = task_words[stage * 8]
                    n_cluster = Uint32(task_words[stage * 8 + 3])
                    pool_block = Uint32(task_words[stage * 8 + 4])
                    valid_m = Uint32(task_words[stage * 8 + 5])
                    if task_phase != Uint32(GCBlockPhase.None_):
                        accum_stage = iteration % Uint32(self.accum_stages)
                        accum_phase = (iteration // Uint32(self.accum_stages)) % Uint32(2)
                        cute.arch.mbarrier_wait(accum_full + accum_stage,
                                                accum_phase)
                        tcgen05_after_thread_sync()
                        release_task_info(empty, Int32(stage))
                        # Match the reference's lane-0 exchange so valid-M
                        # controls the epilogue uniformly within each warp.
                        valid_m = cute.arch.shuffle_sync(valid_m, 0)
                        if physical_warp == 4 and \
                                task_phase == Uint32(GCBlockPhase.Linear2):
                            if elect_one_sync():
                                # The final MMA commit completed every K128
                                # input read. The BF16 peer scatter below uses
                                # TMEM, so L1 may now reuse the input ring.
                                ring_block = pool_block % Uint32(self.ring_blocks)
                                red_gpu_add_u32(
                                    signals.iterator +
                                    SIGNAL_OFFSETS['l2_empty_count'] // 4 + ring_block,
                                    Uint32(1))
                        if task_phase == Uint32(GCBlockPhase.Linear2):
                            # The reference joins every epilogue warp after
                            # the elected routed L2 ring release.
                            cute.arch.sync_warp()
                        is_l1 = task_phase == Uint32(GCBlockPhase.Linear1)
                        if cutlass.const_expr(self.shared_experts > 0):
                            is_l1 = is_l1 or task_phase == Uint32(GCBlockPhase.SharedLinear1)
                        if is_l1:
                            # W1 epilogue: the 16dp register mapping below
                            # predicates stores with this task's valid rows.
                            is_shared_l1 = Uint32(0)
                            if cutlass.const_expr(self.shared_experts > 0):
                                is_shared_l1 = Uint32(1) if task_phase == \
                                    Uint32(GCBlockPhase.SharedLinear1) else Uint32(0)
                            ring_block = pool_block % Uint32(self.ring_blocks)
                            generation = pool_block // Uint32(self.ring_blocks)
                            if not is_shared_l1:
                                l2_empty_ptr = signals.iterator + \
                                    SIGNAL_OFFSETS['l2_empty_count'] // 4 + ring_block
                                while ld_acquire_gpu_u32(l2_empty_ptr) != \
                                        generation * Uint32(self.l2_clusters * 2):
                                    pass
                            output_block = ring_block
                            if is_shared_l1:
                                output_block = pool_block
                            route_weights = cute.recast_ptr(
                                signals.iterator + self.l1_weight_words,
                                dtype=Float32)
                            epi_warp = Uint32(physical_warp - 4)
                            warpgroup = epi_warp // Uint32(4)
                            warp_in_wg = epi_warp % Uint32(4)
                            logical_m = Uint32(self.block_m)
                            if cutlass.const_expr(self.shared_experts > 0 and self.shared_block_m != self.block_m):
                                if is_shared_l1 != Uint32(0):
                                    logical_m = Uint32(self.shared_block_m)
                            wg_start_m = warpgroup * (logical_m // Uint32(2))
                            valid_wg_rows = Uint32(0)
                            if valid_m > wg_start_m:
                                valid_wg_rows = valid_m - wg_start_m
                                if valid_wg_rows > logical_m // Uint32(2):
                                    valid_wg_rows = logical_m // Uint32(2)
                            valid_stores = (valid_wg_rows + Uint32(self.store_m_l1 - 1)) // \
                                Uint32(self.store_m_l1)
                            n_block = n_cluster * Uint32(2) + cta_rank
                            cd_wg = cd_smem + warpgroup * Uint32(
                                2 * self.store_m_l1 * 64)
                            raw_values = cute.make_rmem_tensor(
                                (2 if self.storage_block_m == 240 else 1,
                                 self.store_m_l1 // 8, 8), Float32)
                            stored_cached_weight = Float32(1)
                            clamp_value = activation_clamp
                            if cutlass.const_expr(activation_clamp is None):
                                # Preserve the old direct diagnostic call
                                # while production supplies the FP32 ABI arg.
                                clamp_value = Float32(self.activation_clamp)
                            if valid_stores == Uint32(0):
                                _release_w1_tmem(accum_empty, accum_stage)
                            if cutlass.const_expr(self.storage_block_m == 240):
                                if valid_stores > Uint32(0):
                                    for atom in cutlass.range_constexpr(
                                            self.store_m_l1 // 8):
                                        base = accum_stage * Uint32(self.storage_block_m) + \
                                            wg_start_m + Uint32(atom * 8)
                                        _load_w1_atom(raw_values, 0, atom, base)
                                    if valid_stores == Uint32(1):
                                        cute.arch.fence_view_async_tmem_load()
                                        _release_w1_tmem(accum_empty, accum_stage)
                            for store in cutlass.range_constexpr(
                                    (self.storage_block_m // 2) // self.store_m_l1):
                                if Uint32(store) < valid_stores:
                                    if cutlass.const_expr(self.storage_block_m != 240):
                                        for atom in cutlass.range_constexpr(
                                                self.store_m_l1 // 8):
                                            base = accum_stage * Uint32(self.storage_block_m) + \
                                                wg_start_m + Uint32(store * self.store_m_l1 + atom * 8)
                                            _load_w1_atom(raw_values, 0, atom, base)
                                            if atom == self.store_m_l1 // 8 - 1 and \
                                                    Uint32(store + 1) == valid_stores:
                                                cute.arch.fence_view_async_tmem_load()
                                                _release_w1_tmem(accum_empty, accum_stage)
                                    # BM240 overlaps the next register
                                    # block's loads with this block's math.
                                    cute.arch.fence_view_async_tmem_load()
                                    if cutlass.const_expr(self.storage_block_m == 240):
                                        if Uint32(store + 1) < valid_stores:
                                            for atom in cutlass.range_constexpr(
                                                    self.store_m_l1 // 8):
                                                next_base = accum_stage * Uint32(self.storage_block_m) + \
                                                    wg_start_m + Uint32(
                                                        (store + 1) * self.store_m_l1 + atom * 8)
                                                _load_w1_atom(
                                                    raw_values, (store + 1) % 2,
                                                    atom, next_base)
                                            if Uint32(store + 2) == valid_stores:
                                                cute.arch.fence_view_async_tmem_load()
                                                _release_w1_tmem(accum_empty, accum_stage)
                                    raw_buffer = store % 2 if self.storage_block_m == 240 else 0
                                    activation_values = cute.make_rmem_tensor(
                                        (self.store_m_l1 // 8, 4), Float32)
                                    reduced_amax = cute.make_rmem_tensor(
                                        (self.store_m_l1 // 8, 2), Float32)
                                    for atom in cutlass.range_constexpr(
                                            self.store_m_l1 // 8):
                                        j = store * (self.store_m_l1 // 8) + atom
                                        if not is_shared_l1 and j % 4 == 0:
                                            if self.block_m // 2 % 32 == 0 or \
                                                    Uint32(j * 8 + lane) < \
                                                    Uint32(self.block_m // 2):
                                                weight_token = ring_block * \
                                                    Uint32(self.block_m) + wg_start_m + \
                                                    Uint32(j * 8 + lane)
                                                stored_cached_weight = \
                                                    route_weights[weight_token]
                                        source_lane = Uint32((j * 8) % 32) + \
                                            (Uint32(lane) % Uint32(4)) * Uint32(2)
                                        weight0 = cute.arch.shuffle_sync(
                                            stored_cached_weight, source_lane)
                                        weight1 = cute.arch.shuffle_sync(
                                            stored_cached_weight, source_lane + Uint32(1))
                                        value0, value1 = _swiglu_pair(
                                            raw_values[raw_buffer, atom, 0],
                                            raw_values[raw_buffer, atom, 1],
                                            raw_values[raw_buffer, atom, 2],
                                            raw_values[raw_buffer, atom, 3],
                                            weight0, weight1, clamp_value,
                                            Float32(1), self.has_activation_clamp,
                                            False, self.fast_math)
                                        value2, value3 = _swiglu_pair(
                                            raw_values[raw_buffer, atom, 4],
                                            raw_values[raw_buffer, atom, 5],
                                            raw_values[raw_buffer, atom, 6],
                                            raw_values[raw_buffer, atom, 7],
                                            weight0, weight1, clamp_value,
                                            Float32(1), self.has_activation_clamp,
                                            False, self.fast_math)
                                        activation_values[atom, 0] = value0
                                        activation_values[atom, 1] = value1
                                        activation_values[atom, 2] = value2
                                        activation_values[atom, 3] = value3
                                        amax0 = warp_group4_max(
                                            fmax_f32(
                                                fmax_f32(Float32(0), abs_f32(value0)),
                                                abs_f32(value2)))
                                        amax1 = warp_group4_max(
                                            fmax_f32(
                                                fmax_f32(Float32(0), abs_f32(value1)),
                                                abs_f32(value3)))
                                        reduced_amax[atom, 0] = amax0
                                        reduced_amax[atom, 1] = amax1
                                        if lane < 4:
                                            amax_offset = epi_warp * \
                                                Uint32(self.store_m_l1) + \
                                                Uint32(atom * 8 + lane * 2)
                                            epi_amax[amax_offset] = amax0
                                            epi_amax[amax_offset + 1] = amax1
                                        cute.arch.sync_warp()
                                    tma_store_wait_1()
                                    sync_epilogue_warpgroup(warpgroup)
                                    tma_stage = store % 2
                                    cd_stage = cd_wg + Uint32(
                                        tma_stage * self.store_m_l1 * 64)
                                    for atom in cutlass.range_constexpr(
                                            self.store_m_l1 // 8):
                                        partner_offset = (epi_warp ^ Uint32(1)) * \
                                            Uint32(self.store_m_l1) + \
                                            Uint32(atom * 8) + \
                                            (Uint32(lane) % Uint32(4)) * Uint32(2)
                                        sf_amax0 = fmax_f32(
                                            reduced_amax[atom, 0],
                                            epi_amax[partner_offset])
                                        sf_amax1 = fmax_f32(
                                            reduced_amax[atom, 1],
                                            epi_amax[partner_offset + 1])
                                        sf_exp0 = ue8m0_fp8_scale_exp(sf_amax0)
                                        sf_exp1 = ue8m0_fp8_scale_exp(sf_amax1)
                                        inv0 = ue8m0_fp8_inv(sf_exp0)
                                        inv1 = ue8m0_fp8_inv(sf_exp1)
                                        upper0, upper1 = cute.arch.mul_packed_f32x2(
                                            (activation_values[atom, 0],
                                             activation_values[atom, 1]), (inv0, inv1), rnd='rn', ftz=False)
                                        lower0, lower1 = cute.arch.mul_packed_f32x2(
                                            (activation_values[atom, 2],
                                             activation_values[atom, 3]), (inv0, inv1), rnd='rn', ftz=False)
                                        packed = _w1_pack_fp8x4(
                                            upper0, upper1, lower0, lower1)
                                        row = Uint32(lane)
                                        smem_offset = Uint32(atom * 8 * 64) + \
                                            row * Uint32(64) + \
                                            (warp_in_wg ^ (row // Uint32(2))) * Uint32(16)
                                        stmatrix_fp8x4_trans_late(
                                            cd_stage, smem_offset, packed)
                                        if warp_in_wg % Uint32(2) == Uint32(0) and lane < 4:
                                            output_sf_words = Uint64(self.l2_sf_words)
                                            sf_stride = Uint32(self.sf_ring_tokens)
                                            if is_shared_l1:
                                                output_sf_words = Uint64(
                                                    self.shared_l2_sf_words)
                                                sf_stride = Uint32(
                                                    self.shared_sf_tokens)
                                            l2_sf_bytes = cute.recast_ptr(
                                                signals.iterator, dtype=Uint8) + \
                                                output_sf_words * Uint64(4)
                                            k_sf = n_block * Uint32(2) + \
                                                warp_in_wg // Uint32(2)
                                            token_base = wg_start_m + Uint32(
                                                store * self.store_m_l1 + atom * 8)
                                            assume_u32_lt(
                                                token_base, Uint32(self.storage_block_m))
                                            task_sf_m = Uint32(self.routed_sf_block_m)
                                            if cutlass.const_expr(self.shared_experts > 0 and self.shared_sf_block_m != self.routed_sf_block_m):
                                                if is_shared_l1 != Uint32(0):
                                                    task_sf_m = Uint32(self.shared_sf_block_m)
                                            sf_token = output_block * task_sf_m + \
                                                (token_base & Uint32(~127)) + \
                                                (token_base & Uint32(31)) * Uint32(4) + \
                                                ((token_base >> Uint32(5)) & Uint32(3)) + \
                                                Uint32(lane * 8)
                                            if cutlass.const_expr(
                                                    self.wide_routed_w1_sf or
                                                    self.wide_shared_w1_sf):
                                                sf_addr = Uint64(k_sf // Uint32(4)) * \
                                                    (Uint64(sf_stride) * Uint64(4)) + \
                                                    Uint64(sf_token) * Uint64(4) + \
                                                    Uint64(k_sf % Uint32(4))
                                                l2_sf_bytes[sf_addr] = Uint8(sf_exp0)
                                                l2_sf_bytes[sf_addr + Uint64(16)] = \
                                                    Uint8(sf_exp1)
                                            else:
                                                sf_addr = (k_sf // Uint32(4)) * \
                                                    (sf_stride * Uint32(4)) + \
                                                    sf_token * Uint32(4) + k_sf % Uint32(4)
                                                l2_sf_bytes[sf_addr] = Uint8(sf_exp0)
                                                l2_sf_bytes[sf_addr + Uint32(16)] = \
                                                    Uint8(sf_exp1)
                                        cute.arch.sync_warp()
                                    sync_epilogue_warpgroup(warpgroup)
                                    if warp_in_wg == Uint32(0):
                                        with cute.arch.elect_one():
                                            output_map = tensor_map_4.iterator
                                            if is_shared_l1:
                                                output_map = tensor_map_13.iterator
                                            tma_store_fence()
                                            tile_s2g_2d(
                                                output_map, cd_stage,
                                                n_block * Uint32(64),
                                                output_block * logical_m +
                                                wg_start_m + Uint32(store * self.store_m_l1))
                                            tma_store_arrive()
                                    cute.arch.sync_warp()
                            tma_store_wait_0()
                        else:
                            # Source-contract W2 vector epilogue. The
                            # 16dp register-to-value bijection still
                            # requires validM>8 device verification.
                            is_shared_l2 = Uint32(0)
                            if cutlass.const_expr(self.shared_experts > 0):
                                is_shared_l2 = Uint32(
                                    task_phase == Uint32(GCBlockPhase.SharedLinear2))
                            epi_warp = Uint32(physical_warp - 4)
                            warpgroup = epi_warp // Uint32(4)
                            warp_in_wg = epi_warp % Uint32(4)
                            logical_m = Uint32(self.block_m)
                            if cutlass.const_expr(self.shared_experts > 0 and self.shared_block_m != self.block_m):
                                if is_shared_l2 != Uint32(0):
                                    logical_m = Uint32(self.shared_block_m)
                            wg_start_m = warpgroup * (logical_m // Uint32(2))
                            valid_wg_rows = Uint32(0)
                            if valid_m > wg_start_m:
                                valid_wg_rows = valid_m - wg_start_m
                                if valid_wg_rows > logical_m // Uint32(2):
                                    valid_wg_rows = logical_m // Uint32(2)
                            valid_stores = (valid_wg_rows + Uint32(self.store_m_l2 - 1)) // \
                                Uint32(self.store_m_l2)
                            n_block = n_cluster * Uint32(2) + cta_rank
                            cd_wg = cd_smem + warpgroup * Uint32(
                                self.store_m_l2 * 128 * 2)
                            raw_values = cute.make_rmem_tensor(
                                (2 if self.storage_block_m == 240 else 1,
                                 self.store_m_l2 // 8, 8), Float32)
                            if valid_stores == Uint32(0):
                                _release_w2_tmem(accum_empty, accum_stage)
                            if cutlass.const_expr(self.storage_block_m == 240):
                                if valid_stores > Uint32(0):
                                    base = accum_stage * Uint32(self.storage_block_m) + \
                                        wg_start_m
                                    _load_w2_atom(raw_values, 0, 0, base)
                                    if valid_stores == Uint32(1):
                                        cute.arch.fence_view_async_tmem_load()
                                        _release_w2_tmem(accum_empty, accum_stage)
                            for store in cutlass.range_constexpr(
                                    (self.storage_block_m // 2) // self.store_m_l2):
                                if Uint32(store) < valid_stores:
                                    if cutlass.const_expr(self.storage_block_m != 240):
                                        for atom in cutlass.range_constexpr(
                                                self.store_m_l2 // 8):
                                            base = accum_stage * Uint32(self.storage_block_m) + \
                                                wg_start_m + Uint32(store * self.store_m_l2 + atom * 8)
                                            _load_w2_atom(raw_values, 0, atom, base)
                                            if atom == self.store_m_l2 // 8 - 1 and \
                                                    Uint32(store + 1) == valid_stores:
                                                cute.arch.fence_view_async_tmem_load()
                                                _release_w2_tmem(accum_empty, accum_stage)
                                    # Wait for the current atom before
                                    # issuing the BM240 next-store prefetch.
                                    cute.arch.fence_view_async_tmem_load()
                                    if cutlass.const_expr(self.storage_block_m == 240):
                                        if Uint32(store + 1) < valid_stores:
                                            next_base = accum_stage * Uint32(self.storage_block_m) + \
                                                wg_start_m + Uint32((store + 1) * 8)
                                            _load_w2_atom(
                                                raw_values, (store + 1) % 2,
                                                0, next_base)
                                            if Uint32(store + 2) == valid_stores:
                                                cute.arch.fence_view_async_tmem_load()
                                                _release_w2_tmem(accum_empty, accum_stage)
                                    # One metadata record for each lane's
                                    # row in every 8-row atom.
                                    src_metadata = ()
                                    for atom in cutlass.range_constexpr(
                                            self.store_m_l2 // 8):
                                        token_in_block = wg_start_m + \
                                            Uint32(store * self.store_m_l2 + atom * 8) + \
                                            warp_in_wg * Uint32(2) + Uint32(lane // 16)
                                        pool_token = pool_block * logical_m + \
                                            token_in_block
                                        record = _load_w2_source_metadata(
                                            signals.iterator + self.metadata_words,
                                            token_in_block, valid_m, pool_token,
                                            rank_idx, is_shared_l2, self.topk,
                                            self.shared_experts > 0)
                                        src_metadata += (record,)
                                    cute.arch.sync_warp()
                                    for atom in cutlass.range_constexpr(
                                            self.store_m_l2 // 8):
                                        if atom == 0 and store > 0:
                                            sync_epilogue_warpgroup(warpgroup)
                                        row = Uint32(lane % 8)
                                        col = (epi_warp % Uint32(2)) * Uint32(4) + \
                                            Uint32(lane // 8)
                                        smem_store_offset = (warp_in_wg // Uint32(2)) * \
                                            Uint32(self.store_m_l2 * 128) + \
                                            Uint32(atom * 8 * 128) + row * Uint32(128) + \
                                            (col ^ row) * Uint32(16)
                                        buffer = store % 2 if self.storage_block_m == 240 else 0
                                        stmatrix_bf16x8_trans(
                                            cd_wg + smem_store_offset,
                                            pack_bf16_pair(raw_values[buffer, atom, 0],
                                                            raw_values[buffer, atom, 1]),
                                            pack_bf16_pair(raw_values[buffer, atom, 2],
                                                            raw_values[buffer, atom, 3]),
                                            pack_bf16_pair(raw_values[buffer, atom, 4],
                                                            raw_values[buffer, atom, 5]),
                                            pack_bf16_pair(raw_values[buffer, atom, 6],
                                                            raw_values[buffer, atom, 7]))
                                    sync_epilogue_warpgroup(warpgroup)
                                    for atom in cutlass.range_constexpr(
                                            self.store_m_l2 // 8):
                                        row_in_atom = warp_in_wg * Uint32(2) + \
                                            Uint32(lane // 16)
                                        row_in_store = Uint32(atom * 8) + row_in_atom
                                        token_in_block = wg_start_m + \
                                            Uint32(store * self.store_m_l2) + row_in_store
                                        if token_in_block < valid_m:
                                            bank_group = Uint32(lane % 8)
                                            half = (Uint32(lane) % Uint32(16)) // Uint32(8)
                                            smem_load_offset = half * \
                                                Uint32(self.store_m_l2 * 128) + \
                                                row_in_store * Uint32(128) + \
                                                (bank_group ^ row_in_atom) * Uint32(16)
                                            words = ld_shared_u32x4(
                                                cd_wg + smem_load_offset)
                                            token_bytes = Uint64(self.hidden * 2)
                                            slot_bytes = Uint64(self.capacity) * token_bytes
                                            channel_bytes = n_block * Uint32(256) + \
                                                (Uint32(lane) % Uint32(16)) * Uint32(16)
                                            dst_bytes = (Uint64(src_metadata[atom][2]) * slot_bytes +
                                                         Uint64(src_metadata[atom][1]) * token_bytes +
                                                         Uint64(channel_bytes))
                                            dst = cute.make_ptr(
                                                Uint32, mapped_peer_base(
                                                    peer_ptrs, src_metadata[atom][0],
                                                    self.num_ranks) +
                                                Uint64(self.combine_words * 4) + \
                                                dst_bytes,
                                                cute.AddressSpace.gmem,
                                                assumed_align=16)
                                            st_global_u32x4(
                                                dst, words[0], words[1],
                                                words[2], words[3])
                        sync_aligned(256, 2)
                    is_w1_release = task_phase == Uint32(GCBlockPhase.Linear1)
                    if cutlass.const_expr(self.shared_experts > 0):
                        is_w1_release = is_w1_release or \
                            task_phase == Uint32(GCBlockPhase.SharedLinear1)
                    if is_w1_release:
                        if physical_warp == 4:
                            if elect_one_sync():
                                ring_block = pool_block % self.ring_blocks
                                n_block = n_cluster * 2 + cta_rank
                                if task_phase == Uint32(GCBlockPhase.Linear1):
                                    red_release_gpu_xor_u64(
                                        signals.iterator + SIGNAL_OFFSETS['l2_full_mask'] // 4 +
                                        ring_block * 2,
                                        Uint64(1) << n_block)
                                    red_gpu_add_u32(
                                        signals.iterator + SIGNAL_OFFSETS['l1_empty_count'] // 4 +
                                        ring_block, Uint32(1))
                                else:
                                    if cutlass.const_expr(self.shared_experts > 0):
                                        if task_phase == Uint32(GCBlockPhase.SharedLinear1):
                                            red_release_gpu_add_u32(
                                                signals.iterator +
                                                SIGNAL_OFFSETS['shared_l2_full_count'] // 4 +
                                                pool_block, Uint32(1))
                        cute.arch.sync_warp()
                    running = task_phase != Uint32(GCBlockPhase.None_)
                    iteration = Uint32(iteration + Uint32(1))
                # The same full epilogue warp in both CTAs retires TMEM.
                if physical_warp == 4:
                    tmem_free_2cta(tptr[0], Uint32(self.tmem_cols))
        else:
            # Both graph workers precede role 3. Fused finalization uses
            # warp-owned barriers; legacy paths retain the whole-CTA join.
            combine_smem = cute.recast_ptr(signals.iterator, dtype=Uint8)
            combine_bars = cute.recast_ptr(signals.iterator, dtype=Uint64)
            if cutlass.const_expr(self.finalize_output):
                # One fetch plane per combine slot; the output plane aliases
                # slot 0. Both live inside the role3 reusable prefix.
                combine_alloc = cutlass.utils.SmemAllocator()
                combine_smem = cute.recast_ptr(
                    combine_alloc.allocate(self.shared_layout.field_end, 1024), dtype=Uint8)
                combine_bars = cute.recast_ptr(
                    combine_smem + self.shared_layout.combine_bars, dtype=Uint64)
                if cutlass.const_expr(self.shared_experts > 0):
                    if cutlass.const_expr(self.eco):
                        if Uint32(block) == Uint32(0):
                            _cm_words = self.eco_logical * (2 if self.num_ranks > 32 else 1)
                            _cm_lines = (_cm_words + 31) // 32
                            if cutlass.const_expr(self.eco_dyn_copymask):
                                _r3_gen = (ld_volatile_u32(
                                    signals.iterator + SIGNAL_OFFSETS['role3_epoch'] // 4) - Uint32(1)) & Uint32(1)
                                if Uint32(tid) < Uint32(_cm_lines):
                                    prefetch_global_l2(
                                        signals.iterator + Uint32(self.eco_dyn_copymask_words) +
                                        _r3_gen * Uint32(_cm_words) + Uint32(tid) * Uint32(32))
                                elif Uint32(tid) < Uint32(_cm_lines + 48):
                                    prefetch_global_l2(
                                        signals.iterator + self.topk_offset_words +
                                        (Uint32(tid) - Uint32(_cm_lines)) * Uint32(32))
                            else:
                                if Uint32(tid) < Uint32(_cm_lines):
                                    prefetch_global_l2(tensor_maps.iterator + self.eco_copymask_words + Uint32(tid) * Uint32(32))
                                elif Uint32(tid) < Uint32(_cm_lines + 48):
                                    prefetch_global_l2(
                                        signals.iterator + self.topk_offset_words +
                                        (Uint32(tid) - Uint32(_cm_lines)) * Uint32(32))
                    cute.arch.griddepcontrol_wait()
                else:
                    cute.arch.griddepcontrol_wait()
                    self._initialize_shared_storage(
                        combine_smem, Uint32(physical_warp), Uint32(lane), signals)
            # Role 1's epoch remains immutable throughout this role-3 launch.
            # Each warp caches it independently; the footer advances recv_parity.
            ready_epoch = Uint64(ld_volatile_u32(
                signals.iterator + SIGNAL_OFFSETS['role3_epoch'] // 4))
            if cutlass.const_expr(not (self.finalize_output and self.shared_experts > 0)):
                sync_unaligned(FINALIZE_THREADS, 1)
            recv_off = SIGNAL_OFFSETS['expert_recv_count_sum'] // 4
            recv_ptr = signals.iterator + recv_off
            if physical_warp < 4:
                self._role3_dispatch(signals, peer_ptrs, rank_idx,
                                     Uint32(tid), Uint32(lane), Uint32(block),
                                     recv_ptr, stats, ready_epoch, eco_fixed_slots,
                                     tensor_maps)
            else:
                self._role3_combine(signals, rank_idx, num_tokens, y_out,
                                    block, physical_warp, lane,
                                    combine_smem, combine_bars, ready_epoch,
                                    tensor_maps)

    @cute.jit
    def __call__(self, signals: cute.Tensor, peer_ptrs: cute.Tensor,
                 rank_idx: Uint32, num_tokens: Uint32,
                 tensor_maps=None, y_out=None, stats=None,
                 activation_clamp=None, activation_alpha=None,
                 tensor_map_1=None, tensor_map_2=None, tensor_map_3=None,
                 tensor_map_4=None, tensor_map_5=None, tensor_map_6=None,
                 tensor_map_7=None, tensor_map_8=None, tensor_map_9=None,
                 tensor_map_10=None, tensor_map_11=None, tensor_map_12=None,
                 tensor_map_13=None, tensor_map_14=None, tensor_map_15=None,
                 tensor_map_16=None, tensor_map_17=None,
                 tensor_map_18=None, tensor_map_19=None,
                 tensor_map_20=None, tensor_map_21=None, eco_fixed_slots=None):
        if cutlass.const_expr(self.role == 1):
            if cutlass.const_expr(self.eco or self.eplb):
                # ECO / EPLB: the layer's metadata (int32) rides in the role's unused `tensor_maps` formal
                self.kernel(signals, peer_ptrs, rank_idx, num_tokens,
                            tensor_maps, None, None,
                            activation_clamp, activation_alpha).launch(
                    grid=(self.dispatch_sms, 1, 1),
                    block=(self.dispatch_warps * 32, 1, 1),
                    max_number_threads=(self.dispatch_warps * 32, 1, 1),
                    min_blocks_per_mp=1)
            elif cutlass.const_expr(activation_clamp is None and activation_alpha is None):
                self.kernel(signals, peer_ptrs, rank_idx, num_tokens,
                            tensor_maps).launch(
                    grid=(self.dispatch_sms, 1, 1),
                    block=(self.dispatch_warps * 32, 1, 1),
                    max_number_threads=(self.dispatch_warps * 32, 1, 1),
                    min_blocks_per_mp=1)
            else:
                self.kernel(signals, peer_ptrs, rank_idx, num_tokens,
                            tensor_maps, None, None,
                            activation_clamp, activation_alpha).launch(
                    grid=(self.dispatch_sms, 1, 1),
                    block=(self.dispatch_warps * 32, 1, 1),
                    max_number_threads=(self.dispatch_warps * 32, 1, 1),
                    min_blocks_per_mp=1)
        elif cutlass.const_expr(self.role == 2):
            if cutlass.const_expr(activation_clamp is None and activation_alpha is None):
                self.kernel(signals, peer_ptrs, rank_idx, num_tokens,
                            tensor_maps, None, None, None, None,
                            tensor_map_1, tensor_map_2, tensor_map_3,
                            tensor_map_4, tensor_map_5, tensor_map_6,
                            tensor_map_7, tensor_map_8, tensor_map_9,
                            tensor_map_10, tensor_map_11, tensor_map_12,
                            tensor_map_13, tensor_map_14, tensor_map_15,
                            tensor_map_16, tensor_map_17,
                            tensor_map_18, tensor_map_19,
                            tensor_map_20, tensor_map_21, eco_fixed_slots).launch(
                    grid=(self.compute_sms, 1, 1), block=(384, 1, 1),
                    max_number_threads=(384, 1, 1),
                    cluster=(2, 1, 1), min_blocks_per_mp=1)
            else:
                self.kernel(signals, peer_ptrs, rank_idx, num_tokens, tensor_maps,
                            None, None,
                            activation_clamp, activation_alpha,
                            tensor_map_1, tensor_map_2, tensor_map_3,
                            tensor_map_4, tensor_map_5, tensor_map_6,
                            tensor_map_7, tensor_map_8, tensor_map_9,
                            tensor_map_10, tensor_map_11, tensor_map_12,
                            tensor_map_13, tensor_map_14, tensor_map_15,
                            tensor_map_16, tensor_map_17,
                            tensor_map_18, tensor_map_19,
                            tensor_map_20, tensor_map_21, eco_fixed_slots).launch(
                    grid=(self.compute_sms, 1, 1), block=(384, 1, 1),
                    max_number_threads=(384, 1, 1),
                    cluster=(2, 1, 1), min_blocks_per_mp=1)
        else:
            if cutlass.const_expr(self.finalize_output):
                if cutlass.const_expr(activation_clamp is None and activation_alpha is None):
                    self.kernel(signals, peer_ptrs, rank_idx, num_tokens, tensor_maps,
                                y_out, stats, eco_fixed_slots=eco_fixed_slots).launch(
                        grid=(self.finalize_sms, 1, 1),
                        block=(FINALIZE_THREADS, 1, 1),
                        max_number_threads=(FINALIZE_THREADS, 1, 1), min_blocks_per_mp=1)
                else:
                    self.kernel(signals, peer_ptrs, rank_idx, num_tokens, tensor_maps,
                                y_out, stats,
                                activation_clamp, activation_alpha, eco_fixed_slots=eco_fixed_slots).launch(
                        grid=(self.finalize_sms, 1, 1),
                        block=(FINALIZE_THREADS, 1, 1),
                        max_number_threads=(FINALIZE_THREADS, 1, 1), min_blocks_per_mp=1)
            else:
                if cutlass.const_expr(activation_clamp is None and activation_alpha is None):
                    self.kernel(signals, peer_ptrs, rank_idx, num_tokens,
                                eco_fixed_slots=eco_fixed_slots).launch(
                        grid=(self.finalize_sms, 1, 1),
                        block=(FINALIZE_THREADS, 1, 1),
                        max_number_threads=(FINALIZE_THREADS, 1, 1), min_blocks_per_mp=1)
                else:
                    self.kernel(signals, peer_ptrs, rank_idx, num_tokens,
                                None, None, None,
                                activation_clamp, activation_alpha, eco_fixed_slots=eco_fixed_slots).launch(
                        grid=(self.finalize_sms, 1, 1),
                        block=(FINALIZE_THREADS, 1, 1),
                        max_number_threads=(FINALIZE_THREADS, 1, 1), min_blocks_per_mp=1)
