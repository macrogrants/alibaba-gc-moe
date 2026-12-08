"""Compact `<16 KB` CuTeDSL online ECO planner (ECO_LEAN + Universal CSR-Bitmask).

Computes deterministic token quotas, canonical rank-major start offsets, and per-call
dynamic rank-slice copy masks across all ranks (`R <= 64`, arbitrary `phy2log` orderings).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import lru_cache

import cutlass
import cutlass.cute as cute
from cutlass import Boolean, Float32, Int32, Int64, Uint8, Uint16, Uint32, Uint64
from cutlass.cute.runtime import make_fake_compact_tensor

from ..layout.gc_moe_eco import (
    ECO_COUNT_TAG_SHIFT,
    ECO_FUSED_PLAN_MAX_SCRATCH_BYTES,
    ECO_PLAN_WARPS,
    align,
    eco_count_pack3,
    eco_count_row_words,
    get_eco_plan_smem_offsets,
)
from ..ptx.ld_st import (
    atom_shared_add_u32,
    atom_shared_or_u32,
    atom_shared_or_u64,
    atom_shared_sub_u32,
    bar_warp_sync,
    ld_acquire_gpu_u64,
    ld_global_cg_u32,
    ld_global_cg_u32x4,
    ld_global_u32,
    ld_global_u32x4,
    ld_shared_u16,
    nanosleep_u32,
    st_global_u32,
    st_release_gpu_u32,
    st_shared_u16,
)
from ..ptx.utils import (
    ceil_f32_to_i32,
    fence_gpu,
    ffsll_minus1,
    popcll_u64,
    sqrt_rn_f32,
    sync_aligned,
    warp_first_set_bit,
)
from ..runtime.jit import CompilerIdentity, assemble_ptx, compile_kernel
from .meta import eco_lean_table_words, validate_eco_geometry


ECO_PLAN_ROLE = 4
LEAN_MAX_BLOCKS = 255


def eco_plan_config(num_physical: int, num_ranks: int, num_logical: int,
                    capacity: int, block_m: int, *,
                    dispatch_sms: int,
                    off_epoch: int, off_reps_ready: int, off_plan_ready: int,
                    off_quota: int, off_quota_start: int,
                    off_eco_recv_counts: int, off_dyn_copymask: int,
                    off_routed_pool_blocks: int, off_recv_count_sum: int,
                    off_eco_counts: int,
                    fused: bool = False,
                    local_rep: bool = True,
                    lean_placement: bool = False,
                    auto_bm: bool = False,
                    bm_table: tuple[tuple[float, int], ...] = (),
                    min_bm: int = 0,
                    emit_dyn_copymask: bool = True) -> EcoPlanConfig:
    """Build the planner configuration from workspace offsets and static capacity."""
    return EcoPlanConfig(
        num_physical=num_physical, num_ranks=num_ranks, num_logical=num_logical,
        capacity=capacity, off_epoch=off_epoch, off_reps_ready=off_reps_ready,
        off_plan_ready=off_plan_ready, off_quota=off_quota,
        off_quota_start=off_quota_start,
        off_eco_recv_counts=off_eco_recv_counts,
        off_dyn_copymask=off_dyn_copymask,
        off_routed_pool_blocks=off_routed_pool_blocks,
        off_recv_count_sum=off_recv_count_sum, off_eco_counts=off_eco_counts,
        dispatch_sms=dispatch_sms,
        block_m=block_m, fused=fused,
        local_rep=local_rep,
        lean_placement=lean_placement,
        auto_bm=auto_bm,
        bm_table=bm_table,
        min_bm=min_bm,
        emit_dyn_copymask=emit_dyn_copymask,
    )


def eco_plan_cache_key(config: EcoPlanConfig) -> tuple:
    """Binary-cache key covering planner configuration without live token dependency."""
    return config.cache_key()


@lru_cache(maxsize=64)
def _compile_eco_plan_cached(config: EcoPlanConfig, identity: CompilerIdentity,
                             target: str) -> bytes:
    kernel = EcoPlanKernel(config)
    meta_view = make_fake_compact_tensor(Int32, (1,))
    buffer_view = make_fake_compact_tensor(Int32, (1,))
    peers_view = make_fake_compact_tensor(Int64, (1,))
    rank_view = Uint32(0)
    return compile_kernel(
        kernel,
        (meta_view, buffer_view, peers_view, rank_view),
        identity,
        lambda ptx, dump_dir: assemble_ptx(
            ptx, dump_dir, 'eco_plan', target=target,
            ptxas_options=identity.ptxas_options))


def compile_eco_plan(config: EcoPlanConfig, identity: CompilerIdentity,
                     target: str) -> bytes:
    """Compile standalone Role-4 planner to cubin through cute.compile -> ptxas."""
    return _compile_eco_plan_cached(config, identity, target)


@cute.jit
def _ldu32(ptr: cute.Pointer, idx) -> Uint32:
    return Uint32(ptr[idx])


@cute.jit
def _ldi32(ptr: cute.Pointer, idx) -> Int32:
    return Int32(ptr[idx])


@cute.jit
def _ldu64(ptr: cute.Pointer, idx) -> Uint64:
    return Uint64(ptr[idx])


def _can_overflow_lean_counts(p: int, r: int, e: int, capacity: int,
                              block_m: int, auto_bm: bool,
                              bm_table: tuple[tuple[float, int], ...],
                              min_bm: int = 0) -> bool:
    """Return whether any logical expert can ever exceed `LEAN_MAX_BLOCKS` runtime tiles."""
    max_cnt = capacity * r
    if not auto_bm:
        return max_cnt > LEAN_MAX_BLOCKS * block_m
    if bm_table:
        return max_cnt > LEAN_MAX_BLOCKS * min(cand for _, cand in bm_table)
    eff_ps = min(p, e + 2 * r) if e > 0 else p
    lo_bm = max(16, min_bm)
    for tier_bm, tier_exp in ((16, 2.5), (32, 8.0), (64, 29.0), (96, 96.0)):
        if tier_bm >= lo_bm and max_cnt > LEAN_MAX_BLOCKS * tier_bm and \
                (LEAN_MAX_BLOCKS * tier_bm + 1) <= tier_exp * eff_ps:
            return True
    return max_cnt > LEAN_MAX_BLOCKS * max(96, lo_bm)


@dataclass(frozen=True)
class EcoPlanConfig:
    """Constexpr configuration for one compiled EcoPlanKernel."""
    num_physical: int
    num_ranks: int
    num_logical: int
    capacity: int
    off_epoch: int
    off_reps_ready: int
    off_plan_ready: int
    off_quota: int
    off_quota_start: int
    off_eco_recv_counts: int
    off_dyn_copymask: int
    off_routed_pool_blocks: int
    off_recv_count_sum: int
    off_eco_counts: int
    dispatch_sms: int
    block_m: int
    fused: bool = False
    local_rep: bool = True
    lean_placement: bool = False
    auto_bm: bool = False
    bm_table: tuple[tuple[float, int], ...] = ()
    min_bm: int = 0
    emit_dyn_copymask: bool = True

    def __post_init__(self) -> None:
        p, r, e = self.num_physical, self.num_ranks, self.num_logical
        validate_eco_geometry(e, p, r)
        s = p // r
        em_w = (s + 31) // 32
        max_g = max(0, p - e)
        max_k = min(max_g, e) if max_g > 0 else 1
        max_u = min(2 * max_g, p) if max_g > 0 else 1
        check_lean_counts = _can_overflow_lean_counts(
            p, r, e, self.capacity, self.block_m, self.auto_bm, self.bm_table, self.min_bm)
        lean_only = self.lean_placement and not check_lean_counts
        smem = get_eco_plan_smem_offsets(p, r, e, lean_only=lean_only)
        pack3 = eco_count_pack3(self.capacity)
        cnt_row_words = eco_count_row_words(e, self.capacity)

        cm_words = e if r <= 32 else 2 * e
        off_canon_pk16 = 16
        off_phy2log = off_canon_pk16 + e // 2
        off_num_fixed = off_phy2log + p
        off_fixed_mask = off_num_fixed + r
        off_rank_rep = off_fixed_mask + r * em_w
        off_copymask = off_rank_rep + r + p
        off_lean = align(off_copymask + cm_words, 4)
        lean_k_cap, lean_words = eco_lean_table_words(r, p, e)

        set_ = object.__setattr__
        set_(self, 'ps', p)
        set_(self, 'rs', r)
        set_(self, 'es', e)
        set_(self, 's', s)
        set_(self, 'plan_warps', ECO_PLAN_WARPS)
        set_(self, 'plan_threads', ECO_PLAN_WARPS * 32)
        set_(self, 'helpers', (ECO_PLAN_WARPS - 1) * 32)
        set_(self, 'threads', ECO_PLAN_WARPS * 32)
        set_(self, 'em_w', em_w)
        set_(self, 'em_len', smem['em_len'])
        set_(self, 'lean_k_cap', lean_k_cap)
        set_(self, 'lean_words', lean_words)
        set_(self, 'lean_only', lean_only)
        set_(self, 'check_lean_counts', check_lean_counts)
        set_(self, 'qbank', 2 * p <= 2048)
        set_(self, 'qb', p if 2 * p <= 2048 else 0)
        set_(self, 'pack3', pack3)
        set_(self, 'cnt_row_words', cnt_row_words)
        set_(self, 'cnt_stride_v4', cnt_row_words // 4)
        set_(self, 'max_k', max_k)
        set_(self, 'max_u', max_u)
        set_(self, 'ew', align((max_k + 1) // 2, 4))
        set_(self, 'eoffw', align((max_k + 2) // 2, 4))
        set_(self, 'rmw', align(max_k * (1 if r <= 32 else 2), 4))
        set_(self, 'egidw', align(max_u, 4))
        set_(self, 'roffw', align((r + 2) // 2, 4))
        set_(self, 'rlistw', align(max_u, 4))
        set_(self, 'csr_total_words', smem['csr_total_words'])
        set_(self, 'off_phy2log', off_phy2log)
        set_(self, 'off_num_fixed', off_num_fixed)
        set_(self, 'off_fixed_mask', off_fixed_mask)
        set_(self, 'off_copymask', off_copymask)
        set_(self, 'off_lean', off_lean)
        set_(self, 'off_csr', off_lean + lean_words)
        set_(self, 'smem', smem)
        set_(self, 'smem_bytes', smem['size'])
        if self.fused and self.smem_bytes > ECO_FUSED_PLAN_MAX_SCRATCH_BYTES:
            raise ValueError('ECO placement exceeds the fused planner scratch limit')

    def cache_key(self) -> tuple:
        return tuple(getattr(self, item.name) for item in fields(self))


class EcoPlanKernel:
    """CuTeDSL online ECO planner shared by fused Role 1 CTA 15 and standalone Role 4."""

    def __init__(self, config: EcoPlanConfig):
        self.cfg = config

    @cute.jit
    def __call__(self, meta: cute.Tensor, buffer: cute.Tensor, peers: cute.Tensor, rank: Uint32) -> None:
        self.kernel(meta, buffer, peers, rank).launch(
            grid=(1, 1, 1), block=(self.cfg.threads, 1, 1),
            max_number_threads=(self.cfg.threads, 1, 1), min_blocks_per_mp=1)

    @cute.kernel
    def kernel(self, meta: cute.Tensor, buffer: cute.Tensor, peers: cute.Tensor, rank: Uint32) -> None:
        plan_smem = cutlass.utils.SmemAllocator()
        slab = cute.recast_ptr(plan_smem.allocate(self.cfg.smem_bytes, 16), dtype=Uint8)
        self.eco_plan_body(slab, meta.iterator, buffer.iterator, rank)

    @cute.jit
    def eco_plan_in_role1(self, sm_base: cute.Pointer, meta: cute.Pointer, buffer: cute.Pointer, rank: Uint32) -> None:
        """Fused entry called inline by warps 0..15 of Role 1's planner CTA."""
        if Uint32(cute.arch.thread_idx()[0]) < Uint32(self.cfg.plan_threads):
            self.eco_plan_body(sm_base, meta, buffer, rank)

    @cute.jit
    def _unpack_rank_count(self, table_u32: cute.Pointer, r_idx: Uint32, expert: Uint32) -> Uint32:
        cfg = self.cfg
        if cutlass.const_expr(cfg.pack3):
            w = ld_global_cg_u32(table_u32 + r_idx * Uint32(cfg.cnt_row_words) + (expert // Uint32(3)))
            return (w >> ((expert % Uint32(3)) * Uint32(10))) & Uint32(0x3ff)
        else:
            w = ld_global_cg_u32(table_u32 + r_idx * Uint32(cfg.cnt_row_words) + (expert >> Uint32(1)))
            return (w >> ((expert & Uint32(1)) * Uint32(15))) & Uint32(0x7fff)

    @cute.jit
    def _rmask64(self, u_rmask: cute.Pointer, ti: Uint32) -> Uint64:
        if cutlass.const_expr(self.cfg.rs <= 32):
            return Uint64(_ldu32(u_rmask, ti))
        return (Uint64(_ldu32(u_rmask, Uint32(2) * ti + Uint32(1))) << Uint64(32)) | \
               Uint64(_ldu32(u_rmask, Uint32(2) * ti))

    @cute.jit
    def _select_runtime_bm(self, total_routes: Int32) -> Int32:
        """Exact float32 mirror of `_get_routed_block_m(..., eco=True)` from cluster-uniform `total_routes`."""
        cfg = self.cfg
        eff_ps = min(cfg.ps, cfg.es + 2 * cfg.rs) if cfg.es > 0 else cfg.ps
        exp = Float32(total_routes) / Float32(eff_ps)
        bm = Int32(16)
        if exp > Float32(96.0):
            cov = exp
            nblk = ceil_f32_to_i32(cov / Float32(240.0))
            if nblk == Int32(1) and cov > Float32(192.0) and Int32(cfg.s) < Int32(14):
                nblk = Int32(2)
            bm = Int32(240)
            for cand in (192, 128, 96, 64):
                if Float32(nblk * cand) >= cov:
                    bm = Int32(cand)
            leg_rows = Float32(nblk * bm)
            done = False
            for cand in (96, 128, 192):
                if not done and Int32(cand) < bm:
                    cblk = ceil_f32_to_i32(cov / Float32(cand))
                    if cblk - nblk <= Int32(1):
                        if Float32(cblk * cand + cand) <= leg_rows:
                            bm = Int32(cand)
                            done = True
        elif exp > Float32(29.0):
            bm = Int32(96)
        elif exp > Float32(8.0):
            bm = Int32(64)
        elif exp > Float32(2.5):
            bm = Int32(32)
        if cutlass.const_expr(cfg.min_bm > 0 and len(cfg.bm_table) == 0):
            if bm < Int32(cfg.min_bm):
                bm = Int32(cfg.min_bm)
        if cutlass.const_expr(len(cfg.bm_table) > 0):
            tbl_done = False
            for tbl_idx in cutlass.range_constexpr(len(cfg.bm_table)):
                if not tbl_done and exp <= Float32(cfg.bm_table[tbl_idx][0]):
                    bm = Int32(cfg.bm_table[tbl_idx][1])
                    tbl_done = True
        return bm

    @cute.jit
    def eco_plan_body(self, sm_base: cute.Pointer, meta: cute.Pointer,
                      buffer: cute.Pointer, rank: Uint32) -> None:
        cfg = self.cfg
        smem = cfg.smem
        tid = Uint32(cute.arch.thread_idx()[0])
        lane = tid % Uint32(32)
        warp = tid // Uint32(32)
        signals = cute.recast_ptr(buffer, dtype=Uint32)
        epoch = _ldu32(signals, cfg.off_epoch // 4)
        gen = epoch & Uint32(1)

        counts = cute.recast_ptr(sm_base + smem['counts'], dtype=Uint32)
        phy = cute.recast_ptr(sm_base + smem['phy'], dtype=Int32)
        plist = cute.recast_ptr(sm_base + smem['plist'], dtype=Uint32)
        din2 = cute.recast_ptr(sm_base + smem['din2'], dtype=Int32)
        dip = cute.recast_ptr(sm_base + smem['dip'], dtype=Int32)
        emask = cute.recast_ptr(sm_base + smem['emask'], dtype=Uint32)
        s_nb = cute.recast_ptr(sm_base + smem['s_nb'], dtype=Int32)
        s_warm = cute.recast_ptr(sm_base + smem['s_warm'], dtype=Int32)
        s_prev = cute.recast_ptr(sm_base + smem['s_prev'], dtype=Int32)
        s_plan_bm = cute.recast_ptr(sm_base + smem['s_plan_bm'], dtype=Int32)

        if tid == Uint32(0):
            s_nb[0] = Int32(0)
            s_warm[0] = Int32(0)
            s_prev[0] = Int32(0)
            s_plan_bm[0] = Int32(cfg.block_m)

        # All plan warps (tid < 512) zero counts, load static EcoMeta tables, and poll packed OFF_ECO_COUNTS.
        ze = tid
        while ze < Uint32(cfg.es):
            counts[ze] = Uint32(0)
            ze += Uint32(cfg.plan_threads)

        k_rep_lean = ld_global_u32(meta + 13)
        if cutlass.const_expr(cfg.lean_placement):
            if cutlass.const_expr(cfg.lean_only) or k_rep_lean != Uint32(0):
                if tid == Uint32(0):
                    plist[cfg.lean_words] = k_rep_lean
                    dip[0] = Int32(1)
                if tid < Uint32(cfg.lean_words):
                    plist[tid] = ld_global_u32(meta + cfg.off_lean + tid)
                if tid < Uint32(cfg.rs):
                    din2[tid] = Int32(ld_global_u32(meta + cfg.off_num_fixed + tid))
        if cutlass.const_expr(not cfg.lean_only):
            if not (cutlass.const_expr(cfg.lean_placement) and k_rep_lean != Uint32(0)):
                self._load_csr_and_emask(sm_base, meta, tid)
                if tid == Uint32(0):
                    dip[0] = Int32(0)
        # Load phy2log[0..P-1] with vectorized u32x4 when P % 4 == 0 (all EcoMeta have P % 8 == 0).
        pv = tid
        while pv < Uint32(cfg.ps // 4):
            w0, w1, w2, w3 = ld_global_u32x4(meta + cfg.off_phy2log + pv * Uint32(4))
            phy[pv * Uint32(4)] = Int32(w0)
            phy[pv * Uint32(4) + Uint32(1)] = Int32(w1)
            phy[pv * Uint32(4) + Uint32(2)] = Int32(w2)
            phy[pv * Uint32(4) + Uint32(3)] = Int32(w3)
            pv += Uint32(cfg.plan_threads)
        sync_aligned(cfg.plan_threads, 1)

        # Collect packed OFF_ECO_COUNTS[gen] across all R source ranks via multi-source bitmask polling.
        tag = (epoch // Uint32(2)) % Uint32(3) + Uint32(1)
        taghi = tag << Uint32(ECO_COUNT_TAG_SHIFT)
        table = signals + cfg.off_eco_counts // 4 + gen * Uint32(cfg.rs * cfg.cnt_row_words)
        k_vectors = cfg.cnt_stride_v4
        k_split = min(cfg.rs, max(1, cfg.plan_threads // k_vectors))
        k_max_src = (cfg.rs + k_split - 1) // k_split
        item = tid
        while item < Uint32(k_vectors * k_split):
            cv = item % Uint32(k_vectors)
            part = item // Uint32(k_vectors)
            if cutlass.const_expr(cfg.pack3):
                sums = [Uint32(0)] * 12
                pending = Uint32((1 << k_max_src) - 1)
                while pending != Uint32(0):
                    progressed = False
                    for b in cutlass.range_constexpr(k_max_src):
                        if ((pending >> Uint32(b)) & Uint32(1)) != Uint32(0):
                            src_b = part + Uint32(b * k_split)
                            if src_b >= Uint32(cfg.rs):
                                pending &= ~(Uint32(1) << Uint32(b))
                                progressed = True
                            else:
                                addr = table + (src_b * Uint32(k_vectors) + cv) * Uint32(4)
                                w0, w1, w2, w3 = ld_global_cg_u32x4(addr)
                                ready = (((w0 ^ taghi) | (w1 ^ taghi) | (w2 ^ taghi) | (w3 ^ taghi)) &
                                         Uint32(3 << ECO_COUNT_TAG_SHIFT)) == Uint32(0)
                                if ready:
                                    ws = (w0, w1, w2, w3)
                                    for k in cutlass.range_constexpr(4):
                                        sums[3 * k] += ws[k] & Uint32(0x3ff)
                                        sums[3 * k + 1] += (ws[k] >> Uint32(10)) & Uint32(0x3ff)
                                        sums[3 * k + 2] += (ws[k] >> Uint32(20)) & Uint32(0x3ff)
                                    pending &= ~(Uint32(1) << Uint32(b))
                                    progressed = True
                    if pending != Uint32(0) and not progressed:
                        nanosleep_u32(Uint32(96 if cfg.rs > cfg.dispatch_sms else 32))
                for idx in cutlass.range_constexpr(12):
                    e_idx = cv * Uint32(12) + Uint32(idx)
                    if e_idx < Uint32(cfg.es):
                        atom_shared_add_u32(counts + e_idx, sums[idx])
            else:
                sums = [Uint32(0)] * 8
                pending = Uint32((1 << k_max_src) - 1)
                while pending != Uint32(0):
                    progressed = False
                    for b in cutlass.range_constexpr(k_max_src):
                        if ((pending >> Uint32(b)) & Uint32(1)) != Uint32(0):
                            src_b = part + Uint32(b * k_split)
                            if src_b >= Uint32(cfg.rs):
                                pending &= ~(Uint32(1) << Uint32(b))
                                progressed = True
                            else:
                                addr = table + (src_b * Uint32(k_vectors) + cv) * Uint32(4)
                                w0, w1, w2, w3 = ld_global_cg_u32x4(addr)
                                ready = (((w0 ^ taghi) | (w1 ^ taghi) | (w2 ^ taghi) | (w3 ^ taghi)) &
                                         Uint32(3 << ECO_COUNT_TAG_SHIFT)) == Uint32(0)
                                if ready:
                                    ws = (w0, w1, w2, w3)
                                    for k in cutlass.range_constexpr(4):
                                        sums[2 * k] += ws[k] & Uint32(0x7fff)
                                        sums[2 * k + 1] += (ws[k] >> Uint32(15)) & Uint32(0x7fff)
                                    pending &= ~(Uint32(1) << Uint32(b))
                                    progressed = True
                    if pending != Uint32(0) and not progressed:
                        nanosleep_u32(Uint32(96 if cfg.rs > cfg.dispatch_sms else 32))
                for idx in cutlass.range_constexpr(8):
                    e_idx = cv * Uint32(8) + Uint32(idx)
                    if e_idx < Uint32(cfg.es):
                        atom_shared_add_u32(counts + e_idx, sums[idx])
            item += Uint32(cfg.plan_threads)

        bar_warp_sync()
        sync_aligned(cfg.plan_threads, 1)

        # Runtime auto block_m (cluster-uniform across all ranks from total_routes).
        if cutlass.const_expr(cfg.auto_bm):
            if warp == Uint32(0):
                tot_lane = Int32(0)
                ei = lane
                while ei < Uint32(cfg.es):
                    tot_lane += Int32(counts[ei])
                    ei += Uint32(32)
                tot_routes = Int32(cute.arch.warp_redux_sync(tot_lane, 'add'))
                if lane == Uint32(0):
                    s_plan_bm[0] = self._select_runtime_bm(tot_routes)
            sync_aligned(cfg.plan_threads, 1)

        bm = _ldi32(s_plan_bm, 0) if cutlass.const_expr(cfg.auto_bm) else Int32(cfg.block_m)

        use_lean = cutlass.const_expr(cfg.lean_only)
        if cutlass.const_expr(not cfg.lean_only):
            use_lean = _ldi32(dip, 0) != Int32(0)
            if cutlass.const_expr(cfg.check_lean_counts and cfg.lean_placement):
                if use_lean:
                    if warp == Uint32(0):
                        k_rep_chk = _ldu32(plist, cfg.lean_words)
                        over = False
                        for wk in cutlass.range_constexpr(cfg.lean_k_cap // 32):
                            idx_chk = Uint32(wk * 32) + lane
                            if idx_chk < k_rep_chk:
                                if _ldu32(counts, _ldu32(plist, idx_chk)) > Uint32(LEAN_MAX_BLOCKS) * Uint32(bm):
                                    over = True
                        if cute.arch.vote_ballot_sync(over) != Uint32(0):
                            if lane == Uint32(0):
                                dip[0] = Int32(0)
                    sync_aligned(cfg.plan_threads, 1)
                    if _ldi32(dip, 0) == Int32(0):
                        use_lean = False
                        self._load_csr_and_emask(sm_base, meta, tid)
                        sync_aligned(cfg.plan_threads, 1)

        if cutlass.const_expr(cfg.lean_only):
            if cutlass.const_expr(cfg.rs <= 32):
                self._solve_and_publish_lean32(sm_base, meta, signals, rank, tid, lane, warp, epoch, gen, bm)
            else:
                self._solve_and_publish_lean64(sm_base, meta, signals, rank, tid, lane, warp, epoch, gen, bm)
        elif cutlass.const_expr(cfg.lean_placement):
            if use_lean:
                if cutlass.const_expr(cfg.rs <= 32):
                    self._solve_and_publish_lean32(sm_base, meta, signals, rank, tid, lane, warp, epoch, gen, bm)
                else:
                    self._solve_and_publish_lean64(sm_base, meta, signals, rank, tid, lane, warp, epoch, gen, bm)
            else:
                self._solve_and_publish_csr(sm_base, meta, signals, rank, tid, lane, warp, epoch, gen, bm)
        else:
            self._solve_and_publish_csr(sm_base, meta, signals, rank, tid, lane, warp, epoch, gen, bm)

    @cute.jit
    def _load_csr_and_emask(self, sm_base: cute.Pointer, meta: cute.Pointer, thread_idx: Uint32) -> None:
        cfg = self.cfg
        smem = cfg.smem
        uh = ld_global_u32(meta + 14)
        src4 = meta + Uint32(cfg.off_csr)
        dst4 = cute.recast_ptr(sm_base + smem['csr_e'], dtype=Uint32)
        v = thread_idx
        while v < Uint32(cfg.csr_total_words // 4):
            w0, w1, w2, w3 = ld_global_u32x4(src4 + v * Uint32(4))
            dst4[v * Uint32(4)] = w0
            dst4[v * Uint32(4) + Uint32(1)] = w1
            dst4[v * Uint32(4) + Uint32(2)] = w2
            dst4[v * Uint32(4) + Uint32(3)] = w3
            v += Uint32(cfg.plan_threads)
        ublk = cute.recast_ptr(sm_base + smem['csr_ublk'], dtype=Uint32)
        u = thread_idx
        while u < Uint32(cfg.egidw):
            ublk[u] = Uint32(0)
            u += Uint32(cfg.plan_threads)
        emask = cute.recast_ptr(sm_base + smem['emask'], dtype=Uint32)
        fm_w = thread_idx
        while fm_w < Uint32(cfg.rs * cfg.em_w):
            emask[fm_w] = ld_global_u32(meta + cfg.off_fixed_mask + fm_w)
            fm_w += Uint32(cfg.plan_threads)
        if thread_idx == Uint32(0):
            hdr = cute.recast_ptr(sm_base + smem['csr_hdr'], dtype=Uint32)
            hdr[0] = uh & Uint32(0xffff)
            hdr[1] = uh >> Uint32(16)

    @cute.jit
    def _wait_local_rep_sums_lean(self, signals: cute.Pointer, gen: Uint32, nf_self: Uint32, lane: Uint32) -> None:
        cfg = self.cfg
        target_hi = Uint32(cfg.dispatch_sms * cfg.rs)
        s = nf_self + lane
        while s < Uint32(cfg.s):
            lsum = cute.recast_ptr(
                signals + cfg.off_recv_count_sum // 4 +
                (gen * Uint32(cfg.s) + s) * Uint32(2), dtype=Uint64)
            obs = ld_acquire_gpu_u64(lsum)
            while Uint32(obs >> Uint64(32)) != target_hi:
                nanosleep_u32(Uint32(64 if cfg.rs > cfg.dispatch_sms else 32))
                obs = ld_acquire_gpu_u64(lsum)
            s += Uint32(32)

    @cute.jit
    def _wait_local_rep_sums(self, signals: cute.Pointer, gen: Uint32, rank: Uint32,
                             emask: cute.Pointer, lane: Uint32) -> None:
        cfg = self.cfg
        target_hi = Uint32(cfg.dispatch_sms * cfg.rs)
        s = lane
        while s < Uint32(cfg.s):
            is_fx = ((_ldu32(emask, rank * Uint32(cfg.em_w) + (s >> Uint32(5))) >> (s & Uint32(31))) & Uint32(1)) != Uint32(0)
            if not is_fx:
                lsum = cute.recast_ptr(
                    signals + cfg.off_recv_count_sum // 4 +
                    (gen * Uint32(cfg.s) + s) * Uint32(2), dtype=Uint64)
                obs = ld_acquire_gpu_u64(lsum)
                while Uint32(obs >> Uint64(32)) != target_hi:
                    nanosleep_u32(Uint32(32))
                    obs = ld_acquire_gpu_u64(lsum)
            s += Uint32(32)

    @cute.jit
    def _solve_and_publish_lean32(self, sm_base: cute.Pointer, meta: cute.Pointer, signals: cute.Pointer,
                                  rank: Uint32, tid: Uint32, lane: Uint32, warp: Uint32,
                                  epoch: Uint32, gen: Uint32, bm: Int32) -> None:
        """Register fast path for `R <= 32`, `<= 32` replicated experts, `<= 4` tail replica slots/rank."""
        cfg = self.cfg
        p, r, s = cfg.ps, cfg.rs, cfg.s
        smem = cfg.smem
        counts = cute.recast_ptr(sm_base + smem['counts'], dtype=Uint32)
        phy = cute.recast_ptr(sm_base + smem['phy'], dtype=Int32)
        plist = cute.recast_ptr(sm_base + smem['plist'], dtype=Uint32)
        emask = cute.recast_ptr(sm_base + smem['emask'], dtype=Uint32)
        T0 = cute.recast_ptr(sm_base + smem['T0'], dtype=Int32)
        Bk = cute.recast_ptr(sm_base + smem['Bk'], dtype=Uint32)
        tok = cute.recast_ptr(sm_base + smem['tok'], dtype=Int32)
        din2 = cute.recast_ptr(sm_base + smem['din2'], dtype=Int32)
        csh = cute.recast_ptr(sm_base + smem['csh'], dtype=Int32)
        oadd = cute.recast_ptr(sm_base + smem['oadd'], dtype=Int32)
        s_nb = cute.recast_ptr(sm_base + smem['s_nb'], dtype=Int32)
        s_warm = cute.recast_ptr(sm_base + smem['s_warm'], dtype=Int32)
        s_prev = cute.recast_ptr(sm_base + smem['s_prev'], dtype=Int32)
        oq = signals + cfg.off_quota // 4 + gen * Uint32(cfg.qb)
        os_ = signals + cfg.off_quota_start // 4 + gen * Uint32(cfg.qb)

        # Phase A: fixed-slot base loads in SMEM/registers only (zero global stores on critical path!).
        if cutlass.const_expr(r <= 16):
            if warp < Uint32(r):
                hb = Int32(0)
                ht = Int32(0)
                hb_local = Int32(0)
                hloc = lane
                while hloc < Uint32(s):
                    gs = warp * Uint32(s) + hloc
                    is_fx = Int32(hloc) < _ldi32(din2, warp)
                    qs0 = Int32(_ldu32(counts, _ldi32(phy, gs))) if is_fx else Int32(0)
                    if is_fx and warp == rank and qs0 > Int32(0):
                        hb_local += (qs0 + Int32(cfg.block_m - 1)) // Int32(cfg.block_m)
                    if qs0 > Int32(0):
                        hb += (qs0 + bm - Int32(1)) // bm
                        ht += qs0
                    hloc += Uint32(32)
                hb = Int32(cute.arch.warp_redux_sync(hb, 'add'))
                ht = Int32(cute.arch.warp_redux_sync(ht, 'add'))
                if cutlass.const_expr(cfg.auto_bm):
                    hb_local = Int32(cute.arch.warp_redux_sync(hb_local, 'add'))
                if lane == Uint32(0):
                    T0[warp] = hb
                    tok[warp] = ht
                    if warp == rank:
                        s_prev[0] = hb_local if cutlass.const_expr(cfg.auto_bm) else hb
        else:
            hr = (warp << Uint32(1)) | (lane >> Uint32(4))
            loc0 = lane & Uint32(15)
            hb = Int32(0)
            ht = Int32(0)
            hb_local = Int32(0)
            if hr < Uint32(r):
                hloc = loc0
                while hloc < Uint32(s):
                    gs = hr * Uint32(s) + hloc
                    is_fx = Int32(hloc) < _ldi32(din2, hr)
                    qs0 = Int32(_ldu32(counts, _ldi32(phy, gs))) if is_fx else Int32(0)
                    if is_fx and hr == rank and qs0 > Int32(0):
                        hb_local += (qs0 + Int32(cfg.block_m - 1)) // Int32(cfg.block_m)
                    if qs0 > Int32(0):
                        hb += (qs0 + bm - Int32(1)) // bm
                        ht += qs0
                    hloc += Uint32(16)
            for off in (8, 4, 2, 1):
                hb += Int32(cute.arch.shuffle_sync_bfly(hb, offset=off, mask=-1, mask_and_clamp=31))
                ht += Int32(cute.arch.shuffle_sync_bfly(ht, offset=off, mask=-1, mask_and_clamp=31))
                if cutlass.const_expr(cfg.auto_bm):
                    hb_local += Int32(cute.arch.shuffle_sync_bfly(hb_local, offset=off, mask=-1, mask_and_clamp=31))
            if hr < Uint32(r) and loc0 == Uint32(0):
                T0[hr] = hb
                tok[hr] = ht
                if hr == rank:
                    s_prev[0] = hb_local if cutlass.const_expr(cfg.auto_bm) else hb
        if warp == Uint32(0):
            Bk[lane] = Uint32(0)
            if lane >= Uint32(r):
                T0[lane] = Int32(0)
                tok[lane] = Int32(0)
            k_rep_tot = _ldu32(plist, cfg.lean_words)
            rs0 = Int32(0)
            for wk in cutlass.range_constexpr(cfg.lean_k_cap // 32):
                idx = Uint32(wk * 32) + lane
                ne_l = _ldu32(counts, _ldu32(plist, idx)) if idx < k_rep_tot else Uint32(0)
                nb_l = (ne_l + Uint32(bm - 1)) // Uint32(bm) if ne_l > Uint32(0) else Uint32(0)
                rs0 += Int32(nb_l)
                csh[idx] = Int32(nb_l)
                oadd[idx] = Int32(ne_l)
            rs0 = Int32(cute.arch.warp_redux_sync(rs0, 'add'))
            if lane == Uint32(0):
                s_warm[0] = rs0
        sync_aligned(cfg.plan_threads, 1)

        # Phase B: 6-warp parallel HPOUR=4 waterfill + Warp-6 local recv-count-sum acquire.
        k_rep_tot = Int32(_ldu32(plist, cfg.lean_words))
        if warp < Uint32(6):
            f_b = _ldi32(T0, lane) if lane < Uint32(r) else Int32(0)
            fm0 = Int32(cute.arch.warp_redux_sync(f_b, 'max'))
            fs0 = Int32(cute.arch.warp_redux_sync(f_b, 'add'))
            lb_p4 = max(fm0, (fs0 + _ldi32(s_warm, 0) + Int32(r - 1)) // Int32(r))
            if warp == Uint32(0) and lane == Uint32(0):
                s_nb[0] = lb_p4
            if _ldi32(s_warm, 0) > Int32(0):
                tpk = _ldu32(plist, Uint32(2 * cfg.lean_k_cap) + lane) if lane < Uint32(r) else Uint32(0xffffffff)
                step = Int32(0)
                while step * Int32(6) < k_rep_tot:
                    i = step * Int32(6) + Int32(warp)
                    snap_b = _ldi32(T0, lane) if lane < Uint32(r) else Int32(0)
                    snap_t = _ldi32(tok, lane) if lane < Uint32(r) else Int32(0)
                    wi = Uint32(0)
                    nb = Int32(0)
                    if i < k_rep_tot:
                        nb = _ldi32(csh, i)
                        if nb > Int32(0):
                            rem_d = Uint32(0)
                            for k in cutlass.range_constexpr(4):
                                tk = (tpk >> Uint32(8 * k)) & Uint32(255)
                                if tk < Uint32(cfg.lean_k_cap) and Int32(tk) > i:
                                    rem_d += Uint32(1)
                            has = lane < Uint32(r) and (((_ldu32(plist, Uint32(cfg.lean_k_cap) + Uint32(i)) >> lane) & Uint32(1)) != Uint32(0))
                            rem_u = nb
                            while rem_u > Int32(0):
                                cb = snap_b + Int32(wi)
                                ct_q = Uint32(min(2047, max(0, (snap_t + Int32(wi) * bm) >> Int32(4))))
                                cand = ((Uint32(min(1023, max(0, cb))) << Uint32(21)) |
                                        (ct_q << Uint32(10)) |
                                        (rem_d << Uint32(5)) | lane) if has else Uint32(0xffffffff)
                                cmin = Uint32(cute.arch.warp_redux_sync(cand, 'umin'))
                                win = cmin & Uint32(31)
                                cb_w = Int32(cmin >> Uint32(21))
                                wi_w = Int32(cute.arch.shuffle_sync(Int32(wi), win))
                                ct_w = Int32(cute.arch.shuffle_sync(snap_t, win))
                                take = Int32(2) if (rem_u >= Int32(2) and wi_w == Int32(0) and
                                                    (cb_w + Int32(2) <= lb_p4) and
                                                    (ct_w + Int32(2) * bm <= Int32(9) * bm)) else Int32(1)
                                if lane == win:
                                    wi += Uint32(take)
                                rem_u -= take
                    sync_aligned(192, 4)
                    if wi > Uint32(0):
                        for k in cutlass.range_constexpr(4):
                            if ((tpk >> Uint32(8 * k)) & Uint32(255)) == Uint32(i):
                                atom_shared_or_u32(Bk + lane, wi << Uint32(8 * k))
                        atom_shared_add_u32(cute.recast_ptr(T0 + lane, dtype=Uint32), wi)
                        atom_shared_add_u32(cute.recast_ptr(tok + lane, dtype=Uint32), wi * Uint32(bm))
                    sync_aligned(192, 4)
                    step += Int32(1)
        elif warp == Uint32(6):
            self._wait_local_rep_sums_lean(signals, gen, Uint32(_ldi32(din2, rank)), lane)

        # Phase C: Register-cached 1..7-hop bitmask BFS + token-peak smoother + dynamic remainder shedding.
        if warp == Uint32(0):
            k_r_mask = Uint32(0xffffffff) if r == 32 else Uint32((1 << r) - 1)
            my_b = _ldi32(T0, lane) if lane < Uint32(r) else Int32(0)
            my_tok = _ldi32(tok, lane) if lane < Uint32(r) else Int32(0)
            wpk = _ldu32(Bk, lane) if lane < Uint32(r) else Uint32(0)
            tpk = _ldu32(plist, Uint32(2 * cfg.lean_k_cap) + lane) if lane < Uint32(r) else Uint32(0xffffffff)
            t0 = tpk & Uint32(255)
            t1 = (tpk >> Uint32(8)) & Uint32(255)
            t2 = (tpk >> Uint32(16)) & Uint32(255)
            t3 = tpk >> Uint32(24)
            cm0 = _ldu32(plist, Uint32(cfg.lean_k_cap) + t0) if t0 < Uint32(cfg.lean_k_cap) else Uint32(0)
            cm1 = _ldu32(plist, Uint32(cfg.lean_k_cap) + t1) if t1 < Uint32(cfg.lean_k_cap) else Uint32(0)
            cm2 = _ldu32(plist, Uint32(cfg.lean_k_cap) + t2) if t2 < Uint32(cfg.lean_k_cap) else Uint32(0)
            cm3 = _ldu32(plist, Uint32(cfg.lean_k_cap) + t3) if t3 < Uint32(cfg.lean_k_cap) else Uint32(0)
            lb0 = _ldi32(s_nb, 0)
            top0 = Int32(cute.arch.warp_redux_sync(my_b, 'max'))
            if top0 > lb0:
                hop_go = True
                h_it = Int32(0)
                while h_it < Int32(8) and hop_go:
                    h_it += Int32(1)
                    top_b = Int32(cute.arch.warp_redux_sync(my_b, 'max'))
                    if top_b <= lb0:
                        hop_go = False
                    else:
                        low = Uint32(cute.arch.vote_ballot_sync(lane < Uint32(r) and my_b <= top_b - Int32(2)))
                        if low == Uint32(0):
                            hop_go = False
                        else:
                            peak = Uint32(cute.arch.vote_ballot_sync(lane < Uint32(r) and my_b == top_b))
                            my_adj = (
                                (cm0 if (wpk & Uint32(255)) != Uint32(0) else Uint32(0)) |
                                (cm1 if ((wpk >> Uint32(8)) & Uint32(255)) != Uint32(0) else Uint32(0)) |
                                (cm2 if ((wpk >> Uint32(16)) & Uint32(255)) != Uint32(0) else Uint32(0)) |
                                (cm3 if (wpk >> Uint32(24)) != Uint32(0) else Uint32(0))
                            ) & ~(Uint32(1) << lane)
                            used = Uint32(0)
                            dst_me = Int32(-1)
                            src_me = Int32(-1)
                            moved = False

                            # 1-hop matching (prefer lowest-token eligible neighbor)
                            pk_it = Uint32(cute.arch.vote_ballot_sync(
                                ((peak >> lane) & Uint32(1)) != Uint32(0) and (my_adj & low) != Uint32(0)))
                            while pk_it != Uint32(0) and (low & ~used) != Uint32(0):
                                p_idx = warp_first_set_bit(pk_it)
                                pk_it &= pk_it - Uint32(1)
                                cd = Uint32(cute.arch.shuffle_sync(my_adj, p_idx)) & low & ~used
                                if cd != Uint32(0):
                                    b_cand = ((Uint32(min(65535, max(0, my_tok))) << Uint32(5)) | lane) \
                                        if (((cd >> lane) & Uint32(1)) != Uint32(0)) else Uint32(0xffffffff)
                                    b_idx = Uint32(cute.arch.warp_redux_sync(b_cand, 'umin')) & Uint32(31)
                                    used |= (Uint32(1) << p_idx) | (Uint32(1) << b_idx)
                                    if lane == p_idx:
                                        dst_me = Int32(b_idx)
                                    if lane == b_idx:
                                        src_me = Int32(p_idx)
                                    moved = True

                            # 2-hop matching
                            nl = k_r_mask & ~(peak | low)
                            can1 = Uint32(cute.arch.vote_ballot_sync(
                                (((nl & ~used) >> lane) & Uint32(1)) != Uint32(0) and
                                (my_adj & low & ~used) != Uint32(0)))
                            pk_it = Uint32(cute.arch.vote_ballot_sync(
                                (((peak & ~used) >> lane) & Uint32(1)) != Uint32(0) and
                                (my_adj & can1) != Uint32(0)))
                            while pk_it != Uint32(0) and (low & ~used) != Uint32(0):
                                p_idx = warp_first_set_bit(pk_it)
                                pk_it &= pk_it - Uint32(1)
                                mc = Uint32(cute.arch.shuffle_sync(my_adj, p_idx)) & can1 & ~used
                                done_m = False
                                while mc != Uint32(0) and not done_m:
                                    m_idx = warp_first_set_bit(mc)
                                    mc &= mc - Uint32(1)
                                    bc = Uint32(cute.arch.shuffle_sync(my_adj, m_idx)) & low & ~used
                                    if bc != Uint32(0):
                                        b_idx = warp_first_set_bit(bc)
                                        used |= (Uint32(1) << p_idx) | (Uint32(1) << m_idx) | (Uint32(1) << b_idx)
                                        if lane == p_idx:
                                            dst_me = Int32(m_idx)
                                        if lane == m_idx:
                                            src_me = Int32(p_idx)
                                            dst_me = Int32(b_idx)
                                        if lane == b_idx:
                                            src_me = Int32(m_idx)
                                        moved = True
                                        done_m = True

                            # Shortest-path 3..7-hop BFS fallback when 1..2-hop matching found no path.
                            if not moved:
                                l0 = low
                                l1 = Uint32(cute.arch.vote_ballot_sync(
                                    ((nl >> lane) & Uint32(1)) != Uint32(0) and (my_adj & l0) != Uint32(0)))
                                l2 = Uint32(0)
                                l3 = Uint32(0)
                                l4 = Uint32(0)
                                l5 = Uint32(0)
                                l6 = Uint32(0)
                                reach = l0 | l1
                                hit_d = Int32(-1)
                                hit_pk = Uint32(0)
                                bfs_go = l1 != Uint32(0)
                                if bfs_go:
                                    l2 = Uint32(cute.arch.vote_ballot_sync(
                                        ((nl >> lane) & Uint32(1)) != Uint32(0) and (my_adj & l1) != Uint32(0))) & ~reach
                                    reach |= l2
                                    hp2 = Uint32(cute.arch.vote_ballot_sync(
                                        ((peak >> lane) & Uint32(1)) != Uint32(0) and (my_adj & l2) != Uint32(0)))
                                    if hp2 != Uint32(0):
                                        hit_d = Int32(2)
                                        hit_pk = hp2
                                        bfs_go = False
                                    elif l2 == Uint32(0):
                                        bfs_go = False
                                if bfs_go:
                                    l3 = Uint32(cute.arch.vote_ballot_sync(
                                        ((nl >> lane) & Uint32(1)) != Uint32(0) and (my_adj & l2) != Uint32(0))) & ~reach
                                    reach |= l3
                                    hp3 = Uint32(cute.arch.vote_ballot_sync(
                                        ((peak >> lane) & Uint32(1)) != Uint32(0) and (my_adj & l3) != Uint32(0)))
                                    if hp3 != Uint32(0):
                                        hit_d = Int32(3)
                                        hit_pk = hp3
                                        bfs_go = False
                                    elif l3 == Uint32(0):
                                        bfs_go = False
                                if bfs_go:
                                    l4 = Uint32(cute.arch.vote_ballot_sync(
                                        ((nl >> lane) & Uint32(1)) != Uint32(0) and (my_adj & l3) != Uint32(0))) & ~reach
                                    reach |= l4
                                    hp4 = Uint32(cute.arch.vote_ballot_sync(
                                        ((peak >> lane) & Uint32(1)) != Uint32(0) and (my_adj & l4) != Uint32(0)))
                                    if hp4 != Uint32(0):
                                        hit_d = Int32(4)
                                        hit_pk = hp4
                                        bfs_go = False
                                    elif l4 == Uint32(0):
                                        bfs_go = False
                                if bfs_go:
                                    l5 = Uint32(cute.arch.vote_ballot_sync(
                                        ((nl >> lane) & Uint32(1)) != Uint32(0) and (my_adj & l4) != Uint32(0))) & ~reach
                                    reach |= l5
                                    hp5 = Uint32(cute.arch.vote_ballot_sync(
                                        ((peak >> lane) & Uint32(1)) != Uint32(0) and (my_adj & l5) != Uint32(0)))
                                    if hp5 != Uint32(0):
                                        hit_d = Int32(5)
                                        hit_pk = hp5
                                        bfs_go = False
                                    elif l5 == Uint32(0):
                                        bfs_go = False
                                if bfs_go:
                                    l6 = Uint32(cute.arch.vote_ballot_sync(
                                        ((nl >> lane) & Uint32(1)) != Uint32(0) and (my_adj & l5) != Uint32(0))) & ~reach
                                    hp6 = Uint32(cute.arch.vote_ballot_sync(
                                        ((peak >> lane) & Uint32(1)) != Uint32(0) and (my_adj & l6) != Uint32(0)))
                                    if hp6 != Uint32(0):
                                        hit_d = Int32(6)
                                        hit_pk = hp6
                                if hit_d >= Int32(2):
                                    cur = warp_first_set_bit(hit_pk)
                                    for s_lvl, lvl_m in ((6, l6), (5, l5), (4, l4), (3, l3), (2, l2), (1, l1), (0, l0)):
                                        if Int32(s_lvl) <= hit_d:
                                            nxt = warp_first_set_bit(Uint32(cute.arch.shuffle_sync(my_adj, cur)) & lvl_m)
                                            if lane == cur:
                                                dst_me = Int32(nxt)
                                            if lane == nxt:
                                                src_me = Int32(cur)
                                            cur = nxt
                                    moved = True

                            if not moved:
                                hop_go = False
                            else:
                                # Apply all vertex-disjoint matched edges in one parallel step via shuffles.
                                if cutlass.const_expr(cfg.lean_k_cap <= 32):
                                    open_em0 = (
                                        ((Uint32(1) << t0) if (t0 < Uint32(32) and (wpk & Uint32(255)) > Uint32(0)) else Uint32(0)) |
                                        ((Uint32(1) << t1) if (t1 < Uint32(32) and ((wpk >> Uint32(8)) & Uint32(255)) > Uint32(0)) else Uint32(0)) |
                                        ((Uint32(1) << t2) if (t2 < Uint32(32) and ((wpk >> Uint32(16)) & Uint32(255)) > Uint32(0)) else Uint32(0)) |
                                        ((Uint32(1) << t3) if (t3 < Uint32(32) and (wpk >> Uint32(24)) > Uint32(0)) else Uint32(0))
                                    )
                                    b_open = Uint32(cute.arch.shuffle_sync(
                                        open_em0, Uint32(dst_me) if dst_me >= Int32(0) else Uint32(0)))
                                    my_ti = Uint32(0xffffffff)
                                    if dst_me >= Int32(0):
                                        b_u = Uint32(dst_me)
                                        best_sc = Uint32(0xffffffff)
                                        ow0 = wpk & Uint32(255)
                                        ow1 = (wpk >> Uint32(8)) & Uint32(255)
                                        ow2 = (wpk >> Uint32(16)) & Uint32(255)
                                        ow3 = wpk >> Uint32(24)
                                        if ow0 > Uint32(0) and t0 < Uint32(32) and ((cm0 >> b_u) & Uint32(1)) != Uint32(0):
                                            sc0 = ((Uint32(0) if ow0 == Uint32(1) else Uint32(1)) << Uint32(7)) | \
                                                  ((Uint32(0) if ((b_open >> t0) & Uint32(1)) != Uint32(0) else Uint32(1)) << Uint32(6)) | t0
                                            if sc0 < best_sc:
                                                best_sc = sc0
                                        if ow1 > Uint32(0) and t1 < Uint32(32) and ((cm1 >> b_u) & Uint32(1)) != Uint32(0):
                                            sc1 = ((Uint32(0) if ow1 == Uint32(1) else Uint32(1)) << Uint32(7)) | \
                                                  ((Uint32(0) if ((b_open >> t1) & Uint32(1)) != Uint32(0) else Uint32(1)) << Uint32(6)) | t1
                                            if sc1 < best_sc:
                                                best_sc = sc1
                                        if ow2 > Uint32(0) and t2 < Uint32(32) and ((cm2 >> b_u) & Uint32(1)) != Uint32(0):
                                            sc2 = ((Uint32(0) if ow2 == Uint32(1) else Uint32(1)) << Uint32(7)) | \
                                                  ((Uint32(0) if ((b_open >> t2) & Uint32(1)) != Uint32(0) else Uint32(1)) << Uint32(6)) | t2
                                            if sc2 < best_sc:
                                                best_sc = sc2
                                        if ow3 > Uint32(0) and t3 < Uint32(32) and ((cm3 >> b_u) & Uint32(1)) != Uint32(0):
                                            sc3 = ((Uint32(0) if ow3 == Uint32(1) else Uint32(1)) << Uint32(7)) | \
                                                  ((Uint32(0) if ((b_open >> t3) & Uint32(1)) != Uint32(0) else Uint32(1)) << Uint32(6)) | t3
                                            if sc3 < best_sc:
                                                best_sc = sc3
                                        if best_sc != Uint32(0xffffffff):
                                            my_ti = best_sc & Uint32(63)
                                            if t0 == my_ti:
                                                wpk -= Uint32(1)
                                            elif t1 == my_ti:
                                                wpk -= Uint32(1) << Uint32(8)
                                            elif t2 == my_ti:
                                                wpk -= Uint32(1) << Uint32(16)
                                            elif t3 == my_ti:
                                                wpk -= Uint32(1) << Uint32(24)
                                            my_b -= Int32(1)
                                            my_tok -= bm
                                    recv_ti = Uint32(cute.arch.shuffle_sync(
                                        my_ti, Uint32(src_me) if src_me >= Int32(0) else Uint32(0)))
                                    if src_me >= Int32(0) and recv_ti < Uint32(32):
                                        if t0 == recv_ti:
                                            wpk += Uint32(1)
                                        elif t1 == recv_ti:
                                            wpk += Uint32(1) << Uint32(8)
                                        elif t2 == recv_ti:
                                            wpk += Uint32(1) << Uint32(16)
                                        elif t3 == recv_ti:
                                            wpk += Uint32(1) << Uint32(24)
                                        my_b += Int32(1)
                                        my_tok += bm
                                else:
                                    ow0 = wpk & Uint32(255)
                                    ow1 = (wpk >> Uint32(8)) & Uint32(255)
                                    ow2 = (wpk >> Uint32(16)) & Uint32(255)
                                    ow3 = wpk >> Uint32(24)
                                    open_lo = (
                                        ((Uint32(1) << t0) if (t0 < Uint32(32) and ow0 > Uint32(0)) else Uint32(0)) |
                                        ((Uint32(1) << t1) if (t1 < Uint32(32) and ow1 > Uint32(0)) else Uint32(0)) |
                                        ((Uint32(1) << t2) if (t2 < Uint32(32) and ow2 > Uint32(0)) else Uint32(0)) |
                                        ((Uint32(1) << t3) if (t3 < Uint32(32) and ow3 > Uint32(0)) else Uint32(0))
                                    )
                                    open_hi = (
                                        ((Uint32(1) << (t0 - Uint32(32))) if (t0 >= Uint32(32) and t0 < Uint32(64) and ow0 > Uint32(0)) else Uint32(0)) |
                                        ((Uint32(1) << (t1 - Uint32(32))) if (t1 >= Uint32(32) and t1 < Uint32(64) and ow1 > Uint32(0)) else Uint32(0)) |
                                        ((Uint32(1) << (t2 - Uint32(32))) if (t2 >= Uint32(32) and t2 < Uint32(64) and ow2 > Uint32(0)) else Uint32(0)) |
                                        ((Uint32(1) << (t3 - Uint32(32))) if (t3 >= Uint32(32) and t3 < Uint32(64) and ow3 > Uint32(0)) else Uint32(0))
                                    )
                                    d_lane = Uint32(dst_me) if dst_me >= Int32(0) else Uint32(0)
                                    b_open_lo = Uint32(cute.arch.shuffle_sync(open_lo, d_lane))
                                    b_open_hi = Uint32(cute.arch.shuffle_sync(open_hi, d_lane))
                                    my_ti = Uint32(0xffffffff)
                                    if dst_me >= Int32(0):
                                        b_u = Uint32(dst_me)
                                        best_sc = Uint32(0xffffffff)
                                        if ow0 > Uint32(0) and t0 < Uint32(64) and ((cm0 >> b_u) & Uint32(1)) != Uint32(0):
                                            in_b = ((b_open_lo >> t0) if t0 < Uint32(32) else (b_open_hi >> (t0 - Uint32(32)))) & Uint32(1)
                                            sc0 = ((Uint32(0) if ow0 == Uint32(1) else Uint32(1)) << Uint32(7)) | \
                                                  ((Uint32(0) if in_b != Uint32(0) else Uint32(1)) << Uint32(6)) | t0
                                            if sc0 < best_sc:
                                                best_sc = sc0
                                        if ow1 > Uint32(0) and t1 < Uint32(64) and ((cm1 >> b_u) & Uint32(1)) != Uint32(0):
                                            in_b = ((b_open_lo >> t1) if t1 < Uint32(32) else (b_open_hi >> (t1 - Uint32(32)))) & Uint32(1)
                                            sc1 = ((Uint32(0) if ow1 == Uint32(1) else Uint32(1)) << Uint32(7)) | \
                                                  ((Uint32(0) if in_b != Uint32(0) else Uint32(1)) << Uint32(6)) | t1
                                            if sc1 < best_sc:
                                                best_sc = sc1
                                        if ow2 > Uint32(0) and t2 < Uint32(64) and ((cm2 >> b_u) & Uint32(1)) != Uint32(0):
                                            in_b = ((b_open_lo >> t2) if t2 < Uint32(32) else (b_open_hi >> (t2 - Uint32(32)))) & Uint32(1)
                                            sc2 = ((Uint32(0) if ow2 == Uint32(1) else Uint32(1)) << Uint32(7)) | \
                                                  ((Uint32(0) if in_b != Uint32(0) else Uint32(1)) << Uint32(6)) | t2
                                            if sc2 < best_sc:
                                                best_sc = sc2
                                        if ow3 > Uint32(0) and t3 < Uint32(64) and ((cm3 >> b_u) & Uint32(1)) != Uint32(0):
                                            in_b = ((b_open_lo >> t3) if t3 < Uint32(32) else (b_open_hi >> (t3 - Uint32(32)))) & Uint32(1)
                                            sc3 = ((Uint32(0) if ow3 == Uint32(1) else Uint32(1)) << Uint32(7)) | \
                                                  ((Uint32(0) if in_b != Uint32(0) else Uint32(1)) << Uint32(6)) | t3
                                            if sc3 < best_sc:
                                                best_sc = sc3
                                        if best_sc != Uint32(0xffffffff):
                                            my_ti = best_sc & Uint32(63)
                                            if t0 == my_ti:
                                                wpk -= Uint32(1)
                                            elif t1 == my_ti:
                                                wpk -= Uint32(1) << Uint32(8)
                                            elif t2 == my_ti:
                                                wpk -= Uint32(1) << Uint32(16)
                                            elif t3 == my_ti:
                                                wpk -= Uint32(1) << Uint32(24)
                                            my_b -= Int32(1)
                                            my_tok -= bm
                                    recv_ti = Uint32(cute.arch.shuffle_sync(
                                        my_ti, Uint32(src_me) if src_me >= Int32(0) else Uint32(0)))
                                    if src_me >= Int32(0) and recv_ti < Uint32(64):
                                        if t0 == recv_ti:
                                            wpk += Uint32(1)
                                        elif t1 == recv_ti:
                                            wpk += Uint32(1) << Uint32(8)
                                        elif t2 == recv_ti:
                                            wpk += Uint32(1) << Uint32(16)
                                        elif t3 == recv_ti:
                                            wpk += Uint32(1) << Uint32(24)
                                        my_b += Int32(1)
                                        my_tok += bm

            # 1-hop token-peak smoother within `top_final` (never increases max rank blocks).
            top_final = Int32(cute.arch.warp_redux_sync(my_b, 'max'))
            ts_it = Int32(0)
            ts_go = True
            if cutlass.const_expr(cfg.lean_k_cap > 32):
                ts_go = Int32(cute.arch.warp_redux_sync(my_tok, 'max')) > Int32(9) * bm
            while ts_it < Int32(6) and ts_go:
                ts_it += Int32(1)
                pk_cand = ((Uint32(min(65535, max(0, my_tok))) << Uint32(5)) | lane) if lane < Uint32(r) else Uint32(0)
                pk_max = Uint32(cute.arch.warp_redux_sync(pk_cand, 'umax'))
                p_rk = pk_max & Uint32(31)
                p_tok = Int32(pk_max >> Uint32(5))
                ow0_p = wpk & Uint32(255)
                ow1_p = (wpk >> Uint32(8)) & Uint32(255)
                ow2_p = (wpk >> Uint32(16)) & Uint32(255)
                ow3_p = wpk >> Uint32(24)
                p_adj = (
                    (cm0 if ow0_p != Uint32(0) else Uint32(0)) |
                    (cm1 if ow1_p != Uint32(0) else Uint32(0)) |
                    (cm2 if ow2_p != Uint32(0) else Uint32(0)) |
                    (cm3 if ow3_p != Uint32(0) else Uint32(0))
                ) & ~(Uint32(1) << lane)
                p_adj = Uint32(cute.arch.shuffle_sync(p_adj, p_rk))
                elig = (lane < Uint32(r)) and (((p_adj >> lane) & Uint32(1)) != Uint32(0)) and \
                       (my_b < top_final) and (my_tok + bm < p_tok - (bm >> Int32(1)))
                b_cand = ((Uint32(min(65535, max(0, my_tok))) << Uint32(5)) | lane) if elig else Uint32(0xffffffff)
                b_min = Uint32(cute.arch.warp_redux_sync(b_cand, 'umin'))
                if b_min == Uint32(0xffffffff):
                    ts_go = False
                else:
                    b_rk = b_min & Uint32(31)
                    b_open_lo = Uint32(0)
                    b_open_hi = Uint32(0)
                    if cutlass.const_expr(cfg.lean_k_cap > 32):
                        open_lo_p = (
                            ((Uint32(1) << t0) if (t0 < Uint32(32) and ow0_p > Uint32(0)) else Uint32(0)) |
                            ((Uint32(1) << t1) if (t1 < Uint32(32) and ow1_p > Uint32(0)) else Uint32(0)) |
                            ((Uint32(1) << t2) if (t2 < Uint32(32) and ow2_p > Uint32(0)) else Uint32(0)) |
                            ((Uint32(1) << t3) if (t3 < Uint32(32) and ow3_p > Uint32(0)) else Uint32(0))
                        )
                        open_hi_p = (
                            ((Uint32(1) << (t0 - Uint32(32))) if (t0 >= Uint32(32) and t0 < Uint32(64) and ow0_p > Uint32(0)) else Uint32(0)) |
                            ((Uint32(1) << (t1 - Uint32(32))) if (t1 >= Uint32(32) and t1 < Uint32(64) and ow1_p > Uint32(0)) else Uint32(0)) |
                            ((Uint32(1) << (t2 - Uint32(32))) if (t2 >= Uint32(32) and t2 < Uint32(64) and ow2_p > Uint32(0)) else Uint32(0)) |
                            ((Uint32(1) << (t3 - Uint32(32))) if (t3 >= Uint32(32) and t3 < Uint32(64) and ow3_p > Uint32(0)) else Uint32(0))
                        )
                        b_open_lo = Uint32(cute.arch.shuffle_sync(open_lo_p, b_rk))
                        b_open_hi = Uint32(cute.arch.shuffle_sync(open_hi_p, b_rk))
                    mv_ti = Uint32(0xffffffff)
                    if lane == p_rk:
                        best_m = Uint32(0xffffffff)
                        if cutlass.const_expr(cfg.lean_k_cap > 32):
                            for t_k, ow_k_p, cm_k in (
                                (t0, ow0_p, cm0), (t1, ow1_p, cm1),
                                (t2, ow2_p, cm2), (t3, ow3_p, cm3),
                            ):
                                if ow_k_p > Uint32(0) and t_k < Uint32(cfg.lean_k_cap) and ((cm_k >> b_rk) & Uint32(1)) != Uint32(0):
                                    in_bk = ((b_open_lo >> t_k) if t_k < Uint32(32) else (b_open_hi >> (t_k - Uint32(32)))) & Uint32(1)
                                    if ow_k_p == Uint32(1) or in_bk != Uint32(0):
                                        sc = ((Uint32(0) if ow_k_p == Uint32(1) else Uint32(1)) << Uint32(7)) | \
                                             ((Uint32(0) if in_bk != Uint32(0) else Uint32(1)) << Uint32(6)) | t_k
                                        if sc < best_m:
                                            best_m = sc
                        else:
                            if ow0_p > Uint32(0) and t0 < Uint32(cfg.lean_k_cap) and ((cm0 >> b_rk) & Uint32(1)) != Uint32(0):
                                sc = ((Uint32(0) if ow0_p == Uint32(1) else Uint32(1)) << Uint32(7)) | t0
                                if sc < best_m:
                                    best_m = sc
                            if ow1_p > Uint32(0) and t1 < Uint32(cfg.lean_k_cap) and ((cm1 >> b_rk) & Uint32(1)) != Uint32(0):
                                sc = ((Uint32(0) if ow1_p == Uint32(1) else Uint32(1)) << Uint32(7)) | t1
                                if sc < best_m:
                                    best_m = sc
                            if ow2_p > Uint32(0) and t2 < Uint32(cfg.lean_k_cap) and ((cm2 >> b_rk) & Uint32(1)) != Uint32(0):
                                sc = ((Uint32(0) if ow2_p == Uint32(1) else Uint32(1)) << Uint32(7)) | t2
                                if sc < best_m:
                                    best_m = sc
                            if ow3_p > Uint32(0) and t3 < Uint32(cfg.lean_k_cap) and ((cm3 >> b_rk) & Uint32(1)) != Uint32(0):
                                sc = ((Uint32(0) if ow3_p == Uint32(1) else Uint32(1)) << Uint32(7)) | t3
                                if sc < best_m:
                                    best_m = sc
                        if best_m != Uint32(0xffffffff):
                            mv_ti = best_m & Uint32(63)
                            if t0 == mv_ti:
                                wpk -= Uint32(1)
                            elif t1 == mv_ti:
                                wpk -= Uint32(1) << Uint32(8)
                            elif t2 == mv_ti:
                                wpk -= Uint32(1) << Uint32(16)
                            elif t3 == mv_ti:
                                wpk -= Uint32(1) << Uint32(24)
                            my_b -= Int32(1)
                            my_tok -= bm
                    mv_ti = Uint32(cute.arch.shuffle_sync(mv_ti, p_rk))
                    if mv_ti == Uint32(0xffffffff):
                        ts_go = False
                    elif lane == b_rk:
                        if t0 == mv_ti:
                            wpk += Uint32(1)
                        elif t1 == mv_ti:
                            wpk += Uint32(1) << Uint32(8)
                        elif t2 == mv_ti:
                            wpk += Uint32(1) << Uint32(16)
                        elif t3 == mv_ti:
                            wpk += Uint32(1) << Uint32(24)
                        my_b += Int32(1)
                        my_tok += bm

            # Dynamic remainder-block assignment: route each expert's partial tail to the active owner with highest current `my_tok`.
            i_rem = Int32(0)
            while i_rem < k_rep_tot:
                nb_r = _ldi32(csh, i_rem)
                if nb_r > Int32(1):
                    ui = Uint32(i_rem)
                    has_i = (lane < Uint32(r)) and (
                        (t0 == ui and (wpk & Uint32(255)) > Uint32(0)) or
                        (t1 == ui and ((wpk >> Uint32(8)) & Uint32(255)) > Uint32(0)) or
                        (t2 == ui and ((wpk >> Uint32(16)) & Uint32(255)) > Uint32(0)) or
                        (t3 == ui and (wpk >> Uint32(24)) > Uint32(0))
                    )
                    rcand = (Uint32(0x80000000) |
                             (Uint32(min(65535, max(0, my_tok))) << Uint32(10)) |
                             (Uint32(min(31, max(0, my_b))) << Uint32(5)) |
                             lane) if has_i else Uint32(0)
                    rm_win = Uint32(cute.arch.warp_redux_sync(rcand, 'umax')) & Uint32(31)
                    sav_r = nb_r * bm - _ldi32(oadd, i_rem)
                    if lane == rm_win:
                        my_tok -= sav_r
                        csh[i_rem] = (Int32(rm_win) << Int32(16)) | nb_r
                i_rem += Int32(1)
            if lane < Uint32(r):
                Bk[lane] = wpk
                T0[lane] = my_b

        # Phase D: Critical-path local quota & start publication (warps 0..3) -> join Warp 6 -> immediate plan_ready release.
        if warp < Uint32(4):
            sync_aligned(128, 3)
            tpk_self = _ldu32(plist, Uint32(2 * cfg.lean_k_cap) + rank)
            i_self = (tpk_self >> (Uint32(8) * warp)) & Uint32(255)
            rep_blk_local = Int32(0)
            gs_self = rank * Uint32(s) + Uint32(s - 4) + warp
            wrote_local = False
            if i_self < Uint32(cfg.lean_k_cap):
                nb_raw = _ldi32(csh, i_self)
                nb_i = nb_raw & Int32(0xffff)
                if nb_i == Int32(0):
                    if lane == Uint32(0):
                        oq[gs_self] = Uint32(0)
                        os_[gs_self] = Uint32(0)
                        wrote_local = True
                else:
                    tpk_l = _ldu32(plist, Uint32(2 * cfg.lean_k_cap) + lane) if lane < Uint32(r) else Uint32(0xffffffff)
                    wpk_l = _ldu32(Bk, lane) if lane < Uint32(r) else Uint32(0)
                    wi = Int32(0)
                    for k in cutlass.range_constexpr(4):
                        if ((tpk_l >> Uint32(8 * k)) & Uint32(255)) == i_self:
                            wi = Int32((wpk_l >> Uint32(8 * k)) & Uint32(255))
                    r_max = Uint32(nb_raw) >> Uint32(16)
                    ne_tot = _ldi32(oadd, i_self)
                    rem_t = ne_tot - (nb_i - Int32(1)) * bm
                    qv = (((wi - Int32(1)) * bm + rem_t) if (nb_i == Int32(1) or lane == r_max) else (wi * bm)) if wi > Int32(0) else Int32(0)
                    pfx_q = qv
                    for d in (1, 2, 4, 8, 16):
                        up = Int32(cute.arch.shuffle_sync_up(pfx_q, offset=d, mask=-1, mask_and_clamp=0))
                        if lane >= Uint32(d):
                            pfx_q += up
                    if lane == rank:
                        oq[gs_self] = Uint32(qv)
                        os_[gs_self] = Uint32(pfx_q - qv)
                        wrote_local = True
                        if qv > Int32(0):
                            rep_blk_local = (qv + Int32(cfg.block_m - 1)) // Int32(cfg.block_m)
            elif lane == Uint32(0) and Int32(s - 4) + Int32(warp) >= _ldi32(din2, rank):
                oq[gs_self] = Uint32(0)
                os_[gs_self] = Uint32(0)
                wrote_local = True
            if cutlass.const_expr(cfg.auto_bm):
                if lane == rank and rep_blk_local > Int32(0):
                    atom_shared_add_u32(cute.recast_ptr(s_prev, dtype=Uint32), Uint32(rep_blk_local))
            if wrote_local:
                fence_gpu()
        if warp < Uint32(4) or warp == Uint32(6):
            sync_aligned(160, 5)
        if tid == Uint32(0):
            my_blocks = _ldu32(cute.recast_ptr(s_prev, dtype=Uint32), 0)
            if not cutlass.const_expr(cfg.auto_bm):
                my_blocks = _ldu32(cute.recast_ptr(T0 + rank, dtype=Uint32), 0)
            st_global_u32(signals + cfg.off_routed_pool_blocks // 4, my_blocks)
            st_release_gpu_u32(signals + cfg.off_plan_ready // 4, epoch + Uint32(1))
        sync_aligned(cfg.plan_threads, 1)

        # Off-critical-path tail: SMEM-derived dynamic copy masks + fixed & non-local quotas (zero off_copymask loads).
        dyn_cm = signals + cfg.off_dyn_copymask // 4 + gen * Uint32(cfg.es)
        gs_f = tid
        while gs_f < Uint32(p):
            hr_f = gs_f // Uint32(s)
            hl_f = gs_f % Uint32(s)
            if Int32(hl_f) < _ldi32(din2, hr_f):
                e_fx = _ldu32(cute.recast_ptr(phy, dtype=Uint32), gs_f)
                oq[gs_f] = _ldu32(counts, e_fx)
                os_[gs_f] = Uint32(0)
                if cutlass.const_expr(cfg.emit_dyn_copymask):
                    dyn_cm[e_fx] = Uint32(1) << hr_f
            elif hr_f != rank:
                tpk_f = _ldu32(plist, Uint32(2 * cfg.lean_k_cap) + hr_f)
                kl_f = Int32(hl_f) - Int32(s - 4)
                if kl_f < Int32(0) or ((tpk_f >> Uint32(8 * kl_f)) & Uint32(255)) >= Uint32(cfg.lean_k_cap):
                    oq[gs_f] = Uint32(0)
                    os_[gs_f] = Uint32(0)
            gs_f += Uint32(cfg.plan_threads)

        table_u32 = signals + cfg.off_eco_counts // 4 + gen * Uint32(cfg.rs * cfg.cnt_row_words)
        step_t = Int32(0)
        while step_t * Int32(16) < k_rep_tot:
            i = step_t * Int32(16) + Int32(warp)
            if i < k_rep_tot:
                e_rep = _ldu32(plist, i)
                nb_raw = _ldi32(csh, i)
                nb_i = nb_raw & Int32(0xffff)
                tpk_l = _ldu32(plist, Uint32(2 * cfg.lean_k_cap) + lane) if lane < Uint32(r) else Uint32(0xffffffff)
                k_loc = Int32(-1)
                for k in cutlass.range_constexpr(4):
                    if ((tpk_l >> Uint32(8 * k)) & Uint32(255)) == Uint32(i):
                        k_loc = Int32(k)
                if nb_i == Int32(0):
                    if cutlass.const_expr(cfg.emit_dyn_copymask):
                        if lane == Uint32(0):
                            dyn_cm[e_rep] = Uint32(0)
                    if lane < Uint32(r) and lane != rank and k_loc >= Int32(0):
                        gs = lane * Uint32(s) + Uint32(s - 4) + Uint32(k_loc)
                        oq[gs] = Uint32(0)
                        os_[gs] = Uint32(0)
                else:
                    wpk_l = _ldu32(Bk, lane) if lane < Uint32(r) else Uint32(0)
                    wi = Int32((wpk_l >> Uint32(8 * k_loc)) & Uint32(255)) if k_loc >= Int32(0) else Int32(0)
                    r_max = Uint32(nb_raw) >> Uint32(16)
                    ne_tot = _ldi32(oadd, i)
                    rem_t = ne_tot - (nb_i - Int32(1)) * bm
                    qv = (((wi - Int32(1)) * bm + rem_t) if (nb_i == Int32(1) or lane == r_max) else (wi * bm)) if wi > Int32(0) else Int32(0)
                    pfx_q = qv
                    for d in (1, 2, 4, 8, 16):
                        up = Int32(cute.arch.shuffle_sync_up(pfx_q, offset=d, mask=-1, mask_and_clamp=0))
                        if lane >= Uint32(d):
                            pfx_q += up
                    s0 = Uint32(pfx_q - qv)
                    if cutlass.const_expr(cfg.emit_dyn_copymask):
                        c_lane = self._unpack_rank_count(table_u32, lane, e_rep) if lane < Uint32(r) else Uint32(0)
                        lo_me = Uint32(cute.arch.warp_redux_sync(Int32(c_lane if lane < rank else Uint32(0)), 'add'))
                        c_me = Uint32(cute.arch.shuffle_sync(c_lane, rank))
                        hi_me = lo_me + c_me
                        s1 = Uint32(pfx_q)
                        amask = Uint32(cute.arch.vote_ballot_sync(
                            c_me > Uint32(0) and qv > Int32(0) and s0 < hi_me and s1 > lo_me))
                        if lane == Uint32(0):
                            dyn_cm[e_rep] = amask
                    if lane < Uint32(r) and lane != rank and k_loc >= Int32(0):
                        gs = lane * Uint32(s) + Uint32(s - 4) + Uint32(k_loc)
                        oq[gs] = Uint32(qv)
                        os_[gs] = s0
            step_t += Int32(1)
        sync_aligned(cfg.plan_threads, 1)

    @cute.jit
    def _solve_and_publish_lean64(self, sm_base: cute.Pointer, meta: cute.Pointer, signals: cute.Pointer,
                                  rank: Uint32, tid: Uint32, lane: Uint32, warp: Uint32,
                                  epoch: Uint32, gen: Uint32, bm: Int32) -> None:
        """Single-warp `lo/hi` (`32 < R <= 64`) Lean register path with zero `pair_sync` barriers."""
        cfg = self.cfg
        p, r, s = cfg.ps, cfg.rs, cfg.s
        smem = cfg.smem
        counts = cute.recast_ptr(sm_base + smem['counts'], dtype=Uint32)
        phy = cute.recast_ptr(sm_base + smem['phy'], dtype=Int32)
        plist = cute.recast_ptr(sm_base + smem['plist'], dtype=Uint32)
        emask = cute.recast_ptr(sm_base + smem['emask'], dtype=Uint32)
        T0 = cute.recast_ptr(sm_base + smem['T0'], dtype=Int32)
        Bk = cute.recast_ptr(sm_base + smem['Bk'], dtype=Uint32)
        din2 = cute.recast_ptr(sm_base + smem['din2'], dtype=Int32)
        csh = cute.recast_ptr(sm_base + smem['csh'], dtype=Int32)
        oadd = cute.recast_ptr(sm_base + smem['oadd'], dtype=Int32)
        s_nb = cute.recast_ptr(sm_base + smem['s_nb'], dtype=Int32)
        s_warm = cute.recast_ptr(sm_base + smem['s_warm'], dtype=Int32)
        s_prev = cute.recast_ptr(sm_base + smem['s_prev'], dtype=Int32)
        oq = signals + cfg.off_quota // 4 + gen * Uint32(cfg.qb)
        os_ = signals + cfg.off_quota_start // 4 + gen * Uint32(cfg.qb)

        # Phase A: fixed-slot base loads in SMEM/registers only (8 lanes per rank).
        hr = (warp << Uint32(2)) | (lane >> Uint32(3))
        loc0 = lane & Uint32(7)
        hb = Int32(0)
        hb_local = Int32(0)
        if hr < Uint32(r):
            hloc = loc0
            while hloc < Uint32(s):
                gs = hr * Uint32(s) + hloc
                is_fx = Int32(hloc) < _ldi32(din2, hr)
                qs0 = Int32(_ldu32(counts, _ldi32(phy, gs))) if is_fx else Int32(0)
                if is_fx and hr == rank and qs0 > Int32(0):
                    hb_local += (qs0 + Int32(cfg.block_m - 1)) // Int32(cfg.block_m)
                if qs0 > Int32(0):
                    hb += (qs0 + bm - Int32(1)) // bm
                hloc += Uint32(8)
        for off in (4, 2, 1):
            hb += Int32(cute.arch.shuffle_sync_bfly(hb, offset=off, mask=-1, mask_and_clamp=31))
            if cutlass.const_expr(cfg.auto_bm):
                hb_local += Int32(cute.arch.shuffle_sync_bfly(hb_local, offset=off, mask=-1, mask_and_clamp=31))
        if hr < Uint32(r) and loc0 == Uint32(0):
            T0[hr] = hb
            Bk[hr] = Uint32(0)
            if hr == rank:
                s_prev[0] = hb_local if cutlass.const_expr(cfg.auto_bm) else hb
        if warp == Uint32(0):
            if lane + Uint32(32) >= Uint32(r):
                T0[lane + Uint32(32)] = Int32(0)
                Bk[lane + Uint32(32)] = Uint32(0)
            k_rep_tot = _ldu32(plist, cfg.lean_words)
            ne_l = _ldu32(counts, _ldu32(plist, lane)) if lane < k_rep_tot else Uint32(0)
            nb_l = (ne_l + Uint32(bm - 1)) // Uint32(bm) if ne_l > Uint32(0) else Uint32(0)
            rs0 = Int32(cute.arch.warp_redux_sync(Int32(nb_l), 'add'))
            if lane == Uint32(0):
                s_warm[0] = rs0
            csh[lane] = Int32(nb_l)
            oadd[lane] = Int32(ne_l)
        sync_aligned(cfg.plan_threads, 1)

        r0 = lane
        r1 = lane + Uint32(32)
        k_rep_tot = Int32(_ldu32(plist, cfg.lean_words))

        # Phase B & C: 8-warp single-warp (r0, r1) waterfill + Warp-0 1-hop repair + Warp-8 acquire.
        if warp < Uint32(8):
            b0_f = _ldi32(T0, r0)
            b1_f = _ldi32(T0, r1) if r1 < Uint32(r) else Int32(0)
            fm0 = Int32(cute.arch.warp_redux_sync(max(b0_f, b1_f), 'max'))
            fs0 = Int32(cute.arch.warp_redux_sync(b0_f + b1_f, 'add'))
            lb_true = max(fm0, (fs0 + _ldi32(s_warm, 0) + Int32(r - 1)) // Int32(r))
            if warp == Uint32(0) and lane == Uint32(0):
                s_nb[0] = lb_true
            if _ldi32(s_warm, 0) > Int32(0):
                tpk0 = _ldu32(plist, Uint32(96) + r0) if r0 < Uint32(r) else Uint32(0xffffffff)
                tpk1 = _ldu32(plist, Uint32(96) + r1) if r1 < Uint32(r) else Uint32(0xffffffff)
                step = Int32(0)
                while step * Int32(8) < k_rep_tot:
                    snap_b0 = _ldi32(T0, r0)
                    snap_b1 = _ldi32(T0, r1) if r1 < Uint32(r) else Int32(0)
                    i = step * Int32(8) + Int32(warp)
                    w0 = Uint32(0)
                    w1 = Uint32(0)
                    nb = Int32(0)
                    if i < k_rep_tot:
                        nb = _ldi32(csh, i)
                        if nb > Int32(0):
                            rd0 = Uint32(0)
                            rd1 = Uint32(0)
                            for k in cutlass.range_constexpr(4):
                                tk0 = (tpk0 >> Uint32(8 * k)) & Uint32(255)
                                tk1 = (tpk1 >> Uint32(8 * k)) & Uint32(255)
                                if tk0 < Uint32(32) and Int32(tk0) > i:
                                    rd0 += Uint32(1)
                                if tk1 < Uint32(32) and Int32(tk1) > i:
                                    rd1 += Uint32(1)
                            rm_lo = _ldu32(plist, Uint32(32) + Uint32(2 * i))
                            rm_hi = _ldu32(plist, Uint32(32) + Uint32(2 * i + 1))
                            has0 = r0 < Uint32(r) and ((rm_lo >> lane) & Uint32(1)) != Uint32(0)
                            has1 = r1 < Uint32(r) and ((rm_hi >> lane) & Uint32(1)) != Uint32(0)
                            rem_u = nb
                            while rem_u > Int32(0):
                                cb0 = snap_b0 + Int32(w0)
                                cb1 = snap_b1 + Int32(w1)
                                op0 = Uint32(0) if w0 > Uint32(0) else Uint32(1)
                                op1 = Uint32(0) if w1 > Uint32(0) else Uint32(1)
                                c0 = ((Uint32(min(32767, max(0, cb0))) << Uint32(11)) | (op0 << Uint32(10)) |
                                      (rd0 << Uint32(6)) | r0) if has0 else Uint32(0xffffffff)
                                c1 = ((Uint32(min(32767, max(0, cb1))) << Uint32(11)) | (op1 << Uint32(10)) |
                                      (rd1 << Uint32(6)) | r1) if has1 else Uint32(0xffffffff)
                                cmin = Uint32(cute.arch.warp_redux_sync(min(c0, c1), 'umin'))
                                win = cmin & Uint32(63)
                                cb_w = Int32(cmin >> Uint32(11))
                                wi_w = cute.arch.shuffle_sync(w0 if win < Uint32(32) else w1, win & Uint32(31))
                                take = Int32(2) if (rem_u >= Int32(2) and wi_w == Uint32(0) and cb_w + Int32(2) <= lb_true) else Int32(1)
                                if r0 == win:
                                    w0 += Uint32(take)
                                if r1 == win:
                                    w1 += Uint32(take)
                                rem_u -= take
                    sync_aligned(256, 4)
                    if w0 > Uint32(0):
                        for k in cutlass.range_constexpr(4):
                            if ((tpk0 >> Uint32(8 * k)) & Uint32(255)) == Uint32(i):
                                atom_shared_or_u32(Bk + r0, w0 << Uint32(8 * k))
                        atom_shared_add_u32(cute.recast_ptr(T0 + r0, dtype=Uint32), w0)
                    if w1 > Uint32(0):
                        for k in cutlass.range_constexpr(4):
                            if ((tpk1 >> Uint32(8 * k)) & Uint32(255)) == Uint32(i):
                                atom_shared_or_u32(Bk + r1, w1 << Uint32(8 * k))
                        atom_shared_add_u32(cute.recast_ptr(T0 + r1, dtype=Uint32), w1)
                    sync_aligned(256, 4)
                    step += Int32(1)
            if warp == Uint32(0):
                my_b0 = _ldi32(T0, r0)
                my_b1 = _ldi32(T0, r1) if r1 < Uint32(r) else Int32(0)
                wpk0 = _ldu32(Bk, r0)
                wpk1 = _ldu32(Bk, r1) if r1 < Uint32(r) else Uint32(0)
                tpk0 = _ldu32(plist, Uint32(96) + r0) if r0 < Uint32(r) else Uint32(0xffffffff)
                tpk1 = _ldu32(plist, Uint32(96) + r1) if r1 < Uint32(r) else Uint32(0xffffffff)
                r_it = Int32(0)
                r_go = True
                while r_it < Int32(4) and r_go:
                    r_it += Int32(1)
                    top_b = Int32(cute.arch.warp_redux_sync(max(my_b0, my_b1), 'max'))
                    if top_b <= lb_true:
                        r_go = False
                    else:
                        lo_m0 = Uint32(cute.arch.vote_ballot_sync(r0 < Uint32(r) and my_b0 <= top_b - Int32(2)))
                        lo_m1 = Uint32(cute.arch.vote_ballot_sync(r1 < Uint32(r) and my_b1 <= top_b - Int32(2)))
                        low64 = (Uint64(lo_m1) << Uint64(32)) | Uint64(lo_m0)
                        if low64 == Uint64(0):
                            r_go = False
                        else:
                            pk_m0 = Uint32(cute.arch.vote_ballot_sync(r0 < Uint32(r) and my_b0 == top_b))
                            pk_m1 = Uint32(cute.arch.vote_ballot_sync(r1 < Uint32(r) and my_b1 == top_b))
                            pk64 = (Uint64(pk_m1) << Uint64(32)) | Uint64(pk_m0)
                            adj0 = Uint64(0)
                            adj1 = Uint64(0)
                            if r0 < Uint32(r):
                                for k in cutlass.range_constexpr(4):
                                    tk = (tpk0 >> Uint32(8 * k)) & Uint32(255)
                                    if ((wpk0 >> Uint32(8 * k)) & Uint32(255)) > Uint32(0) and tk < Uint32(32):
                                        adj0 |= (Uint64(_ldu32(plist, Uint32(32) + Uint32(2) * tk + Uint32(1))) << Uint64(32)) | \
                                                Uint64(_ldu32(plist, Uint32(32) + Uint32(2) * tk))
                                adj0 &= ~(Uint64(1) << Uint64(r0))
                            if r1 < Uint32(r):
                                for k in cutlass.range_constexpr(4):
                                    tk = (tpk1 >> Uint32(8 * k)) & Uint32(255)
                                    if ((wpk1 >> Uint32(8 * k)) & Uint32(255)) > Uint32(0) and tk < Uint32(32):
                                        adj1 |= (Uint64(_ldu32(plist, Uint32(32) + Uint32(2) * tk + Uint32(1))) << Uint64(32)) | \
                                                Uint64(_ldu32(plist, Uint32(32) + Uint32(2) * tk))
                                adj1 &= ~(Uint64(1) << Uint64(r1))
                            used = Uint64(0)
                            pit = pk64
                            while pit != Uint64(0) and (low64 & ~used) != Uint64(0):
                                p_idx = ffsll_minus1(pit)
                                pit &= pit - Uint64(1)
                                a_p = (Uint64(cute.arch.shuffle_sync(Uint32(adj0 >> Uint64(32)), p_idx & Uint32(31))) << Uint64(32) |
                                       Uint64(cute.arch.shuffle_sync(Uint32(adj0), p_idx & Uint32(31)))) if p_idx < Uint32(32) else (
                                       Uint64(cute.arch.shuffle_sync(Uint32(adj1 >> Uint64(32)), p_idx & Uint32(31))) << Uint64(32) |
                                       Uint64(cute.arch.shuffle_sync(Uint32(adj1), p_idx & Uint32(31))))
                                cd = a_p & low64 & ~used
                                if cd != Uint64(0):
                                    b_idx = ffsll_minus1(cd)
                                    best_sc = Uint32(0xffffffff)
                                    if r0 == p_idx:
                                        for k in cutlass.range_constexpr(4):
                                            owk = (wpk0 >> Uint32(8 * k)) & Uint32(255)
                                            tk = (tpk0 >> Uint32(8 * k)) & Uint32(255)
                                            if owk > Uint32(0) and tk < Uint32(32):
                                                bmw = _ldu32(plist, Uint32(32) + Uint32(2) * tk + (b_idx >> Uint32(5)))
                                                if ((bmw >> (b_idx & Uint32(31))) & Uint32(1)) != Uint32(0):
                                                    sc = ((Uint32(0) if owk == Uint32(1) else Uint32(1)) << Uint32(8)) | (Uint32(k) << Uint32(6)) | tk
                                                    if sc < best_sc:
                                                        best_sc = sc
                                    elif r1 == p_idx:
                                        for k in cutlass.range_constexpr(4):
                                            owk = (wpk1 >> Uint32(8 * k)) & Uint32(255)
                                            tk = (tpk1 >> Uint32(8 * k)) & Uint32(255)
                                            if owk > Uint32(0) and tk < Uint32(32):
                                                bmw = _ldu32(plist, Uint32(32) + Uint32(2) * tk + (b_idx >> Uint32(5)))
                                                if ((bmw >> (b_idx & Uint32(31))) & Uint32(1)) != Uint32(0):
                                                    sc = ((Uint32(0) if owk == Uint32(1) else Uint32(1)) << Uint32(8)) | (Uint32(k) << Uint32(6)) | tk
                                                    if sc < best_sc:
                                                        best_sc = sc
                                    best_sc = Uint32(cute.arch.shuffle_sync(best_sc, p_idx & Uint32(31)))
                                    if best_sc != Uint32(0xffffffff):
                                        used |= (Uint64(1) << Uint64(p_idx)) | (Uint64(1) << Uint64(b_idx))
                                        ti = best_sc & Uint32(31)
                                        if r0 == p_idx:
                                            wpk0 -= Uint32(1) << (Uint32(8) * ((best_sc >> Uint32(6)) & Uint32(3)))
                                            my_b0 -= Int32(1)
                                        if r1 == p_idx:
                                            wpk1 -= Uint32(1) << (Uint32(8) * ((best_sc >> Uint32(6)) & Uint32(3)))
                                            my_b1 -= Int32(1)
                                        if r0 == b_idx:
                                            for k in cutlass.range_constexpr(4):
                                                if ((tpk0 >> Uint32(8 * k)) & Uint32(255)) == ti:
                                                    wpk0 += Uint32(1) << Uint32(8 * k)
                                            my_b0 += Int32(1)
                                        if r1 == b_idx:
                                            for k in cutlass.range_constexpr(4):
                                                if ((tpk1 >> Uint32(8 * k)) & Uint32(255)) == ti:
                                                    wpk1 += Uint32(1) << Uint32(8 * k)
                                            my_b1 += Int32(1)
                            if used == Uint64(0):
                                r_go = False
                Bk[r0] = wpk0
                T0[r0] = my_b0
                if r1 < Uint32(r):
                    Bk[r1] = wpk1
                    T0[r1] = my_b1
        elif warp == Uint32(8):
            self._wait_local_rep_sums_lean(signals, gen, Uint32(_ldi32(din2, rank)), lane)

        # Phase D: critical-path local replica quota publication (warps 0..3) -> join Warp 8 -> immediate plan_ready release.
        if warp < Uint32(4):
            sync_aligned(128, 3)
            tpk_self = _ldu32(plist, Uint32(96) + rank)
            i_self = (tpk_self >> (Uint32(8) * warp)) & Uint32(255)
            rep_blk_local = Int32(0)
            gs_self = rank * Uint32(s) + Uint32(s - 4) + warp
            wrote_local = False
            if i_self < Uint32(32):
                nb_i = _ldi32(csh, i_self)
                if nb_i == Int32(0):
                    if lane == Uint32(0):
                        oq[gs_self] = Uint32(0)
                        os_[gs_self] = Uint32(0)
                        wrote_local = True
                else:
                    tpk_l0 = _ldu32(plist, Uint32(96) + r0)
                    tpk_l1 = _ldu32(plist, Uint32(96) + r1) if r1 < Uint32(r) else Uint32(0xffffffff)
                    wpk_l0 = _ldu32(Bk, r0)
                    wpk_l1 = _ldu32(Bk, r1) if r1 < Uint32(r) else Uint32(0)
                    wi0 = Int32(0)
                    wi1 = Int32(0)
                    for k in cutlass.range_constexpr(4):
                        if ((tpk_l0 >> Uint32(8 * k)) & Uint32(255)) == i_self:
                            wi0 = Int32((wpk_l0 >> Uint32(8 * k)) & Uint32(255))
                        if ((tpk_l1 >> Uint32(8 * k)) & Uint32(255)) == i_self:
                            wi1 = Int32((wpk_l1 >> Uint32(8 * k)) & Uint32(255))
                    rk0 = ((Uint32(_ldi32(T0, r0)) << Uint32(6)) | r0) if wi0 > Int32(0) else Uint32(0)
                    rk1 = ((Uint32(_ldi32(T0, r1)) << Uint32(6)) | r1) if wi1 > Int32(0) else Uint32(0)
                    r_max = Uint32(cute.arch.warp_redux_sync(max(rk0, rk1), 'max')) & Uint32(63)
                    ne_tot = _ldi32(oadd, i_self)
                    rem_t = ne_tot - (nb_i - Int32(1)) * bm
                    qv0 = (((wi0 - Int32(1)) * bm + rem_t) if r0 == r_max else (wi0 * bm)) if wi0 > Int32(0) else Int32(0)
                    qv1 = (((wi1 - Int32(1)) * bm + rem_t) if r1 == r_max else (wi1 * bm)) if wi1 > Int32(0) else Int32(0)
                    pfx0 = qv0
                    pfx1 = qv1
                    for d in (1, 2, 4, 8, 16):
                        u0 = Int32(cute.arch.shuffle_sync_up(pfx0, offset=d, mask=-1, mask_and_clamp=0))
                        u1 = Int32(cute.arch.shuffle_sync_up(pfx1, offset=d, mask=-1, mask_and_clamp=0))
                        if lane >= Uint32(d):
                            pfx0 += u0
                            pfx1 += u1
                    tot0 = Int32(cute.arch.shuffle_sync(pfx0, Uint32(31)))
                    if r0 == rank:
                        oq[gs_self] = Uint32(qv0)
                        os_[gs_self] = Uint32(pfx0 - qv0)
                        wrote_local = True
                        if qv0 > Int32(0):
                            rep_blk_local = (qv0 + Int32(cfg.block_m - 1)) // Int32(cfg.block_m)
                    elif r1 == rank:
                        oq[gs_self] = Uint32(qv1)
                        os_[gs_self] = Uint32(tot0 + pfx1 - qv1)
                        wrote_local = True
                        if qv1 > Int32(0):
                            rep_blk_local = (qv1 + Int32(cfg.block_m - 1)) // Int32(cfg.block_m)
            elif lane == Uint32(0) and Int32(s - 4) + Int32(warp) >= _ldi32(din2, rank):
                oq[gs_self] = Uint32(0)
                os_[gs_self] = Uint32(0)
                wrote_local = True
            if cutlass.const_expr(cfg.auto_bm):
                if ((r0 == rank or r1 == rank) and rep_blk_local > Int32(0)):
                    atom_shared_add_u32(cute.recast_ptr(s_prev, dtype=Uint32), Uint32(rep_blk_local))
            if wrote_local:
                fence_gpu()
        if warp < Uint32(4) or warp == Uint32(8):
            sync_aligned(160, 5)
        if tid == Uint32(0):
            my_blocks = _ldu32(cute.recast_ptr(s_prev, dtype=Uint32), 0)
            if not cutlass.const_expr(cfg.auto_bm):
                my_blocks = _ldu32(cute.recast_ptr(T0 + rank, dtype=Uint32), 0)
            st_global_u32(signals + cfg.off_routed_pool_blocks // 4, my_blocks)
            st_release_gpu_u32(signals + cfg.off_plan_ready // 4, epoch + Uint32(1))
        sync_aligned(cfg.plan_threads, 1)

        # Off-critical-path tail: SMEM-derived 64-bit dyn_copymask + fixed & non-local quota rows.
        dyn_cm64 = signals + cfg.off_dyn_copymask // 4 + gen * Uint32(2 * cfg.es)
        gs_f = tid
        while gs_f < Uint32(p):
            hr_f = gs_f // Uint32(s)
            hl_f = gs_f % Uint32(s)
            if Int32(hl_f) < _ldi32(din2, hr_f):
                e_fx = _ldu32(cute.recast_ptr(phy, dtype=Uint32), gs_f)
                oq[gs_f] = _ldu32(counts, e_fx)
                os_[gs_f] = Uint32(0)
                if cutlass.const_expr(cfg.emit_dyn_copymask):
                    dyn_cm64[Uint32(2) * e_fx] = (Uint32(1) << hr_f) if hr_f < Uint32(32) else Uint32(0)
                    dyn_cm64[Uint32(2) * e_fx + Uint32(1)] = (Uint32(1) << (hr_f - Uint32(32))) if hr_f >= Uint32(32) else Uint32(0)
            elif hr_f != rank:
                tpk_f = _ldu32(plist, Uint32(96) + hr_f)
                kl_f = Int32(hl_f) - Int32(s - 4)
                if kl_f < Int32(0) or ((tpk_f >> Uint32(8 * kl_f)) & Uint32(255)) >= Uint32(32):
                    oq[gs_f] = Uint32(0)
                    os_[gs_f] = Uint32(0)
            gs_f += Uint32(cfg.plan_threads)

        table_u32 = signals + cfg.off_eco_counts // 4 + gen * Uint32(cfg.rs * cfg.cnt_row_words)
        for step in cutlass.range_constexpr(2):
            i = Int32(step * 16) + Int32(warp)
            if i < k_rep_tot:
                e_rep = _ldu32(plist, i)
                nb_i = _ldi32(csh, i)
                tpk0 = _ldu32(plist, Uint32(96) + r0) if r0 < Uint32(r) else Uint32(0xffffffff)
                tpk1 = _ldu32(plist, Uint32(96) + r1) if r1 < Uint32(r) else Uint32(0xffffffff)
                kl0 = Int32(-1)
                kl1 = Int32(-1)
                for k in cutlass.range_constexpr(4):
                    if ((tpk0 >> Uint32(8 * k)) & Uint32(255)) == Uint32(i):
                        kl0 = Int32(k)
                    if ((tpk1 >> Uint32(8 * k)) & Uint32(255)) == Uint32(i):
                        kl1 = Int32(k)
                if nb_i == Int32(0):
                    if cutlass.const_expr(cfg.emit_dyn_copymask):
                        if lane == Uint32(0):
                            dyn_cm64[Uint32(2) * e_rep] = Uint32(0)
                            dyn_cm64[Uint32(2) * e_rep + Uint32(1)] = Uint32(0)
                    if r0 < Uint32(r) and r0 != rank and kl0 >= Int32(0):
                        gs0 = r0 * Uint32(s) + Uint32(s - 4) + Uint32(kl0)
                        oq[gs0] = Uint32(0)
                        os_[gs0] = Uint32(0)
                    if r1 < Uint32(r) and r1 != rank and kl1 >= Int32(0):
                        gs1 = r1 * Uint32(s) + Uint32(s - 4) + Uint32(kl1)
                        oq[gs1] = Uint32(0)
                        os_[gs1] = Uint32(0)
                else:
                    wpk0 = _ldu32(Bk, r0)
                    wpk1 = _ldu32(Bk, r1) if r1 < Uint32(r) else Uint32(0)
                    wi0 = Int32((wpk0 >> Uint32(8 * kl0)) & Uint32(255)) if kl0 >= Int32(0) else Int32(0)
                    wi1 = Int32((wpk1 >> Uint32(8 * kl1)) & Uint32(255)) if kl1 >= Int32(0) else Int32(0)
                    rk0 = ((Uint32(_ldi32(T0, r0)) << Uint32(6)) | r0) if wi0 > Int32(0) else Uint32(0)
                    rk1 = ((Uint32(_ldi32(T0, r1)) << Uint32(6)) | r1) if wi1 > Int32(0) else Uint32(0)
                    r_max = Uint32(cute.arch.warp_redux_sync(max(rk0, rk1), 'max')) & Uint32(63)
                    ne_tot = _ldi32(oadd, i)
                    rem_t = ne_tot - (nb_i - Int32(1)) * bm
                    qv0 = (((wi0 - Int32(1)) * bm + rem_t) if r0 == r_max else (wi0 * bm)) if wi0 > Int32(0) else Int32(0)
                    qv1 = (((wi1 - Int32(1)) * bm + rem_t) if r1 == r_max else (wi1 * bm)) if wi1 > Int32(0) else Int32(0)
                    pfx0 = qv0
                    pfx1 = qv1
                    for d in (1, 2, 4, 8, 16):
                        u0 = Int32(cute.arch.shuffle_sync_up(pfx0, offset=d, mask=-1, mask_and_clamp=0))
                        u1 = Int32(cute.arch.shuffle_sync_up(pfx1, offset=d, mask=-1, mask_and_clamp=0))
                        if lane >= Uint32(d):
                            pfx0 += u0
                            pfx1 += u1
                    tot0 = Int32(cute.arch.shuffle_sync(pfx0, Uint32(31)))
                    s0_0 = Uint32(pfx0 - qv0)
                    s0_1 = Uint32(tot0 + pfx1 - qv1)
                    if cutlass.const_expr(cfg.emit_dyn_copymask):
                        s1_0 = Uint32(pfx0)
                        s1_1 = Uint32(tot0 + pfx1)
                        cl0 = self._unpack_rank_count(table_u32, r0, e_rep) if r0 < Uint32(r) else Uint32(0)
                        cl1 = self._unpack_rank_count(table_u32, r1, e_rep) if r1 < Uint32(r) else Uint32(0)
                        lo_me = Uint32(cute.arch.warp_redux_sync(
                            Int32((cl0 if r0 < rank else Uint32(0)) + (cl1 if r1 < rank else Uint32(0))), 'add'))
                        c_me = Uint32(cute.arch.shuffle_sync(cl0 if rank < Uint32(32) else cl1, rank & Uint32(31)))
                        hi_me = lo_me + c_me
                        am0 = Uint32(cute.arch.vote_ballot_sync(c_me > Uint32(0) and qv0 > Int32(0) and s0_0 < hi_me and s1_0 > lo_me))
                        am1 = Uint32(cute.arch.vote_ballot_sync(c_me > Uint32(0) and qv1 > Int32(0) and s0_1 < hi_me and s1_1 > lo_me))
                        if lane == Uint32(0):
                            dyn_cm64[Uint32(2) * e_rep] = am0
                            dyn_cm64[Uint32(2) * e_rep + Uint32(1)] = am1
                    if r0 < Uint32(r) and r0 != rank and kl0 >= Int32(0):
                        gs0 = r0 * Uint32(s) + Uint32(s - 4) + Uint32(kl0)
                        oq[gs0] = Uint32(qv0)
                        os_[gs0] = s0_0
                    if r1 < Uint32(r) and r1 != rank and kl1 >= Int32(0):
                        gs1 = r1 * Uint32(s) + Uint32(s - 4) + Uint32(kl1)
                        oq[gs1] = Uint32(qv1)
                        os_[gs1] = s0_1
        sync_aligned(cfg.plan_threads, 1)

    @cute.jit
    def _solve_and_publish_csr(self, sm_base: cute.Pointer, meta: cute.Pointer, signals: cute.Pointer,
                               rank: Uint32, tid: Uint32, lane: Uint32, warp: Uint32,
                               epoch: Uint32, gen: Uint32, bm: Int32) -> None:
        """Universal `<16 KB` CSR-Bitmask path supporting arbitrary `P, R <= 64, K_rep, and slot orderings`."""
        cfg = self.cfg
        p, r, s = cfg.ps, cfg.rs, cfg.s
        smem = cfg.smem
        counts = cute.recast_ptr(sm_base + smem['counts'], dtype=Uint32)
        phy = cute.recast_ptr(sm_base + smem['phy'], dtype=Int32)
        emask = cute.recast_ptr(sm_base + smem['emask'], dtype=Uint32)
        u_e = cute.recast_ptr(sm_base + smem['csr_e'], dtype=Uint16)
        u_eoff = cute.recast_ptr(sm_base + smem['csr_eoff'], dtype=Uint16)
        u_rmask = cute.recast_ptr(sm_base + smem['csr_rmask'], dtype=Uint32)
        u_egid = cute.recast_ptr(sm_base + smem['csr_egid'], dtype=Uint32)
        u_roff = cute.recast_ptr(sm_base + smem['csr_roff'], dtype=Uint16)
        u_rlist = cute.recast_ptr(sm_base + smem['csr_rlist'], dtype=Uint32)
        u_blk = cute.recast_ptr(sm_base + smem['csr_ublk'], dtype=Uint32)
        adj64 = cute.recast_ptr(sm_base + smem['csr_adj64'], dtype=Uint64)
        hdr = cute.recast_ptr(sm_base + smem['csr_hdr'], dtype=Uint32)

        T0 = cute.recast_ptr(sm_base + smem['T0'], dtype=Int32)
        Bk = cute.recast_ptr(sm_base + smem['Bk'], dtype=Uint32)
        de1 = cute.recast_ptr(sm_base + smem['de1'], dtype=Uint32)
        din2 = cute.recast_ptr(sm_base + smem['din2'], dtype=Int32)
        csh = cute.recast_ptr(sm_base + smem['csh'], dtype=Int32)
        oadd = cute.recast_ptr(sm_base + smem['oadd'], dtype=Int32)
        s_nb = cute.recast_ptr(sm_base + smem['s_nb'], dtype=Int32)
        s_warm = cute.recast_ptr(sm_base + smem['s_warm'], dtype=Int32)
        s_prev = cute.recast_ptr(sm_base + smem['s_prev'], dtype=Int32)
        oq = signals + cfg.off_quota // 4 + gen * Uint32(cfg.qb)
        os_ = signals + cfg.off_quota_start // 4 + gen * Uint32(cfg.qb)

        u_krep = hdr[0]
        u_urep = hdr[1]

        # Phase A: Per-rank fixed loads via bitmask `emask` in SMEM/registers only (zero global stores on critical path!).
        if cutlass.const_expr(r <= 16):
            if warp < Uint32(r):
                hb = Int32(0)
                hb_local = Int32(0)
                hloc = lane
                while hloc < Uint32(s):
                    gs = warp * Uint32(s) + hloc
                    is_fx = ((_ldu32(emask, warp * Uint32(cfg.em_w) + (hloc >> Uint32(5))) >> (hloc & Uint32(31))) & Uint32(1)) != Uint32(0)
                    qs0 = Int32(_ldu32(counts, _ldi32(phy, gs))) if is_fx else Int32(0)
                    if is_fx and warp == rank and qs0 > Int32(0):
                        hb_local += (qs0 + Int32(cfg.block_m - 1)) // Int32(cfg.block_m)
                    if qs0 > Int32(0):
                        hb += (qs0 + bm - Int32(1)) // bm
                    hloc += Uint32(32)
                hb = Int32(cute.arch.warp_redux_sync(hb, 'add'))
                if cutlass.const_expr(cfg.auto_bm):
                    hb_local = Int32(cute.arch.warp_redux_sync(hb_local, 'add'))
                if lane == Uint32(0):
                    T0[warp] = hb
                    din2[warp] = Int32(ld_shared_u16(u_roff + warp + Uint32(1))) - Int32(ld_shared_u16(u_roff + warp))
                    if warp == rank:
                        s_prev[0] = hb_local if cutlass.const_expr(cfg.auto_bm) else hb
        elif cutlass.const_expr(r <= 32):
            hr = (warp << Uint32(1)) | (lane >> Uint32(4))
            loc0 = lane & Uint32(15)
            hb = Int32(0)
            hb_local = Int32(0)
            if hr < Uint32(r):
                hloc = loc0
                while hloc < Uint32(s):
                    gs = hr * Uint32(s) + hloc
                    is_fx = ((_ldu32(emask, hr * Uint32(cfg.em_w) + (hloc >> Uint32(5))) >> (hloc & Uint32(31))) & Uint32(1)) != Uint32(0)
                    qs0 = Int32(_ldu32(counts, _ldi32(phy, gs))) if is_fx else Int32(0)
                    if is_fx and hr == rank and qs0 > Int32(0):
                        hb_local += (qs0 + Int32(cfg.block_m - 1)) // Int32(cfg.block_m)
                    if qs0 > Int32(0):
                        hb += (qs0 + bm - Int32(1)) // bm
                    hloc += Uint32(16)
            for off in (8, 4, 2, 1):
                hb += Int32(cute.arch.shuffle_sync_bfly(hb, offset=off, mask=-1, mask_and_clamp=31))
                if cutlass.const_expr(cfg.auto_bm):
                    hb_local += Int32(cute.arch.shuffle_sync_bfly(hb_local, offset=off, mask=-1, mask_and_clamp=31))
            if hr < Uint32(r) and loc0 == Uint32(0):
                T0[hr] = hb
                din2[hr] = Int32(ld_shared_u16(u_roff + hr + Uint32(1))) - Int32(ld_shared_u16(u_roff + hr))
                if hr == rank:
                    s_prev[0] = hb_local if cutlass.const_expr(cfg.auto_bm) else hb
        else:
            hr = (warp << Uint32(2)) | (lane >> Uint32(3))
            loc0 = lane & Uint32(7)
            hb = Int32(0)
            hb_local = Int32(0)
            if hr < Uint32(r):
                hloc = loc0
                while hloc < Uint32(s):
                    gs = hr * Uint32(s) + hloc
                    is_fx = ((_ldu32(emask, hr * Uint32(cfg.em_w) + (hloc >> Uint32(5))) >> (hloc & Uint32(31))) & Uint32(1)) != Uint32(0)
                    qs0 = Int32(_ldu32(counts, _ldi32(phy, gs))) if is_fx else Int32(0)
                    if is_fx and hr == rank and qs0 > Int32(0):
                        hb_local += (qs0 + Int32(cfg.block_m - 1)) // Int32(cfg.block_m)
                    if qs0 > Int32(0):
                        hb += (qs0 + bm - Int32(1)) // bm
                    hloc += Uint32(8)
            for off in (4, 2, 1):
                hb += Int32(cute.arch.shuffle_sync_bfly(hb, offset=off, mask=-1, mask_and_clamp=31))
                if cutlass.const_expr(cfg.auto_bm):
                    hb_local += Int32(cute.arch.shuffle_sync_bfly(hb_local, offset=off, mask=-1, mask_and_clamp=31))
            if hr < Uint32(r) and loc0 == Uint32(0):
                T0[hr] = hb
                din2[hr] = Int32(ld_shared_u16(u_roff + hr + Uint32(1))) - Int32(ld_shared_u16(u_roff + hr))
                if hr == rank:
                    s_prev[0] = hb_local if cutlass.const_expr(cfg.auto_bm) else hb

        rs_acc = Int32(0)
        ti = tid
        while ti < u_krep:
            ne_l = _ldu32(counts, ld_shared_u16(u_e + ti))
            nb_l = (ne_l + Uint32(bm - 1)) // Uint32(bm) if ne_l > Uint32(0) else Uint32(0)
            csh[ti] = Int32(nb_l)
            oadd[ti] = Int32(ne_l)
            rs_acc += Int32(nb_l)
            ti += Uint32(cfg.plan_threads)
        rs_w = Int32(cute.arch.warp_redux_sync(rs_acc, 'add'))
        if lane == Uint32(0):
            atom_shared_add_u32(cute.recast_ptr(s_warm, dtype=Uint32), Uint32(rs_w))
        if tid >= Uint32(r) and tid < Uint32(64 if r > 32 else 32):
            T0[tid] = Int32(0)
            din2[tid] = Int32(0)
        sync_aligned(cfg.plan_threads, 1)

        r0 = lane
        r1 = lane + Uint32(32)
        if warp == Uint32(0):
            b0_f = _ldi32(T0, r0)
            b1_f = _ldi32(T0, r1) if r1 < Uint32(r) else Int32(0)
            fm0 = Int32(cute.arch.warp_redux_sync(max(b0_f, b1_f), 'max'))
            fs0 = Int32(cute.arch.warp_redux_sync(b0_f + b1_f, 'add'))
            lb_true = max(fm0, (fs0 + _ldi32(s_warm, 0) + Int32(r - 1)) // Int32(r))
            if lane == Uint32(0):
                s_nb[0] = lb_true
        sync_aligned(cfg.plan_threads, 1)

        # Phase B & C: 8-warp CSR constructive waterfill + 6-pass live-bitmask 1..3-hop repair + 8-warp apply.
        if warp < Uint32(8):
            lb_true = _ldi32(s_nb, 0)
            if _ldi32(s_warm, 0) > Int32(0):
                w_base = Uint32(0)
                while w_base < u_krep:
                    i = w_base + warp
                    snap_b0 = _ldi32(T0, r0)
                    snap_b1 = _ldi32(T0, r1) if r1 < Uint32(r) else Int32(0)
                    rd0 = Uint32(min(Int32(15), max(Int32(0), _ldi32(din2, r0)))) if r0 < Uint32(r) else Uint32(15)
                    rd1 = Uint32(min(Int32(15), max(Int32(0), _ldi32(din2, r1)))) if r1 < Uint32(r) else Uint32(15)
                    active_i = False
                    nb = Int32(0)
                    rm = Uint64(0)
                    is_deg2 = False
                    ra = Uint32(0)
                    rb = Uint32(0)
                    wa_2 = Int32(0)
                    wb_2 = Int32(0)
                    has0 = False
                    has1 = False
                    w0 = Uint32(0)
                    w1 = Uint32(0)
                    if i < u_krep:
                        nb = _ldi32(csh, i)
                        if nb > Int32(0):
                            active_i = True
                            rm = self._rmask64(u_rmask, i)
                            deg_i = popcll_u64(rm)
                            if deg_i == Uint32(2):
                                is_deg2 = True
                                if lane == Uint32(0):
                                    ra = ffsll_minus1(rm)
                                    rb = ffsll_minus1(rm & ~(Uint64(1) << Uint64(ra)))
                                    ba = _ldi32(T0, ra)
                                    bb = _ldi32(T0, rb)
                                    dda = _ldi32(din2, ra)
                                    ddb = _ldi32(din2, rb)
                                    if nb == Int32(1):
                                        if ba < bb or (ba == bb and dda <= ddb):
                                            wa_2 = Int32(1)
                                        else:
                                            wb_2 = Int32(1)
                                    elif bm <= Int32(16) and nb == Int32(2) and ba + Int32(2) <= lb_true and ba <= bb:
                                        wa_2 = Int32(2)
                                    elif bm <= Int32(16) and nb == Int32(2) and bb + Int32(2) <= lb_true and bb < ba:
                                        wb_2 = Int32(2)
                                    elif ba <= bb:
                                        d_step = min(nb, bb - ba)
                                        r_rem = nb - d_step
                                        wa_2 = d_step + (r_rem >> Int32(1))
                                        wb_2 = r_rem >> Int32(1)
                                        if (r_rem & Int32(1)) != Int32(0):
                                            if ba + wa_2 < bb + wb_2 or (ba + wa_2 == bb + wb_2 and dda <= ddb):
                                                wa_2 += Int32(1)
                                            else:
                                                wb_2 += Int32(1)
                                    else:
                                        d_step = min(nb, ba - bb)
                                        r_rem = nb - d_step
                                        wb_2 = d_step + (r_rem >> Int32(1))
                                        wa_2 = r_rem >> Int32(1)
                                        if (r_rem & Int32(1)) != Int32(0):
                                            if bb + wb_2 < ba + wa_2 or (bb + wb_2 == ba + wa_2 and ddb < dda):
                                                wb_2 += Int32(1)
                                            else:
                                                wa_2 += Int32(1)
                            else:
                                has0 = r0 < Uint32(r) and ((rm >> Uint64(r0)) & Uint64(1)) != Uint64(0)
                                has1 = r1 < Uint32(r) and ((rm >> Uint64(r1)) & Uint64(1)) != Uint64(0)
                                rem_u = nb
                                pour_go = bm <= Int32(16)
                                for _pick_it in cutlass.range_constexpr(4):
                                    if pour_go and rem_u > Int32(0):
                                        cb0 = snap_b0 + Int32(w0)
                                        cb1 = snap_b1 + Int32(w1)
                                        u0_ok = has0 and (cb0 < lb_true)
                                        u1_ok = has1 and (cb1 < lb_true)
                                        nw0 = Uint32(0) if w0 > Uint32(0) else Uint32(1)
                                        nw1 = Uint32(0) if w1 > Uint32(0) else Uint32(1)
                                        c0 = ((Uint32(min(2047, max(0, cb0))) << Uint32(11)) | (nw0 << Uint32(10)) | (rd0 << Uint32(6)) | r0) if u0_ok else Uint32(0xffffffff)
                                        c1 = ((Uint32(min(2047, max(0, cb1))) << Uint32(11)) | (nw1 << Uint32(10)) | (rd1 << Uint32(6)) | r1) if u1_ok else Uint32(0xffffffff)
                                        gmin = Uint32(cute.arch.warp_redux_sync(min(c0, c1), 'umin'))
                                        if gmin == Uint32(0xffffffff):
                                            pour_go = False
                                        else:
                                            win = gmin & Uint32(63)
                                            cb_w = Int32(gmin >> Uint32(11))
                                            wi_lane = w1 if (win & Uint32(32)) != Uint32(0) else w0
                                            wi_w = Uint32(cute.arch.shuffle_sync(wi_lane, win & Uint32(31)))
                                            take = Int32(2) if (rem_u >= Int32(2) and wi_w == Uint32(0) and cb_w + Int32(2) <= lb_true) else Int32(1)
                                            if r0 == win:
                                                w0 += Uint32(take)
                                            if r1 == win:
                                                w1 += Uint32(take)
                                            rem_u -= take
                                if rem_u == Int32(1):
                                    cb0 = snap_b0 + Int32(w0)
                                    cb1 = snap_b1 + Int32(w1)
                                    nw0 = Uint32(0) if w0 > Uint32(0) else Uint32(1)
                                    nw1 = Uint32(0) if w1 > Uint32(0) else Uint32(1)
                                    c0 = ((Uint32(min(32767, max(0, cb0))) << Uint32(11)) | (nw0 << Uint32(10)) | (rd0 << Uint32(6)) | r0) if has0 else Uint32(0xffffffff)
                                    c1 = ((Uint32(min(32767, max(0, cb1))) << Uint32(11)) | (nw1 << Uint32(10)) | (rd1 << Uint32(6)) | r1) if has1 else Uint32(0xffffffff)
                                    win = Uint32(cute.arch.warp_redux_sync(min(c0, c1), 'umin')) & Uint32(63)
                                    if r0 == win:
                                        w0 += Uint32(1)
                                    if r1 == win:
                                        w1 += Uint32(1)
                                elif rem_u > Int32(1):
                                    cb0 = snap_b0 + Int32(w0)
                                    cb1 = snap_b1 + Int32(w1)
                                    lo = Int32(cute.arch.warp_redux_sync(
                                        min(cb0 if has0 else Int32(0x3fffffff),
                                            cb1 if has1 else Int32(0x3fffffff)), 'min'))
                                    hi = lo + rem_u + Int32(1)
                                    while hi - lo > Int32(1):
                                        mid = lo + ((hi - lo) >> Int32(1))
                                        s_add = (max(Int32(0), mid - cb0) if has0 else Int32(0)) + \
                                                (max(Int32(0), mid - cb1) if has1 else Int32(0))
                                        if Int32(cute.arch.warp_redux_sync(s_add, 'add')) <= rem_u:
                                            lo = mid
                                        else:
                                            hi = mid
                                    bw0 = max(Int32(0), lo - cb0) if has0 else Int32(0)
                                    bw1 = max(Int32(0), lo - cb1) if has1 else Int32(0)
                                    rem_b = rem_u - Int32(cute.arch.warp_redux_sync(bw0 + bw1, 'add'))
                                    elig0 = has0 and (cb0 <= lo)
                                    elig1 = has1 and (cb1 <= lo)
                                    opn0 = (Int32(w0) + bw0) > Int32(0)
                                    opn1 = (Int32(w1) + bw1) > Int32(0)
                                    g0 = (Uint64(cute.arch.vote_ballot_sync(elig1 and opn1)) << Uint64(32)) | \
                                         Uint64(cute.arch.vote_ballot_sync(elig0 and opn0))
                                    g1 = (Uint64(cute.arch.vote_ballot_sync(elig1 and not opn1)) << Uint64(32)) | \
                                         Uint64(cute.arch.vote_ballot_sync(elig0 and not opn0))
                                    p0 = Int32(popcll_u64(g0))
                                    m0 = (Uint64(1) << Uint64(r0)) - Uint64(1)
                                    m1 = ((Uint64(1) << Uint64(r1)) - Uint64(1)) if r1 < Uint32(64) else Uint64(0xffffffffffffffff)
                                    ord0 = Int32(popcll_u64(g0 & m0)) if opn0 else (p0 + Int32(popcll_u64(g1 & m0)))
                                    ord1 = Int32(popcll_u64(g0 & m1)) if opn1 else (p0 + Int32(popcll_u64(g1 & m1)))
                                    w0 += Uint32(bw0 + (Int32(1) if (elig0 and ord0 < rem_b) else Int32(0)))
                                    w1 += Uint32(bw1 + (Int32(1) if (elig1 and ord1 < rem_b) else Int32(0)))
                    sync_aligned(256, 4)
                    if active_i:
                        u_base = ld_shared_u16(u_eoff + i)
                        if is_deg2:
                            if lane == Uint32(0):
                                if wa_2 > Int32(0):
                                    u_blk[u_base] = Uint32(wa_2)
                                    atom_shared_add_u32(cute.recast_ptr(T0 + ra, dtype=Uint32), Uint32(wa_2))
                                if wb_2 > Int32(0):
                                    u_blk[u_base + Uint32(1)] = Uint32(wb_2)
                                    atom_shared_add_u32(cute.recast_ptr(T0 + rb, dtype=Uint32), Uint32(wb_2))
                                atom_shared_sub_u32(cute.recast_ptr(din2 + ra, dtype=Uint32), Uint32(1))
                                atom_shared_sub_u32(cute.recast_ptr(din2 + rb, dtype=Uint32), Uint32(1))
                        else:
                            if has0:
                                if w0 > Uint32(0):
                                    ord_u0 = popcll_u64(rm & ((Uint64(1) << Uint64(r0)) - Uint64(1)))
                                    u_blk[u_base + ord_u0] = w0
                                    atom_shared_add_u32(cute.recast_ptr(T0 + r0, dtype=Uint32), w0)
                                atom_shared_sub_u32(cute.recast_ptr(din2 + r0, dtype=Uint32), Uint32(1))
                            if has1:
                                if w1 > Uint32(0):
                                    ord_u1 = popcll_u64(rm & ((Uint64(1) << Uint64(r1)) - Uint64(1)))
                                    u_blk[u_base + ord_u1] = w1
                                    atom_shared_add_u32(cute.recast_ptr(T0 + r1, dtype=Uint32), w1)
                                atom_shared_sub_u32(cute.recast_ptr(din2 + r1, dtype=Uint32), Uint32(1))
                    sync_aligned(256, 4)
                    w_base += Uint32(8)

            # Phase C: 6-pass live-bitmask 1..3-hop repair + 8-warp edge selection + 256-thread atomic apply.
            k_r_mask64 = Uint64(0xffffffffffffffff) if r == 64 else ((Uint64(1) << Uint64(r)) - Uint64(1))
            tgt_b = _ldi32(s_nb, 0)
            rep_go = True
            for _r_it in cutlass.range_constexpr(6):
                if rep_go:
                    cur_b0 = _ldi32(T0, r0) if r0 < Uint32(r) else Int32(0)
                    cur_b1 = _ldi32(T0, r1) if r1 < Uint32(r) else Int32(0)
                    top_b = Int32(cute.arch.warp_redux_sync(max(cur_b0, cur_b1), 'max'))
                    if top_b <= tgt_b:
                        rep_go = False
                    else:
                        if tid < Uint32(r):
                            adj64[tid] = Uint64(0)
                        sync_aligned(256, 4)
                        u = tid
                        while u < u_urep:
                            if _ldu32(u_blk, u) > Uint32(0):
                                info = _ldu32(u_egid, u)
                                ei = info >> Uint32(16)
                                r_src = (info & Uint32(0xffff)) // Uint32(s)
                                atom_shared_or_u64(adj64 + r_src, self._rmask64(u_rmask, ei) & ~(Uint64(1) << Uint64(r_src)))
                            u += Uint32(256)
                        sync_aligned(256, 4)
                        if warp == Uint32(0):
                            ne_cnt = Int32(0)
                            tgt_w = tgt_b
                            lo_m0 = Uint32(cute.arch.vote_ballot_sync(r0 < Uint32(r) and cur_b0 < tgt_w))
                            lo_m1 = Uint32(cute.arch.vote_ballot_sync(r1 < Uint32(r) and cur_b1 < tgt_w))
                            low64 = (Uint64(lo_m1) << Uint64(32)) | Uint64(lo_m0)
                            if low64 == Uint64(0):
                                tgt_w = top_b - Int32(1)
                                lo_m0 = Uint32(cute.arch.vote_ballot_sync(r0 < Uint32(r) and cur_b0 < tgt_w))
                                lo_m1 = Uint32(cute.arch.vote_ballot_sync(r1 < Uint32(r) and cur_b1 < tgt_w))
                                low64 = (Uint64(lo_m1) << Uint64(32)) | Uint64(lo_m0)
                            if low64 != Uint64(0) and top_b > tgt_w:
                                pt_m0 = Uint32(cute.arch.vote_ballot_sync(r0 < Uint32(r) and cur_b0 == top_b))
                                pt_m1 = Uint32(cute.arch.vote_ballot_sync(r1 < Uint32(r) and cur_b1 == top_b))
                                pk_top64 = (Uint64(pt_m1) << Uint64(32)) | Uint64(pt_m0)
                                pk_m0 = Uint32(cute.arch.vote_ballot_sync(r0 < Uint32(r) and cur_b0 > tgt_w))
                                pk_m1 = Uint32(cute.arch.vote_ballot_sync(r1 < Uint32(r) and cur_b1 > tgt_w))
                                pk64 = (Uint64(pk_m1) << Uint64(32)) | Uint64(pk_m0)
                                a0 = _ldu64(adj64, r0) if r0 < Uint32(r) else Uint64(0)
                                a1 = _ldu64(adj64, r1) if r1 < Uint32(r) else Uint64(0)
                                nl64 = k_r_mask64 & ~(pk64 | low64)
                                used = Uint64(0)
                                # 1-hop matching
                                pk1_it = (Uint64(cute.arch.vote_ballot_sync(((pk64 >> Uint64(r1)) & Uint64(1)) != Uint64(0) and (a1 & low64) != Uint64(0))) << Uint64(32)) | \
                                         Uint64(cute.arch.vote_ballot_sync(((pk64 >> Uint64(r0)) & Uint64(1)) != Uint64(0) and (a0 & low64) != Uint64(0)))
                                while pk1_it != Uint64(0) and (low64 & ~used) != Uint64(0) and ne_cnt < Int32(32):
                                    pk1_hi = pk1_it & pk_top64
                                    cand_p = pk1_hi if pk1_hi != Uint64(0) else pk1_it
                                    p_idx = ffsll_minus1(cand_p)
                                    pk1_it &= ~(Uint64(1) << Uint64(p_idx))
                                    if ((used >> Uint64(p_idx)) & Uint64(1)) == Uint64(0):
                                        cd = _ldu64(adj64, p_idx) & low64 & ~used
                                        if cd != Uint64(0):
                                            b_idx = ffsll_minus1(cd)
                                            used |= (Uint64(1) << Uint64(p_idx)) | (Uint64(1) << Uint64(b_idx))
                                            if lane == Uint32(0):
                                                de1[ne_cnt] = (p_idx << Uint32(8)) | b_idx
                                            ne_cnt += Int32(1)
                                # 2-hop matching
                                can1 = (Uint64(cute.arch.vote_ballot_sync(((nl64 >> Uint64(r1)) & Uint64(1)) != Uint64(0) and ((used >> Uint64(r1)) & Uint64(1)) == Uint64(0) and (a1 & low64 & ~used) != Uint64(0))) << Uint64(32)) | \
                                       Uint64(cute.arch.vote_ballot_sync(((nl64 >> Uint64(r0)) & Uint64(1)) != Uint64(0) and ((used >> Uint64(r0)) & Uint64(1)) == Uint64(0) and (a0 & low64 & ~used) != Uint64(0)))
                                pk2_it = (Uint64(cute.arch.vote_ballot_sync(((pk64 >> Uint64(r1)) & Uint64(1)) != Uint64(0) and ((used >> Uint64(r1)) & Uint64(1)) == Uint64(0) and (a1 & can1) != Uint64(0))) << Uint64(32)) | \
                                         Uint64(cute.arch.vote_ballot_sync(((pk64 >> Uint64(r0)) & Uint64(1)) != Uint64(0) and ((used >> Uint64(r0)) & Uint64(1)) == Uint64(0) and (a0 & can1) != Uint64(0)))
                                while pk2_it != Uint64(0) and (low64 & ~used) != Uint64(0) and ne_cnt + Int32(2) <= Int32(32):
                                    pk2_hi = pk2_it & pk_top64
                                    cand_p = pk2_hi if pk2_hi != Uint64(0) else pk2_it
                                    p_idx = ffsll_minus1(cand_p)
                                    pk2_it &= ~(Uint64(1) << Uint64(p_idx))
                                    if ((used >> Uint64(p_idx)) & Uint64(1)) == Uint64(0):
                                        mc = _ldu64(adj64, p_idx) & can1 & ~used
                                        done_m = False
                                        while mc != Uint64(0) and not done_m:
                                            m_idx = ffsll_minus1(mc)
                                            mc &= mc - Uint64(1)
                                            bc = _ldu64(adj64, m_idx) & low64 & ~used
                                            if bc != Uint64(0):
                                                b_idx = ffsll_minus1(bc)
                                                used |= (Uint64(1) << Uint64(p_idx)) | (Uint64(1) << Uint64(m_idx)) | (Uint64(1) << Uint64(b_idx))
                                                if lane == Uint32(0):
                                                    de1[ne_cnt] = (p_idx << Uint32(8)) | m_idx
                                                    de1[ne_cnt + Int32(1)] = (m_idx << Uint32(8)) | b_idx
                                                ne_cnt += Int32(2)
                                                done_m = True
                                # 3-hop matching
                                if ne_cnt == Int32(0):
                                    hop3_go = True
                                    while hop3_go and ne_cnt + Int32(3) <= Int32(32) and (pk64 & ~used) != Uint64(0) and (low64 & ~used) != Uint64(0):
                                        live_low = low64 & ~used
                                        live_nl = nl64 & ~used
                                        live_c1 = (Uint64(cute.arch.vote_ballot_sync(((live_nl >> Uint64(r1)) & Uint64(1)) != Uint64(0) and (a1 & live_low) != Uint64(0))) << Uint64(32)) | \
                                                  Uint64(cute.arch.vote_ballot_sync(((live_nl >> Uint64(r0)) & Uint64(1)) != Uint64(0) and (a0 & live_low) != Uint64(0)))
                                        if live_c1 == Uint64(0):
                                            hop3_go = False
                                        else:
                                            live_nl2 = live_nl & ~live_c1
                                            live_c2 = (Uint64(cute.arch.vote_ballot_sync(((live_nl2 >> Uint64(r1)) & Uint64(1)) != Uint64(0) and (a1 & live_c1) != Uint64(0))) << Uint64(32)) | \
                                                      Uint64(cute.arch.vote_ballot_sync(((live_nl2 >> Uint64(r0)) & Uint64(1)) != Uint64(0) and (a0 & live_c1) != Uint64(0)))
                                            if live_c2 == Uint64(0):
                                                hop3_go = False
                                            else:
                                                rem_pk = pk64 & ~used
                                                live_pk3 = (Uint64(cute.arch.vote_ballot_sync(((rem_pk >> Uint64(r1)) & Uint64(1)) != Uint64(0) and (a1 & live_c2) != Uint64(0))) << Uint64(32)) | \
                                                           Uint64(cute.arch.vote_ballot_sync(((rem_pk >> Uint64(r0)) & Uint64(1)) != Uint64(0) and (a0 & live_c2) != Uint64(0)))
                                                if live_pk3 == Uint64(0):
                                                    hop3_go = False
                                                else:
                                                    p_idx = ffsll_minus1(live_pk3)
                                                    u1 = ffsll_minus1(_ldu64(adj64, p_idx) & live_c2)
                                                    u2 = ffsll_minus1(_ldu64(adj64, u1) & live_c1)
                                                    b_idx = ffsll_minus1(_ldu64(adj64, u2) & live_low)
                                                    used |= (Uint64(1) << Uint64(p_idx)) | (Uint64(1) << Uint64(u1)) | (Uint64(1) << Uint64(u2)) | (Uint64(1) << Uint64(b_idx))
                                                    if lane == Uint32(0):
                                                        de1[ne_cnt] = (p_idx << Uint32(8)) | u1
                                                        de1[ne_cnt + Int32(1)] = (u1 << Uint32(8)) | u2
                                                        de1[ne_cnt + Int32(2)] = (u2 << Uint32(8)) | b_idx
                                                    ne_cnt += Int32(3)
                            if lane == Uint32(0):
                                s_warm[0] = ne_cnt
                                s_nb[0] = tgt_w
                        sync_aligned(256, 4)
                        tgt_b = _ldi32(s_nb, 0)
                        ne_cnt_s = _ldi32(s_warm, 0)
                        if ne_cnt_s <= Int32(0):
                            if tgt_b < top_b - Int32(1):
                                tgt_b = top_b - Int32(1)
                            else:
                                rep_go = False
                        else:
                            # Step 3a (read-only on u_blk): 8 warps pick `(u_a, u_b)` per matched edge in parallel.
                            m_idx = Int32(warp)
                            while m_idx < ne_cnt_s:
                                ab = _ldu32(de1, m_idx)
                                a_r = ab >> Uint32(8)
                                b_r = ab & Uint32(255)
                                p_beg = ld_shared_u16(u_roff + a_r)
                                p_end = ld_shared_u16(u_roff + a_r + Uint32(1))
                                best_sc = Uint32(0xffffffff)
                                best_pack = Uint32(0xffffffff)
                                p_it = p_beg + lane
                                while p_it < p_end:
                                    rl = _ldu32(u_rlist, p_it)
                                    ua = rl >> Uint32(16)
                                    ti = rl & Uint32(0xffff)
                                    wa_c = _ldu32(u_blk, ua)
                                    if wa_c > Uint32(0):
                                        rm_t = self._rmask64(u_rmask, ti)
                                        if ((rm_t >> Uint64(b_r)) & Uint64(1)) != Uint64(0):
                                            ord_b = popcll_u64(rm_t & ((Uint64(1) << Uint64(b_r)) - Uint64(1)))
                                            ub = ld_shared_u16(u_eoff + ti) + ord_b
                                            wb_c = _ldu32(u_blk, ub)
                                            sc = ((Uint32(0) if wa_c == Uint32(1) else Uint32(1)) << Uint32(17)) | \
                                                 ((Uint32(0) if wb_c > Uint32(0) else Uint32(1)) << Uint32(16)) | ti
                                            if sc < best_sc:
                                                best_sc = sc
                                                best_pack = (ua << Uint32(16)) | ub
                                    p_it += Uint32(32)
                                w_sc = Uint32(cute.arch.warp_redux_sync(best_sc, 'umin'))
                                w_mask = Uint32(cute.arch.vote_ballot_sync(w_sc != Uint32(0xffffffff) and best_sc == w_sc))
                                if w_mask != Uint32(0):
                                    wl = warp_first_set_bit(w_mask)
                                    chosen = Uint32(cute.arch.shuffle_sync(best_pack, wl))
                                    if lane == Uint32(0):
                                        Bk[m_idx] = chosen
                                elif lane == Uint32(0):
                                    Bk[m_idx] = Uint32(0xffffffff)
                                m_idx += Int32(8)
                            sync_aligned(256, 4)
                            # Step 3b: 256-thread atomic apply (4 shared atomics per matched edge).
                            m_apply = Int32(tid)
                            while m_apply < ne_cnt_s:
                                chosen = _ldu32(Bk, m_apply)
                                if chosen != Uint32(0xffffffff):
                                    ab = _ldu32(de1, m_apply)
                                    a_r = ab >> Uint32(8)
                                    b_r = ab & Uint32(255)
                                    ua = chosen >> Uint32(16)
                                    ub = chosen & Uint32(0xffff)
                                    atom_shared_sub_u32(u_blk + ua, Uint32(1))
                                    atom_shared_add_u32(u_blk + ub, Uint32(1))
                                    atom_shared_sub_u32(cute.recast_ptr(T0 + a_r, dtype=Uint32), Uint32(1))
                                    atom_shared_add_u32(cute.recast_ptr(T0 + b_r, dtype=Uint32), Uint32(1))
                                m_apply += Int32(256)
                            sync_aligned(256, 4)
        elif warp == Uint32(8):
            target_hi = Uint32(cfg.dispatch_sms * cfg.rs)
            w_beg = ld_shared_u16(u_roff + rank)
            w_end = ld_shared_u16(u_roff + rank + Uint32(1))
            w_it = w_beg + lane
            while w_it < w_end:
                u_loc = _ldu32(u_rlist, w_it) >> Uint32(16)
                s_loc = (_ldu32(u_egid, u_loc) & Uint32(0xffff)) - rank * Uint32(s)
                lsum = cute.recast_ptr(
                    signals + cfg.off_recv_count_sum // 4 +
                    (gen * Uint32(cfg.s) + s_loc) * Uint32(2), dtype=Uint64)
                obs = ld_acquire_gpu_u64(lsum)
                while Uint32(obs >> Uint64(32)) != target_hi:
                    nanosleep_u32(Uint32(32))
                    obs = ld_acquire_gpu_u64(lsum)
                w_it += Uint32(32)
        sync_aligned(cfg.plan_threads, 1)

        # Phase D: Zero all local non-fixed slots (covers passive same-rank copies in stock EPLB),
        # then 16-warp critical-path self-rank active replica publication + immediate plan_ready release.
        wrote_local = False
        loc_z = tid
        while loc_z < Uint32(s):
            is_fx_z = ((_ldu32(emask, rank * Uint32(cfg.em_w) + (loc_z >> Uint32(5))) >> (loc_z & Uint32(31))) & Uint32(1)) != Uint32(0)
            if not is_fx_z:
                gs_z = rank * Uint32(s) + loc_z
                oq[gs_z] = Uint32(0)
                os_[gs_z] = Uint32(0)
                wrote_local = True
            loc_z += Uint32(cfg.plan_threads)
        sync_aligned(cfg.plan_threads, 1)

        p_beg = ld_shared_u16(u_roff + rank)
        p_end = ld_shared_u16(u_roff + rank + Uint32(1))
        p_it = p_beg + warp
        rep_blk_local = Int32(0)
        while p_it < p_end:
            rl = _ldu32(u_rlist, p_it)
            u_self = rl >> Uint32(16)
            i = rl & Uint32(0xffff)
            wi_self = _ldu32(u_blk, u_self)
            nb_i = _ldi32(csh, i)
            gs_self = _ldu32(u_egid, u_self) & Uint32(0xffff)
            if nb_i > Int32(0) and wi_self > Uint32(0):
                rm = self._rmask64(u_rmask, i)
                u_base = ld_shared_u16(u_eoff + i)
                has0 = r0 < Uint32(r) and ((rm >> Uint64(r0)) & Uint64(1)) != Uint64(0)
                has1 = r1 < Uint32(r) and ((rm >> Uint64(r1)) & Uint64(1)) != Uint64(0)
                wi0 = Int32(_ldu32(u_blk, u_base + popcll_u64(rm & ((Uint64(1) << Uint64(r0)) - Uint64(1))))) if has0 else Int32(0)
                wi1 = Int32(_ldu32(u_blk, u_base + popcll_u64(rm & ((Uint64(1) << Uint64(r1)) - Uint64(1))))) if has1 else Int32(0)
                rk0 = ((Uint32(_ldi32(T0, r0)) << Uint32(6)) | r0) if wi0 > Int32(0) else Uint32(0)
                rk1 = ((Uint32(_ldi32(T0, r1)) << Uint32(6)) | r1) if wi1 > Int32(0) else Uint32(0)
                r_max = Uint32(cute.arch.warp_redux_sync(max(rk0, rk1), 'max')) & Uint32(63)
                ne_tot = _ldi32(oadd, i)
                rem_t = ne_tot - (nb_i - Int32(1)) * bm
                qv0 = (((wi0 - Int32(1)) * bm + rem_t) if r0 == r_max else (wi0 * bm)) if wi0 > Int32(0) else Int32(0)
                qv1 = (((wi1 - Int32(1)) * bm + rem_t) if r1 == r_max else (wi1 * bm)) if wi1 > Int32(0) else Int32(0)
                pfx0 = qv0
                pfx1 = qv1
                for d in (1, 2, 4, 8, 16):
                    u0 = Int32(cute.arch.shuffle_sync_up(pfx0, offset=d, mask=-1, mask_and_clamp=0))
                    u1 = Int32(cute.arch.shuffle_sync_up(pfx1, offset=d, mask=-1, mask_and_clamp=0))
                    if lane >= Uint32(d):
                        pfx0 += u0
                        pfx1 += u1
                tot0 = Int32(cute.arch.shuffle_sync(pfx0, Uint32(31)))
                if r0 == rank:
                    oq[gs_self] = Uint32(qv0)
                    os_[gs_self] = Uint32(pfx0 - qv0)
                    wrote_local = True
                    if qv0 > Int32(0):
                        rep_blk_local += (qv0 + Int32(cfg.block_m - 1)) // Int32(cfg.block_m)
                elif r1 == rank:
                    oq[gs_self] = Uint32(qv1)
                    os_[gs_self] = Uint32(tot0 + pfx1 - qv1)
                    wrote_local = True
                    if qv1 > Int32(0):
                        rep_blk_local += (qv1 + Int32(cfg.block_m - 1)) // Int32(cfg.block_m)
            elif lane == Uint32(0):
                oq[gs_self] = Uint32(0)
                os_[gs_self] = Uint32(0)
                wrote_local = True
            p_it += Uint32(cfg.plan_warps)
        if cutlass.const_expr(cfg.auto_bm):
            if (r0 == rank or r1 == rank) and rep_blk_local > Int32(0):
                atom_shared_add_u32(cute.recast_ptr(s_prev, dtype=Uint32), Uint32(rep_blk_local))
        if wrote_local:
            fence_gpu()
        sync_aligned(cfg.plan_threads, 1)
        if tid == Uint32(0):
            my_blocks = _ldu32(cute.recast_ptr(s_prev, dtype=Uint32), 0)
            if not cutlass.const_expr(cfg.auto_bm):
                my_blocks = _ldu32(cute.recast_ptr(T0 + rank, dtype=Uint32), 0)
            st_global_u32(signals + cfg.off_routed_pool_blocks // 4, my_blocks)
            st_release_gpu_u32(signals + cfg.off_plan_ready // 4, epoch + Uint32(1))

        # Off-critical-path tail: dynamic copy masks + fixed & non-local quotas (including passive same-rank copies).
        gs_f = tid
        while gs_f < Uint32(p):
            hr_f = gs_f // Uint32(s)
            hl_f = gs_f % Uint32(s)
            is_fx_f = ((_ldu32(emask, hr_f * Uint32(cfg.em_w) + (hl_f >> Uint32(5))) >> (hl_f & Uint32(31))) & Uint32(1)) != Uint32(0)
            if is_fx_f:
                oq[gs_f] = _ldu32(counts, _ldi32(phy, gs_f))
                os_[gs_f] = Uint32(0)
            elif hr_f != rank:
                oq[gs_f] = Uint32(0)
                os_[gs_f] = Uint32(0)
            gs_f += Uint32(cfg.plan_threads)
        sync_aligned(cfg.plan_threads, 1)
        cm_stride = cfg.es if r <= 32 else 2 * cfg.es
        dyn_cm = signals + cfg.off_dyn_copymask // 4 + gen * Uint32(cm_stride)
        if cutlass.const_expr(cfg.emit_dyn_copymask):
            e_i = tid
            while e_i < Uint32(cfg.es):
                if cutlass.const_expr(r <= 32):
                    cm_e = ld_global_u32(meta + cfg.off_copymask + e_i)
                    if Uint32(cute.arch.popc(cm_e)) <= Uint32(1):
                        dyn_cm[e_i] = cm_e
                else:
                    cm_lo = ld_global_u32(meta + cfg.off_copymask + Uint32(2) * e_i)
                    cm_hi = ld_global_u32(meta + cfg.off_copymask + Uint32(2) * e_i + Uint32(1))
                    if Uint32(cute.arch.popc(cm_lo)) + Uint32(cute.arch.popc(cm_hi)) <= Uint32(1):
                        dyn_cm[Uint32(2) * e_i] = cm_lo
                        dyn_cm[Uint32(2) * e_i + Uint32(1)] = cm_hi
                e_i += Uint32(cfg.plan_threads)

        table_u32 = signals + cfg.off_eco_counts // 4 + gen * Uint32(cfg.rs * cfg.cnt_row_words)
        i = warp
        while i < u_krep:
            e_rep = ld_shared_u16(u_e + i)
            nb_i = _ldi32(csh, i)
            rm = self._rmask64(u_rmask, i)
            u_base = ld_shared_u16(u_eoff + i)
            has0 = r0 < Uint32(r) and ((rm >> Uint64(r0)) & Uint64(1)) != Uint64(0)
            has1 = r1 < Uint32(r) and ((rm >> Uint64(r1)) & Uint64(1)) != Uint64(0)
            u0_idx = (u_base + popcll_u64(rm & ((Uint64(1) << Uint64(r0)) - Uint64(1)))) if has0 else Uint32(0)
            u1_idx = (u_base + popcll_u64(rm & ((Uint64(1) << Uint64(r1)) - Uint64(1)))) if has1 else Uint32(0)
            if nb_i == Int32(0):
                if cutlass.const_expr(cfg.emit_dyn_copymask):
                    if lane == Uint32(0):
                        if cutlass.const_expr(r <= 32):
                            dyn_cm[e_rep] = Uint32(0)
                        else:
                            dyn_cm[Uint32(2) * e_rep] = Uint32(0)
                            dyn_cm[Uint32(2) * e_rep + Uint32(1)] = Uint32(0)
                if has0 and r0 != rank:
                    gs0 = _ldu32(u_egid, u0_idx) & Uint32(0xffff)
                    oq[gs0] = Uint32(0)
                    os_[gs0] = Uint32(0)
                if has1 and r1 != rank:
                    gs1 = _ldu32(u_egid, u1_idx) & Uint32(0xffff)
                    oq[gs1] = Uint32(0)
                    os_[gs1] = Uint32(0)
            else:
                wi0 = Int32(_ldu32(u_blk, u0_idx)) if has0 else Int32(0)
                wi1 = Int32(_ldu32(u_blk, u1_idx)) if has1 else Int32(0)
                rk0 = ((Uint32(_ldi32(T0, r0)) << Uint32(6)) | r0) if wi0 > Int32(0) else Uint32(0)
                rk1 = ((Uint32(_ldi32(T0, r1)) << Uint32(6)) | r1) if wi1 > Int32(0) else Uint32(0)
                r_max = Uint32(cute.arch.warp_redux_sync(max(rk0, rk1), 'max')) & Uint32(63)
                ne_tot = _ldi32(oadd, i)
                rem_t = ne_tot - (nb_i - Int32(1)) * bm
                qv0 = (((wi0 - Int32(1)) * bm + rem_t) if r0 == r_max else (wi0 * bm)) if wi0 > Int32(0) else Int32(0)
                qv1 = (((wi1 - Int32(1)) * bm + rem_t) if r1 == r_max else (wi1 * bm)) if wi1 > Int32(0) else Int32(0)
                pfx0 = qv0
                pfx1 = qv1
                for d in (1, 2, 4, 8, 16):
                    u0 = Int32(cute.arch.shuffle_sync_up(pfx0, offset=d, mask=-1, mask_and_clamp=0))
                    u1 = Int32(cute.arch.shuffle_sync_up(pfx1, offset=d, mask=-1, mask_and_clamp=0))
                    if lane >= Uint32(d):
                        pfx0 += u0
                        pfx1 += u1
                tot0 = Int32(cute.arch.shuffle_sync(pfx0, Uint32(31)))
                s0_0 = Uint32(pfx0 - qv0)
                s0_1 = Uint32(tot0 + pfx1 - qv1)
                if cutlass.const_expr(cfg.emit_dyn_copymask):
                    s1_0 = Uint32(pfx0)
                    s1_1 = Uint32(tot0 + pfx1)
                    cl0 = self._unpack_rank_count(table_u32, r0, e_rep) if r0 < Uint32(r) else Uint32(0)
                    cl1 = self._unpack_rank_count(table_u32, r1, e_rep) if r1 < Uint32(r) else Uint32(0)
                    lo_me = Uint32(cute.arch.warp_redux_sync(
                        Int32((cl0 if r0 < rank else Uint32(0)) + (cl1 if r1 < rank else Uint32(0))), 'add'))
                    c_me = Uint32(cute.arch.shuffle_sync(cl0 if rank < Uint32(32) else cl1, rank & Uint32(31)))
                    hi_me = lo_me + c_me
                    am0 = Uint32(cute.arch.vote_ballot_sync(c_me > Uint32(0) and qv0 > Int32(0) and s0_0 < hi_me and s1_0 > lo_me))
                    if cutlass.const_expr(r <= 32):
                        if lane == Uint32(0):
                            dyn_cm[e_rep] = am0
                    else:
                        am1 = Uint32(cute.arch.vote_ballot_sync(c_me > Uint32(0) and qv1 > Int32(0) and s0_1 < hi_me and s1_1 > lo_me))
                        if lane == Uint32(0):
                            dyn_cm[Uint32(2) * e_rep] = am0
                            dyn_cm[Uint32(2) * e_rep + Uint32(1)] = am1
                if has0 and r0 != rank:
                    gs0 = _ldu32(u_egid, u0_idx) & Uint32(0xffff)
                    oq[gs0] = Uint32(qv0) if wi0 > Int32(0) else Uint32(0)
                    os_[gs0] = s0_0 if wi0 > Int32(0) else Uint32(0)
                if has1 and r1 != rank:
                    gs1 = _ldu32(u_egid, u1_idx) & Uint32(0xffff)
                    oq[gs1] = Uint32(qv1) if wi1 > Int32(0) else Uint32(0)
                    os_[gs1] = s0_1 if wi1 > Int32(0) else Uint32(0)
            i += Uint32(cfg.plan_warps)
        sync_aligned(cfg.plan_threads, 1)
