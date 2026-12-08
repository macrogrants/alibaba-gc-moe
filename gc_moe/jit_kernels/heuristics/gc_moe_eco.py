"""GC MoE block, ring and role-local shared-memory sizing rules."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, gcd, sqrt
from struct import pack, unpack

from ...layout.gc_moe_eco import (
    CANDIDATE_BLOCK_M,
    COMBINE_WARPS,
    ECO_FUSED_PLAN_MIN_STAGING_BYTES,
    ECO_PLAN_WARPS,
    ECO_UNIT_THREADS,
    FINALIZE_THREADS,
    SharedStorageLayout,
    align,
    ceil_div,
    get_eco_plan_smem_offsets,
    get_fused_eco_plan_smem_limit,
    get_role_shared_layout,
)


SMEM_CAPACITY = 232448
BLOCK_N = 128
BLOCK_K = 128
BLOCK_M_CANDIDATES = (16, 32, 64, 96, 128, 192, 240)


def _f32(value):
    return unpack('f', pack('f', value))[0]


def parse_block_m_table(table: str | None = None) -> tuple[tuple[float, int], ...]:
    """Parse ``GC_MOE_BLOCK_M_TABLE`` into ``((float32 limit, block_m), ...)`` pairs."""
    raw = os.environ.get('GC_MOE_BLOCK_M_TABLE', '') if table is None else table
    raw = raw.strip()
    if not raw:
        return ()
    entries = []
    for item in raw.split(','):
        if ':' not in item:
            raise ValueError(f'invalid GC_MOE_BLOCK_M_TABLE entry: {item!r}')
        limit_str, cand_str = item.split(':', 1)
        cand = int(cand_str)
        if cand not in BLOCK_M_CANDIDATES:
            raise ValueError(f'block_m must be one of {BLOCK_M_CANDIDATES}')
        entries.append((_f32(float(limit_str)), cand))
    return tuple(entries)


def parse_eco_block_m_table(table: str | None = None) -> tuple[tuple[float, int], ...]:
    """Parse ``GC_MOE_ECO_BLOCK_M_TABLE`` if set, else fall back to ``GC_MOE_BLOCK_M_TABLE``."""
    raw = os.environ.get('GC_MOE_ECO_BLOCK_M_TABLE', '') if table is None else table
    if raw.strip():
        return parse_block_m_table(raw)
    return parse_block_m_table()


def _get_routed_block_m(num_ranks: int, num_experts: int, num_tokens: int, num_topk: int,
                        *, eco: bool = False) -> int:
    # The C++ selector rounds each arithmetic operation to float32.
    expected = _f32(_f32(_f32(_f32(num_tokens) * _f32(num_ranks))
                                * _f32(num_topk)) / _f32(num_experts))
    if eco:
        # Calibrated SM100 online-ECO thresholds: keep weight reloads low without inflating covered rows.
        if expected <= 2.5:
            block_m = 16
        elif expected <= 8.0:
            block_m = 32
        elif expected <= 29.0:
            block_m = 64
        elif expected <= 96.0:
            block_m = 96
        else:
            covered = expected
            num_blocks = ceil(_f32(covered / 240))
            if num_blocks == 1 and covered > 192 and num_experts // num_ranks < 14:
                num_blocks = 2
            for candidate in (64, 96, 128, 192, 240):
                block_m = candidate
                if _f32(num_blocks * candidate) >= covered:
                    break
            legacy_rows = _f32(num_blocks * block_m)
            for candidate in (96, 128, 192):
                if candidate >= block_m:
                    break
                candidate_blocks = ceil(_f32(covered / candidate))
                if candidate_blocks - num_blocks > 1:
                    continue
                rows = _f32(candidate_blocks * candidate)
                if _f32(rows + candidate) <= legacy_rows:
                    block_m = candidate
                    break
        for limit, candidate in parse_eco_block_m_table():
            if expected <= limit:
                return candidate
        return block_m

    covered = _f32(expected + _f32(sqrt(expected)))
    block_m = 16 if expected <= 10 else 32
    if expected > 24:
        num_blocks = ceil(_f32(covered / 240))
        if num_blocks == 1 and covered > 192 and num_experts // num_ranks < 14:
            num_blocks = 2
        for candidate in (64, 96, 128, 192, 240):
            block_m = candidate
            if _f32(num_blocks * candidate) >= covered:
                break
        # The legacy count above is derived from the 240-row tile, so a
        # mid-sized estimate can leave the last block mostly padding.  Trade
        # at most one extra m-block of weight traffic for at least a full
        # tile of padded MMA rows, and only for tiles that keep the 24-warp
        # loader (block_m >= 96).
        legacy_rows = _f32(num_blocks * block_m)
        for candidate in (96, 128, 192):
            if candidate >= block_m:
                break
            candidate_blocks = ceil(_f32(covered / candidate))
            if candidate_blocks - num_blocks > 1:
                continue
            rows = _f32(candidate_blocks * candidate)
            if _f32(rows + candidate) <= legacy_rows:
                block_m = candidate
                break
    # Measured per-GPU override, '<max expected tokens per slot>:<block M>,...' ascending; e.g. EP64 L20B
    # (EPLB512 sweep, 128-1024 tokens per rank): GC_MOE_BLOCK_M_TABLE=400:96,100000:192
    for limit, candidate in parse_block_m_table():
        if expected <= limit:
            return candidate
    return block_m


def get_block_m_for_gc_moe_eco(
    num_ranks: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_tokens: int,
    num_topk: int,
    mma_type: str = 'fp8xfp4',
    *,
    shared: bool = False,
    hidden: int = 0,
    intermediate: int = 0,
    num_shared_experts: int = 1,
    block_m: int = 0,
    shared_block_m: int = 0,
    shared_single_wave: bool | None = None,
    compute_sms: int = 0,
    logical_experts: int = 0,
    eco: bool = False,
    eco_min_block_m: int = 0,
) -> int:
    """Return the routed M tile, or the shared-expert M tile with ``shared=True``.

    Routed selection uses ``block_m``, then ``GC_MOE_BLOCK_M``, then
    ``GC_MOE_ECO_BLOCK_M_TABLE`` / ``GC_MOE_BLOCK_M_TABLE``, then the automatic
    selector (using calibrated online-ECO thresholds when ``eco=True`` or
    ``logical_experts > 0``, floored by ``eco_min_block_m`` or
    ``GC_MOE_ECO_MIN_BLOCK_M``). All ranks must match on nonzero ``block_m``,
    ``eco_min_block_m``, and table overrides. Pass the model dimensions and shared
    expert count when using single-wave shared selection.
    """
    if (num_ranks <= 0 or num_experts <= 0 or num_experts % num_ranks or
            num_tokens < 0 or num_tokens > num_max_tokens_per_rank or
            num_topk <= 0 or num_topk > 32 or mma_type not in ('fp8xfp4', 'fp8xfp8', 'bf16xbf16')):
        raise ValueError('invalid GC MoE block query')
    is_eco = bool(eco or logical_experts > 0)
    routed_bm = block_m or int(os.environ.get('GC_MOE_BLOCK_M', '0') or 0)
    if not routed_bm:
        eff_experts = (min(num_experts, logical_experts + 2 * num_ranks)
                       if logical_experts > 0 else num_experts)
        routed_bm = _get_routed_block_m(num_ranks, eff_experts, num_tokens, num_topk, eco=is_eco)
        if is_eco and not parse_eco_block_m_table():
            min_bm = eco_min_block_m or int(os.environ.get('GC_MOE_ECO_MIN_BLOCK_M', '0') or 0)
            if min_bm:
                if min_bm not in BLOCK_M_CANDIDATES:
                    raise ValueError(f'eco_min_block_m must be one of {BLOCK_M_CANDIDATES}')
                routed_bm = max(routed_bm, min_bm)
    if routed_bm not in BLOCK_M_CANDIDATES:
        raise ValueError(f'block_m must be one of {BLOCK_M_CANDIDATES}')
    if not shared or num_shared_experts <= 0:
        return routed_bm
    env_sbm = os.environ.get('GC_MOE_SHARED_BLOCK_M', '').strip()
    if shared_block_m == 0 and env_sbm and env_sbm.lower() not in ('auto', 'single_wave'):
        shared_block_m = int(env_sbm)
    if shared_block_m:
        if shared_block_m not in BLOCK_M_CANDIDATES:
            raise ValueError(f'shared_block_m must be one of {BLOCK_M_CANDIDATES}')
        return shared_block_m
    if shared_single_wave is None:
        shared_single_wave = (
            env_sbm.lower() == 'single_wave' or
            os.environ.get('GC_MOE_SHARED_SINGLE_WAVE', '0') == '1'
        )
    if not shared_single_wave or num_tokens <= routed_bm or hidden <= 0 or intermediate <= 0:
        return routed_bm
    if compute_sms <= 0:
        from ...runtime.gc_moe_eco import get_context
        compute_sms = get_context(num_ranks=num_ranks).compute_sms
    compute_clusters = max(1, compute_sms // 2)
    max_n_clusters = max((2 * intermediate * num_shared_experts) // 256, hidden // 256)
    single_wave_tiles = (16, 32, 64, 96, 128, 192)
    local_e = max(1, num_experts // max(1, num_ranks))
    base_stages = get_role_config(
        2, routed_bm, num_experts, hidden, local_experts=local_e).num_stages
    min_stages = min(10, base_stages)
    chosen = routed_bm
    for cand in single_wave_tiles:
        if cand < routed_bm:
            continue
        if cand > routed_bm:
            cand_stages = get_role_config(
                2, routed_bm, num_experts, hidden, local_experts=local_e,
                shared_block_m=cand).num_stages
            if cand_stages < min_stages:
                break
        chosen = cand
        if ceil_div(num_tokens, cand) * max_n_clusters <= compute_clusters or cand >= num_tokens:
            return cand
    return chosen


def num_l1_warmup_waves(total_m_blocks: int, num_clusters: int,
                        l1_n_clusters: int, l2_n_clusters: int) -> int:
    first_l2_m = ceil_div(num_clusters, l2_n_clusters)
    first_l2_waves = ceil_div(first_l2_m * l1_n_clusters, num_clusters)
    diff = max(0, l1_n_clusters - l2_n_clusters)
    interleave = ceil_div(l1_n_clusters + (total_m_blocks - 1) * diff, num_clusters) + 1
    return max(first_l2_waves, interleave)


def num_max_live_pool_blocks(total_m_blocks: int, num_sms: int,
                             hidden: int, intermediate: int) -> int:
    if num_sms < 2 or num_sms % 2 or hidden % 256 or intermediate * 2 % 256:
        raise ValueError('invalid GC MoE cluster/ring geometry')
    clusters = num_sms // 2
    l1_n = intermediate * 2 // 256
    l2_n = hidden // 256
    l1_waves = ceil_div(total_m_blocks * l1_n, clusters)
    warmup = min(num_l1_warmup_waves(total_m_blocks, clusters, l1_n, l2_n), l1_waves)
    live_after_warmup = ceil_div(min(warmup * clusters, total_m_blocks * l1_n), l1_n)
    frontier = ceil_div(total_m_blocks * (l2_n - l1_n), l2_n) if l2_n > l1_n else 0
    wave_margin = ceil_div(clusters, min(l1_n, l2_n))
    return min(total_m_blocks, live_after_warmup + frontier + wave_margin)


def get_ring_tokens(num_ranks: int, num_experts: int, capacity: int, topk: int,
                    hidden: int, intermediate: int, num_sms: int) -> tuple[int, int]:
    local_experts = num_experts // num_ranks
    max_routed = capacity * num_ranks * min(topk, local_experts)
    largest = 0
    for bm in CANDIDATE_BLOCK_M:
        pool_blocks = ceil_div(max_routed, bm) + local_experts
        largest = max(largest, num_max_live_pool_blocks(pool_blocks, num_sms, hidden, intermediate) * bm)
    ring_pad = int(os.environ.get('GC_MOE_RING_PAD', '0'))
    ring_tokens = align(largest + ring_pad, 1920)
    sf_tokens = max((ring_tokens // bm) * align(bm, 128) for bm in CANDIDATE_BLOCK_M)
    return ring_tokens, sf_tokens


@dataclass(frozen=True)
class RoleConfig:
    role: int
    block_m: int
    block_n: int
    block_k: int
    store_m_l1: int
    store_m_l2: int
    dispatch_threads: int
    threads: int
    num_stages: int
    dynamic_smem: int
    stage_bytes: int
    fixed_bytes: int
    load_m: int
    sf_block_m: int
    swizzle_acts: int
    swizzle_weights: int
    swizzle_output: int
    routing_warps: int
    pull_bytes: int
    pull_stages: int
    shared_layout: SharedStorageLayout


def can_fuse_eco_plan(num_physical: int, num_ranks: int, num_logical: int,
                      dispatch_sms: int, dispatch_config: RoleConfig, *,
                      local_rep: bool = True, use_pull_pipeline: bool = True) -> bool:
    """Check that planner scratch fits the dispatch staging it can safely reuse."""
    dispatch_warps = dispatch_config.routing_warps
    pull_warp_bytes = dispatch_config.pull_stages * dispatch_config.pull_bytes
    plan_warps = ECO_PLAN_WARPS if local_rep else ECO_UNIT_THREADS // 32
    if (dispatch_sms < 2 or dispatch_warps < plan_warps or
            dispatch_warps * pull_warp_bytes < ECO_FUSED_PLAN_MIN_STAGING_BYTES):
        return False
    limit = get_fused_eco_plan_smem_limit(dispatch_warps, plan_warps, pull_warp_bytes,
                                         use_pull_pipeline=use_pull_pipeline)
    return get_eco_plan_smem_offsets(num_physical, num_ranks, num_logical)['size'] <= limit


def _store_sizes(bm: int) -> tuple[int, int]:
    s1 = 8 if bm <= 16 else 16 if bm <= 96 else 32 if bm <= 192 else 24
    s2 = 8 if bm == 240 else s1
    return s1, s2


@lru_cache(maxsize=256)
def get_role_config(role: int, block_m: int, num_experts: int,
                    hidden: int, *, local_experts: int,
                    self_route: bool = False,
                    shared_block_m: int | None = None) -> RoleConfig:
    if role not in (1, 2, 3) or block_m not in CANDIDATE_BLOCK_M or block_m % 16:
        raise ValueError('invalid GC role/block M')
    sbm = block_m if shared_block_m is None else shared_block_m
    if sbm not in CANDIDATE_BLOCK_M or sbm % 16:
        raise ValueError('invalid GC shared block M')
    storage_bm = max(block_m, sbm) if role == 2 else block_m
    pull_bytes = hidden
    while pull_bytes > 8192:
        if pull_bytes % 2:
            raise ValueError('raw-address pull must divide hidden bytes')
        pull_bytes //= 2
    if role == 2 and sbm != block_m:
        r_s1, r_s2 = _store_sizes(block_m)
        sh_s1, sh_s2 = _store_sizes(sbm)
        store1, store2 = gcd(r_s1, sh_s1), gcd(r_s2, sh_s2)
    else:
        store1, store2 = _store_sizes(storage_bm)
    default_warps = ((24 if local_experts <= 64 else 12) if self_route else
                     ((24 if local_experts <= 64 else 12) if block_m >= 96 else 8))
    routing_warps = int(os.environ.get('GC_MOE_ROUTING_WARPS', default_warps))
    dispatch_threads = routing_warps * 32 if role == 1 else 128
    dispatch_warps = dispatch_threads // 32
    smem_cd = align(max(2 * store1 * 64 * 2, 2 * store2 * 128 * 2), 1024)
    smem_amax = store1 * 8 * 4
    stage = storage_bm // 2 * 128 + 128 * 128 + align(storage_bm, 128) * 4 + 128 * 4 + 16
    # get_gc_moe_config budgets dispatch/finalize SMEM with the base four
    # dispatch warps. Its JIT separately widens role1 and fixes its stages=2.
    budget_dispatch = (1024 if role == 2 else
                       align(num_experts * 4, 1024) + align(4 * pull_bytes, 1024))
    budget_barriers = (4 + 4 + COMBINE_WARPS + 4) * 8
    budget_fixed = budget_dispatch + smem_cd + smem_amax + budget_barriers + 2 * 32 + 4
    budget_stages = (SMEM_CAPACITY - budget_fixed) // stage
    if budget_stages < 2:
        raise ValueError('insufficient shared memory for two TMA stages')
    dynamic_smem = budget_fixed + budget_stages * stage
    stages = 2 if role == 1 else budget_stages
    # Role1 double-buffers its pull staging (only pays off with whole-token
    # chunks); GC_MOE_PULL_STAGES=1 forces the single-buffered serial pull loop.
    pull_stages = 2 if role == 1 and pull_bytes == hidden else 1
    if __import__('os').environ.get('GC_MOE_PULL_STAGES', '2') != '2':
        pull_stages = 1

    min_pull_bytes = 65536 if (role == 1 and self_route and hidden < 1792) else 0

    def role_fixed(ps: int) -> int:
        # Actual SharedStorage uses the widened role1 pull region. Keep its byte
        # count distinct from the launch allocation retained by the reference.
        actual_dispatch = (1024 if role == 2 else align(num_experts * 4, 1024) +
                           align(max(dispatch_warps * ps * pull_bytes, min_pull_bytes), 1024))
        actual_barriers = (dispatch_warps * ps + 4 + COMBINE_WARPS + 4) * 8
        return actual_dispatch + smem_cd + smem_amax + actual_barriers + 2 * 32 + 4

    def role_layout(ps: int):
        return get_role_shared_layout(
            role, storage_bm, num_experts, pull_bytes, stages,
            store_m_l1=store1, store_m_l2=store2, dispatch_warps=dispatch_warps,
            block_n=BLOCK_N, block_k=BLOCK_K, sf_block_m=align(storage_bm, 128),
            pull_stages=ps, min_pull_bytes=min_pull_bytes)

    fixed = role_fixed(pull_stages)
    if role != 1 and fixed + stages * stage > dynamic_smem:
        raise ValueError('role shared-storage footprint exceeds launch allocation')
    threads = (dispatch_threads if role == 1 else
               FINALIZE_THREADS if role == 3 else 384)
    shared_layout = role_layout(pull_stages)
    if role == 1:
        num_ranks_est = max(1, num_experts // max(local_experts, 1))
        disp_sms_est = int(os.environ.get('GC_MOE_DISPATCH_SMS', 8 if num_ranks_est <= 8 else 16))
        sr_waves = max(1, (num_ranks_est + disp_sms_est - 1) // disp_sms_est)
        eco_table = (2 * num_experts + 64) * 4 + sr_waves * align(num_experts * 4, 16) + 64 * 8 + 1024
        if shared_layout.field_end + eco_table > SMEM_CAPACITY and pull_stages == 2:
            pull_stages = 1
            fixed = role_fixed(1)
            shared_layout = role_layout(1)
        dynamic_smem = shared_layout.field_end + eco_table
        if dynamic_smem > SMEM_CAPACITY:
            raise ValueError('role1 pull region exceeds shared memory')
    if shared_layout.field_end > dynamic_smem:
        raise ValueError('role shared storage exceeds its launch allocation')
    return RoleConfig(role, storage_bm, BLOCK_N, BLOCK_K, store1, store2,
                      dispatch_threads, threads, stages, dynamic_smem,
                      stage, fixed, storage_bm // 2, align(storage_bm, 128),
                      int(os.environ.get('GC_MOE_SWZ_ACTS', '128')),
                      128, 64, routing_warps, pull_bytes, pull_stages,
                      shared_layout)


def get_combine_geometry(hidden: int, slots: int, reusable_bytes: int,
                         launch_bytes: int) -> tuple[int, int, int]:
    """Reusable-prefix and per-warp combine scratch geometry.

    A chunk fetches every routed slot at once, so the scratch holds `slots`
    fetch planes per warp; the output plane aliases the first fetch plane.
    """
    if hidden <= 0 or slots <= 0 or reusable_bytes <= 0 or launch_bytes <= 0:
        raise ValueError('invalid role3 combine resources')
    # Every chunk needs at least one 16-byte value per lane (512 bytes).
    # Preserve power-of-two splits when possible, then try other divisors.
    candidates = sorted(range(1, hidden // 256 + 1),
                        key=lambda chunks: (bool(chunks & (chunks - 1)), chunks))
    for chunks in candidates:
        if hidden % chunks:
            continue
        chunk_bytes = 2 * hidden // chunks
        if chunk_bytes % 512 == 0:
            scratch_bytes = slots * COMBINE_WARPS * chunk_bytes
            if scratch_bytes <= reusable_bytes:
                break
    else:
        raise ValueError('role3 combine scratch exceeds reusable shared memory')
    if scratch_bytes + COMBINE_WARPS * 8 > launch_bytes:
        raise ValueError('role3 compact combine allocation exceeds launch shared memory')
    return chunks, chunk_bytes, chunk_bytes // 512
