"""ECO placement, metadata and routed-only CUDA regressions on four or eight ranks.

Run the CPU checks with `python tests/sm100/test_gc_moe_eco.py` or run the
full suite with `torchrun --standalone --nproc-per-node=8 tests/sm100/test_gc_moe_eco.py`.
"""

from __future__ import annotations

import argparse
import os
import sys
import weakref
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from unittest.mock import patch

_REPO_ROOT = os.path.realpath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.distributed as dist

import gc_moe
from gc_moe.eco.meta import (
    ECO_META_COPY_WORDS,
    ECO_META_HEADER_WORDS,
    ECO_META_UNIT_OFFSET,
    build_eco_tables,
    build_eplb_metas,
    eco_lean_table_words,
    eco_rebalance_place,
    eco_section,
)
from gc_moe.eco.plan import _can_overflow_lean_counts
from gc_moe.gc_eco import _transpose_scales
from gc_moe.jit_kernels.heuristics.gc_moe_eco import (
    can_fuse_eco_plan,
    get_role_config,
    parse_block_m_table,
    parse_eco_block_m_table,
)
from gc_moe.jit_kernels.impls.sm100_fp8_fp4_gc_moe_eco import _token_bucket
from gc_moe.layout.gc_moe_eco import ECO_SIGNAL_OFFSETS, get_eco_plan_smem_offsets
from gc_moe.runtime import gc_moe_eco as eco_runtime


def _cache_graph_count(cache) -> int:
    """Child graphs bound to one launch cache across the live context pairs."""
    return sum(len(pair.graphs.get(cache, {}))
               for pair in eco_runtime._LIVE_PAIRS.values())


def _assert_cache_released(cache) -> None:
    assert not cache.prepared and not cache.dispatch_metas and not cache.contexts
    assert cache.peer_table is None
    assert all(cache not in pair.graphs for pair in eco_runtime._LIVE_PAIRS.values())


def _check_placement(weights: np.ndarray, num_ranks: int, num_physical: int) -> np.ndarray:
    phy = eco_rebalance_place(weights, num_ranks, num_physical)
    E, R, P = len(weights), num_ranks, num_physical
    S = P // R
    assert len(phy) == P, (len(phy), P)
    assert eco_rebalance_place(weights, num_ranks, num_physical).tolist() == phy.tolist(), 'not deterministic'
    copies = np.bincount(phy, minlength=E)
    assert np.all(copies >= 1), 'every logical expert needs a copy'
    assert (copies <= R).all(), 'at most one copy per rank'
    for e in range(E):
        slots = np.nonzero(phy == e)[0]
        ranks = slots // S
        assert len(set(ranks.tolist())) == len(ranks), 'duplicate copy on one rank'
        if copies[e] > 1:
            assert all((slots % S) >= S - 4), 'replica slots must sit in the rank tail'
    return phy


def _check_section(phy: np.ndarray, num_ranks: int, num_logical: int) -> None:
    P, R, E = len(phy), num_ranks, num_logical
    S = P // R
    sec = eco_section(phy, R, E).view(np.uint32)
    tbl = build_eco_tables(phy, R, E)
    assert int(sec[0]) == int(tbl['K_rep']), 'K_rep header mismatch'
    assert int(sec[1]) == int(tbl['U_rep']), 'U_rep header mismatch'
    csr_u32 = tbl['csr_words'].view(np.uint32)
    lean_u32 = tbl['lean_words'].view(np.uint32)
    assert int(sec[2]) == len(csr_u32), 'CSR length header mismatch'
    exp_hdr = (4 | (int(tbl['K_rep']) << 16)) if tbl['is_lean'] else 0
    assert int(sec[3]) == exp_hdr, f'lean header mismatch: {int(sec[3])} != {exp_hdr}'
    assert np.array_equal(sec[4:], np.concatenate([lean_u32, csr_u32])), 'eco_section payload mismatch'
    # Arbitrary non-tail slot order (interleaved fixed and replica slots per rank) must also validate.
    rolled = np.roll(phy.reshape(R, S), 2, axis=1).ravel()
    rolled_meta = gc_moe.build_eco_meta(rolled, R, E, torch.device('cpu'))
    assert gc_moe.validate_eco_meta(rolled_meta, R, P) == E


def _check_eplb(phy: np.ndarray, num_logical: int) -> None:
    E, P = num_logical, len(phy)
    metas, rows = build_eplb_metas(phy[None, :], E, torch.device('cpu'))
    assert rows.shape == (1, P)
    words = metas[0].view(torch.int32).numpy().astype(np.uint32)
    heads = words[:E].astype(np.int64)
    slots = words[E:].view(np.uint16)
    for e in range(E):
        base, cnt = heads[e] & 0xffff, heads[e] >> 16
        expected = np.nonzero(phy == e)[0]
        assert cnt == len(expected), (e, cnt, len(expected))
        assert np.array_equal(slots[base:base + cnt].astype(np.int64), expected), 'heads/slots disagree with phy2log'


def _check_eco_meta(phy: np.ndarray, num_ranks: int, num_logical: int) -> None:
    meta = gc_moe.build_eco_meta(phy, num_ranks, num_logical)
    assert gc_moe.validate_eco_meta(meta, num_ranks, phy.size) == num_logical
    phy_start = ECO_META_HEADER_WORDS + num_logical * ECO_META_COPY_WORDS
    fixed_start = phy_start + phy.size
    invalid = (
        (0, 0),
        (2, phy.size + num_ranks),
        (ECO_META_UNIT_OFFSET, 0),
        (ECO_META_UNIT_OFFSET, int(meta[ECO_META_UNIT_OFFSET]) + 1),
        (ECO_META_UNIT_OFFSET, meta.numel()),
        (ECO_META_HEADER_WORDS, 0xffff),
        (phy_start, num_logical),
        (fixed_start, -1),
        (meta.numel() - 1, -1),
    )
    for index, value in invalid:
        malformed = meta.clone()
        malformed[index] = value
        try:
            gc_moe.validate_eco_meta(malformed, num_ranks, phy.size, num_logical)
        except ValueError:
            pass
        else:
            raise AssertionError(f'accepted corrupt EcoMeta word {index}')


def _check_block_m_overrides() -> None:
    query = gc_moe.get_block_m_for_gc_moe_eco
    assert parse_block_m_table('') == ()
    assert parse_block_m_table('8:16,100000:96') == ((8.0, 16), (100000.0, 96))
    args = (4, 96, 64, 64, 8)
    with patch.dict(os.environ, {
        'GC_MOE_BLOCK_M': '96',
        'GC_MOE_BLOCK_M_TABLE': '50:64',
        'GC_MOE_SHARED_BLOCK_M': 'auto',
        'GC_MOE_SHARED_SINGLE_WAVE': '0',
    }):
        assert query(*args) == query(*args, shared=True) == 96
        assert query(*args, block_m=128) == query(*args, shared=True, block_m=128) == 128
        with patch.dict(os.environ, {'GC_MOE_BLOCK_M': '0'}):
            assert query(*args) == 64
        with patch.dict(os.environ, {'GC_MOE_SHARED_BLOCK_M': '32'}):
            assert query(*args, shared=True) == 32
            assert query(*args, shared=True, shared_block_m=128) == 128
            assert query(*args, shared=True, num_shared_experts=0) == 96
        invalid = (
            ({}, {'block_m': 17}, 'block_m'),
            ({'GC_MOE_BLOCK_M': '17'}, {}, 'block_m'),
            ({'GC_MOE_BLOCK_M': '0', 'GC_MOE_BLOCK_M_TABLE': '50:17'}, {}, 'block_m'),
            ({}, {'shared': True, 'shared_block_m': 17}, 'shared_block_m'),
            ({'GC_MOE_SHARED_BLOCK_M': '17'}, {'shared': True}, 'shared_block_m'),
        )
        for env, overrides, param in invalid:
            with patch.dict(os.environ, env):
                try:
                    query(*args, **overrides)
                except ValueError as exc:
                    assert str(exc).startswith(f'{param} must be one of')
                else:
                    raise AssertionError(f'accepted unsupported {param}')

    # Verify non-ECO invariance and ECO-only calibrated thresholds / overrides.
    with patch.dict(os.environ, {
        'GC_MOE_BLOCK_M': '0',
        'GC_MOE_BLOCK_M_TABLE': '',
        'GC_MOE_ECO_BLOCK_M_TABLE': '',
        'GC_MOE_ECO_MIN_BLOCK_M': '0',
        'GC_MOE_SHARED_BLOCK_M': '0',
        'GC_MOE_SHARED_SINGLE_WAVE': '0',
    }):
        # Static plain/eplb (eco=False, logical_experts=0) remains untouched.
        assert query(8, 272, 128, 32, 8) == 16
        assert query(8, 272, 128, 64, 8) == 32
        assert query(16, 288, 128, 128, 8) == 96
        assert query(32, 320, 128, 128, 8) == 128
        # Calibrated online ECO selector (`eco=True` / `logical_experts > 0`).
        assert query(8, 272, 128, 16, 8, logical_experts=256) == 32
        assert query(8, 272, 128, 32, 8, logical_experts=256) == 32
        assert query(8, 272, 128, 64, 8, logical_experts=256) == 64
        assert query(8, 272, 128, 128, 8, logical_experts=256) == 96
        assert query(16, 288, 128, 16, 8, logical_experts=256) == 32
        assert query(16, 288, 128, 32, 8, logical_experts=256) == 64
        assert query(16, 288, 128, 64, 8, logical_experts=256) == 64
        assert query(16, 288, 128, 128, 8, logical_experts=256) == 96
        assert query(8, 400, 128, 16, 6, logical_experts=384) == 16
        assert query(8, 400, 128, 32, 6, logical_experts=384) == 32
        assert query(8, 400, 128, 128, 6, logical_experts=384) == 64
        # Floor clamp affects ECO only, never static plain/eplb, via env or kwarg.
        with patch.dict(os.environ, {'GC_MOE_ECO_MIN_BLOCK_M': '32'}):
            assert query(8, 400, 128, 16, 6, logical_experts=0) == 16
            assert query(8, 400, 128, 16, 6, logical_experts=384) == 32
        assert query(8, 400, 128, 16, 6, logical_experts=0, eco_min_block_m=64) == 16
        assert query(8, 400, 128, 16, 6, logical_experts=384, eco_min_block_m=64) == 64
        assert query(8, 400, 128, 16, 6, block_m=16, logical_experts=384, eco_min_block_m=64) == 16
        # Overflow eligibility helper accounts for calibrated tiers and min_bm/bm_table overrides.
        assert _can_overflow_lean_counts(288, 16, 256, 2048, 0, True, ())
        assert not _can_overflow_lean_counts(288, 16, 256, 2048, 0, True, (), min_bm=192)
        assert not _can_overflow_lean_counts(288, 16, 256, 2048, 0, True, ((1000.0, 192),))
        assert not _can_overflow_lean_counts(288, 16, 256, 2048, 192, False, ())
        # Invalid eco_min_block_m is rejected directly in block query and call validation.
        try:
            query(8, 400, 128, 16, 6, logical_experts=384, eco_min_block_m=24)
        except ValueError as exc:
            assert 'eco_min_block_m must be one of' in str(exc)
        else:
            raise AssertionError('accepted invalid eco_min_block_m')
        # ECO-specific table overrides ECO without altering plain/eplb.
        with patch.dict(os.environ, {'GC_MOE_ECO_BLOCK_M_TABLE': '100:16', 'GC_MOE_BLOCK_M_TABLE': '100:64'}):
            assert parse_eco_block_m_table() == ((100.0, 16),)
            assert query(8, 272, 128, 64, 8) == 64
            assert query(8, 272, 128, 64, 8, eco=True) == 16
        # Exercise direct _get_routed_block_m consistency against eco=True/logical_experts query.
        assert query(8, 400, 128, 128, 6, logical_experts=384, eco_min_block_m=32) == 64


def _check_ep16_plan_fusion() -> None:
    ranks, logical = 16, 256
    loads = np.arange(1, logical + 1) ** -0.8
    for physical in (800, 816, 864, 896):
        _check_eco_meta(eco_rebalance_place(loads, ranks, physical), ranks, logical)
        assert get_eco_plan_smem_offsets(physical, ranks, logical)['size'] < 24 * 1024

    # Compact <16 KB scratch enables fused CTA-15 planning across all these EP16 placements.
    with patch.dict(os.environ, {'GC_MOE_ROUTING_WARPS': '24', 'GC_MOE_PULL_STAGES': '2'}):
        for physical in (800, 816, 864, 896):
            dispatch = get_role_config.__wrapped__(
                1, 64, physical, 2048, local_experts=physical // ranks, self_route=True)
            for use_pull_pipeline in (False, True):
                assert can_fuse_eco_plan(
                    physical, ranks, logical, 16, dispatch,
                    local_rep=True, use_pull_pipeline=use_pull_pipeline)
            assert not can_fuse_eco_plan(
                physical, ranks, logical, 1, dispatch, local_rep=True, use_pull_pipeline=False)

    # Fewer than 16 routing warps cannot run the 16-warp online planner.
    with patch.dict(os.environ, {'GC_MOE_ROUTING_WARPS': '12', 'GC_MOE_PULL_STAGES': '2'}):
        dispatch = get_role_config.__wrapped__(
            1, 64, 816, 2048, local_experts=816 // ranks, self_route=True)
        assert not can_fuse_eco_plan(
            816, ranks, logical, 16, dispatch, local_rep=True, use_pull_pipeline=False)

    # Pull staging below 69632 bytes cannot hold planner + concurrent self-route buffers.
    with patch.dict(os.environ, {'GC_MOE_ROUTING_WARPS': '16', 'GC_MOE_PULL_STAGES': '1'}):
        dispatch = get_role_config.__wrapped__(
            1, 64, 816, 2048, local_experts=816 // ranks, self_route=True)
        assert not can_fuse_eco_plan(
            816, ranks, logical, 16, dispatch, local_rep=True, use_pull_pipeline=False)
    print('ok EP16 planner scratch and concurrent pull partition')


def _check_cpu() -> None:
    _check_block_m_overrides()
    _check_ep16_plan_fusion()
    scales = torch.arange(2 * 256 * 8, dtype=torch.int32).reshape(2, 256, 8)
    expected = scales.reshape(2, 2, 4, 32, 8).transpose(2, 3).reshape_as(scales)
    for source in (scales, scales.transpose(-1, -2).contiguous().transpose(-1, -2)):
        packed = _transpose_scales(source)
        assert packed.stride() == (256 * 8, 1, 256)
        assert torch.equal(packed, expected)
    cases = (
        (32, 40, 4),   # general planner path
        (64, 72, 4),   # LEAN planner path
        (64, 80, 8),
        (640, 672, 32),
    )
    for E, P, R in cases:
        pop = 1.0 / (np.arange(E) + 1.0) ** 0.8
        pop /= pop.sum()
        for weights in (pop * (R * 256 * 4), np.full(E, float(R * 256 * 4) / E)):
            phy = _check_placement(weights, R, P)
            _check_section(phy, R, E)
            _check_eplb(phy, E)
            _check_eco_meta(phy, R, E)
        print(f'ok E={E} P={P} R={R}')
    E, P, R = 256, 384, 32
    phy = eco_rebalance_place(np.arange(1, E + 1) ** -1.3, R, P)
    copies = np.bincount(phy, minlength=E)
    assert int((copies * (copies - 1)).sum()) > 2048
    sec_lg = eco_section(phy, R, E)
    assert int(sec_lg[3]) == 0 and int(sec_lg[2]) > 0
    _check_section(phy, R, E)
    _check_eco_meta(phy, R, E)
    invalid = eco_rebalance_place(np.ones(32), 4, 36)
    try:
        gc_moe.build_eco_meta(invalid, 4, 32)
    except ValueError as exc:
        assert 'multiples of 8' in str(exc)
    else:
        raise AssertionError('accepted an unaligned physical expert count')
    phy_k64 = eco_rebalance_place(np.arange(1, 257) ** -0.4, 32, 320)
    k_rep_k64 = int((np.bincount(phy_k64, minlength=256) > 1).sum())
    assert 32 < k_rep_k64 <= 64, k_rep_k64
    tbl_k64 = build_eco_tables(phy_k64, 32, 256)
    assert tbl_k64['is_lean_ext'] and not tbl_k64['is_lean']
    assert eco_lean_table_words(32, 320, 256) == (64, 192)
    assert int(eco_section(phy_k64, 32, 256)[3]) == 0
    _check_eco_meta(phy_k64, 32, 256)
    print('all ECO placement checks passed')


@dataclass(frozen=True)
class _Case:
    tokens: int | tuple[int, ...]
    topk: int = 4
    hidden: int = 2048
    intermediate: int = 1024
    logical: int = 32
    physical: int = 40
    shared: int = 0
    hot: int = 0
    block_m: int = 64
    uniform_placement: bool = False
    expect_lean: bool | None = None
    eplb: bool = False
    placements: int = 1
    check_balance: bool = False
    shared_weight_gran_k: int = 128
    all_routes_invalid: bool = False
    eco_min_block_m: int = 0
    routed_tokens_hint: int | None = None
    env: tuple[tuple[str, str], ...] = ()


def _routed_weights(ids: np.ndarray, case: _Case, device: torch.device):
    weights = []
    for matrix, (n, k) in enumerate(((2 * case.intermediate, case.hidden),
                                      (case.hidden, case.intermediate))):
        payload = torch.empty((len(ids), n, k // 2), device=device, dtype=torch.int8)
        for slot, expert in enumerate(ids):
            gen = torch.Generator(device=device).manual_seed(2 * int(expert) + matrix)
            payload[slot].copy_(torch.randint(-128, 128, (n, k // 2), device=device,
                                              generator=gen, dtype=torch.int16).to(torch.int8))
        scales = torch.full((len(ids), k // 128, n), 0x79797979,
                            device=device, dtype=torch.int32).transpose(-2, -1)
        weights.append((payload, scales))
    return weights


def _shared_weights(case: _Case, device: torch.device):
    from tests.sm100.test_gc_moe_se import cast_shared_weight_to_fp8

    weights = []
    gen = torch.Generator(device=device).manual_seed(71)
    shared_i = case.shared * case.intermediate
    recipe = (1, 1, 32) if case.shared_weight_gran_k == 32 else (1, 128, 128)
    for n, k in ((2 * shared_i, case.hidden), (case.hidden, shared_i)):
        weight = torch.randn((n, k), device=device, dtype=torch.bfloat16, generator=gen) * 0.05
        weights.append(cast_shared_weight_to_fp8(weight, recipe))
    return weights


def _plan_quota_views(buffer) -> tuple[torch.Tensor, torch.Tensor]:
    signals = buffer.buffer.view(torch.int32)
    base = buffer.layout.eco_base
    ready = (base + ECO_SIGNAL_OFFSETS['eco_plan_ready']) // 4
    physical = buffer.num_experts
    quota = (base + ECO_SIGNAL_OFFSETS['eco_quota']) // 4
    return signals[ready], signals[quota:quota + 2 * physical].view(2, physical)


def _read_plan_quotas(buffer) -> np.ndarray:
    ready, banks = _plan_quota_views(buffer)
    epoch = int(ready.item()) - 1
    assert epoch >= 0, 'online planner did not publish a quota table'
    return banks[epoch & 1].cpu().numpy()


def _read_plan_quotas_and_starts(buffer) -> tuple[np.ndarray, np.ndarray]:
    signals = buffer.buffer.view(torch.int32)
    base = buffer.layout.eco_base
    ready = signals[(base + ECO_SIGNAL_OFFSETS['eco_plan_ready']) // 4]
    epoch = int(ready.item()) - 1
    assert epoch >= 0, 'online planner did not publish a quota table'
    physical = buffer.num_experts
    quota = (base + ECO_SIGNAL_OFFSETS['eco_quota']) // 4
    quota_start = (base + ECO_SIGNAL_OFFSETS['eco_quota_start']) // 4
    bank = epoch & 1 if 2 * physical <= 2048 else 0
    return (
        signals[quota + bank * physical:quota + (bank + 1) * physical].cpu().numpy(),
        signals[quota_start + bank * physical:quota_start + (bank + 1) * physical].cpu().numpy(),
    )


def _check_gpu_case(case: _Case, device: torch.device, rank: int, ranks: int) -> None:
    tokens = case.tokens if isinstance(case.tokens, tuple) else (case.tokens,) * ranks
    assert len(tokens) == ranks and min(tokens) >= 0, (case, ranks)
    t, capacity = tokens[rank], max(1, max(tokens))
    topk, e, p = case.topk, case.logical, case.physical
    loads = np.ones(e)
    if not case.uniform_placement:
        loads = 1.0 / (np.arange(e) + 1) ** 0.8
        loads[0] *= 8
    phy = eco_rebalance_place(loads, ranks, p)
    if case.hot:
        assert case.hot <= t and np.count_nonzero(phy == 0) > 1
    if case.uniform_placement:
        assert np.count_nonzero(phy == 0) == 2
        assert int(eco_section(phy, ranks, e)[3]) != 0
    route_scores = np.random.default_rng(43 + rank).random((t, e))
    route_scores[:, 0] = -1.0
    route_scores[:case.hot, 0] = 2.0
    ids = np.argsort(-route_scores, axis=-1)[:, :topk].copy()
    if case.expect_lean is not None:
        assert np.count_nonzero(ids == 0) == case.hot
    if case.all_routes_invalid:
        ids.fill(-1)
    routes = torch.from_numpy(ids).to(device)
    route_weights = torch.full((t, topk), 1.0 / topk, device=device)
    gen = torch.Generator(device=device).manual_seed(31 + rank)
    x = (torch.randn((t, case.hidden), device=device, generator=gen) * 0.125).to(torch.float8_e4m3fn)

    group = dist.group.WORLD
    plain = gc_moe.get_symm_buffer_for_gc_moe(group, e, capacity, topk, case.hidden,
                                             case.intermediate, num_shared_experts=case.shared)
    eco = gc_moe.get_symm_buffer_for_gc_moe_eco(group, p, capacity, topk, case.hidden,
                                               case.intermediate, num_shared_experts=case.shared)
    for buf in (plain, eco):
        buf.x[:t].copy_(x)
        buf.x_sf[:t].fill_(0x7F7F7F7F)
        buf.topk_idx.fill_(-1)
        buf.topk_idx[:t].copy_(routes)
        buf.topk_weights[:t].copy_(route_weights)
        if case.shared:
            buf.shared_l1_acts_sf.fill_(0x7F7F7F7F)
    if isinstance(case.tokens, tuple) and t < capacity:
        # Simulate live route IDs left in this workspace by a longer batch.
        eco.topk_idx[t:capacity] = torch.arange(topk, device=device)

    plain_ids = np.arange(rank * (e // ranks), (rank + 1) * (e // ranks))
    plain_weights = gc_moe.transform_weights_for_gc_moe(*_routed_weights(plain_ids, case, device))
    plain_kwargs = {}
    if case.shared:
        shared = _shared_weights(case, device)
        p1, p2 = gc_moe.transform_weights_for_gc_moe(*shared)
        recipe = (1, 1, 32) if case.shared_weight_gran_k == 32 else (1, 128, 128)
        plain_kwargs = dict(shared_l1_weights=p1, shared_l2_weights=p2, shared_recipe=recipe)

    ref = torch.empty((t, case.hidden), device=device, dtype=torch.bfloat16)
    out = torch.empty_like(ref)
    gc_moe.fp8_fp4_gc_moe(ref, *plain_weights, plain, **plain_kwargs)
    torch.cuda.synchronize()
    dist.barrier()

    if case.all_routes_invalid and case.shared:
        from tests.sm100.test_gc_moe_se import cosine, dequantize_reference, reference_linear_pair

        shared_l1, shared_l2 = [dequantize_reference(pair, case.shared_weight_gran_k) for pair in shared]
        expected_shared = reference_linear_pair(x.float(), shared_l1, shared_l2, float('inf'))
        agreement = torch.tensor(cosine(ref, expected_shared), device=device)
        dist.all_reduce(agreement, op=dist.ReduceOp.MIN)
        assert agreement.item() >= 0.99, (case, agreement.item())

    general_plan = eco_section(phy, ranks, e)[3] == 0
    check_counts = case.check_balance or (isinstance(case.tokens, tuple) and general_plan)
    if case.check_balance:
        assert case.hot > 0 and general_plan, 'requires the general planner'
    if check_counts:
        counts = torch.from_numpy(np.bincount(ids[ids >= 0], minlength=e)).to(device)
        dist.all_reduce(counts)
        expected_counts = counts.cpu().numpy()

    def check(placement: np.ndarray) -> None:
        max_diff = (out.float() - ref.float()).abs().max() if t else out.new_zeros((), dtype=torch.float32)
        max_diff = torch.nan_to_num(max_diff, nan=float('inf'))
        dist.all_reduce(max_diff, op=dist.ReduceOp.MAX)
        assert max_diff.item() == 0, (case, max_diff.item())
        if check_counts:
            quotas, starts = _read_plan_quotas_and_starts(eco)
            for name, arr in (('quotas', quotas), ('starts', starts)):
                arr_tensor = torch.from_numpy(arr.astype(np.int64, copy=False)).to(device)
                arr_min = arr_tensor.clone()
                arr_max = arr_tensor.clone()
                dist.all_reduce(arr_min, op=dist.ReduceOp.MIN)
                dist.all_reduce(arr_max, op=dist.ReduceOp.MAX)
                assert torch.equal(arr_min, arr_max), (
                    case, name, rank, arr, arr_min.cpu().numpy(), arr_max.cpu().numpy())
            totals = np.zeros(e, dtype=np.int64)
            np.add.at(totals, placement, quotas)
            assert np.all(quotas >= 0) and np.all(starts >= 0) and np.array_equal(totals, expected_counts), (
                case, totals, expected_counts)
            assert np.all(starts[quotas == 0] == 0), (case, quotas, starts)
            for exp in range(e):
                slots = np.flatnonzero((placement == exp) & (quotas > 0))
                pairs = sorted((int(starts[slot]), int(quotas[slot]), int(slot)) for slot in slots)
                cur = 0
                for start, quota, _ in pairs:
                    assert start == cur, (case, exp, pairs, expected_counts[exp])
                    cur += quota
                assert cur == int(expected_counts[exp]), (case, exp, pairs, expected_counts[exp])
            if case.check_balance:
                copies = quotas[placement == 0]
                assert copies.size > 1 and copies.min() > 0, (case, copies)
                blocks = (copies + case.block_m - 1) // case.block_m
                assert blocks.max() - blocks.min() <= 1, (case, copies, blocks)
        if case.expect_lean is not None:
            copies = _read_plan_quotas(eco)[placement == 0]
            assert copies.size == 2 and copies.sum() == case.hot * ranks, (case, copies)
            # LEAN assigns whole blocks when counts fit (255 blocks); the CSR fallback
            # still waterfills at block granularity (one remainder copy, rest full blocks).
            if case.expect_lean:
                assert np.all(copies % case.block_m == 0), (case, copies)
            else:
                rem = case.hot * ranks - 255 * case.block_m
                assert sorted(copies.tolist()) == [127 * case.block_m + rem, 128 * case.block_m], (case, copies)

    for generation in range(case.placements):
        placement = (phy + generation) % e
        eco_ids = placement[rank * (p // ranks):(rank + 1) * (p // ranks)]
        eco_weights = gc_moe.transform_weights_for_gc_moe_eco(*(
            (payload, scales.contiguous()) for payload, scales in _routed_weights(eco_ids, case, device)
        ))
        eco_kwargs = {}
        if case.shared:
            # Pack independent ECO tensors so only its cache owns them after deletion.
            eco_kwargs['shared_l1_weights'], eco_kwargs['shared_l2_weights'] = (
                gc_moe.transform_weights_for_gc_moe_eco(*shared))
            if case.shared_weight_gran_k != 32:
                eco_kwargs['shared_recipe'] = recipe
        if case.eplb:
            metas, _ = build_eplb_metas(placement, e, device)
            eco_kwargs.update(eplb_meta=metas[0], eplb_logical_experts=e)
        else:
            eco_kwargs['eco_meta'] = gc_moe.build_eco_meta(placement, ranks, e, device)

        sr_modes = ('0', '1') if case.eplb else (None,)
        for sr_val in sr_modes:
            env_patch = dict(case.env)
            if sr_val is not None:
                env_patch['GC_MOE_SELF_ROUTE'] = sr_val
            ctx_mgr = patch.dict(os.environ, env_patch) if env_patch else nullcontext()
            with ctx_mgr:
                def launch():
                    extra_call = {}
                    if not case.eplb:
                        if case.eco_min_block_m:
                            extra_call['eco_min_block_m'] = case.eco_min_block_m
                        if case.routed_tokens_hint is not None:
                            extra_call['routed_tokens_hint'] = case.routed_tokens_hint
                    gc_moe.fp8_fp4_gc_moe_eco(out, *eco_weights, eco, block_m=case.block_m, **eco_kwargs, **extra_call)

                launch()
                check(placement)
                graph = torch.cuda.CUDAGraph()
                dist.barrier()
                with torch.cuda.graph(graph):
                    launch()
                for _ in range(7):
                    graph.replay()
                    check(placement)
                if case.placements > 1 and sr_val == sr_modes[-1]:
                    cache = eco._launch_cache
                    retained = [weakref.ref(tensor) for pair in eco_weights for tensor in pair]
                    if case.shared:
                        retained.extend(weakref.ref(tensor) for name in ('shared_l1_weights', 'shared_l2_weights')
                                        for tensor in eco_kwargs[name])
                    retained.extend(weakref.ref(tensor) for entry in cache.dispatch_metas.values()
                                    for tensor in entry[:2])
                    del eco_weights, eco_kwargs
                    assert all(ref() is not None for ref in retained)
                    out.fill_(float('nan'))
                    graph.replay()
                    check(placement)
                    graph.reset()
                    eco.release_cached_launches()
                    _assert_cache_released(cache)
                    assert all(ref() is None for ref in retained)
                else:
                    graph.reset()
    torch.cuda.synchronize()
    dist.barrier()
    cache = eco._launch_cache
    eco.destroy()
    eco.release_cached_launches()
    _assert_cache_released(cache)
    plain.destroy()
    if rank == 0:
        print(f'ok CUDA {case}', flush=True)


def _check_rank_token_switch(case: _Case, device: torch.device, rank: int, ranks: int, *, fused: bool) -> None:
    vectors = ((case.tokens, 32, 0, 64) + (16,) * (ranks - 4),
               (case.tokens, 32, 64, 0) + (12,) * (ranks - 4))
    counts = tuple(vector[rank] for vector in vectors)
    rows = np.arange(case.tokens * case.topk).reshape(case.tokens, case.topk)
    half = case.logical // 2
    routes = [(rows + 7 * source) % half + (source % 2) * half for source in range(ranks)]
    expected_counts = [np.bincount(np.concatenate([ids[:t].ravel() for ids, t in zip(routes, vector)]),
                                   minlength=case.logical) for vector in vectors]
    assert not np.array_equal(*expected_counts)
    placement = eco_rebalance_place(np.arange(1, case.logical + 1) ** -0.8, ranks, case.physical)
    assert eco_section(placement, ranks, case.logical)[3] == 0, 'requires the general planner'
    meta = gc_moe.build_eco_meta(placement, ranks, case.logical, device)
    group = dist.group.WORLD
    geometry = (case.tokens, case.topk, case.hidden, case.intermediate)
    plain = gc_moe.get_symm_buffer_for_gc_moe(group, case.logical, *geometry)
    eco = gc_moe.get_symm_buffer_for_gc_moe_eco(group, case.physical, *geometry)
    graphs = []
    try:
        gen = torch.Generator(device=device).manual_seed(77 + rank)
        x = (torch.randn((case.tokens, case.hidden), device=device, generator=gen) * 0.125).to(torch.float8_e4m3fn)
        ids = torch.from_numpy(routes[rank]).to(device)
        sf_rows = torch.arange(case.tokens, device=device, dtype=torch.int32)[:, None]
        sf_cols = torch.arange(case.hidden // 128, device=device, dtype=torch.int32)[None, :]
        exponents = 121 + (sf_rows + 3 * sf_cols + rank) % ranks
        scales = exponents * 0x01010101
        for buf in (plain, eco):
            buf.x[:case.tokens].copy_(x)
            buf.x_sf[:case.tokens].copy_(scales)
            buf.topk_idx[:case.tokens].copy_(ids)
            buf.topk_weights[:case.tokens].fill_(1.0 / case.topk)

        plain_ids = np.array_split(np.arange(case.logical), ranks)[rank]
        eco_ids = np.array_split(placement, ranks)[rank]
        plain_weights = gc_moe.transform_weights_for_gc_moe(*_routed_weights(plain_ids, case, device))
        eco_weights = gc_moe.transform_weights_for_gc_moe_eco(*(
            (payload, scales.contiguous()) for payload, scales in _routed_weights(eco_ids, case, device)))
        storage = torch.empty((case.tokens, case.hidden), device=device, dtype=torch.bfloat16)
        refs = [torch.empty_like(storage[:count]) for count in counts]
        torch.cuda.synchronize()
        dist.barrier()
        for ref in refs:
            gc_moe.fp8_fp4_gc_moe(ref, *plain_weights, plain)
            torch.cuda.synchronize()
            dist.barrier()

        def launch(index):
            gc_moe.fp8_fp4_gc_moe_eco(storage[:counts[index]], *eco_weights, eco, eco_meta=meta,
                                     block_m=case.block_m)

        plan_ready, quota_banks = _plan_quota_views(eco)

        def check(index, output, ready, banks):
            epoch = int(ready.item()) - 1
            matches = torch.equal(output, refs[index])
            totals = np.zeros(case.logical, dtype=np.int64)
            np.add.at(totals, placement, banks[epoch & 1].cpu().numpy())
            correct = epoch >= 0 and matches and np.array_equal(totals, expected_counts[index])
            failed = torch.tensor(int(not correct), device=device)
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            assert failed.item() == 0, (vectors[index], rank, epoch, matches, totals, expected_counts[index])

        # Snapshot each result on the launch stream. Both quota banks are kept
        # so selecting the published epoch does not synchronize between launches.
        queued = []
        for index in (0, 1, 0):
            output = storage[:counts[index]]
            output.fill_(float('nan'))
            launch(index)
            queued.append((index, output.clone(), plan_ready.clone(), quota_banks.clone()))
        for snapshot in queued:
            check(*snapshot)

        cache = eco._launch_cache
        prepared_count = len({_token_bucket(c) for c in counts})
        graph_count = len(set(counts))
        assert len(cache.dispatch_metas) == 1 and len(cache.prepared) == prepared_count
        assert _cache_graph_count(cache) == graph_count
        expected_roles = (1, 2, 3) if fused else (1, 2, 3, 4)
        actual_roles = {tuple(binary.role for binary in prepared.binaries) for prepared in cache.prepared.values()}
        assert actual_roles == {expected_roles}, (case, actual_roles, expected_roles)
        for index in (0, 1):
            graph = torch.cuda.CUDAGraph()
            dist.barrier()
            with torch.cuda.graph(graph):
                launch(index)
            graphs.append(graph)
        del graph

        launch(1)
        check(1, storage[:counts[1]], plan_ready, quota_banks)
        for index in (0, 1, 0):
            graphs[index].replay()
            check(index, storage[:counts[index]], plan_ready, quota_banks)
        # 10-step back-to-back no-barrier uneven-rank launch loop with 2.5 ms skew on rank 0 every odd step.
        skew_queued = []
        for step in range(10):
            index = step & 1
            if (step & 1) and rank == 0:
                torch.cuda._sleep(5_000_000)
            out_step = storage[:counts[index]]
            out_step.fill_(float('nan'))
            launch(index)
            skew_queued.append((index, out_step.clone(), plan_ready.clone(), quota_banks.clone()))
        for snapshot in skew_queued:
            check(*snapshot)
        assert len(cache.dispatch_metas) == 1 and len(cache.prepared) == prepared_count
        assert _cache_graph_count(cache) == graph_count
    finally:
        graphs.clear()
        eco.release_cached_launches()
        eco.destroy()
        plain.destroy()
    _assert_cache_released(eco._launch_cache)
    if rank == 0:
        planner = 'fused' if fused else 'standalone'
        print(f'ok ECO rank token switch with {planner} planner, SF staging and independent CUDA graphs', flush=True)


def _check_gpu(make_cases: Callable[[int], tuple[_Case, ...]], *, check_rank_token_switch: bool = False) -> None:
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    if torch.cuda.get_device_capability(device) not in ((10, 0), (10, 3)):
        raise RuntimeError('ECO GPU tests require SM100 or SM103')
    dist.init_process_group('nccl', device_id=device)
    rank, ranks = dist.get_rank(), dist.get_world_size()
    try:
        if ranks not in (4, 8):
            raise ValueError(f'ECO CUDA regression requires 4 or 8 ranks, got {ranks}')
        for case in make_cases(ranks):
            if case.logical % ranks or case.physical % ranks:
                raise ValueError(f'ECO fixture E={case.logical}, P={case.physical} must shard evenly across {ranks} ranks')
            _check_gpu_case(case, device, rank, ranks)
        if check_rank_token_switch:
            with patch.dict(os.environ, {'GC_MOE_PULL_META': '2', 'GC_MOE_PULL_PIPE': '1'}):
                _check_rank_token_switch(_Case(128, logical=64, physical=96), device, rank, ranks, fused=True)
                _check_rank_token_switch(_Case(128, hidden=1024, intermediate=512, logical=256, physical=1016),
                                         device, rank, ranks, fused=False)
    finally:
        dist.destroy_process_group()


def _routed_cases(ranks: int) -> tuple[_Case, ...]:
    # Both rank counts divide the global LEAN limit of 255 BM16 blocks.
    lean_tokens = 255 * 16 // ranks
    return (
        _Case(1, topk=3),
        _Case(4, placements=5),
        _Case(8, eplb=True),
        _Case((0, 7, 1, 4) * (ranks // 4), eplb=True),
        _Case(9),
        _Case(64, logical=64, physical=96),
        _Case(2048, logical=64, physical=72, hot=1203),
        _Case(2048, logical=64, physical=96, hot=1203),
        # Exercise the compile-time LEAN selection and both runtime outcomes.
        _Case(lean_tokens, topk=1, hidden=4096, hot=lean_tokens, block_m=16,
              uniform_placement=True, expect_lean=True),
        _Case(lean_tokens + 1, topk=1, hidden=4096, hot=lean_tokens, block_m=16,
              uniform_placement=True, expect_lean=True),
        _Case(lean_tokens + 1, topk=1, hidden=4096, hot=lean_tokens + 1, block_m=16,
              uniform_placement=True, expect_lean=False),
        _Case(2048, topk=1, hidden=4096, hot=2048, block_m=16, uniform_placement=True),
        _Case(4, hidden=1024, intermediate=512, logical=256, physical=1016),
        _Case((0,) * ranks),
        _Case((0, 7, 1, 4) * (ranks // 4)),
        _Case((0, 33) * (ranks // 2), logical=64, physical=96, block_m=0),
        _Case((0, 33) * (ranks // 2), logical=64, physical=96, block_m=0,
              env=(('GC_MOE_BLOCK_M_TABLE', '8:16,100000:96'),)),
        _Case((0, 65) * (ranks // 2), logical=64, physical=96, block_m=0,
              env=(('GC_MOE_BLOCK_M_TABLE', '5:16,100000:96'),)),
        _Case((0,) * (ranks - 1) + (65,)),
        _Case(129, topk=1, logical=64, physical=96, hot=129, check_balance=True),
        _Case((0, 16, 32, 64) * (ranks // 4), block_m=0, routed_tokens_hint=32, eco_min_block_m=32),
        _Case((0, 16, 32, 64) * (ranks // 4), logical=64, physical=96, block_m=0,
              env=(('GC_MOE_ECO_DYN_CM', '1'),)),
        _Case(33, topk=8, hidden=6144, intermediate=2048, logical=256, physical=288, block_m=0),
        _Case(33, topk=6, hidden=5120, intermediate=2304, logical=384, physical=416, block_m=0),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', action='store_true', help='run the four- or eight-rank CUDA regression')
    args = parser.parse_args()
    run_gpu = args.gpu or 'LOCAL_RANK' in os.environ
    if not run_gpu or int(os.environ.get('RANK', '0')) == 0:
        _check_cpu()
    if run_gpu:
        _check_gpu(_routed_cases, check_rank_token_switch=True)


if __name__ == '__main__':
    main()
