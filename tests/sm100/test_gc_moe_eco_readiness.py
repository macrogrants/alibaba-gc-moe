"""Fixed-address online ECO readiness for routed experts on four or eight ranks.

  torchrun --standalone --nproc-per-node=8 tests/sm100/test_gc_moe_eco_readiness.py

Use --mode eager for the control or --steps 1 for the first A-to-B transition.
Each graph captures one call. Inputs and hot experts alternate in place while
the placement, weight pointers, and symmetric workspace stay fixed.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.distributed as dist

import gc_moe
from gc_moe.eco.meta import eco_rebalance_place, eco_section
from tests.sm100.test_gc_moe_eco import _Case, _read_plan_quotas, _routed_weights, _shared_weights


def _arguments(description, suite):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--num-tokens', type=int, default=64)
    parser.add_argument('--steps', type=int, default=200, help='alternating replays after the initial A')
    parser.add_argument('--mode', choices=('graph', 'eager'), default='graph')
    parser.add_argument('--seed', type=int, default=20261010)
    parser.add_argument('--output-dir', type=Path, default=Path(f'gc_moe_{suite}_readiness_evidence'))
    args = parser.parse_args()
    if not 1 <= args.num_tokens <= 256:
        parser.error('--num-tokens must be between 1 and 256')
    if args.steps < 1:
        parser.error('--steps must be positive')
    if not 0 <= args.seed < 2**63 - 2000000:
        parser.error('--seed must be in [0, 2**63 - 2000000)')
    return args


def _variant(case, rank, device, seed, variant):
    from deep_gemm.utils import per_token_cast_to_fp8

    gen = torch.Generator(device=device).manual_seed(seed + variant * 1000003 + rank * 7919)
    x = torch.randn((case.tokens, case.hidden), device=device, dtype=torch.bfloat16, generator=gen)
    x = x * 0.25 + (0.25 if variant else -0.25)
    x_fp8, x_sf = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    rows = torch.arange(case.tokens, device=device)[:, None]
    slots = torch.arange(case.topk - 1, device=device)[None, :]
    other_experts = 2 + (rows * 7 + slots + rank * 11 + variant * 17) % (case.logical - 2)
    indices = torch.cat((torch.full_like(rows, variant), other_experts), dim=1)
    weights = torch.rand(indices.shape, device=device, generator=gen) + 0.1
    return x_fp8, x_sf, indices, weights / weights.sum(dim=1, keepdim=True)


def _stage(buffer, data, shared_block_m):
    x, x_sf, indices, weights = data
    tokens = x.shape[0]
    buffer.x[:tokens].copy_(x)
    buffer.x_sf[:tokens].copy_(x_sf)
    buffer.topk_idx[:tokens].copy_(indices)
    buffer.topk_weights[:tokens].copy_(weights)
    if buffer.num_shared_experts:
        from tests.sm100.test_gc_moe_se import make_shared_input_sf

        make_shared_input_sf(x_sf, buffer.shared_l1_acts_sf, shared_block_m)


def _addresses(out, buffer, weights, metadata):
    tensors = [out, buffer.buffer, metadata]
    tensors.extend(getattr(buffer, name) for name in buffer._views if getattr(buffer, name) is not None)
    tensors.extend(tensor for pair in weights for tensor in pair)
    return tuple(tensor.data_ptr() for tensor in tensors)


def _report(log, group, record):
    log.write(json.dumps(record, sort_keys=True, allow_nan=False) + '\n')
    log.flush()
    reports = [None] * dist.get_world_size(group)
    dist.all_gather_object(reports, record, group=group)
    failures = [item for item in reports if item['failed']]
    if failures:
        raise AssertionError(f'ECO readiness failures: {failures}')


def _run(args, device, host_group, rank, ranks, shared, log):
    case = _Case(args.num_tokens, topk=3, logical=64, physical=96, shared=shared)
    loads = np.ones(case.logical)
    loads[:2] = 20
    placement = eco_rebalance_place(loads, ranks, case.physical)
    assert np.all(np.bincount(placement, minlength=case.logical)[:2] > 1)
    assert eco_section(placement, ranks, case.logical)[3] == 0, 'requires the general planner'
    meta = gc_moe.build_eco_meta(placement, ranks, case.logical, device)
    variants = [_variant(case, rank, device, args.seed, variant) for variant in (0, 1)]
    counts = []
    for _, _, ids, _ in variants:
        histogram = torch.bincount(ids.flatten(), minlength=case.logical)
        dist.all_reduce(histogram)
        counts.append(histogram.cpu().numpy())

    plain_ids = np.array_split(np.arange(case.logical), ranks)[rank]
    eco_ids = np.array_split(placement, ranks)[rank]
    plain_weights = gc_moe.transform_weights_for_gc_moe(*_routed_weights(plain_ids, case, device))
    eco_weights = gc_moe.transform_weights_for_gc_moe_eco(*(
        (payload, scales.contiguous()) for payload, scales in _routed_weights(eco_ids, case, device)))
    plain_kwargs, eco_kwargs = {}, {'eco_meta': meta, 'block_m': case.block_m}
    retained_weights = list(eco_weights)
    if shared:
        raw_shared = _shared_weights(case, device)
        for transform, kwargs in ((gc_moe.transform_weights_for_gc_moe, plain_kwargs),
                                  (gc_moe.transform_weights_for_gc_moe_eco, eco_kwargs)):
            w1, w2 = transform(*raw_shared)
            kwargs.update(shared_l1_weights=w1, shared_l2_weights=w2, shared_recipe=(1, 128, 128))
        retained_weights.extend((eco_kwargs['shared_l1_weights'], eco_kwargs['shared_l2_weights']))

    group = dist.group.WORLD
    geometry = (case.tokens, case.topk, case.hidden, case.intermediate, shared)
    plain = gc_moe.get_symm_buffer_for_gc_moe(group, case.logical, *geometry)
    eco = gc_moe.get_symm_buffer_for_gc_moe_eco(group, case.physical, *geometry)
    graph = None
    try:
        plain_bm = gc_moe.get_block_m_for_gc_moe(
            ranks, case.logical, plain.num_max_tokens_per_rank, case.tokens, case.topk, 'fp8xfp4')
        eco_bm = gc_moe.get_block_m_for_gc_moe_eco(
            ranks, case.physical, eco.num_max_tokens_per_rank, case.tokens, case.topk,
            shared=True, hidden=case.hidden, intermediate=case.intermediate,
            num_shared_experts=shared, block_m=case.block_m)
        out = torch.empty((case.tokens, case.hidden), device=device, dtype=torch.bfloat16)
        addresses = _addresses(out, eco, retained_weights, meta)
        references = []
        for data in variants:
            ref = torch.empty_like(out)
            _stage(plain, data, plain_bm)
            torch.cuda.synchronize(device)
            dist.barrier(group=host_group)
            gc_moe.fp8_fp4_gc_moe(ref, *plain_weights, plain, **plain_kwargs)
            torch.cuda.synchronize(device)
            references.append(ref)

        def launch():
            gc_moe.fp8_fp4_gc_moe_eco(out, *eco_weights, eco, **eco_kwargs)

        _stage(eco, variants[0], eco_bm)
        torch.cuda.synchronize(device)
        dist.barrier(group=host_group)
        warmup_stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(warmup_stream):
            launch()
        torch.cuda.synchronize(device)
        dist.barrier(group=host_group)
        if args.mode == 'graph':
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                launch()

        for step in range(args.steps + 1):
            variant = step % 2
            _stage(eco, variants[variant], eco_bm)
            out.fill_(float('nan'))
            torch.cuda.synchronize(device)
            dist.barrier(group=host_group)
            if graph is None:
                launch()
            else:
                graph.replay()
            torch.cuda.synchronize(device)

            quotas = _read_plan_quotas(eco)
            totals = np.zeros(case.logical, dtype=np.int64)
            np.add.at(totals, placement, quotas)
            quotas_ok = bool(np.all(quotas >= 0) and np.array_equal(totals, counts[variant]))
            pointers_ok = addresses == _addresses(out, eco, retained_weights, meta)
            current_ok = torch.equal(out, references[variant]) and bool(torch.isfinite(out).all().item())
            previous_distinct = not torch.equal(out, references[1 - variant])
            _report(log, host_group, {
                'rank': rank, 'shared': bool(shared), 'step': step, 'variant': variant,
                'mode': args.mode, 'matches_plain_gc': current_ok, 'differs_from_previous': previous_distinct,
                'addresses_unchanged': pointers_ok, 'quota_counts_match': quotas_ok,
                'hot_quotas': quotas[placement == variant].tolist(),
                'failed': not (current_ok and previous_distinct and pointers_ok and quotas_ok),
            })
    finally:
        del graph
        eco.release_cached_launches()
        eco.destroy()
        plain.destroy()


def run_readiness(*, shared: int, description: str) -> None:
    suite = 'eco_se' if shared else 'eco'
    args = _arguments(description, suite)
    ranks = int(os.environ.get('WORLD_SIZE', '0'))
    if ranks not in (4, 8):
        raise SystemExit('launch with torchrun with four or eight ranks')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) not in ((10, 0), (10, 3)):
        raise RuntimeError('ECO GPU tests require SM100 or SM103')
    timeout = timedelta(minutes=5)
    dist.init_process_group('nccl', device_id=device, timeout=timeout)
    host_group = dist.new_group(backend='gloo', timeout=timeout)
    try:
        rank = dist.get_rank()
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir / f'{suite}_{args.mode}_rank{rank}.jsonl').open('w', encoding='utf-8') as log:
            _run(args, device, host_group, rank, ranks, shared, log)
        if rank == 0:
            print(f'ok {suite.upper()} readiness EP{ranks} {args.mode}: {args.steps + 1} launches', flush=True)
    finally:
        dist.destroy_process_group(host_group)
        dist.destroy_process_group()


if __name__ == '__main__':
    run_readiness(shared=0, description=__doc__)
