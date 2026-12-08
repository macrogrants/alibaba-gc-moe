"""Two-CTA GC task handoff and the four task phase identifiers.

The 32-byte task lives in each CTA's SMEM. The scheduler warp in the leader
CTA publishes both copies with transaction-counted DSM stores; the two
epilogue warpgroups per CTA retire a slot through the leader empty barrier.
"""

from __future__ import annotations

from enum import IntEnum

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32, Uint64

from ..common.math import warp_inclusive_sum
from ..layout.gc_moe_eco import (ECO_SIGNAL_OFFSETS, MAX_EXPERTS,
                                               SIGNAL_OFFSETS, XO_FLAG_OFF)
from ..ptx.ld_st import (
    atom_add_u32,
    ld_acquire_gpu_u32,
    ld_acquire_gpu_u64,
    ld_acquire_sys_u32,
    ld_acquire_sys_u64,
    ld_global_nc_u32,
    ld_volatile_u32,
    ld_volatile_u64,
    nanosleep_u32,
    st_async_cluster_u32x4,
    warp_light_wait_eq_u32,
    warp_wait_count_u64,
)
from ..ptx.utils import (
    device_trap,
    elect_one_sync,
    read_clock64,
    read_globaltimer,
    warp_first_set_bit,
)




@cute.jit
def _extend_eco_l1_warmup(routed_m_blocks: Uint32, l1_warmup: Uint32, l1_done: Uint32,
                          init_l1_warmup: Uint32, first_l2_warmup: cutlass.Constexpr,
                          l1_clusters: cutlass.Constexpr, interleave_diff: cutlass.Constexpr,
                          num_clusters: cutlass.Constexpr) -> Uint32:
    """Extend the active Linear1 warmup window after the ECO planner publishes replica blocks."""
    updated = l1_warmup
    if routed_m_blocks > Uint32(0) and l1_warmup != l1_done:
        interleave_waves = (
            l1_clusters + (routed_m_blocks - Uint32(1)) * interleave_diff + num_clusters - Uint32(1)
        ) // num_clusters + Uint32(1)
        total_l1_waves = (routed_m_blocks * l1_clusters + num_clusters - Uint32(1)) // num_clusters
        target_warmup = min(total_l1_waves, max(Uint32(first_l2_warmup), interleave_waves))
        if target_warmup > init_l1_warmup:
            updated = l1_warmup + (target_warmup - init_l1_warmup)
    return updated


class GCBlockPhase(IntEnum):
    None_ = 0
    Linear1 = 1
    Linear2 = 2
    SharedLinear1 = 3
    SharedLinear2 = 4


TASK_WORDS = 8
TASK_BYTES = 32
SCHEDULE_STAGES = 2
TASK_EMPTY_CONSUMERS = 512


@cute.jit
def publish_task32(task_ptr: cute.Pointer, full_ptr: cute.Pointer,
                   stage: Int32, peer_cta: Int32,
                   block_phase: Uint32, local_expert: Uint32,
                   m_block: Uint32, n_cluster: Uint32,
                   pool_block: Uint32, valid_m: Uint32,
                   shape_n: Uint32, shape_k: Uint32) -> None:
    cute.arch.mbarrier_arrive_and_expect_tx(full_ptr + stage, TASK_BYTES, peer_cta)
    base = stage * TASK_WORDS
    st_async_cluster_u32x4(task_ptr, full_ptr + stage, peer_cta, base,
                  block_phase, local_expert, m_block, n_cluster)
    st_async_cluster_u32x4(task_ptr, full_ptr + stage, peer_cta, base + 4,
                  pool_block, valid_m, shape_n, shape_k)


@cute.jit
def release_task_info(empty_ptr: cute.Pointer, stage: Int32) -> None:
    cute.arch.fence_acq_rel_cta()
    cute.arch.mbarrier_arrive(empty_ptr + stage, peer_cta_rank_in_cluster=0)


@cute.jit
def claim_task(task_count_ptr: cute.Pointer, lane: Int32) -> Uint32:
    task_idx = Uint32(0)
    if elect_one_sync():
        task_idx = atom_add_u32(task_count_ptr, Uint32(1))
    return cute.arch.shuffle_sync(task_idx, 0)


@cute.jit
def wait_task_slot(empty_ptr: cute.Pointer, iteration: Uint32) -> None:
    """Wait for the next task slot before entering its claim loop."""
    stage = Int32(iteration % 2)
    parity = Int32((iteration // 2) % 2)
    cute.arch.mbarrier_wait(empty_ptr + stage, parity ^ 1)


@cute.jit
def publish_iteration(task_ptr: cute.Pointer, full_ptr: cute.Pointer,
                      iteration: Uint32,
                      lane: Int32, block_phase: Uint32,
                      local_expert: Uint32,
                      m_block: Uint32, n_cluster: Uint32,
                      pool_block: Uint32, valid_m: Uint32,
                      shape_n: Uint32, shape_k: Uint32) -> None:
    stage = Int32(iteration % 2)
    if lane < 2:
        publish_task32(task_ptr, full_ptr, stage, lane,
                       block_phase, local_expert, m_block, n_cluster,
                       pool_block, valid_m, shape_n, shape_k)
    cute.arch.sync_warp()


@cute.jit
def publish_shared_phase(task_ptr: cute.Pointer, full_ptr: cute.Pointer,
                         empty_ptr: cute.Pointer, counter_ptr: cute.Pointer,
                         iteration: Uint32, lane: Int32,
                         cluster_idx: Uint32,
                         phase: Uint32, num_tokens: Uint32,
                         block_m: cutlass.Constexpr,
                         n_clusters: cutlass.Constexpr,
                         num_compute_sms: cutlass.Constexpr,
                         shape_n: cutlass.Constexpr,
                         shape_k: cutlass.Constexpr) -> Uint32:
    """Reference shared_mainloop: static one task/cluster, else global claims."""
    m_blocks = (num_tokens + Uint32(block_m - 1)) // Uint32(block_m)
    total = m_blocks * Uint32(n_clusters)
    if total <= Uint32(num_compute_sms // 2):
        wait_task_slot(empty_ptr, iteration)
        if cluster_idx < Uint32(total):
            m_block = cluster_idx // Uint32(n_clusters)
            n_cluster = cluster_idx % Uint32(n_clusters)
            valid_m = min(Uint32(block_m), Uint32(num_tokens) - m_block * Uint32(block_m))
            publish_iteration(task_ptr, full_ptr, iteration,
                              lane, phase, Uint32(0), m_block, n_cluster, m_block,
                              valid_m, Uint32(shape_n), Uint32(shape_k))
            iteration += Uint32(1)
            # Match the reference's wait before the static path's failed claim.
            wait_task_slot(empty_ptr, iteration)
    else:
        scheduling = True
        while scheduling:
            wait_task_slot(empty_ptr, iteration)
            task_idx = claim_task(counter_ptr, lane)
            if task_idx >= Uint32(total):
                scheduling = False
            else:
                m_block = task_idx // Uint32(n_clusters)
                n_cluster = task_idx % Uint32(n_clusters)
                valid_m = min(Uint32(block_m), Uint32(num_tokens) - m_block * Uint32(block_m))
                publish_iteration(task_ptr, full_ptr, iteration,
                                  lane, phase, Uint32(0), m_block, n_cluster, m_block,
                                  valid_m, Uint32(shape_n), Uint32(shape_k))
                iteration += Uint32(1)
    return iteration


@cute.jit
def locate_routed_pool_block(counts: cute.Tensor,
                             pool_block: Uint32, lane: Uint32,
                             local_experts: cutlass.Constexpr,
                             block_m: cutlass.Constexpr,
                             eco: cutlass.Constexpr = False,
                             fixed_mask_t: cute.Tensor = None,
                             fixed_m_blocks: Uint32 = Uint32(0)):
    """Reference GCMoEScheduler::create_task from per-lane count registers."""
    expert = Uint32(0)
    m_block = Uint32(0)
    valid_m = Uint32(0)
    block_offset = Uint32(0)
    want_fixed = Uint32(1)
    if cutlass.const_expr(eco):
        if pool_block >= fixed_m_blocks:
            want_fixed = Uint32(0)
            block_offset = fixed_m_blocks
    for wave in cutlass.range_constexpr((local_experts + 31) // 32):
        expert_idx = Uint32(wave * 32) + lane
        received = Uint32(0)
        if cutlass.const_expr(eco):
            if ((fixed_mask_t[wave] >> lane) & Uint32(1)) == want_fixed:
                received = counts[wave]
        else:
            received = counts[wave]
        blocks = (received + Uint32(block_m - 1)) // Uint32(block_m)
        inclusive = warp_inclusive_sum(blocks, lane)
        lane_offset = block_offset + inclusive - blocks
        is_owner = expert_idx < Uint32(local_experts) and \
            pool_block >= lane_offset and pool_block < lane_offset + blocks
        owner_mask = Uint32(cute.arch.vote_ballot_sync(is_owner))
        if owner_mask != Uint32(0):
            owner_lane = warp_first_set_bit(owner_mask)
            local_m = pool_block - lane_offset
            local_valid = min(Uint32(block_m),
                              received - local_m * Uint32(block_m))
            expert = cute.arch.shuffle_sync(expert_idx, owner_lane)
            m_block = cute.arch.shuffle_sync(local_m, owner_lane)
            valid_m = cute.arch.shuffle_sync(local_valid, owner_lane)
        block_offset += cute.arch.shuffle_sync(inclusive, 31)
    return expert, m_block, valid_m


@cute.jit
def locate_push_pool_block(pair_word: Uint64, pool_block: Uint32,
                           pair_blocks: cutlass.Constexpr,
                           num_ranks: cutlass.Constexpr,
                           block_m: cutlass.Constexpr):
    """deepEP low-latency layout: block = pair*pair_blocks + m_block with
    pair = local_slot*num_ranks + src_rank. A block whose rows already reached
    block_m is FULL and needs no pair count; otherwise the pair count word
    (total + 1; 0 = not ready) gives the tail shape."""
    pair = pool_block // Uint32(pair_blocks)
    m_block = pool_block % Uint32(pair_blocks)
    expert = pair // Uint32(num_ranks)
    cnt = Uint32(pair_word - Uint64(1))
    used = m_block * Uint32(block_m)
    valid_m = Uint32(0)
    if cnt > used:
        valid_m = min(Uint32(block_m), cnt - used)
    return expert, m_block, valid_m


@cute.jit
def cached_num_tokens(counts: cute.Tensor, expert: Int32,
                      lane: Uint32,
                      local_experts: cutlass.Constexpr,
                      eco_filter: cutlass.Constexpr = False,
                      fixed_mask_t: cute.Tensor = None,
                      want_fixed: Uint32 = Uint32(1)) -> Uint32:
    """GCMoEScheduler::get_num_tokens from expert wave*32+lane registers."""
    selected = Uint32(0)
    for wave in cutlass.range_constexpr((local_experts + 31) // 32):
        if Uint32(expert) == Uint32(wave * 32) + lane:
            if cutlass.const_expr(eco_filter):
                if ((fixed_mask_t[wave] >> lane) & Uint32(1)) == want_fixed:
                    selected = counts[wave]
            else:
                selected = counts[wave]
    return cute.arch.shuffle_sync(selected, Uint32(expert) % Uint32(32))


@cute.jit
def advance_expert(counts: cute.Tensor, token_idx: Uint32,
                   current_expert: Int32, expert_start: Uint32,
                   expert_end: Uint32, pool_block_offset: Uint32,
                   lane: Uint32, local_experts: cutlass.Constexpr,
                   block_m: cutlass.Constexpr,
                   eco_filter: cutlass.Constexpr = False,
                   fixed_mask_t: cute.Tensor = None,
                   want_fixed: Uint32 = Uint32(1)):
    """Advance the unpadded token interval and its padded pool prefix."""
    while token_idx >= expert_end and current_expert < Int32(local_experts):
        current_expert += Int32(1)
        if current_expert < Int32(local_experts):
            pool_block_offset += (expert_end - expert_start +
                                  Uint32(block_m - 1)) // Uint32(block_m)
            expert_start = expert_end
            expert_end += cached_num_tokens(
                counts, current_expert, lane, local_experts,
                eco_filter, fixed_mask_t, want_fixed)
    return current_expert, expert_start, expert_end, pool_block_offset


@cute.jit
def eco_wait_plan(signals: cute.Pointer, epoch: Uint32, eco_base: cutlass.Constexpr,
                  light_wait: cutlass.Constexpr = False) -> None:
    """Acquire the plan."""
    ready = signals + (eco_base + ECO_SIGNAL_OFFSETS['eco_plan_ready']) // 4
    if cutlass.const_expr(light_wait):
        warp_light_wait_eq_u32(ready, epoch + Uint32(1))
    else:
        while ld_acquire_gpu_u32(ready) != epoch + Uint32(1):
            pass


@cute.jit
def eco_load_replicas(signals: cute.Pointer, rank_idx: Uint32, epoch: Uint32,
                      fixed_mask_t: cute.Tensor, expert_counts: cute.Tensor, lane: Int32,
                      local_experts: cutlass.Constexpr,
                      block_m: cutlass.Constexpr, eco_base: cutlass.Constexpr,
                      num_ranks: cutlass.Constexpr = 1,
                      block: Int32 = None,
                      light_wait: cutlass.Constexpr = False) -> Uint32:
    """ECO: wait for this call's plan, cache non-fixed slots' quotas, return the routed M-block total"""
    eco_wait_plan(signals, epoch, eco_base, light_wait)
    qbank = epoch & Uint32(1)
    lane_m_blocks = Uint32(0)
    for wave in cutlass.range_constexpr((local_experts + 31) // 32):
        slot_idx = Uint32(wave * 32 + lane)
        is_fix = ((fixed_mask_t[wave] >> Uint32(lane)) & Uint32(1)) != Uint32(0)
        if (not is_fix) and slot_idx < Uint32(local_experts):
            expert_counts[wave] = ld_volatile_u32(
                signals + (eco_base + ECO_SIGNAL_OFFSETS['eco_quota']) // 4 +
                qbank * Uint32(num_ranks * local_experts
                               if 2 * num_ranks * local_experts <= MAX_EXPERTS else 0) +
                rank_idx * Uint32(local_experts) + slot_idx)
        lane_m_blocks += (expert_counts[wave] + Uint32(block_m - 1)) // Uint32(block_m)
    return cute.arch.warp_redux_sync(lane_m_blocks, 'add')


@cute.jit
def schedule_tasks(task: cute.Pointer, full: cute.Pointer, empty: cute.Pointer,
                   recv_ptr: cute.Pointer, l1_count_ptr: cute.Pointer,
                   l2_count_ptr: cute.Pointer, shared_l1_count_ptr: cute.Pointer,
                   shared_l2_count_ptr: cute.Pointer, expert_counts: cute.Tensor,
                   iteration: Uint32, lane: Int32, block: Int32, num_tokens: Uint32,
                   block_m: cutlass.Constexpr,
                   compute_sms: cutlass.Constexpr,
                   dispatch_sms: cutlass.Constexpr,
                   hidden: cutlass.Constexpr,
                   intermediate: cutlass.Constexpr,
                   l1_clusters: cutlass.Constexpr,
                   l2_clusters: cutlass.Constexpr,
                   local_experts: cutlass.Constexpr,
                   num_ranks: cutlass.Constexpr,
                   shared_experts: cutlass.Constexpr,
                   eco: cutlass.Constexpr = False,
                   signals: cute.Pointer = None,
                   rank_idx: Uint32 = None,
                   eco_base: cutlass.Constexpr = 0,
                   eco_fixed_slots: Uint64 = None,
                   eco_light_wait: cutlass.Constexpr = False,
                   shared_dynamic: cutlass.Constexpr = False,
                   eco_gpu_acq: cutlass.Constexpr = False,
                   shared_block_m: cutlass.Constexpr = 0,
) -> None:
    """Publish shared and interleaved routed tasks, then the end sentinel.

    Shared tasks use `shared_block_m` (widened when `shared_single_wave` is enabled so W1/W2 fit in one wave);
    ECO schedules single-copy fixed blocks immediately while `CTA 15` computes replica quotas, then appends
    replica blocks seamlessly once `eco_plan_ready` arrives.
    """
    sh_bm = shared_block_m if shared_block_m > 0 else block_m
    shared_m_blocks = (num_tokens + Uint32(sh_bm - 1)) // Uint32(sh_bm)
    shared_l2_early = (shared_m_blocks * Uint32(l2_clusters) <= Uint32(compute_sms))
    if cutlass.const_expr(shared_experts > 0):
        shared_l1_clusters = l1_clusters * shared_experts
        sh_sched_sms = 0 if shared_dynamic else compute_sms
        iteration = publish_shared_phase(
            task, full, empty, shared_l1_count_ptr, iteration,
            Int32(lane), Uint32(block // 2),
            Uint32(GCBlockPhase.SharedLinear1),
            num_tokens, sh_bm, shared_l1_clusters,
            sh_sched_sms, 2 * intermediate * shared_experts, hidden)
        if shared_l2_early:
            iteration = publish_shared_phase(
                task, full, empty, shared_l2_count_ptr, iteration,
                Int32(lane), Uint32(block // 2),
                Uint32(GCBlockPhase.SharedLinear2),
                num_tokens, sh_bm, l2_clusters,
                sh_sched_sms, hidden, intermediate * shared_experts)
    eco_epoch = Uint32(0)
    eco_plan_loaded = Uint32(0)
    eco_fixed_m_blocks = Uint32(0)
    fixed_mask_t = cute.make_rmem_tensor(((local_experts + 31) // 32,), Uint32)
    for wave in cutlass.range_constexpr((local_experts + 31) // 32):
        fixed_mask_t[wave] = Uint32(0)
    if cutlass.const_expr(eco):
        eco_epoch = ld_volatile_u32(signals + SIGNAL_OFFSETS['recv_parity'] // 4)
        for wave in cutlass.range_constexpr((local_experts + 31) // 32):
            slot_idx = Uint32(wave * 32 + lane)
            if cutlass.const_expr(local_experts <= 64):
                fixed_mask_t[wave] = Uint32(eco_fixed_slots >> Uint64(wave * 32))
            else:
                fm_ptr = cute.make_ptr(
                    Uint32, eco_fixed_slots + Uint64(wave * 4), cute.AddressSpace.gmem)
                fixed_mask_t[wave] = ld_global_nc_u32(fm_ptr)
            is_fix = (((fixed_mask_t[wave] >> Uint32(lane)) & Uint32(1)) != Uint32(0)) and (
                slot_idx < Uint32(local_experts))
            expert_counts[wave] = warp_wait_count_u64(
                recv_ptr + slot_idx * Uint32(2), Uint32(1) if is_fix else Uint32(0),
                dispatch_sms * num_ranks)
            if is_fix:
                if cutlass.const_expr(eco_gpu_acq):
                    expert_counts[wave] = Uint32(ld_acquire_gpu_u64(recv_ptr + slot_idx * Uint32(2)))
                else:
                    expert_counts[wave] = Uint32(ld_acquire_sys_u64(recv_ptr + slot_idx * Uint32(2)))
    else:
        for wave in cutlass.range_constexpr((local_experts + 31) // 32):
            local_expert = Uint32(wave * 32 + lane)
            count = Uint64(0)
            if local_expert < Uint32(local_experts):
                while Uint32(count >> 32) != Uint32(dispatch_sms * num_ranks):
                    count = ld_volatile_u64(recv_ptr + local_expert * 2)
                count = ld_acquire_sys_u64(recv_ptr + local_expert * 2)
            expert_counts[wave] = Uint32(count)
    cute.arch.sync_warp()
    lane_m_blocks = Uint32(0)
    for wave in cutlass.range_constexpr((local_experts + 31) // 32):
        received = expert_counts[wave]
        lane_m_blocks += (received + Uint32(block_m - 1)) // Uint32(block_m)
    routed_m_blocks = cute.arch.warp_redux_sync(lane_m_blocks, 'add')
    eco_fixed_m_blocks = routed_m_blocks
    if cutlass.const_expr(eco):
        if ld_volatile_u32(signals + (eco_base + ECO_SIGNAL_OFFSETS['eco_plan_ready']) // 4) == \
                eco_epoch + Uint32(1):
            routed_m_blocks = eco_load_replicas(
                signals, rank_idx, eco_epoch, fixed_mask_t, expert_counts, Int32(lane),
                local_experts, block_m, eco_base, num_ranks, block, eco_light_wait)
            eco_plan_loaded = Uint32(1)
    num_clusters = compute_sms // 2
    first_l2_m_blocks = (num_clusters + l2_clusters - 1) // l2_clusters
    first_l2_warmup = (first_l2_m_blocks * l1_clusters + num_clusters - 1) // num_clusters
    interleave_diff = max(l1_clusters - l2_clusters, 0)
    l1_warmup = Uint32(0)
    if routed_m_blocks > 0:
        interleave_warmup = (l1_clusters + (routed_m_blocks - 1) * interleave_diff + num_clusters - 1) // num_clusters + 1
        total_l1_waves = (routed_m_blocks * l1_clusters + num_clusters - 1) // num_clusters
        l1_warmup = min(total_l1_waves, max(Uint32(first_l2_warmup), interleave_warmup))
    if cutlass.const_expr(eco):
        if eco_plan_loaded == Uint32(0) and routed_m_blocks == Uint32(0):
            l1_warmup = Uint32(first_l2_warmup)
    init_l1_warmup = l1_warmup
    l1_done = Uint32(0xffffffff)
    local_expert = Uint32(0)
    m_block = Uint32(0)
    valid_m = Uint32(0)
    pool_block = Uint32(0)
    n_cluster = Uint32(0)
    scheduling = True
    while scheduling:
        wait_task_slot(empty, iteration)
        fetching = True
        while fetching:
            if l1_warmup != l1_done and l1_warmup > 0:
                l1_warmup -= Uint32(1)
                task_idx = claim_task(l1_count_ptr, Int32(lane))
                if cutlass.const_expr(eco):
                    if eco_plan_loaded == Uint32(0) and task_idx >= routed_m_blocks * l1_clusters:
                        routed_m_blocks = eco_load_replicas(
                            signals, rank_idx, eco_epoch, fixed_mask_t, expert_counts, Int32(lane),
                            local_experts, block_m, eco_base, num_ranks, block, eco_light_wait)
                        eco_plan_loaded = Uint32(1)
                        l1_warmup = _extend_eco_l1_warmup(
                            routed_m_blocks, l1_warmup, l1_done, init_l1_warmup,
                            first_l2_warmup, l1_clusters, interleave_diff, num_clusters)
                if task_idx >= routed_m_blocks * l1_clusters:
                    l1_warmup = l1_done
                else:
                    pool_block = task_idx // l1_clusters
                    n_cluster = task_idx % l1_clusters
                    local_expert, m_block, valid_m = locate_routed_pool_block(
                        expert_counts, pool_block, Uint32(lane), local_experts, block_m,
                        eco, fixed_mask_t, eco_fixed_m_blocks)
                    publish_iteration(task, full, iteration, Int32(lane),
                                      Uint32(GCBlockPhase.Linear1), local_expert,
                                      m_block, n_cluster, pool_block, valid_m,
                                      Uint32(2 * intermediate), Uint32(hidden))
                    iteration = Uint32(iteration + Uint32(1))
                    fetching = False
                    if cutlass.const_expr(eco):
                        if eco_plan_loaded == Uint32(0):
                            if ld_volatile_u32(signals + (eco_base + ECO_SIGNAL_OFFSETS['eco_plan_ready']) // 4) == \
                                    eco_epoch + Uint32(1):
                                routed_m_blocks = eco_load_replicas(
                                    signals, rank_idx, eco_epoch, fixed_mask_t, expert_counts, Int32(lane),
                                    local_experts, block_m, eco_base, num_ranks, block, eco_light_wait)
                                eco_plan_loaded = Uint32(1)
                                l1_warmup = _extend_eco_l1_warmup(
                                    routed_m_blocks, l1_warmup, l1_done, init_l1_warmup,
                                    first_l2_warmup, l1_clusters, interleave_diff, num_clusters)
            else:
                task_idx = claim_task(l2_count_ptr, Int32(lane))
                if cutlass.const_expr(eco):
                    if eco_plan_loaded == Uint32(0) and task_idx >= routed_m_blocks * l2_clusters:
                        routed_m_blocks = eco_load_replicas(
                            signals, rank_idx, eco_epoch, fixed_mask_t, expert_counts, Int32(lane),
                            local_experts, block_m, eco_base, num_ranks, block, eco_light_wait)
                        eco_plan_loaded = Uint32(1)
                if task_idx >= routed_m_blocks * l2_clusters:
                    scheduling = False
                    fetching = False
                else:
                    if l1_warmup != l1_done:
                        l1_warmup = Uint32(1)
                    pool_block = task_idx // l2_clusters
                    n_cluster = task_idx % l2_clusters
                    local_expert, m_block, valid_m = locate_routed_pool_block(
                        expert_counts, pool_block, Uint32(lane), local_experts, block_m,
                        eco, fixed_mask_t, eco_fixed_m_blocks)
                    required_l1 = (pool_block + 1) * l1_clusters
                    while ld_volatile_u32(l1_count_ptr) < required_l1:
                        pass
                    publish_iteration(task, full, iteration, Int32(lane),
                                      Uint32(GCBlockPhase.Linear2), local_expert,
                                      m_block, n_cluster, pool_block, valid_m,
                                      Uint32(hidden), Uint32(intermediate))
                    iteration = Uint32(iteration + Uint32(1))
                    fetching = False
                    if cutlass.const_expr(eco):
                        if eco_plan_loaded == Uint32(0):
                            if ld_volatile_u32(signals + (eco_base + ECO_SIGNAL_OFFSETS['eco_plan_ready']) // 4) == \
                                    eco_epoch + Uint32(1):
                                routed_m_blocks = eco_load_replicas(
                                    signals, rank_idx, eco_epoch, fixed_mask_t, expert_counts, Int32(lane),
                                    local_experts, block_m, eco_base, num_ranks, block, eco_light_wait)
                                eco_plan_loaded = Uint32(1)
    if cutlass.const_expr(shared_experts > 0):
        if not shared_l2_early:
            iteration = publish_shared_phase(
                task, full, empty, shared_l2_count_ptr, iteration,
                Int32(lane), Uint32(block // 2),
                Uint32(GCBlockPhase.SharedLinear2),
                num_tokens, sh_bm, l2_clusters,
                sh_sched_sms, hidden, intermediate * shared_experts)
    wait_task_slot(empty, iteration)
    publish_iteration(task, full, iteration, Int32(lane),
                      Uint32(GCBlockPhase.None_), Uint32(0),
                      Uint32(0), Uint32(0),
                      Uint32(0), Uint32(0), Uint32(0), Uint32(0))
