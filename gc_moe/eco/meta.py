"""Static placement and metadata for the online ECO planner."""

from __future__ import annotations

import numpy as np
import torch


ECO_META_MAGIC = 0x314F4345
ECO_META_LEGACY_MAGIC = 0x45434F31
ECO_META_HEADER_WORDS = 16
ECO_META_MAX_COPIES = 32
ECO_META_COPY_WORDS = ECO_META_MAX_COPIES // 2
ECO_META_UNIT_OFFSET = 15
ECO_META_UNIT_FLAG = 2


def eco_lean_table_words(num_ranks: int, num_physical: int, num_logical: int) -> tuple[int, int]:
    """Return `(lean_k_cap, lean_words)` shared by dispatch metadata, Role 1, and EcoPlanKernel."""
    max_g = max(0, int(num_physical) - int(num_logical))
    max_k = min(max_g, int(num_logical)) if max_g > 0 else 1
    if int(num_ranks) <= 32:
        k_cap = 64 if max_k > 32 else 32
        return k_cap, 2 * k_cap + 64
    return 32, 224


def validate_eco_geometry(num_logical: int, num_physical: int, num_ranks: int) -> None:
    if (not 1 <= num_ranks <= 64 or num_physical % num_ranks or num_physical % 8 or
            not 0 < num_logical < num_physical or num_logical % 8 or
            num_physical + num_ranks > 1024 or num_physical // num_ranks > 512):
        raise ValueError(
            'ECO requires 1..64 equal ranks, 1..512 slots per rank, logical and physical counts '
            'that are positive multiples of 8, more physical than logical experts, and physical experts + ranks <= 1024')


def _placement_tables(phy: np.ndarray, num_ranks: int, num_logical: int) -> tuple[np.ndarray, np.ndarray]:
    if phy.ndim != 1 or phy.dtype.kind not in 'iu':
        raise ValueError('ECO placement must be a one-dimensional integer array')
    num_physical = phy.size
    validate_eco_geometry(num_logical, num_physical, num_ranks)
    if np.any(phy < 0) or np.any(phy >= num_logical):
        raise ValueError('ECO placement contains an out-of-range logical expert')
    phy = phy.astype(np.int64, copy=False)
    counts = np.bincount(phy, minlength=num_logical)
    if np.any(counts == 0) or np.any(counts > ECO_META_MAX_COPIES):
        raise ValueError('ECO placement needs 1..32 copies of each logical expert')
    slots_per_rank = num_physical // num_ranks
    single = (counts[phy] == 1).reshape(num_ranks, slots_per_rank)
    fixed = single.sum(axis=1, dtype=np.int32)

    copies = np.full((num_logical, ECO_META_MAX_COPIES), 0xffff, dtype=np.uint16)
    for expert in range(num_logical):
        slots = np.flatnonzero(phy == expert)
        ranks = slots // slots_per_rank
        passive = np.r_[False, ranks[1:] == ranks[:-1]]
        copies[expert, :slots.size] = slots | (passive.astype(np.int64) << 15)
    return copies.view(np.int32).reshape(-1), fixed


def build_eco_meta(phy2log, num_ranks: int, num_logical: int,
                   device: torch.device | str | None = None) -> torch.Tensor:
    """Pack a complete int32 EcoMeta from physical slots in rank-major order.

    Repeated copies on a rank are passive after the first copy. Use
    `eco_rebalance_place` to obtain fixed slots followed by replicas.
    """
    phy = np.asarray(phy2log)
    copies, fixed = _placement_tables(phy, num_ranks, num_logical)
    unit = eco_section(phy, num_ranks, num_logical)
    header = np.zeros(ECO_META_HEADER_WORDS, dtype=np.int32)
    header[:5] = (ECO_META_MAGIC, num_logical, phy.size, num_ranks, ECO_META_MAX_COPIES)
    header[14] = ECO_META_UNIT_FLAG
    prefix_words = header.size + copies.size + phy.size + fixed.size
    header[ECO_META_UNIT_OFFSET] = (prefix_words + 3) // 4 * 4
    padding = np.zeros(header[ECO_META_UNIT_OFFSET] - prefix_words, dtype=np.int32)
    words = np.concatenate((header, copies, phy.astype(np.int32), fixed, padding, unit))
    return torch.from_numpy(words).to(device=device)


def validate_eco_meta(meta: torch.Tensor, num_ranks: int, num_physical: int,
                      num_logical: int | None = None) -> int:
    """Validate the complete tensor against the workspace and return its logical expert count.

    A CUDA tensor is read back on the current stream. Validate a table before
    graph capture and keep it immutable while any captured graph can replay.
    """
    if (not isinstance(meta, torch.Tensor) or meta.dtype != torch.int32 or
            meta.ndim != 1 or not meta.is_contiguous() or meta.numel() < ECO_META_HEADER_WORDS):
        raise ValueError('EcoMeta must be a contiguous one-dimensional int32 tensor with a header')
    words = meta.detach().cpu().numpy()
    magic, logical, physical, ranks, max_copies = (int(value) for value in words[:5])
    if magic not in (ECO_META_MAGIC, ECO_META_LEGACY_MAGIC) or max_copies != ECO_META_MAX_COPIES:
        raise ValueError('invalid EcoMeta header or copy table format')
    if (physical != num_physical or ranks != num_ranks or
            (num_logical is not None and logical != num_logical)):
        raise ValueError('EcoMeta expert counts or ranks disagree with the workspace')
    validate_eco_geometry(logical, physical, ranks)

    copies_start = ECO_META_HEADER_WORDS
    phy_start = copies_start + logical * ECO_META_COPY_WORDS
    fixed_start = phy_start + physical
    prefix_end = fixed_start + ranks
    unit_start = int(words[ECO_META_UNIT_OFFSET])
    if unit_start < prefix_end or unit_start % 4 or unit_start >= words.size:
        raise ValueError('EcoMeta unit table offset is missing, misaligned, or outside the tensor')
    phy = words[phy_start:fixed_start]
    copies, fixed = _placement_tables(phy, ranks, logical)
    if not np.array_equal(words[copies_start:phy_start], copies):
        raise ValueError('EcoMeta copy table disagrees with phy2log')
    if not np.array_equal(words[fixed_start:prefix_end], fixed):
        raise ValueError('EcoMeta fixed slot counts disagree with phy2log')
    unit = eco_section(phy, ranks, logical)
    if not np.array_equal(words[unit_start:], unit):
        raise ValueError('EcoMeta planner table disagrees with phy2log or is incomplete')
    return logical


def build_eplb_metas(phy2log_layers: np.ndarray, num_logical: int,
                     device: torch.device) -> tuple[list[torch.Tensor], np.ndarray]:
    """Pack `phy2log` `[layers, P]` into compact `int32` `eplb_meta` tensors `[heads[E] | uint16_slots[P]]`
    consumed by Role-1 / Role-3 fused `log2phy` lookup."""
    p2l = np.asarray(phy2log_layers, dtype=np.int64)
    if p2l.ndim == 1:
        p2l = p2l[None, :]
    E, P = int(num_logical), int(p2l.shape[1])
    metas: list[torch.Tensor] = []
    for row in p2l:
        heads = np.empty(E, dtype=np.uint32)
        flat_slots = np.empty(P + (P & 1), dtype=np.uint16)
        flat_slots[-1] = 0
        cursor = 0
        for e in range(E):
            cps = np.nonzero(row == e)[0].astype(np.uint16)
            cnt = int(len(cps))
            if cnt <= 0:
                raise ValueError(f"logical expert {e} has 0 physical copies in phy2log")
            heads[e] = np.uint32(cursor | (cnt << 16))
            flat_slots[cursor:cursor + cnt] = cps
            cursor += cnt
        assert cursor == P, (cursor, P)
        words = np.concatenate([heads, flat_slots.view(np.uint32)]).view(np.int32)
        metas.append(torch.from_numpy(words.copy()).to(device=device, dtype=torch.int32).contiguous())
    return metas, p2l


def eco_rebalance_place(weights: np.ndarray, num_ranks: int, num_physical: int,
                        ranks_per_node: int = 4, *, lean_cap: bool = True) -> np.ndarray:
    """Deterministic two-phase LPT + co-placement-aware Gale-Ryser + intra-node affinity (`ro`) placement.

    When `lean_cap=True` (default), enforces the closed-form register-fast-path (`ECO_LEAN`) bound
    (`<= 32` or `<= 64` for `R <= 32` replicated experts and `<= 4` replica slots/rank whenever `P - E < 4 * R`);
    when `lean_cap=False` or `P - E >= 4 * R`, any resulting replica geometry runs via Universal CSR-Bitmask.
    """
    w = np.asarray(weights, dtype=np.float64).ravel()
    E = int(w.size)
    R = int(num_ranks)
    P = int(num_physical)
    if not 1 <= R <= 64 or E == 0 or P < E or P % R or P > E * min(R, ECO_META_MAX_COPIES):
        raise ValueError(f"invalid placement geometry: E={E}, P={P}, R={R}")
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError('expert loads must be finite and nonnegative')
    S = P // R
    extra = P - E
    if extra == 0:
        return np.arange(E, dtype=np.int64)
    # Closed-form `ECO_LEAN` invariant when `lean_cap=True` and `P - E < 4 * R`; unconstrained otherwise.
    k_lean_lim = 64 if R <= 32 else 32
    k_max = (min(k_lean_lim, 4 * R - extra) if extra < 4 * R else extra) if lean_cap else extra

    # Step 1: Cardinality-bounded greedy waterfill replication (`max w[e] / copies[e]`).
    copies = np.ones(E, dtype=np.int64)
    n_rep = 0
    max_cp = min(R, ECO_META_MAX_COPIES)
    for _ in range(extra):
        elig = (copies < max_cp) & ((copies > 1) | (n_rep < k_max))
        if not np.any(elig):
            elig = copies < max_cp
        e = int(np.argmax(np.where(elig, w / copies, -1.0)))
        n_rep += int(copies[e] == 1)
        copies[e] += 1

    # Step 2: Two-phase LPT base packing + Gale-Ryser residual-capacity replica assignment.
    tot_rep = int(copies[copies > 1].sum())
    rep_cap = np.full(R, tot_rep // R, dtype=np.int64)
    rep_cap[:tot_rep % R] += 1
    fix_cap = S - rep_cap

    rank_load = np.zeros(R, dtype=np.float64)
    fix_r: list[list[int]] = [[] for _ in range(R)]
    rep_r: list[list[int]] = [[] for _ in range(R)]
    for e in np.argsort(-w):
        if copies[e] == 1:
            r = min((r for r in range(R) if len(fix_r[r]) < fix_cap[r]),
                    key=lambda r: (rank_load[r], len(fix_r[r])))
            fix_r[r].append(int(e))
            rank_load[r] += w[e]

    # Co-placement overlap-aware Gale-Ryser assignment: preserves residual-capacity feasibility (`len - rep_cap`
    # primary key) while minimizing pairwise rank co-occurrence among hot replicated experts (expander dispersion).
    co = np.zeros((R, R), dtype=np.int64)
    for e in sorted(np.nonzero(copies > 1)[0].tolist(), key=lambda e: (-int(copies[e]), -w[e])):
        ke = int(copies[e])
        chosen: list[int] = []
        for _ in range(ke):
            r = min(
                (r for r in range(R) if len(rep_r[r]) < rep_cap[r] and r not in chosen),
                key=lambda r: (
                    len(rep_r[r]) - int(rep_cap[r]),
                    sum(int(co[r, u]) for u in chosen),
                    len(fix_r[r]),
                    rank_load[r],
                ),
            )
            chosen.append(r)
        for i_a in range(len(chosen)):
            for i_b in range(i_a + 1, len(chosen)):
                co[chosen[i_a], chosen[i_b]] += 1
                co[chosen[i_b], chosen[i_a]] += 1
        for r in chosen:
            rep_r[r].append(int(e))
            rank_load[r] += w[e] / ke

    # Step 3 (`ro`): Deterministic intra-node replica affinity grouping (invariance of per-rank expert sets).
    order = list(range(R))
    g = int(ranks_per_node)
    if g > 1 and R > g and R % g == 0 and tot_rep > 0:
        aff = np.zeros((R, R), dtype=np.float64)
        rep_w = np.zeros(R, dtype=np.float64)
        for e in np.nonzero(copies > 1)[0]:
            owners = [r for r in range(R) if int(e) in rep_r[r]]
            we = float(w[e]) / float(copies[e])
            for r in owners:
                rep_w[r] += we
            for i_a in range(len(owners)):
                for i_b in range(i_a + 1, len(owners)):
                    ra, rb = owners[i_a], owners[i_b]
                    aff[ra, rb] += we
                    aff[rb, ra] += we
        rem = set(range(R))
        order = []
        while rem:
            seed = max(rem, key=lambda r: (rep_w[r], -r))
            node = [seed]
            rem.remove(seed)
            while len(node) < g and rem:
                nxt = max(rem, key=lambda r: (sum(aff[r, u] for u in node), rep_w[r], -r))
                node.append(nxt)
                rem.remove(nxt)
            order.extend(node)

    return np.concatenate([np.array(fix_r[r] + rep_r[r], dtype=np.int64) for r in order])


def build_eco_tables(phy, num_ranks: int, num_logical: int) -> dict:
    """Analyze arbitrary `phy2log[P]` (`P >= E`, arbitrary slot order, passive same-rank copies, arbitrary `K_rep`)
    and return exact slot classifications, optional register-`ECO_LEAN` words, and Universal CSR-Bitmask words."""
    phy = np.asarray(phy, dtype=np.int64).ravel()
    P, R, E = int(phy.size), int(num_ranks), int(num_logical)
    if R <= 0 or P < E or P % R != 0:
        raise ValueError(f"invalid ECO placement geometry: E={E}, P={P}, R={R}")
    S = P // R
    em_w = (S + 31) // 32
    act: list[list[int]] = [[] for _ in range(E)]
    is_fixed = np.zeros(P, dtype=bool)
    is_active_rep = np.zeros(P, dtype=bool)
    n_passive = 0

    for e in range(E):
        slots = np.nonzero(phy == e)[0]
        if slots.size == 0:
            raise ValueError(f"logical expert {e} has 0 physical copies in phy2log")
        seen_ranks: set[int] = set()
        a: list[int] = []
        for s_raw in slots.tolist():
            s = int(s_raw)
            r = s // S
            if r not in seen_ranks:
                seen_ranks.add(r)
                a.append(s)
            else:
                n_passive += 1
        act[e] = a
        if len(a) == 1:
            is_fixed[a[0]] = True
        else:
            for s in a:
                is_active_rep[s] = True

    ecnt = np.array([len(act[e]) for e in range(E)], dtype=np.int64)
    n_fix = [int(is_fixed[r * S:(r + 1) * S].sum()) for r in range(R)]
    fixed_mask = np.zeros((R, em_w), dtype=np.uint32)
    rank_n_rep = np.zeros(R, dtype=np.uint32)
    rank_rep_pack = np.zeros((R, S), dtype=np.uint32)
    for r in range(R):
        rep_cnt = 0
        for loc in range(S):
            gs = r * S + loc
            if is_fixed[gs]:
                fixed_mask[r, loc >> 5] |= np.uint32(1 << (loc & 31))
            elif is_active_rep[gs]:
                rank_rep_pack[r, rep_cnt] = np.uint32((loc << 16) | int(phy[gs]))
                rep_cnt += 1
        rank_n_rep[r] = np.uint32(rep_cnt)

    rep_es_raw = sorted([e for e in range(E) if ecnt[e] >= 2], key=lambda e: (int(ecnt[e]), int(act[e][0])))
    k_lean_lim = 64 if R <= 32 else 32
    is_lean = (
        R <= 64 and S >= 4 and 0 < len(rep_es_raw) <= 32 and n_passive == 0 and
        all(all(bool(is_fixed[r * S + loc]) for loc in range(n_fix[r])) and (S - n_fix[r]) <= 4
            for r in range(R)) and
        all((s % S) >= S - 4 for e in rep_es_raw for s in act[e])
    )
    is_lean_ext = (
        R <= 64 and S >= 4 and 0 < len(rep_es_raw) <= k_lean_lim and n_passive == 0 and
        all(all(bool(is_fixed[r * S + loc]) for loc in range(n_fix[r])) and (S - n_fix[r]) <= 4
            for r in range(R)) and
        all((s % S) >= S - 4 for e in rep_es_raw for s in act[e])
    )

    rmask_py = {e: sum(1 << (s // S) for s in act[e]) for e in rep_es_raw}
    if len(rep_es_raw) <= 256:
        wave_w = 6 if (is_lean_ext and R <= 32) else 8
        rem_es = list(rep_es_raw)
        rep_es: list[int] = []
        while rem_es:
            used_m = 0
            for _ in range(min(wave_w, len(rem_es))):
                min_c = min(int(ecnt[e]) for e in rem_es)
                cands = [e for e in rem_es if int(ecnt[e]) <= min_c + 1]
                best_e = min(cands, key=lambda e: (
                    (rmask_py[e] & used_m).bit_count(),
                    int(ecnt[e]),
                    int(act[e][0]),
                ))
                rem_es.remove(best_e)
                rep_es.append(best_e)
                used_m |= rmask_py[best_e]
    else:
        rep_es = rep_es_raw

    K_rep = len(rep_es)
    lean_words_len = 128 if R <= 32 else 224
    lean_words = np.zeros(lean_words_len, dtype=np.uint32)
    if is_lean:
        r_slots = 32 if R <= 32 else 64
        lean_e = np.zeros(32, dtype=np.uint32)
        lean_tail = np.full((r_slots, 4), 0xFF, dtype=np.uint32)
        lean_rdeg = np.zeros(r_slots, dtype=np.uint32)
        lean_rmask = np.zeros(32 if R <= 32 else 64, dtype=np.uint32)
        for i, e in enumerate(rep_es):
            lean_e[i] = np.uint32(e)
            rm = rmask_py[e]
            for s in act[e]:
                r, loc = s // S, s % S
                lean_tail[r, loc - (S - 4)] = np.uint32(i)
                lean_rdeg[r] += 1
            if R <= 32:
                lean_rmask[i] = np.uint32(rm & 0xFFFFFFFF)
            else:
                lean_rmask[2 * i] = np.uint32(rm & 0xFFFFFFFF)
                lean_rmask[2 * i + 1] = np.uint32((rm >> 32) & 0xFFFFFFFF)
        lean_tail_pk = (lean_tail[:, 0] | (lean_tail[:, 1] << 8) |
                        (lean_tail[:, 2] << 16) | (lean_tail[:, 3] << 24)).astype(np.uint32)
        lean_words = np.concatenate([lean_e, lean_rmask, lean_tail_pk, lean_rdeg])

    lean_k64_words = np.zeros(192, dtype=np.uint32)
    if is_lean_ext and R <= 32:
        k64_e = np.zeros(64, dtype=np.uint32)
        k64_tail = np.full((32, 4), 0xFF, dtype=np.uint32)
        k64_rdeg = np.zeros(32, dtype=np.uint32)
        k64_rmask = np.zeros(64, dtype=np.uint32)
        for i, e in enumerate(rep_es):
            k64_e[i] = np.uint32(e)
            rm = rmask_py[e]
            k64_rmask[i] = np.uint32(rm & 0xFFFFFFFF)
            for s in act[e]:
                r, loc = s // S, s % S
                k64_tail[r, loc - (S - 4)] = np.uint32(i)
                k64_rdeg[r] += 1
        k64_tail_pk = (k64_tail[:, 0] | (k64_tail[:, 1] << 8) |
                       (k64_tail[:, 2] << 16) | (k64_tail[:, 3] << 24)).astype(np.uint32)
        lean_k64_words = np.concatenate([k64_e, k64_rmask, k64_tail_pk, k64_rdeg])

    max_g = P - E if P > E else 0
    max_k = min(max_g, E) if max_g > 0 else 1
    max_u = min(2 * max_g, P) if max_g > 0 else 1
    ew = (((max_k + 1) // 2) + 3) & ~3
    eoffw = (((max_k + 2) // 2) + 3) & ~3
    rmw = ((max_k * (1 if R <= 32 else 2)) + 3) & ~3
    egidw = (max_u + 3) & ~3
    roffw = (((R + 2) // 2) + 3) & ~3
    rlistw = (max_u + 3) & ~3

    u_e = np.zeros(2 * ew, dtype=np.uint16)
    u_eoff = np.zeros(2 * eoffw, dtype=np.uint16)
    u_rmask = np.zeros(rmw, dtype=np.uint32)
    u_egid32 = np.zeros(egidw, dtype=np.uint32)
    u_roff = np.zeros(2 * roffw, dtype=np.uint16)
    u_rlist = np.zeros(rlistw, dtype=np.uint32)

    rank_buckets: list[list[tuple[int, int, int]]] = [[] for _ in range(R)]
    u_cur = 0
    for i, e in enumerate(rep_es):
        u_e[i] = np.uint16(e)
        u_eoff[i] = np.uint16(u_cur)
        rm = rmask_py[e]
        if R <= 32:
            u_rmask[i] = np.uint32(rm & 0xFFFFFFFF)
        else:
            u_rmask[2 * i] = np.uint32(rm & 0xFFFFFFFF)
            u_rmask[2 * i + 1] = np.uint32((rm >> 32) & 0xFFFFFFFF)
        for s in act[e]:
            r = s // S
            u_egid32[u_cur] = np.uint32((i << 16) | s)
            rank_buckets[r].append((s, u_cur, i))
            u_cur += 1
    u_eoff[K_rep] = np.uint16(u_cur)
    U_rep = u_cur

    r_cur = 0
    for r in range(R):
        u_roff[r] = np.uint16(r_cur)
        for _s, u_idx, i_idx in sorted(rank_buckets[r]):
            u_rlist[r_cur] = np.uint32((u_idx << 16) | i_idx)
            r_cur += 1
    u_roff[R] = np.uint16(r_cur)
    assert r_cur == U_rep, (r_cur, U_rep)

    csr_words = np.concatenate([
        u_e.view(np.uint32),
        u_eoff.view(np.uint32),
        u_rmask,
        u_egid32,
        u_roff.view(np.uint32),
        u_rlist,
    ])
    return dict(
        act=act,
        is_fixed=is_fixed,
        is_active_rep=is_active_rep,
        n_fix=tuple(n_fix),
        fixed_mask=fixed_mask,
        rank_n_rep=rank_n_rep,
        rank_rep_pack=rank_rep_pack,
        is_lean=is_lean,
        is_lean_ext=is_lean_ext,
        K_rep=K_rep,
        U_rep=U_rep,
        lean_words=lean_words.view(np.int32),
        lean_k64_words=lean_k64_words.view(np.int32),
        csr_words=csr_words.view(np.int32),
    )


def eco_section(phy, num_ranks: int, num_logical: int) -> np.ndarray:
    """Compact static ECO planner section (`int32` words appended to `EcoMeta`), supporting arbitrary
    replica counts, per-rank slot distributions, passive copies, and intra-rank slot orderings."""
    t = build_eco_tables(phy, num_ranks, num_logical)
    K_rep, U_rep = int(t['K_rep']), int(t['U_rep'])
    lean_words = t['lean_words'].view(np.uint32)
    csr_words = t['csr_words'].view(np.uint32)
    hdr = np.array([
        np.uint32(K_rep),
        np.uint32(U_rep),
        np.uint32(len(csr_words)),
        np.uint32((4 | (K_rep << 16)) if t['is_lean'] else 0),
    ], dtype=np.uint32)
    words = np.concatenate([hdr, lean_words, csr_words])
    return words.view(np.int32)
