"""Compare fused FP8 shared experts in NVFP4 GC and NVFP4 Mega MoE."""

from unittest.mock import patch
from weakref import ref

import torch
import torch.distributed as dist

if __package__:
    from .test_nvfp4_gc_moe import _stage_shared, capture, main
else:
    from test_nvfp4_gc_moe import _stage_shared, capture, main

import gc_moe
from gc_moe.jit_kernels.impls import sm100_nvfp4_nvfp4_gc_moe as jit
from gc_moe.runtime import nvfp4_gc_moe as runtime


def check_shared_intermediate_128(device):
    """Check 4D routed W2, shared scale layouts and prepared weight lifetimes across replay."""
    h, i, tokens = 256, 128, 3
    world = dist.get_world_size()
    buf = gc_moe.get_symm_buffer_for_gc_moe_nvfp4(dist.group.WORLD, world, tokens, 1, h, i, 1)
    owner = runtime.get_context(num_ranks=world)
    try:
        def routed(rows, k, gsf_shape):
            return (torch.zeros(1, rows, k // 2, dtype=torch.int8, device=device),
                    torch.full((1, rows, k // 64), 0x38383838, dtype=torch.int32, device=device),
                    torch.ones(gsf_shape, device=device))

        idx = torch.arange(i, device=device)
        rows = torch.arange(h, device=device)
        rank = dist.get_rank()
        peer = (rank + 1) % world
        gate_up = routed(2 * i, h, (1, 2))
        down_proj = routed(h, i, (1,))
        # Each gate sums 24 inputs. Alternate K16 groups produce 24*x or
        # 48*x. With up=0 the OAI SwiGLU preserves these values in FP32.
        double_gate = (idx // 16) % 2 == 1
        gate_up[0][0, :i, :12] = torch.where(double_gate, 0x44, 0x22).to(torch.int8)[:, None]
        # Each W2 row selects one E2M1 nibble. The two output halves have
        # opposite signs, and the expert's global scale identifies its rank.
        cols = rows % i
        codes = torch.where(rows < i, 2, 10)
        down_proj[0][0, rows, cols // 2] = (codes << (4 * (cols % 2))).to(torch.int8)
        down_proj[2].fill_(rank + 1)
        routed_w = gc_moe.transform_weights_for_gc_moe_nvfp4(gate_up, down_proj)
        assert routed_w[1][0].shape == (1, i // 128, h, 64)
        w1 = torch.zeros(2 * i, h, device=device)
        w1[idx, idx], w1[i + idx, idx] = 32, 1
        w2 = torch.zeros(h, i, device=device)
        w2[rows, rows % i] = 1
        w1, w2 = w1.to(torch.float8_e4m3fn), w2.to(torch.float8_e4m3fn)
        x = torch.tensor([1, 2, 1], device=device).view(tokens, 1)
        buf.x[:tokens].fill_(0x22)  # Two E2M1 ones per packed byte.
        buf.x_sf[:tokens].fill_(0x38383838)  # Four E4M3 ones.
        buf.x_gsf[:tokens].copy_(x.flatten())
        buf.topk_weights[:tokens].fill_(1)
        buf.topk_idx[:tokens].fill_(-1)
        routed_expected = (x * torch.where(double_gate[cols], 48, 24)
                           * torch.where(rows < i, 1, -1) * (peer + 1))
        _, shared_m = gc_moe.get_block_m_for_gc_moe_nvfp4(
            world, buf.num_experts, buf.num_max_tokens_per_rank, tokens, buf.num_topk,
            intermediate_hidden=buf.intermediate_hidden, num_shared_experts=buf.num_shared_experts)
        _stage_shared(buf, x.expand(tokens, h).to(torch.float8_e4m3fn),
                      torch.full((tokens, h // 128), 0x7f7f7f7f, device=device, dtype=torch.int32), shared_m)
        scale_refs = []
        for recipe in ((1, 1, 32), (1, 128, 128)):
            if recipe[2] == 128:
                producer = torch.cuda.Stream(device=device)
                with torch.cuda.stream(producer):
                    sf1 = torch.tensor([[127, 0, 127, 0], [126, 0, 126, 0]], device=device, dtype=torch.uint8)[:, ::2]
                    sf2 = torch.tensor([[126, 0], [127, 0]], device=device, dtype=torch.uint8)[:, :1]
                torch.cuda.current_stream(device).wait_stream(producer)
                down = torch.where(rows < i, 0.5, 1.0)
            else:
                sf1 = torch.full((2 * i, h // 128), 0x7f7f7f7f, device=device, dtype=torch.int32)
                sf1[i:].fill_(0x7e7e7e7e)
                down = torch.where(rows % 3 == 0, 0.5, 1.0)
                sf2 = torch.where(rows % 3 == 0, 0x7e7e7e7e, 0x7f7f7f7f).to(torch.int32).view(h, 1)
            if recipe[2] == 32:
                shared_w = gc_moe.transform_weights_for_gc_moe_nvfp4((w1, sf1), (w2, sf2))
                assert shared_w[1][1].stride() == (1, h)
            else:
                assert not sf1.is_contiguous() and not sf2.is_contiguous()
                recorded = set()
                record_stream = torch.Tensor.record_stream

                def track_stream(tensor, stream):
                    if stream == torch.cuda.current_stream(device):
                        recorded.add(id(tensor))
                    return record_stream(tensor, stream)

                with patch.object(torch.Tensor, 'record_stream', track_stream):
                    shared_w = gc_moe.transform_weights_for_gc_moe_nvfp4(
                        (w1, sf1), (w2, sf2), 'swiglu_oai')
                assert {id(sf1), id(sf2)} <= recorded
                del sf1, sf2
                assert shared_w[1][1].numel() == 2
            expected = (32 * x * (1 + 0.5 * x) * down).to(torch.bfloat16)

            payload, scale, global_scale = routed_w[0]
            if recipe[2] == 32:
                # With one K256 pair the bytes are also in legacy 5D tile order.
                payload = payload.view(1, 2 * i // 128, h // 128, 64, 128)
            payload = payload.as_strided(payload.shape, (1, *payload.stride()[1:]))
            weights = ((payload, scale, global_scale.clone()), routed_w[1])
            scale_refs.append(ref(weights[0][2]))

            def launch(y):
                gc_moe.nvfp4_nvfp4_gc_moe(y, *weights, buf, *shared_w,
                                          activation='swiglu_oai', shared_recipe=recipe)

            eager_output = torch.empty_like(expected)
            graph_output = torch.empty_like(expected)
            if recipe[2] == 32:
                with patch.object(owner, 'launch', wraps=owner.launch) as run:
                    launch(eager_output[:0])
                binaries, _ = run.call_args.args
                assert [binary.role for binary in binaries] == [1, 2, 3]
            launch(eager_output)
            with patch.object(jit, '_compiler_identity', side_effect=AssertionError('unexpected warm JIT lookup')):
                # A fresh output address misses the child cache with the JIT prepared.
                graph_count = len(owner.graphs)
                graph = capture(lambda: launch(graph_output))
                assert len(owner.graphs) == graph_count + 1
                graph_output.zero_()
                graph.replay()
                torch.testing.assert_close(eager_output, expected, rtol=0, atol=0)
                torch.testing.assert_close(graph_output, expected, rtol=0, atol=0)
                buf.topk_idx[:tokens].fill_(peer)
                fused_expected = (expected.float() + routed_expected).to(torch.bfloat16)
                launch(eager_output)
                del weights
                assert scale_refs[-1]() is not None
                graph_output.fill_(float('nan'))
                graph.replay()
                torch.testing.assert_close(eager_output, fused_expected, rtol=0, atol=0)
                torch.testing.assert_close(graph_output, fused_expected, rtol=0, atol=0)
                buf.topk_idx[:tokens].fill_(-1)
                del graph
    finally:
        torch.cuda.synchronize(device)
        buf.destroy()
    assert all(scale() is None for scale in scale_refs)


if __name__ == '__main__':
    main(shared=True, shared_boundary_check=check_shared_intermediate_128)
