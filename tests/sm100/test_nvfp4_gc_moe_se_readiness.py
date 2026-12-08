"""Eight-rank GLM-5.2 NVFP4 fused shared-expert readiness regression.

Run with torchrun --standalone --nproc-per-node=8 tests/sm100/test_nvfp4_gc_moe_se_readiness.py.
The shared expert uses K32 activation scales and 128x128 weight scales.
"""

if __package__:
    from .test_nvfp4_gc_moe_readiness import main
else:
    from test_nvfp4_gc_moe_readiness import main


if __name__ == '__main__':
    main(shared=True)
