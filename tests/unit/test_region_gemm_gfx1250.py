# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""One gfx1250 wave computes a 16 x 16 tile of A @ B.T in two BF16 WMMA steps."""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from tests.unit.region_support import compile_alone, needs_region_modes, only_report

torch = pytest.importorskip("torch")
pytestmark = [pytest.mark.rocm_lower, needs_region_modes]


def _build(mode):
    @flyc.kernel(known_block_size=[32, 1, 1])
    def gemm(a: fx.Tensor, b: fx.Tensor, c: fx.Tensor):
        lane = fx.thread_idx.x
        row, half = lane % 16, lane // 16
        lds = fx.SharedAllocator()

        def stage(src):
            # One 16 x 64 BF16 tile per operand. Keep the single K tile as the rest mode.
            ptr = fx.recast_iter(fx.BFloat16, lds.allocate(16 * 64 * 2, alignment=16).peek().ptr)
            layout = fx.make_layout((16, 64), (64, 1))
            g = fx.make_view(fx.get_iter(src), layout)
            atom, coord = fx.rocdl.cdna5.make_tiled_tdm_atom(fx.rocdl.TensorLoad(), g, layout, (16, 64), num_warps=1)
            block = fx.zipped_divide(coord, (16, 64))[None, (0, None)]
            s = fx.make_view(ptr, fx.make_layout(((16, 64), 1), ((64, 1), 1024)))
            dst, source = fx.rocdl.cdna5.tdm_partition(atom, 0, fx.make_layout(1, 1), s, block)
            fx.copy(atom, source[None, 0], dst[None, 0])
            return ptr

        sa, sb = stage(a), stage(b)
        fx.rocdl.s_wait_tensorcnt(0)
        fx.barrier()

        def fragment(ptr, k):
            # Each half-wave takes eight BF16s from each half of a 32-element row segment.
            p = ptr + (row * 64 + k + half * 8)
            chunk = fx.Vector.make_type(8, fx.BFloat16)
            lo = fx.ptr_load(p, result_type=chunk)
            hi = fx.ptr_load(p + 16, result_type=chunk)
            frag = fx.make_rmem_tensor(16, fx.BFloat16)
            frag.store(lo.shuffle(hi, list(range(16))))
            return frag

        mma = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        acc = fx.make_rmem_tensor(8, fx.Float32)
        acc.store(fx.full(8, 0.0, fx.Float32))
        with fx.region("k_loop", mode=mode):
            for step in fx.range_constexpr(2):
                lhs = fragment(sa, step * 32)
                rhs = fragment(sb, step * 32)
                fx.rocdl.s_wait_dscnt(0)
                # B first gives each lane eight consecutive output columns.
                fx.gemm(mma, acc, rhs, lhs, acc)
        fx.ptr_store(acc.load().to(fx.BFloat16), fx.get_iter(c) + (row * 16 + half * 8))

    @flyc.jit
    def launch(a: fx.Tensor, b: fx.Tensor, c: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        gemm(a, b, c).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    return launch


def _check_order(compiled):
    report = only_report(compiled)
    assert report["arch"] == "gfx1250" and report["status"] == "ok"
    (region,) = report["regions"]
    assert (region["name"], region["mode"], region["status"]) == ("k_loop", "manual", "ok")
    assert region["order"]["result"] == "ok"
    # Waits are placed between numbered instructions in the report.
    ops = [i for i in region["listing"] if i["asm"].startswith(("ds_load", "v_wmma"))]
    assert [i["asm"].split()[0] for i in ops] == (["ds_load_b128"] * 4 + ["v_wmma_f32_16x16x32_bf16"]) * 2
    waits = [
        (i["after_pos"], int(i["asm"].split()[1], 0))
        for i in region["added_lines"]
        if i.get("origin") == "author" and i["asm"].startswith("s_wait_dscnt ")
    ]
    assert waits == [(ops[3]["pos"], 0), (ops[8]["pos"], 0)]


@pytest.mark.l1b_target_dialect
def test_manual_gemm_instruction_order(monkeypatch, tmp_path):
    compile_alone(monkeypatch, tmp_path, arch="gfx1250")
    a, b, c = [torch.empty(16, k, dtype=torch.bfloat16) for k in (64, 64, 16)]
    _check_order(flyc.compile(_build("manual"), a, b, c, compile_only=True))


@pytest.mark.l2_device
def test_manual_gemm_matches_auto_and_reference(monkeypatch, tmp_path):
    device = torch.cuda.get_device_properties(torch.cuda.current_device()) if torch.cuda.is_available() else None
    if getattr(device, "gcnArchName", "").split(":")[0] != "gfx1250":
        pytest.skip("requires a gfx1250 device")
    compile_alone(monkeypatch, tmp_path, arch="gfx1250")
    # Small integers keep products and sums exact in FP32. Round once to the output type.
    rng = torch.Generator().manual_seed(1250)
    a, b = [torch.randint(-4, 5, (16, 64), generator=rng).bfloat16() for _ in range(2)]
    expected = (a.float() @ b.float().T).bfloat16()
    a, b = a.cuda(), b.cuda()
    for mode in ("auto", "manual"):
        c = torch.full_like(expected, float("nan"), device="cuda")
        compiled = flyc.compile(_build(mode), a, b, c, torch.cuda.current_stream())
        if mode == "manual":
            _check_order(compiled)
        else:
            (region,) = only_report(compiled)["regions"]
            assert region["mode"] == "auto"
        torch.testing.assert_close(c.cpu(), expected, rtol=0, atol=0)
