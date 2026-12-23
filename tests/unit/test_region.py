# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``fx.region``: a span of a kernel with its own mode, checked after code generation.

Compile-only (host tensors are compile placeholders), so no device is needed.
Every test that depends on the region checker first shows the check failing.
"""

import importlib
import importlib.util
import json
import os
import threading
import warnings
from pathlib import Path

import pytest

import flydsl
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir._mlir_libs import _mlirDialectsFly
from flydsl.compiler import jit_function
from flydsl.experimental import register_allocation as reg
from flydsl.runtime.device import get_rocm_arch
from tests.unit.region_support import compile_alone, compile_pointers, mnemonics, needs_region_modes, only_report

torch = pytest.importorskip("torch")
# ``flydsl.expr.region`` the attribute is the context manager; this is its module.
region_mod = importlib.import_module("flydsl.expr.region")


pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower, needs_region_modes]

REPO_ROOT = Path(__file__).resolve().parents[2]
_ROWS, _COLS = 16, 64
#: What the kernel below is traced with; a test sets it before compiling.
_CFG = {}
#: For a test that is not about one architecture: it compiles for wave64 CDNA and for wave32 gfx1250.
_ON_BOTH = pytest.mark.parametrize("arch", ["gfx942", "gfx1250"])
#: The 128-bit load and the author's wait of ``_kernel``, as each architecture spells them.
_LOAD = {"gfx942": "global_load_dwordx4", "gfx1250": "global_load_b128"}
_WAIT = {"gfx942": "s_waitcnt vmcnt(0) lgkmcnt(0)", "gfx1250": "s_wait_loadcnt 0x0"}


# Plain helpers: Python decides at trace time which variant is traced.
def _wait_for_loads():
    if get_rocm_arch() == "gfx1250":  # it has no s_waitcnt
        fx.rocdl.s_wait_loadcnt(0)
    else:
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)


def _sum(rC, rA):
    rC.store(rC.load() + rA.load())


@flyc.kernel
def _kernel(A: fx.Tensor, C: fx.Tensor, tiled_copy: fx.TiledCopy, n: fx.Int32):
    tid = fx.thread_idx.x
    bid_x, bid_y = fx.block_idx.x, fx.block_idx.y
    tile_mn = tiled_copy.tile_mn

    gA = fx.flat_divide(A, tile_mn)[None, None, bid_x, bid_y]
    gC = fx.flat_divide(C, tile_mn)[None, None, bid_x, bid_y]
    thr_copy = tiled_copy.get_slice(tid)
    thr_gA = thr_copy.partition_S(gA)
    thr_gC = thr_copy.partition_D(gC)
    rA = fx.make_fragment_like(thr_gA)
    rC = fx.make_fragment_like(thr_gC)
    copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)

    plan = _CFG.get("plan", {})
    if "place" in plan:
        reg.register_place(rA, reg.rocdl.VGPR32, start_idx=plan["place"])

    def accumulate():
        fx.copy(copy_atom, thr_gA, rA)  # loop-invariant
        if _CFG.get("variant") == "wait_after_load":
            _wait_for_loads()
        _sum(rC, rA)

    def in_region():
        with fx.region("body", **_CFG.get("region", {})):
            accumulate()
            if _CFG.get("variant") == "nested":
                with fx.region("inner"):
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
            if _CFG.get("variant") == "hint":
                fx.rocdl.sched_mfma(1)

    def loop():
        for _ in range(n):
            if _CFG.get("variant") == "no_region":
                accumulate()
            else:
                in_region()

    rC.fill(0)
    loop()
    fx.copy(copy_atom, rC, thr_gC)


@flyc.jit
def _launch(A: fx.Tensor, C: fx.Tensor, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
    tiled_copy = fx.make_tiled_copy_tv(
        copy_atom,
        fx.make_ordered_layout((4, 16), order=(1, 0)),
        fx.make_ordered_layout((1, 4), order=(0, 1)),
    )
    tile_m, tile_n = tiled_copy.tile_mn.unpack()
    _kernel(A, C, tiled_copy, n).launch(grid=(_ROWS // tile_m, _COLS // tile_n, 1), block=(4 * 16, 1, 1), stream=stream)


@pytest.fixture
def arch():
    """The architecture a test compiles for, unless it is marked ``_ON_BOTH``."""
    return "gfx942"


@pytest.fixture
def compile_region(monkeypatch, tmp_path, arch):
    """compile(region=..., variant=..., hints=...) -> the compiled function.

    ``.counter["n"]`` counts real compiles.
    """
    compile_alone(monkeypatch, tmp_path, arch=arch, also=("FLYDSL_DUMP_IR", "COMPILE_ONLY"))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    # The file that declares the region, as a message names it: not this test file.
    monkeypatch.setattr(region_mod, "_user_file", lambda f=region_mod._user_file: (str(tmp_path / "kernel.py"), f()[1]))

    real = jit_function.MlirCompiler.compile.__func__
    counter = {"n": 0}

    def counting(cls, *args, **kwargs):
        counter["n"] += 1
        return real(cls, *args, **kwargs)

    monkeypatch.setattr(jit_function.MlirCompiler, "compile", classmethod(counting))

    def compile(region=None, variant=None, hints=None, plan=None):
        _CFG.clear()
        _CFG.update(region=region or {}, variant=variant, plan=plan or {})
        _launch._mem_cache.clear()  # only the disk cache may answer
        a, c = torch.zeros(_ROWS, _COLS), torch.zeros(_ROWS, _COLS)
        try:
            return (flyc.compile[hints] if hints else flyc.compile)(_launch, a, c, 5)
        finally:
            _launch.compile_hints = {}

    compile.counter = counter
    compile.cache = tmp_path / "cache"
    return compile


# ──────────────────────────────────────────────────────────────
# Modes and their overrides
# ──────────────────────────────────────────────────────────────


def test_mode_overrides_resolve_in_order(monkeypatch):
    monkeypatch.delenv("FLYDSL_REGION_MODE", raising=False)
    assert region_mod.resolve_modes({}) == {}
    assert region_mod.resolve_modes({"region_mode": "manual"}) == {"*": "manual"}
    # The hint has the grammar of the variable: the kernel default, and single regions by name.
    hints = {"region_mode": "*=auto,mma=manual"}
    assert region_mod.resolve_modes(hints) == {"*": "auto", "mma": "manual"}
    assert region_mod.resolve_modes({"region_mode": "mma=manual"}) == {"mma": "manual"}
    # The environment wins over the hint, name by name; a bare mode is the kernel's.
    monkeypatch.setenv("FLYDSL_REGION_MODE", "mma=auto,epi=manual")
    assert region_mod.resolve_modes(hints) == {"*": "auto", "mma": "auto", "epi": "manual"}
    monkeypatch.setenv("FLYDSL_REGION_MODE", "manual")
    assert region_mod.kernel_mode({}) == "manual" and region_mod.kernel_mode(hints) == "manual"
    monkeypatch.setenv("FLYDSL_REGION_MODE", "mma=fast")
    with pytest.raises(ValueError, match="FLYDSL_REGION_MODE: the mode of region 'mma'"):
        region_mod.resolve_modes({})
    monkeypatch.setenv("FLYDSL_REGION_MODE", "mma")
    with pytest.raises(ValueError, match='a kernel\'s mode must be "auto" or "manual"'):
        region_mod.resolve_modes({})
    monkeypatch.delenv("FLYDSL_REGION_MODE")
    with pytest.raises(TypeError, match="the region_mode hint: expected a string"):
        region_mod.resolve_modes({"region_mode": {"mma": "manual"}})


@_ON_BOTH
def test_manual_region_is_checked_and_an_auto_region_is_only_named(compile_region):
    auto = compile_region()
    manual = compile_region(region={"mode": "manual"})
    assert compile_region.counter["n"] == 2

    report = only_report(manual)
    assert report["kernel_mode"] == "auto" and report["status"] == "ok" and report["tagged"]
    (body,) = report["regions"]
    assert (body["name"], body["mode"], body["status"], body["order"]["result"]) == ("body", "manual", "ok", "ok")
    # What is written in the region is emitted in it, the loop-invariant load included.
    assert mnemonics(body)[0].startswith("global_load") and "v_pk_add_f32" in mnemonics(body)
    assert report["fenced_loops"]

    auto_report = only_report(auto)
    (auto_body,) = auto_report["regions"]
    assert (auto_body["name"], auto_body["mode"], auto_body["order"]["result"]) == ("body", "auto", "unchecked")
    assert not auto_report["fenced_loops"]
    # A kernel without a region, in the default mode, has no report at all.
    assert compile_region(variant="no_region").region_reports() == {}


def _loop_block(report: dict) -> dict:
    """The block of a manual kernel's report that holds the accumulation."""
    (block,) = [r for r in report["regions"] if "v_pk_add_f32" in mnemonics(r)]
    return block


@_ON_BOTH
def test_an_instruction_moved_out_of_its_loop_is_reported(compile_region, monkeypatch, arch):
    """A pass that has no hook to ask is not fenced: what it moves is detected.

    Partial redundancy elimination does the loop-invariant load once, before
    the loop. In manual-mode code that is an error that names the load; the
    author writes it before the loop.
    """
    monkeypatch.setenv("FLYDSL_REGION_MODE", "manual")
    moved = rf"moved: '{_LOAD[arch]} .*' in bb\.\d+ \(load\.as1\) was written inside a loop and is outside it"
    with pytest.raises(flydsl.RegionError, match=moved):
        compile_region(variant="no_region")
    assert not list(compile_region.cache.rglob("*.pkl"))

    # With the load in a region of its own the markers keep it in place, and the report says so.
    report = only_report(compile_region())
    assert report["status"] == "ok" and report["kernel_mode"] == "manual"
    assert any(m.startswith("global_load") for m in mnemonics(_loop_block(report)))

    # In the default mode the compiler may move it: nothing is reported.
    monkeypatch.delenv("FLYDSL_REGION_MODE")
    assert compile_region(variant="no_region").region_reports() == {}


@_ON_BOTH
def test_a_wait_in_a_manual_region_is_in_the_report_with_who_wrote_it(compile_region, arch):
    # The sum uses the load right after it, so the compiler has to wait for the load.
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        # The wait is added and reported, and nothing warns.
        (body,) = only_report(compile_region(region={"mode": "manual"}))["regions"]
        assert body["status"] == "ok" and [p["origin"] for p in body["added_lines"]] == ["compiler"]
        assert body["added"]["waits"] == 1

        # The author writes the wait: it is the author's, the compiler adds none, and nothing warns.
        (body,) = only_report(compile_region(region={"mode": "manual"}, variant="wait_after_load"))["regions"]
    assert [(p["asm"], p["origin"]) for p in body["added_lines"]] == [(_WAIT[arch], "author")]
    assert body["status"] == "ok" and body["added"]["waits"] == 0


def test_override_switches_the_region_without_a_stale_cache_hit(compile_region, monkeypatch):
    auto = compile_region().binaries()
    manual = compile_region(region={"mode": "manual"}).binaries()
    assert compile_region.counter["n"] == 2

    # Same source as `auto`; the environment makes the region manual: the manual binary, from the cache.
    monkeypatch.setenv("FLYDSL_REGION_MODE", "body=manual")
    assert compile_region().binaries() == manual
    assert compile_region.counter["n"] == 2
    # The hint does the same, and the environment wins over the source.
    monkeypatch.delenv("FLYDSL_REGION_MODE")
    assert compile_region(hints={"region_mode": "body=manual"}).binaries() == manual
    monkeypatch.setenv("FLYDSL_REGION_MODE", "body=auto")
    assert compile_region(region={"mode": "manual"}).binaries() == auto
    assert compile_region.counter["n"] == 2

    # Kernel level: another binary, compiled, with every block reported.
    monkeypatch.setenv("FLYDSL_REGION_MODE", "manual")
    kernel_level = compile_region()
    assert compile_region.counter["n"] == 3
    report = only_report(kernel_level)
    assert report["kernel_mode"] == "manual"
    assert {r["mode"] for r in report["regions"]} == {"manual"}
    assert len(list(compile_region.cache.rglob("*.pkl"))) == 3


@pytest.mark.parametrize(
    "region, variant, env, message",
    [
        ({"mode": "manual"}, "nested", None, '"inner" is "auto" inside the "manual" region "body"'),
    ],
)
def test_restrictions_are_trace_time_errors(compile_region, monkeypatch, region, variant, env, message):
    if env:
        monkeypatch.setenv("FLYDSL_REGION_MODE", env)
    with pytest.raises(ValueError, match=message):
        compile_region(region=region, variant=variant)
    assert compile_region.counter["n"] == 0
    # The failed trace leaves no region open: the next kernel traces normally.
    monkeypatch.delenv("FLYDSL_REGION_MODE", raising=False)
    compile_region()


def test_a_scheduling_hint_is_allowed_in_an_auto_region(compile_region):
    compile_region(variant="hint")


# ──────────────────────────────────────────────────────────────
# Branches, loops and regions inside a region
# ──────────────────────────────────────────────────────────────


def _parts(report: dict, name: str) -> dict:
    """The parts of the region called ``name``, by part name."""
    return {r.get("part", "0"): r for r in report["regions"] if r.get("name") == name}


def test_regions_nest_and_the_inner_one_overrides(compile_region):
    # An auto region inside an auto region; the inner one is reported on its own, with its parent.
    report = only_report(compile_region(variant="nested"))
    (inner,) = _parts(report, "inner").values()
    outer = _parts(report, "body")
    assert inner["parent"] == next(iter(outer.values()))["id"] and inner["mode"] == "auto"
    assert list(outer) == ["0", "0+1"], "the outer region is the stretches before and after the inner one"
    assert [(p["asm"], p["origin"]) for p in inner["added_lines"]] == [("s_waitcnt vmcnt(0) lgkmcnt(0)", "author")]
    # A manual region inside an auto one: the override of one region by name.
    report = only_report(compile_region(variant="nested", hints={"region_mode": "inner=manual"}))
    assert {r["mode"] for r in _parts(report, "inner").values()} == {"manual"}
    assert {r["mode"] for r in _parts(report, "body").values()} == {"auto"}


def test_a_barrier_in_a_manual_region_of_a_one_wave_group_is_kept_on_gfx1250(monkeypatch, tmp_path):
    compile_alone(monkeypatch, tmp_path, arch="gfx1250")

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        with fx.region("hot", mode="manual"):
            x = A[tid]
            fx.rocdl.s_barrier()
            C[tid] = x

    report = only_report(compile_pointers(kernel, threads=32))
    assert report["status"] == "ok"
    (hot,) = report["regions"]
    assert mnemonics(hot) == ["global_load_b32", "s_barrier_signal", "s_barrier_wait", "global_store_b32"]


# ──────────────────────────────────────────────────────────────
# The report is the proof that the checked path ran
# ──────────────────────────────────────────────────────────────


def test_a_cached_artifact_without_reports_is_rebuilt():
    kernels = {"k": {"mode": "auto", "spec": "", "regions": [{"id": 1}]}}
    assert jit_function._accept_cached_region_reports(None, kernels) is False
    assert jit_function._accept_cached_region_reports({"other": {}}, kernels) is False


@_ON_BOTH
def test_a_placed_fragment_is_loaded_into_its_registers_in_a_manual_region(compile_region, arch):
    report = only_report(compile_region(region={"mode": "manual"}, plan={"place": 40}))
    assert report["status"] == "ok"
    # The load goes into the placed registers.
    (body,) = report["regions"]
    assert body["listing"][0]["asm"].startswith(f"{_LOAD[arch]} v[40:43]")


@flyc.kernel
def _read_twice(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
    tid = fx.thread_idx.x
    A, B, C = fx.rocdl.make_buffer_tensor(A), fx.rocdl.make_buffer_tensor(B), fx.rocdl.make_buffer_tensor(C)
    mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 4, fx.Float32))
    tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((2, 2, 1), (1, 2, 0)))
    thr_mma = tiled_mma.thr_slice(tid)
    copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
    copy_A = fx.make_tiled_copy_A(copy_atom, tiled_mma).get_slice(tid)
    copy_B = fx.make_tiled_copy_B(copy_atom, tiled_mma).get_slice(tid)
    copy_C = fx.make_tiled_copy_C(copy_atom, tiled_mma).get_slice(tid)
    frag_A, frag_B, frag_C = thr_mma.make_fragment_A(A), thr_mma.make_fragment_B(B), thr_mma.make_fragment_C(C)
    src_A, dst_A = copy_A.partition_S(A), copy_A.retile(frag_A)
    src_B, dst_B = copy_B.partition_S(B), copy_B.retile(frag_B)
    c0, c1 = frag_C[(None, 0), 0, 0], frag_C[(None, 0), 1, 0]
    frag_C.fill(0)
    with fx.region("tile", mode="manual"):
        # The same address read twice into two fragments; the MFMAs differ in B, so they stay two.
        fx.copy(copy_atom, src_A[None, 0, 0], dst_A[None, 0, 0])
        fx.copy(copy_atom, src_A[None, 0, 0], dst_A[None, 1, 0])
        fx.copy(copy_atom, src_B[None, 0, 0], dst_B[None, 0, 0])
        fx.copy(copy_atom, src_B[None, 1, 0], dst_B[None, 1, 0])
        fx.gemm(mma_atom, c0, frag_A[None, 0, 0], frag_B[None, 0, 0], c0)
        fx.gemm(mma_atom, c1, frag_A[None, 1, 0], frag_B[None, 1, 0], c1)
    fx.copy(copy_atom, copy_C.retile(frag_C), copy_C.partition_S(C), pred=None)


def test_a_buffer_read_the_front_end_merges_is_removed(monkeypatch, tmp_path):
    compile_alone(monkeypatch, tmp_path)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        A = fx.Tensor(fx.make_view(fx.get_iter(A), fx.make_layout((64, 4), (4, 1))))
        B = fx.Tensor(fx.make_view(fx.get_iter(B), fx.make_layout((64, 4), (4, 1))))
        C = fx.Tensor(fx.make_view(fx.get_iter(C), fx.make_layout((64, 64), (64, 1))))
        _read_twice(A, B, C).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream)

    removed = r"removed: 'rocdl\.raw\.ptr\.buffer\.load': 4 written in region \"tile\", 3 reached code generation"
    with pytest.raises(flydsl.RegionError, match=removed):
        flyc.compile(launch, torch.zeros(64, 4), torch.zeros(64, 4), torch.zeros(64, 64), compile_only=True)


@flyc.kernel
def _scalar_read_twice(A: fx.Pointer, C: fx.Pointer):
    tid = fx.thread_idx.x
    buf = fx.rocdl.make_buffer_ptr(A)
    with fx.region("hot", mode="manual"):
        x, y = fx.rocdl.s_buffer_load(buf, 0), fx.rocdl.s_buffer_load(buf, 0)
        C[tid] = x + tid
        C[tid + 64] = y + 1


def test_a_buffer_read_written_as_a_rocdl_op_and_merged_is_removed(monkeypatch, tmp_path):
    compile_alone(monkeypatch, tmp_path)
    removed = r"removed: 'rocdl\.ptr\.s\.buffer\.load': 2 written in region \"hot\", 1 reached code generation"
    with pytest.raises(flydsl.RegionError, match=removed):
        compile_pointers(_scalar_read_twice)


@flyc.kernel
def _scalar_read_in_a_loop_that_never_runs(A: fx.Pointer, C: fx.Pointer):
    tid = fx.thread_idx.x
    buf = fx.rocdl.make_buffer_ptr(A)
    with fx.region("hot", mode="manual"):
        for i in range(fx.Int32(0)):
            C[tid + i] = fx.rocdl.s_buffer_load(buf, 1)
        C[tid + 64] = fx.rocdl.s_buffer_load(buf, 0)


def test_a_buffer_read_in_a_loop_that_never_runs_is_not_removed(monkeypatch, tmp_path):
    compile_alone(monkeypatch, tmp_path)
    compile_pointers(_scalar_read_in_a_loop_that_never_runs)


@flyc.kernel
def _unread_load(A: fx.Pointer, C: fx.Pointer):
    tid = fx.thread_idx.x
    with fx.region("hot", mode="manual"):
        unread = A[tid + 1]  # noqa: F841  nothing reads it: the front end deletes it
        C[tid] = A[tid] + tid


def test_a_compile_that_fails_a_front_end_check_keeps_a_report_that_says_so(monkeypatch, tmp_path, capsys):
    compile_alone(monkeypatch, tmp_path)
    monkeypatch.setenv("FLYDSL_REGION_REPORT", str(tmp_path / "reports"))
    with pytest.raises(flydsl.RegionError, match=r"removed: 'load\.as1': 2 written in region \"hot\""):
        compile_pointers(_unread_load)
    (saved,) = (tmp_path / "reports").glob("*.regions.json")
    report = json.loads(saved.read_text())
    (hot,) = [r for r in report["regions"] if r.get("name") == "hot"]
    assert hot["status"] == "violation"
    assert [v["check"] for v in hot["violations"]] == ["removed"]

    # The tool that reads the kept file fails too, and prints why.
    spec = importlib.util.spec_from_file_location("region_report_tool", REPO_ROOT / "tools" / "region_report.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    assert tool.main([str(saved)]) == 1
    assert "removed: 'load.as1': 2 written" in capsys.readouterr().out


def _two_reads(apart):
    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        with fx.region("hot", mode="manual"):
            C[tid] = A[tid] + A[tid + apart]

    return kernel


@pytest.mark.parametrize("arch", ["gfx942", "gfx950", "gfx1250"])
def test_two_threads_that_compile_kernels_of_one_name_each_get_their_own_report(monkeypatch, tmp_path, arch):
    compile_alone(monkeypatch, tmp_path, arch)
    # A waits inside the pipeline until B has prepared its own options.
    # B's duplicate read must still fail after A has written its report.
    a_inside, b_came, a_done = threading.Event(), threading.Event(), threading.Event()
    run_pipeline = jit_function._run_pipeline

    def reject_global_option(name, value):
        pytest.fail(f"unexpected global LLVM option {name}={value}")

    monkeypatch.setattr(_mlirDialectsFly, "set_llvm_option_bool", reject_global_option)
    monkeypatch.setattr(_mlirDialectsFly, "set_llvm_option_str", reject_global_option)

    def scheduled(*args, **kwargs):
        if threading.current_thread().name == "A":
            a_inside.set()
            assert b_came.wait(60)
        else:
            b_came.set()
            assert a_done.wait(60)
        return run_pipeline(*args, **kwargs)

    monkeypatch.setattr(jit_function, "_run_pipeline", scheduled)
    got = {}

    def compile(kernel):
        name = threading.current_thread().name
        try:
            got[name] = only_report(compile_pointers(kernel))
        except flydsl.RegionError as exc:
            got[name] = exc
        finally:
            if name == "A":
                a_done.set()

    a = threading.Thread(target=compile, args=(_two_reads(64),), name="A", daemon=True)
    b = threading.Thread(target=compile, args=(_two_reads(0),), name="B", daemon=True)
    a.start()
    assert a_inside.wait(60)
    b.start()
    a.join(120), b.join(120)
    assert not a.is_alive() and not b.is_alive()

    assert not isinstance(got["A"], Exception), got["A"]
    assert got["A"]["arch"] == arch
    (hot,) = got["A"]["regions"]
    loads = [rec["asm"] for rec in hot["listing"] if "global_load" in rec["asm"]]
    assert len(loads) == 2 and "offset:256" in loads[1].split()
    assert "removed: 'load.as1': 2 written in region \"hot\", 1 reached code generation" in str(got["B"])


def test_region_report_path_is_local_to_the_binary_and_isa_passes(monkeypatch, tmp_path):
    compile_alone(monkeypatch, tmp_path)
    scratch = tmp_path / 'quoted "path" with spaces'
    scratch.mkdir()
    monkeypatch.setattr(jit_function.tempfile, "tempdir", str(scratch))
    monkeypatch.setenv("FLYDSL_DEBUG_DUMP_ASM", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path / "dump"))
    compiled = compile_pointers(_two_reads(64))
    assert only_report(compiled)["status"] == "ok"
    assert any((tmp_path / "dump").rglob("*_final_isa.s"))
    assert not list(scratch.glob("flydsl_region_*"))


def test_region_report_directory_keeps_the_report_on_a_cache_hit(compile_region, monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_REGION_REPORT", str(tmp_path / "reports"))
    compile_region(region={"mode": "manual"})
    (saved,) = (tmp_path / "reports").glob("*.regions.json")
    saved.unlink()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compile_region(region={"mode": "manual"})
    assert compile_region.counter["n"] == 1
    assert saved.exists()


@pytest.mark.parametrize("lost", ["moved away", "replaced", "same size and time", "written by another mode"])
def test_a_call_the_memory_answers_keeps_its_report_again_when_the_file_is_not_its_own(
    compile_region, monkeypatch, tmp_path, lost
):
    monkeypatch.setenv("FLYDSL_REGION_REPORT", str(tmp_path / "reports"))
    compile_region(region={"mode": "manual"})
    (saved,) = (tmp_path / "reports").glob("*.regions.json")
    kept = json.loads(saved.read_text())
    a, c = torch.zeros(_ROWS, _COLS), torch.zeros(_ROWS, _COLS)
    if lost == "same size and time":
        # Populate the expected digest before an in-place edit that defeats stat checks.
        flyc.compile(_launch, a, c, 5)
        before = saved.stat()
        data = saved.read_bytes()
        changed = data.replace(b'"manual"', b'"xxxxxx"', 1)
        assert changed != data
        saved.write_bytes(changed)
        os.utime(saved, ns=(before.st_atime_ns, before.st_mtime_ns))
    elif lost == "moved away":
        saved.rename(tmp_path / "moved.json")
    elif lost == "replaced":
        saved.write_text('{"kernel": "of another process"}\n')
    else:
        # The same kernel switched to auto writes the same file.
        try:
            flyc.compile[{"region_mode": "body=auto"}](_launch, a, c, 5)
        finally:
            _launch.compile_hints = {}
        assert json.loads(saved.read_text()) != kept
    compiles = compile_region.counter["n"]
    # The manual one again, from the memory of the JIT: the same directory and warning filters, nothing compiled.
    flyc.compile(_launch, a, c, 5)
    assert json.loads(saved.read_text()) == kept
    # The file is its own now: the next call leaves it alone.
    written = saved.stat().st_mtime_ns
    flyc.compile(_launch, a, c, 5)
    assert saved.stat().st_mtime_ns == written
    assert compile_region.counter["n"] == compiles


def test_a_change_of_a_returned_report_does_not_reach_the_report_the_function_holds(
    compile_region, monkeypatch, tmp_path
):
    monkeypatch.setenv("FLYDSL_REGION_REPORT", str(tmp_path / "reports"))
    compiled = compile_region(region={"mode": "manual"})
    (saved,) = (tmp_path / "reports").glob("*.regions.json")
    text, kept = compiled.region_report_text(listing=True), saved.read_text()

    def body(of):
        (region,) = only_report(of)["regions"]
        return region

    status, listing = body(compiled)["status"], list(body(compiled)["listing"])
    assert status == "ok" and listing
    mine = body(compiled)
    mine["status"] = "changed by the caller"
    mine["listing"].clear()

    assert (body(compiled)["status"], body(compiled)["listing"]) == (status, listing)
    assert compiled.region_report_text(listing=True) == text
    # A call the memory answers gives the report as it was checked, and the kept file still holds it.
    again = flyc.compile(_launch, torch.zeros(_ROWS, _COLS), torch.zeros(_ROWS, _COLS), 5)
    assert (body(again)["status"], body(again)["listing"]) == (status, listing)
    assert saved.read_text() == kept


def _compile_hint_in_manual(hint):
    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        with fx.region("hot", mode="manual"):
            hint()
            y = A[tid] + tid
        C[tid] = y

    return compile_pointers(kernel)


HINTS_WRITTEN = [
    (lambda: fx.rocdl.sched_dsrd(1), "fx.rocdl.sched_dsrd"),
    (lambda: fx.rocdl.sched_mfma(1), "fx.rocdl.sched_mfma"),
    (lambda: fx.rocdl.sched_vmem(1), "fx.rocdl.sched_vmem"),
    (lambda: fx.rocdl.sched_dswr(1), "fx.rocdl.sched_dswr"),
    (lambda: fx.rocdl.sched_group_barrier(fx.rocdl.mask_mfma, 1, 0), "fx.rocdl.sched_group_barrier"),
    (lambda: fx.rocdl.sched_barrier(fx.rocdl.mask_dsrd), "fx.rocdl.sched_barrier with a mask"),
]


@pytest.mark.parametrize("hint, written", HINTS_WRITTEN)
def test_a_hint_in_manual_code_is_refused_by_the_name_written(monkeypatch, tmp_path, hint, written):
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("FLYDSL_REGION_MODE", raising=False)
    with pytest.raises(ValueError) as no:
        _compile_hint_in_manual(hint)
    text = str(no.value)
    assert text.startswith(f'{written} is a scheduling hint, and it is written in "manual" code'), text
    assert text.endswith(
        'fix: drop the hint and write the instructions in the order you want; for a helper shared with "auto" '
        'code, wrap its call in "with fx.region.drop_hints_in_manual():".'
    ), text


def _compile_class_level_queries(seen, hint):
    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        with fx.region("r", mode="manual"):
            seen["mode"] = fx.region.current_mode()
            used = hint()
            y = A[tid] + tid
            if used is not None:
                y = y + used
        C[tid] = y

    return compile_pointers(kernel)


def test_the_class_level_queries_work_inside_a_kernel(monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    compile_alone(monkeypatch, tmp_path)

    def dropped():
        with fx.region.drop_hints_in_manual():
            fx.rocdl.sched_dsrd(1)

    seen = {}
    _compile_class_level_queries(seen, dropped)
    assert seen == {"mode": "manual"}
    with pytest.raises(ValueError, match="is a scheduling hint"):
        _compile_class_level_queries({}, lambda: fx.rocdl.sched_dsrd(1))
