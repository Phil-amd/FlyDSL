# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Waits written in a manual region stay as written.

Compile-only, so no device is needed.
"""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from tests.unit.region_support import compile_alone, compile_pointers, needs_region_modes, only_report

pytest.importorskip("torch")

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower, needs_region_modes]


def test_two_adjacent_waits_are_both_kept(monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    compile_alone(monkeypatch, tmp_path)

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        with fx.region("hot", mode="manual"):
            a = A[tid]
            b = A[tid + 64]
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            y = a + b
        C[tid] = y

    (hot,) = only_report(compile_pointers(kernel))["regions"]
    assert hot["status"] == "ok", hot
    loads = [rec["pos"] for rec in hot["listing"] if rec["asm"].startswith("global_load")]
    assert len(loads) == 2, hot["listing"]
    waits = [(p["asm"], p["origin"]) for p in hot["added_lines"] if p["after_pos"] >= loads[-1]]
    assert waits == [("s_waitcnt vmcnt(0)", "author"), ("s_waitcnt lgkmcnt(0)", "author")]
