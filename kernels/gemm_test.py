"""Official vs ours, int8 GEMM, on the cycle-accurate RTL model.

Every shape: same random inputs (values in [-127, 127], the official test's
range); both outputs are compared with numpy exactly; then MAC/cycle for each.
"""
import os
import numpy as np
from bazel_tools.tools.python.runfiles import runfiles
from coralnpu_test_utils.coralflow.runner import coralflow_main, coralflow_test

SYMS = ["lhs_input", "rhs_input", "out_official", "out_ours", "active_m",
        "active_k", "active_n", "which", "cyc_official", "cyc_ours", "cyc_pack"]

# Official test shapes (main loop and tails; the official N=1024 cases are
# capped at 512 here by buffer size) plus larger ones.
SHAPES = [
    (1, 64, 64), (1, 64, 512), (1, 512, 64),
    (1, 1, 64), (1, 5, 64), (1, 4, 1), (1, 4, 32), (1, 4, 33), (1, 4, 65),
    (1, 4, 96), (1, 4, 97), (1, 1, 1), (1, 5, 97),
    (4, 64, 64), (4, 64, 512), (4, 512, 64),
    (4, 1, 64), (4, 5, 64), (4, 4, 1), (4, 4, 32), (4, 4, 33), (4, 4, 65),
    (4, 4, 96), (4, 4, 97), (4, 1, 1), (4, 5, 97),
    (16, 128, 128), (16, 256, 256), (64, 128, 128), (64, 256, 256),
    (16, 512, 32), (64, 512, 32),
]
VARIANTS = [int(v) for v in os.environ.get("GEMM_VARIANTS", "9").split(",")]
if os.environ.get("GEMM_SHAPES"):
    SHAPES = [tuple(int(x) for x in s.split("x"))
              for s in os.environ["GEMM_SHAPES"].split(",")]


@coralflow_test(highmem=True)
async def gemm(fixture):
    r = runfiles.Create()
    await fixture.load_elf_and_lookup_symbols(
        r.Rlocation("coralnpu_hw/lz/gemm.elf"), SYMS)
    rng = np.random.default_rng(42)
    print("\n%-14s %10s %10s %10s %10s %8s %10s" %
          ("MxKxN", "cyc_off", "cyc_ours", "MAC/c off", "MAC/c ours", "speedup",
           "cyc_pack"))
    failures = []
    for M, K, N, var in [(m, k, n, v) for (m, k, n) in SHAPES for v in VARIANTS]:
        A = rng.integers(-127, 128, size=(M, K), dtype=np.int8)
        B = rng.integers(-127, 128, size=(K, N), dtype=np.int8)
        gold = A.astype(np.int32) @ B.astype(np.int32)
        await fixture.write_word("active_m", M)
        await fixture.write_word("active_k", K)
        await fixture.write_word("active_n", N)
        await fixture.write_word("which", 3 | (var << 2))
        await fixture.write("lhs_input", A.flatten())
        await fixture.write("rhs_input", B.flatten())
        await fixture.write("out_official", np.zeros(M * N, dtype=np.int32))
        await fixture.write("out_ours", np.zeros(M * N, dtype=np.int32))
        await fixture.run_to_halt(timeout_cycles=50_000_000)
        co = int(await fixture.read_word("cyc_official"))
        cu = int(await fixture.read_word("cyc_ours"))
        cp = int(await fixture.read_word("cyc_pack"))
        oo = (await fixture.read("out_official", M * N * 4)).view(np.int32).reshape(M, N)
        ou = (await fixture.read("out_ours", M * N * 4)).view(np.int32).reshape(M, N)
        ok_o = bool((oo == gold).all())
        ok_u = bool((ou == gold).all())
        macs = M * K * N
        print("%-14s %10d %10d %10.2f %10.2f %7.2fx %10d  exact: official=%s ours=%s" %
              (f"{M}x{K}x{N} v{var}", co, cu, macs / co, macs / cu, co / cu, cp, ok_o, ok_u),
              flush=True)
        if not ok_u:
            failures.append(f"{M}x{K}x{N}")
    assert not failures, f"ours wrong for {failures}"


if __name__ == "__main__":
    coralflow_main()
