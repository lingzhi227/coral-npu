"""int8 GEMM: official RVV kernel vs our RVV kernel vs our VME kernel.

Cycle-accurate VmeCoreMiniHighmemAxi model; same inputs for all three
(values in [-127, 127], the official test's range); every output is compared
with numpy exactly. Packing cycles are reported separately.
"""
import os
import numpy as np
from bazel_tools.tools.python.runfiles import runfiles
from coralnpu_test_utils.coralflow.runner import coralflow_main, coralflow_test

SYMS = ["lhs_input", "rhs_input", "out_official", "out_rvv", "out_vme", "active_m",
        "active_k", "active_n", "which", "cyc_official", "cyc_rvv", "cyc_vme",
        "cyc_pack_a", "cyc_pack_b", "cyc_pack_a_scalar", "cyc_small", "cyc_pack_a16", "out_small", "trap_cause", "trap_pc"]

SHAPES = [
    (32, 32, 32), (32, 256, 32), (64, 256, 64), (64, 512, 64), (128, 256, 128),
    (64, 256, 256), (16, 256, 256), (4, 64, 64), (4, 5, 97), (1, 512, 64),
    (33, 70, 45),
]
if os.environ.get("GEMM_SHAPES"):
    SHAPES = [tuple(int(x) for x in s.split("x"))
              for s in os.environ["GEMM_SHAPES"].split(",")]
WHICH = int(os.environ.get("GEMM_WHICH", "7"))


@coralflow_test(highmem=True)
async def vme_gemm(fixture):
    r = runfiles.Create()
    await fixture.load_elf_and_lookup_symbols(
        r.Rlocation("coralnpu_hw/lz/vme_gemm.elf"), SYMS)
    rng = np.random.default_rng(42)
    print("\n%-12s %9s %9s %9s | %8s %8s %8s | %7s %7s | %8s %8s  exact(off,rvv,vme)" %
          ("MxKxN", "cyc_off", "cyc_rvv", "cyc_vme", "off", "rvv", "vme",
           "vme/off", "vme/rvv", "packA", "packB"))
    failures = []
    for M, K, N in SHAPES:
        A = rng.integers(-127, 128, size=(M, K), dtype=np.int8)
        B = rng.integers(-127, 128, size=(K, N), dtype=np.int8)
        gold = A.astype(np.int32) @ B.astype(np.int32)
        for name, val in (("active_m", M), ("active_k", K), ("active_n", N), ("which", WHICH),
                          ("trap_cause", 0)):
            await fixture.write_word(name, val)
        await fixture.write("lhs_input", A.flatten())
        await fixture.write("rhs_input", B.flatten())
        for o in ("out_official", "out_rvv", "out_vme"):
            await fixture.write(o, np.zeros(M * N, dtype=np.int32))
        await fixture.run_to_halt(timeout_cycles=100_000_000)
        cause = int(await fixture.read_word("trap_cause"))
        if cause:
            print(f"{M}x{K}x{N}: TRAP cause={cause:#x} pc={int(await fixture.read_word('trap_pc')):#x}")
            failures.append(f"{M}x{K}x{N} trap")
            continue
        cyc = {k: int(await fixture.read_word(k)) for k in
               ("cyc_official", "cyc_rvv", "cyc_vme", "cyc_pack_a", "cyc_pack_b",
                "cyc_pack_a_scalar")}
        ok = []
        for o in ("out_official", "out_rvv", "out_vme"):
            out = (await fixture.read(o, M * N * 4)).view(np.int32).reshape(M, N)
            ok.append(bool((out == gold).all()))
        macs = M * K * N
        rate = lambda c: macs / c if c else 0.0
        print("%-12s %9d %9d %9d | %8.2f %8.2f %8.1f | %6.1fx %6.1fx | %8d %8d  %s" %
              (f"{M}x{K}x{N}", cyc["cyc_official"], cyc["cyc_rvv"], cyc["cyc_vme"],
               rate(cyc["cyc_official"]), rate(cyc["cyc_rvv"]), rate(cyc["cyc_vme"]),
               cyc["cyc_official"] / max(cyc["cyc_vme"], 1), cyc["cyc_rvv"] / max(cyc["cyc_vme"], 1),
               cyc["cyc_pack_a"], cyc["cyc_pack_b"], ok), flush=True)
        print("%-12s packA scalar %d -> VME transpose %d (%.1fx)" % (
            f"{M}x{K}x{N}", cyc["cyc_pack_a_scalar"], cyc["cyc_pack_a"],
            cyc["cyc_pack_a_scalar"] / max(cyc["cyc_pack_a"], 1)), flush=True)
        if (WHICH & 4) and not ok[2]:
            failures.append(f"{M}x{K}x{N}")
        if (WHICH & 4) and M <= 16:
            cs = int(await fixture.read_word("cyc_small"))
            out = (await fixture.read("out_small", M * N * 4)).view(np.int32).reshape(M, N)
            oks = bool((out == gold).all())
            print("%-12s small-M path: %d cycles, %.1f MAC/c (32x32 path %.1f), %.1fx official,"
                  " packA16 %d, exact=%s" % (f"{M}x{K}x{N}", cs, macs / cs, rate(cyc["cyc_vme"]),
                                            cyc["cyc_official"] / cs if cyc["cyc_official"] else 0,
                                            int(await fixture.read_word("cyc_pack_a16")), oks),
                  flush=True)
            if not oks:
                failures.append(f"{M}x{K}x{N} small")
    assert not failures, f"wrong: {failures}"


if __name__ == "__main__":
    coralflow_main()
