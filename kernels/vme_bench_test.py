"""VME microbenchmarks on the cycle-accurate VmeCoreMiniHighmemAxi model."""
import numpy as np
from bazel_tools.tools.python.runfiles import runfiles
from coralnpu_test_utils.coralflow.runner import coralflow_main, coralflow_test

# name, MACs per iteration (vtmms with tk=4 = 1024 MACs), vtmms per iteration
BENCH = [
    ("16 vtmms, 4 tiles", 16 * 1024, 16),
    ("16 vtmms, 1 tile", 16 * 1024, 16),
    ("16 vtmms, 2 tiles", 16 * 1024, 16),
    ("2x2 step: 2 vl8re8 + 4 vtmms", 4 * 1024, 4),
    ("2x2 step, double-buffered x2", 8 * 1024, 8),
    ("readback tile: vtmv + vse32", 0, 16),
    ("readback tile: vtse32", 0, 16),
    ("pipelined: loads before vtmms", 8 * 1024, 8),
    ("pipelined + interleaved", 8 * 1024, 8),
    ("loads only: 4 x vl8re8", 8 * 1024, 8),
    ("pipelined, m4 loads", 8 * 1024, 8),
]


@coralflow_test(highmem=True)
async def vme_bench(fixture):
    r = runfiles.Create()
    elf = r.Rlocation("coralnpu_hw/lz/vme_bench.elf")
    await fixture.load_elf_and_lookup_symbols(
        elf, ["results", "chk_a", "chk_b", "chk_c", "chk_c_hi", "trap_cause",
              "trap_pc", "trap_val", "progress"])
    rng = np.random.default_rng(7)
    A = rng.integers(-128, 128, size=(4, 16), dtype=np.int8)
    B = rng.integers(-128, 128, size=(4, 16), dtype=np.int8)
    await fixture.write("chk_a", A.flatten())
    await fixture.write("chk_b", B.flatten())
    await fixture.run_to_halt(timeout_cycles=20_000_000)
    print("\ntrap cause=%#x pc=%#x tval=%#x progress=%d" % (
        await fixture.read_word("trap_cause"), await fixture.read_word("trap_pc"),
        await fixture.read_word("trap_val"), await fixture.read_word("progress")))
    gold = A.astype(np.int32).T @ B.astype(np.int32)
    c = (await fixture.read("chk_c", 1024)).view(np.int32).reshape(16, 16)
    chi = (await fixture.read("chk_c_hi", 1024)).view(np.int32).reshape(16, 16)
    print("\ncorrectness A=v8,B=v16:", bool((c == gold).all()),
          " half-hi A=v9,B=v17:", bool((chi == gold).all()))
    res = (await fixture.read("results", 64 * 4)).view(np.uint32)
    print("%-30s %10s %12s %10s" % ("benchmark", "cyc/iter", "cyc/vtmms", "MAC/cycle"))
    for i, (name, macs, n) in enumerate(BENCH):
        c16, c32 = int(res[2 * i]), int(res[2 * i + 1])
        cpi = (c32 - c16) / 16.0 or 1e-9
        print("%-30s %10.2f %12.2f %10.1f   (raw %d, %d)" %
              (name, cpi, cpi / n, macs / cpi if (macs and cpi) else 0, c16, c32))


if __name__ == "__main__":
    coralflow_main()
