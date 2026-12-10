"""Runs microbench2.elf on the cycle-accurate model and prints throughput."""
import numpy as np
from bazel_tools.tools.python.runfiles import runfiles
from coralnpu_test_utils.coralflow.runner import coralflow_main, coralflow_test

# name, work per iteration, uops per iteration, unit
BENCH = [
    ("tile4 k-pair, 2 vsetvli", 128, 32, "MAC"),
    ("tile4 k-pair, no vsetvli", 128, 32, "MAC"),
    ("tile4 k-pair, 4 vsetvli", 128, 32, "MAC"),
    ("vle8 m1 x16 same addr", 256, 16, "byte"),
    ("vle8 m1 x16 sequential", 256, 16, "byte"),
    ("vle8 m8 x2", 256, 16, "byte"),
    ("vle32 m4 x4", 256, 16, "byte"),
    ("4 vle8 m1 + 8 vwmul m1", 128, 20, "MAC"),
    ("vse32 m4 x4", 256, 16, "byte"),
    ("lw x16", 64, 16, "byte"),
    ("vlse8 m1 x8 stride 64", 128, 8, "byte"),
]


@coralflow_test(highmem=True)
async def microbench2(fixture):
    r = runfiles.Create()
    elf = r.Rlocation("coralnpu_hw/lz/microbench2.elf")
    await fixture.load_elf_and_lookup_symbols(elf, ["results"])
    await fixture.run_to_halt(timeout_cycles=20_000_000)
    res = (await fixture.read("results", 64 * 4)).view(np.uint32)
    print("\n%-30s %10s %10s %10s %8s" % ("benchmark", "cyc/iter", "work/cyc", "uops/cyc", "unit"))
    for i, (name, work, uops, unit) in enumerate(BENCH):
        c64, c128 = int(res[2 * i]), int(res[2 * i + 1])
        cpi = (c128 - c64) / 64.0
        print("%-30s %10.2f %10.2f %10.2f %8s   (raw %d, %d)" %
              (name, cpi, work / cpi, uops / cpi, unit, c64, c128))


if __name__ == "__main__":
    coralflow_main()
