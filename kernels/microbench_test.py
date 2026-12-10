"""Runs microbench.elf on the cycle-accurate model and prints throughput."""
import numpy as np
from bazel_tools.tools.python.runfiles import runfiles
from coralnpu_test_utils.coralflow.runner import coralflow_main, coralflow_test

# name, MACs (or elements/bytes) per iteration, uops per iteration
BENCH = [
    ("vwmul.vx e8m2->e16m4 x4", 128, 16, "MAC"),
    ("vwmacc.vx e8m2->e16m4 x4", 128, 16, "MAC"),
    ("vwadd.wv e16m2->e32m4 x4", 64, 16, "elem"),
    ("vwmacc.vx e16m2->e32m4 x4", 64, 16, "MAC"),
    ("vmacc.vx e8m4 x4", 256, 16, "MAC"),
    ("vle8.v m4 x4", 256, 16, "byte"),
    ("official body, no loads", 128, 40 - 8, "MAC"),
    ("official body, with loads", 128, 40, "MAC"),
]


@coralflow_test(highmem=True)
async def microbench(fixture):
    r = runfiles.Create()
    elf = r.Rlocation("coralnpu_hw/lz/microbench.elf")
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
