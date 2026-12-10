"""Runs microbench5.elf on the cycle-accurate model and prints throughput."""
import numpy as np
from bazel_tools.tools.python.runfiles import runfiles
from coralnpu_test_utils.coralflow.runner import coralflow_main, coralflow_test

# name, work per iteration, uops per iteration, unit
BENCH = [
    ("16 vadd m1 independent", 16, 16, "instr"),
    ("16 vadd m1 chain", 16, 16, "instr"),
    ("16 vmul m1 independent", 16, 16, "instr"),
    ("16 vmacc m1 chain", 16, 16, "instr"),
    ("16 vadd/vmul m1 alternating", 16, 16, "instr"),
    ("vmul->vadd adjacent x8", 16, 16, "instr"),
    ("vmul x8 then vadd x8", 16, 16, "instr"),
    ("vle8 m8 + 16 indep vadd", 17, 24, "instr"),
    ("vle8 m8 alone", 1, 8, "instr"),
    ("vle8 m1 -> vadd x8", 16, 16, "instr"),
]


@coralflow_test(highmem=True)
async def microbench5(fixture):
    r = runfiles.Create()
    elf = r.Rlocation("coralnpu_hw/lz/microbench5.elf")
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
