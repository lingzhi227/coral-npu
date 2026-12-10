"""Runs microbench3.elf on the cycle-accurate model and prints throughput."""
import numpy as np
from bazel_tools.tools.python.runfiles import runfiles
from coralnpu_test_utils.coralflow.runner import coralflow_main, coralflow_test

# name, work per iteration, uops per iteration, unit
BENCH = [
    ("2x32 pair compute only", 128, 32, "MAC"),
    ("2x32 group, m8 load first", 256, 72, "MAC"),
    ("2x32 group, m4 loads pipelined", 256, 72, "MAC"),
    ("2x32 group, m4 loads later", 256, 72, "MAC"),
    ("1x64 official compute only", 128, 32, "MAC"),
    ("2x32 group + lw at top", 256, 72, "MAC"),
    ("2x32 group + lw after vle", 256, 72, "MAC"),
    ("2x32 group, real body", 256, 72, "MAC"),
    ("real body, advancing A and B", 256, 72, "MAC"),
    ("real body, advancing A, fixed B", 256, 72, "MAC"),
]


@coralflow_test(highmem=True)
async def microbench3(fixture):
    r = runfiles.Create()
    elf = r.Rlocation("coralnpu_hw/lz/microbench3.elf")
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
