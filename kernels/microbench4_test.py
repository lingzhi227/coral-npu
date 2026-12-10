"""Runs microbench4.elf on the cycle-accurate model and prints throughput."""
import numpy as np
from bazel_tools.tools.python.runfiles import runfiles
from coralnpu_test_utils.coralflow.runner import coralflow_main, coralflow_test

# name, work per iteration, uops per iteration, unit
BENCH = [
    ("s0 2x32 plain", 128, 32, "MAC"),
    ("s1 2x32 keep-vl vsetvli", 128, 32, "MAC"),
    ("s2 1x32 pipelined", 128, 32, "MAC"),
    ("s3 1x32 pipelined 2 acc", 128, 32, "MAC"),
    ("s4 3x16 pipelined", 192, 48, "MAC"),
    ("s5 2x32 interleaved", 128, 32, "MAC"),
    ("s6 independent MAC+ALU mix", 128, 32, "MAC"),
    ("s7 s6 with keep-vl", 128, 32, "MAC"),
    ("s8 MAC only, 2 chains", 256, 32, "MAC"),
]


@coralflow_test(highmem=True)
async def microbench4(fixture):
    r = runfiles.Create()
    elf = r.Rlocation("coralnpu_hw/lz/microbench4.elf")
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
