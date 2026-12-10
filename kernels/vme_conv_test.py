# Based on the official sw/opt/litert-micro/test/conv_test.py (@1a274a0, Apache-2.0),
# extended with our VME Conv2D (bit-exact check against the TFLM reference).
# Copyright 2026 Google LLC
import os
import numpy as np
from bazel_tools.tools.python.runfiles import runfiles
from coralnpu_test_utils.coralflow.runner import coralflow_main, coralflow_test

_CONV_SYMBOLS = [
    "input_dims",
    "input_data",
    "filter_dims",
    "filter_data",
    "bias_dims",
    "bias_data",
    "output_dims",
    "output_data",
    "output_data_ref",
    "params_stride_width",
    "params_stride_height",
    "params_padding_width",
    "params_padding_height",
    "params_input_offset",
    "params_output_offset",
    "params_activation_min",
    "params_activation_max",
    "per_channel_multiplier",
    "per_channel_shift",
    "ref_cycles",
    "opt_cycles",
    "heartbeat",
    "vme_cycles",
    "vme_pack_cycles",
    "vme_gemm_cycles",
    "vme_post_cycles",
    "output_data_vme",
    "trap_cause",
    "trap_pc",
    "run_mask",
]

# Cases whose TFLM reference also runs in the simulator (small ones): they
# check that the numpy reference below is bit-exact with TFLM. The TFLM
# reference is too slow on the RTL model for the rest (2.9M cycles for case 0).
TFLM_CHECK = {8, 11}  # case 0 was checked against TFLM in run 26


def _srdhm(a, b):
    """gemmlowp SaturatingRoundingDoublingHighMul, int32 x int32 -> int32."""
    a = a.astype(np.int64)
    b = np.int64(b)
    ab = a * b
    nudge = np.where(ab >= 0, np.int64(1 << 30), np.int64(1 - (1 << 30)))
    t = ab + nudge
    r = np.where(t >= 0, t // (1 << 31), -((-t) // (1 << 31)))
    r = np.where((a == -(1 << 31)) & (b == -(1 << 31)), (1 << 31) - 1, r)
    return r


def _rdbpot(x, e):
    """gemmlowp RoundingDivideByPOT."""
    mask = np.int64((1 << e) - 1)
    rem = x & mask
    thr = (mask >> 1) + (x < 0).astype(np.int64)
    return (x >> e) + (rem > thr).astype(np.int64)


def numpy_conv_ref(inp, filt, bias, mult, shift, stride, pad, io, oo, amin, amax, out_hw):
    """TFLite int8 ConvPerChannel (non-single-rounding), bit-exact."""
    _, H, W, IC = inp.shape
    OC, KH, KW, _ = filt.shape
    OH, OW = out_hw
    sh, sw = stride
    ph, pw = pad
    x = inp[0].astype(np.int64) + io
    xp = np.zeros((H + 2 * ph + KH, W + 2 * pw + KW, IC), dtype=np.int64)  # padded: contributes 0
    xp[ph:ph + H, pw:pw + W] = x
    acc = np.zeros((OH, OW, OC), dtype=np.int64)
    f = filt.astype(np.int64)
    for ky in range(KH):
        for kx in range(KW):
            patch = xp[ky:ky + sh * OH:sh, kx:kx + sw * OW:sw, :][:OH, :OW]  # OH x OW x IC
            acc += np.einsum("hwc,oc->hwo", patch, f[:, ky, kx, :])
    acc += bias.astype(np.int64)
    out = np.zeros_like(acc)
    for oc in range(OC):
        s = int(shift[oc])
        left, right = max(s, 0), max(-s, 0)
        a = acc[..., oc] * (1 << left)
        a = ((a + (1 << 31)) % (1 << 32)) - (1 << 31)  # int32 wrap
        out[..., oc] = _rdbpot(_srdhm(a, int(mult[oc])), right)
    out = np.clip(out + oo, amin, amax)
    return out.astype(np.int8).reshape(-1)


async def run_test_case(
    fixture, input_shape, filter_shape, stride, padding_type="VALID", case_index=0
):
    # Parameters
    filter_height = filter_shape[1]
    filter_width = filter_shape[2]
    output_depth = filter_shape[0]
    stride_height, stride_width = stride

    input_offset = 128
    output_offset = -128
    activation_min = -128
    activation_max = 127

    if padding_type == "SAME":
        out_h = (input_shape[1] + stride_height - 1) // stride_height
        out_w = (input_shape[2] + stride_width - 1) // stride_width
        pad_h = (
            max(
                0, (out_h - 1) * stride_height + filter_height - input_shape[1]
            ) // 2
        )
        pad_w = max(
            0, (out_w - 1) * stride_width + filter_width - input_shape[2]
        ) // 2
    else:  # VALID
        out_h = (input_shape[1] - filter_height) // stride_height + 1
        out_w = (input_shape[2] - filter_width) // stride_width + 1
        pad_h = 0
        pad_w = 0

    output_shape = [input_shape[0], out_h, out_w, output_depth]
    out_size = int(np.prod(output_shape))
    zero_out = np.zeros(out_size, dtype=np.int8)

    print(
        f"Testing: Input {input_shape}, Filter {filter_shape}, Stride {stride}, Padding {padding_type} -> Output {output_shape}",
        flush=True,
    )

    # Generate random data
    input_data = np.random.randint(-128, 127, size=input_shape, dtype=np.int8)
    filter_data = np.random.randint(
        -128, 127, size=filter_shape, dtype=np.int8
    )
    bias_data = np.random.randint(
        -1000, 1000, size=(output_depth, ), dtype=np.int32
    )
    per_channel_multiplier = np.random.randint(
        1073741824, 2147483647, size=(output_depth, ), dtype=np.int32
    )
    per_channel_shift = np.random.randint(
        -10, -1, size=(output_depth, ), dtype=np.int32
    )

    await fixture.write("input_dims", np.array(input_shape, dtype=np.int32))
    await fixture.write("input_data", input_data)
    await fixture.write("filter_dims", np.array(filter_shape, dtype=np.int32))
    await fixture.write("filter_data", filter_data)
    await fixture.write("bias_dims", np.array([output_depth], dtype=np.int32))
    await fixture.write("bias_data", bias_data)
    await fixture.write("output_dims", np.array(output_shape, dtype=np.int32))
    await fixture.write("output_data", zero_out)
    await fixture.write("output_data_ref", zero_out)

    await fixture.write_word("params_stride_width", stride_width)
    await fixture.write_word("params_stride_height", stride_height)
    await fixture.write_word("params_padding_width", pad_w)
    await fixture.write_word("params_padding_height", pad_h)
    await fixture.write_word("params_input_offset", input_offset)
    await fixture.write_word("params_output_offset", output_offset)
    await fixture.write_word("params_activation_min", activation_min)
    await fixture.write_word("params_activation_max", activation_max)
    await fixture.write("per_channel_multiplier", per_channel_multiplier)
    await fixture.write("per_channel_shift", per_channel_shift)

    use_tflm = case_index in TFLM_CHECK
    mask = (1 if use_tflm else 0) | 2 | 4
    if os.environ.get("CONV_MASK"):  # e.g. 4: ours only (official timings already known)
        mask = int(os.environ["CONV_MASK"])
        use_tflm = bool(mask & 1)
    await fixture.write_word("run_mask", mask)
    await fixture.write_word("trap_cause", 0)

    # Run Simulation
    await fixture.run_to_halt(timeout_cycles=500_000_000)

    py_ref = numpy_conv_ref(input_data, filter_data, bias_data, per_channel_multiplier,
                            per_channel_shift, (stride_height, stride_width), (pad_h, pad_w),
                            input_offset, output_offset, activation_min, activation_max,
                            (out_h, out_w))

    # Read Results
    ref_cycles = int.from_bytes((await fixture.read("ref_cycles",
                                                    8)).tobytes(), "little")
    print(f"  Ref Cycles: {ref_cycles}")

    if use_tflm:
        tflm_out = await fixture.read("output_data_ref", dtype=np.int8, shape=(out_size, ))
        same = bool((tflm_out == py_ref).all())
        print(f"  numpy reference == TFLM reference: {same}", flush=True)
        assert same, "numpy reference differs from TFLM"
    ref_out = py_ref

    opt_cycles = int.from_bytes((await fixture.read("opt_cycles",
                                                    8)).tobytes(), "little")
    print(f"  Opt Cycles: {opt_cycles}")

    if opt_cycles > 0:
        print(f"  Speedup: {ref_cycles / opt_cycles:.2f}x")

    opt_out = await fixture.read(
        "output_data", dtype=np.int8, shape=(out_size, )
    )

    # Our VME conv
    cause = int(await fixture.read_word("trap_cause"))
    if cause:
        raise AssertionError(f"TRAP cause={cause:#x} pc={int(await fixture.read_word('trap_pc')):#x}")
    vme_cycles = int.from_bytes((await fixture.read("vme_cycles", 8)).tobytes(), "little")
    vp = int(await fixture.read_word("vme_pack_cycles"))
    vg = int(await fixture.read_word("vme_gemm_cycles"))
    vq = int(await fixture.read_word("vme_post_cycles"))
    vme_out = await fixture.read("output_data_vme", dtype=np.int8, shape=(out_size, ))
    vme_ok = bool((vme_out == ref_out).all())
    macs = out_h * out_w * output_depth * filter_height * filter_width * input_shape[3]
    print("  RESULT %-34s MACs %8d | cycles ref %9d off %8d vme %7d | MAC/c off %6.2f vme %6.1f"
          " | vme/off %5.1fx | vme = pack %d + gemm %d + requant %d | exact off=%s vme=%s" % (
              f"{input_shape}x{filter_shape} s{stride} {padding_type}", macs, ref_cycles,
              opt_cycles, vme_cycles, macs / max(opt_cycles, 1), macs / max(vme_cycles, 1),
              opt_cycles / max(vme_cycles, 1), vp, vg, vq, bool((opt_out == ref_out).all()),
              vme_ok), flush=True)
    if not vme_ok:
        idx = np.where(vme_out != ref_out)[0][0]
        raise AssertionError(f"VME mismatch: {np.sum(vme_out != ref_out)} at {idx}: "
                             f"vme {vme_out[idx]} ref {ref_out[idx]}")

    if not (mask & 2):  # official kernel not run in this pass
        return

    # Verify
    mismatches = np.sum(opt_out != ref_out)
    if mismatches > 0:
        idx = np.where(opt_out != ref_out)[0][0]
        msg = (
            f"FAILED: {mismatches} mismatches found! "
            f"First mismatch at index {idx}: Opt {opt_out[idx]}, Ref {ref_out[idx]}"
        )
        print(f"  {msg}", flush=True)
        raise AssertionError(msg)
    else:
        print("  SUCCESS: Outputs match.", flush=True)


@coralflow_test(highmem=True)
async def run_conv_sim_test(fixture):
    r = runfiles.Create()
    elf_file = r.Rlocation("coralnpu_hw/lz/vme_conv.elf")

    if not os.path.exists(elf_file):
        raise FileNotFoundError(f"ELF file not found: {elf_file}")

    await fixture.load_elf_and_lookup_symbols(elf_file, _CONV_SYMBOLS)

    test_cases = [
        # 1. Conv_4_4_16_StrideN (ic <= 16)
        {
            "input": [1, 10, 10, 16],
            "filter": [16, 4, 4, 16],
            "stride": (1, 1)
        },
        {
            "input": [1, 10, 10, 16],
            "filter": [16, 4, 4, 16],
            "stride": (2, 2)
        },
        {
            "input": [1, 10, 10, 16],
            "filter": [48, 4, 4, 16],
            "stride": (1, 1)
        },
        # 2. Conv_4_4_48_Stride1 (ic <= 48, stride 1)
        {
            "input": [1, 10, 10, 48],
            "filter": [16, 4, 4, 48],
            "stride": (1, 1)
        },
        # 3. Conv_48_4_4_48 (ic=48, oc=48)
        {
            "input": [1, 10, 10, 48],
            "filter": [48, 4, 4, 48],
            "stride": (1, 1)
        },
        {
            "input": [1, 10, 10, 48],
            "filter": [48, 4, 4, 48],
            "stride": (2, 2)
        },
        # 4. Conv2D_4x4 (Generic 4x4)
        {
            "input": [1, 8, 8, 32],
            "filter": [32, 4, 4, 32],
            "stride": (1, 1)
        },
        {
            "input": [1, 8, 8, 16],
            "filter": [48, 4, 4, 16],
            "stride": (1, 1)
        },
        # 5. Fallback (fh=3, fw=3)
        {
            "input": [1, 8, 8, 16],
            "filter": [16, 3, 3, 16],
            "stride": (1, 1)
        },
    ]

    # Extra cases (ours vs TFLM reference): SAME padding, and IC not a
    # multiple of 16 (explicit im2col fallback).
    test_cases += [
        {"input": [1, 10, 10, 16], "filter": [16, 3, 3, 16], "stride": (1, 1), "pad": "SAME"},
        {"input": [1, 10, 10, 48], "filter": [48, 4, 4, 48], "stride": (1, 1), "pad": "SAME"},
        {"input": [1, 8, 8, 8], "filter": [16, 3, 3, 8], "stride": (1, 1), "pad": "SAME"},
    ]
    only = os.environ.get("CONV_CASES")
    # Bazel shard variables do not reach this process (run 27), so cases are
    # selected with CONV_CASES and spread over separate workspaces instead.
    for i in range(len(test_cases)):
        if only and str(i) not in only.split(","):
            continue
        tc = test_cases[i]
        await run_test_case(fixture, tc["input"], tc["filter"], tc["stride"],
                            tc.get("pad", "VALID"), case_index=i)


if __name__ == "__main__":
    coralflow_main()
