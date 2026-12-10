load("//rules:coralflow_test.bzl", "coralflow_test")
load("//rules:coralnpu_v2.bzl", "coralnpu_v2_binary")
load("//third_party/python:requirements.bzl", "requirement")
load("//rules:coco_tb.bzl", "verilator_cocotb_model")
load("//tests/cocotb:build_defs.bzl", "VERILATOR_BUILD_ARGS")

package(default_visibility = ["//visibility:public"])

coralnpu_v2_binary(
    name = "microbench",
    srcs = ["microbench.cc"],
    dtcm_size_kbytes = 1024,
    enable_vmem = False,
    hdrs = ["//sw/utils:utils.h"],
    itcm_size_kbytes = 1024,
)

coralflow_test(
    name = "microbench_test",
    size = "large",
    srcs = ["microbench_test.py"],
    elf = ":microbench.elf",
    highmem = True,
    main = "microbench_test.py",
    targets = ["verilator"],
    deps = ["@bazel_tools//tools/python/runfiles"],
)

coralnpu_v2_binary(
    name = "gemm",
    srcs = [
        "gemm_int8.cc",
        "official/rvv_int8_matmul.cc",
        "runner.cc",
    ],
    dtcm_size_kbytes = 1024,
    enable_vmem = False,
    hdrs = ["//sw/utils:utils.h"],
    itcm_size_kbytes = 1024,
)

coralflow_test(
    name = "gemm_test",
    size = "enormous",
    srcs = ["gemm_test.py"],
    elf = ":gemm.elf",
    highmem = True,
    main = "gemm_test.py",
    targets = ["verilator"],
    deps = ["@bazel_tools//tools/python/runfiles"],
)

coralnpu_v2_binary(
    name = "microbench2",
    srcs = ["microbench2.cc"],
    dtcm_size_kbytes = 1024,
    enable_vmem = False,
    hdrs = ["//sw/utils:utils.h"],
    itcm_size_kbytes = 1024,
)

coralflow_test(
    name = "microbench2_test",
    size = "large",
    srcs = ["microbench2_test.py"],
    elf = ":microbench2.elf",
    highmem = True,
    main = "microbench2_test.py",
    targets = ["verilator"],
    deps = ["@bazel_tools//tools/python/runfiles"],
)

coralnpu_v2_binary(
    name = "microbench3",
    srcs = ["microbench3.cc"],
    dtcm_size_kbytes = 1024,
    enable_vmem = False,
    hdrs = ["//sw/utils:utils.h"],
    itcm_size_kbytes = 1024,
)

coralflow_test(
    name = "microbench3_test",
    size = "large",
    srcs = ["microbench3_test.py"],
    elf = ":microbench3.elf",
    highmem = True,
    main = "microbench3_test.py",
    targets = ["verilator"],
    deps = ["@bazel_tools//tools/python/runfiles"],
)

coralnpu_v2_binary(
    name = "microbench4",
    srcs = ["microbench4.cc"],
    dtcm_size_kbytes = 1024,
    enable_vmem = False,
    hdrs = ["//sw/utils:utils.h"],
    itcm_size_kbytes = 1024,
)

coralflow_test(
    name = "microbench4_test",
    size = "large",
    srcs = ["microbench4_test.py"],
    elf = ":microbench4.elf",
    highmem = True,
    main = "microbench4_test.py",
    targets = ["verilator"],
    deps = ["@bazel_tools//tools/python/runfiles"],
)

coralnpu_v2_binary(
    name = "microbench5",
    srcs = ["microbench5.cc"],
    dtcm_size_kbytes = 1024,
    enable_vmem = False,
    hdrs = ["//sw/utils:utils.h"],
    itcm_size_kbytes = 1024,
)

coralflow_test(
    name = "microbench5_test",
    size = "large",
    srcs = ["microbench5_test.py"],
    elf = ":microbench5.elf",
    highmem = True,
    main = "microbench5_test.py",
    targets = ["verilator"],
    deps = ["@bazel_tools//tools/python/runfiles"],
)

# ---------------------------------------------------------------------------
# VME (matrix engine): highmem model built from the official
# VmeCoreMiniHighmemAxi configuration (1 MB ITCM / 1 MB DTCM).

verilator_cocotb_model(
    name = "vme_highmem_model",
    cflags = VERILATOR_BUILD_ARGS + [
        "-DZVT_ON",
        "-DZVTBF16FMM_ON",
        "-DZVTI16I32MM_ON",
    ],
    hdl_toplevel = "VmeCoreMiniHighmemAxi",
    trace = False,
    verilog_source = "//hdl/chisel/src/coralnpu:VmeCoreMiniHighmemAxi.sv",
    deps = ["//hdl/verilog:sram_backdoor"],
)

cc_library(
    name = "zvt",
    hdrs = ["zvt.h"],
)

coralnpu_v2_binary(
    name = "vme_bench",
    srcs = ["vme_bench.cc"],
    dtcm_size_kbytes = 1024,
    enable_vmem = False,
    hdrs = ["//sw/utils:utils.h"],
    itcm_size_kbytes = 1024,
    deps = [":zvt"],
)

coralflow_test(
    name = "vme_bench_test",
    size = "large",
    srcs = ["vme_bench_test.py"],
    elf = ":vme_bench.elf",
    hdl_toplevel = "VmeCoreMiniHighmemAxi",
    highmem = True,
    main = "vme_bench_test.py",
    targets = ["verilator"],
    verilator_model = ":vme_highmem_model",
    deps = ["@bazel_tools//tools/python/runfiles"],
)

coralnpu_v2_binary(
    name = "vme_gemm",
    srcs = [
        "gemm_int8.cc",
        "official/rvv_int8_matmul.cc",
        "vme_gemm.cc",
        "vme_runner.cc",
    ],
    dtcm_size_kbytes = 1024,
    enable_vmem = False,
    hdrs = ["//sw/utils:utils.h"],
    itcm_size_kbytes = 1024,
    deps = [":zvt"],
)

coralflow_test(
    name = "vme_gemm_test",
    size = "enormous",
    srcs = ["vme_gemm_test.py"],
    elf = ":vme_gemm.elf",
    hdl_toplevel = "VmeCoreMiniHighmemAxi",
    highmem = True,
    main = "vme_gemm_test.py",
    targets = ["verilator"],
    verilator_model = ":vme_highmem_model",
    deps = ["@bazel_tools//tools/python/runfiles"],
)

coralnpu_v2_binary(
    name = "vme_conv",
    srcs = [
        "vme_conv.cc",
        "vme_conv_runner.cc",
        "vme_gemm.cc",
    ],
    dtcm_size_kbytes = 1024,
    enable_vmem = False,
    itcm_size_kbytes = 1024,
    deps = [
        ":zvt",
        "//sw/opt/litert-micro:accumulator_util",
        "//sw/opt/litert-micro:conv",
        "//sw/utils",
        "@tflite_micro//tensorflow/lite/kernels/internal:reference_base",
    ],
)

coralflow_test(
    name = "vme_conv_test",
    size = "enormous",
    srcs = ["vme_conv_test.py"],
    elf = ":vme_conv.elf",
    hdl_toplevel = "VmeCoreMiniHighmemAxi",
    highmem = True,
    main = "vme_conv_test.py",
    targets = ["verilator"],
    verilator_model = ":vme_highmem_model",
    deps = ["@bazel_tools//tools/python/runfiles"],
)
