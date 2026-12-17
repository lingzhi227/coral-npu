# coral-npu

int8 kernels for Google's open-source [Coral NPU](https://github.com/google-coral/coralnpu), on its vector unit and on its matrix engine. Each kernel is compared with the official one on the same inputs and checked bit for bit. All numbers come from the cycle-accurate model of the RTL.

| kernel | official (MAC/cycle) | ours (MAC/cycle) | speedup |
|---|---|---|---|
| int8 GEMM, vector unit (RVV), 64x256x256 | 7.41 | 7.86 | 1.06x |
| int8 GEMM, matrix engine (VME), 64x512x64 | 7.42 (vector unit) | 172.5 | 23.2x |
| int8 Conv2D, matrix engine, 12 shapes | 0.61 | 21.2 | 34.8x |

The matrix engine peaks at 256 MAC/cycle. With four int32 accumulator tiles and a 128-bit load path, a GEMM streamed from on-chip memory is bound at 204.8 MAC/cycle, and at about 177 once the results are written (K = 512). The kernel reaches 172.5.

Full report: [docs/report.md](docs/report.md). Every run, with its prediction written before it ran: [docs/log.md](docs/log.md).

## What is here

- **`kernels/gemm_int8.cc`: int8 GEMM on the vector unit.**
  - 1x64 tile with B packed in k-pairs and one whole-register load per pair.
  - 2x32 tile for N <= 32.
- **`kernels/vme_gemm.cc`: int8 GEMM on the matrix engine.**
  - 32x32 blocks with software-pipelined loads.
  - 16x64 blocks for M <= 16.
  - A transposed with the engine's own tile transpose.
- **`kernels/vme_conv.cc`: TFLite int8 per-channel Conv2D.**
  - Implicit im2col through the tile transpose.
  - Matrix-engine GEMM.
  - The official requantization.
- **`kernels/zvt.h`:** encodings of the matrix-engine instructions used.
- **`kernels/microbench*.cc`, `kernels/vme_bench.cc`:** the microbenchmarks behind the timing model in the report.
- **`kernels/*_test.py`:** cocotb tests that run official and ours on the same inputs, check every output and print cycles.
- **`results/`:** the raw tables of the runs quoted in the report.
- **`formal/`: formal verification of two blocks of the vector backend's RTL**, with open-source tools (Yosys,
  SymbiYosys, Bitwuzla): the multi-push, multi-pop FIFO behind the ROB, the queues and the reservation stations, in
  all ten configurations of the default build, and the round-robin arbiter. Proven by k-induction, with covers;
  the RTL is checked unchanged. See [formal/README.md](formal/README.md).

Some files come from the Coral NPU repository and keep their Apache-2.0 headers:
- `kernels/official/rvv_int8_matmul.cc` (unchanged);
- `kernels/vme_conv_runner.cc` and `kernels/vme_conv_test.py` (adapted from the official Conv2D test).

## Reproduce

1. Clone the official repository at the commit used here.
2. Build its Docker image (`utils/coralnpu.dockerfile`).
3. Mount `kernels/` as the package `//lz`.

```sh
git clone https://github.com/google-coral/coralnpu.git && cd coralnpu && git checkout 1a274a0
docker build -t coralnpu -f utils/coralnpu.dockerfile .
docker run -d --name coralnpu-dev -v "$PWD":/work -v /path/to/coral-npu/kernels:/work/lz -w /work coralnpu sleep infinity
docker exec coralnpu-dev bash -lc "bazel test //lz:gemm_test_verilator --test_output=all"       # vector-unit GEMM
docker exec coralnpu-dev bash -lc "bazel test //lz:vme_gemm_test_verilator --test_output=all"   # matrix-engine GEMM
docker exec coralnpu-dev bash -lc "bazel test //lz:vme_conv_test_verilator --test_output=all --test_timeout=14400 --test_env=CONV_CASES=0,1,2"
```

Notes:
- `GEMM_SHAPES=MxKxN,...` selects GEMM shapes.
- `CONV_CASES` selects Conv2D cases.
- `CONV_MASK=4` runs only our Conv2D (the official kernel takes most of the simulation time).

The RTL model simulates about 5,500 cycles per second. Do not build more than one Bazel output base at a time on a machine with 32 GB of memory.

This is an independent project, not a Google product.
