# Coral NPU kernels: report

Google's [Coral NPU](https://github.com/google-coral/coralnpu) is an open-source NPU design. It has:
- a RISC-V scalar core;
- an RVV 1.0 vector unit (VLEN = 128 bits);
- an experimental matrix engine, VME (the Zvt extension), with a 64-PE array.

This project writes int8 kernels for it, in the order below. Each one is compared with the official kernel in the same repository, run on the same inputs:
- matrix multiplication on the vector unit;
- matrix multiplication on the matrix engine;
- 2D convolution on the matrix engine.

All cycle counts come from the cycle-accurate Verilator model of the RTL at commit `1a274a0` (2026-12-09). The cycle counter (`mcycle`) is read around each kernel call. The model is deterministic, so one run per shape is exact. The functional simulator in the repository (MPACT npusim) does not model timing and is not used for any number here.

## Results

| kernel | official kernel (MAC/cycle) | ours (MAC/cycle) | speedup | limit of the hardware (MAC/cycle) |
|---|---|---|---|---|
| int8 GEMM, vector unit, 64x256x256 | 7.41 | 7.86 | 1.06x | 11.1 (best instruction mix measured) |
| int8 GEMM, vector unit, 64x512x32 | 4.86 | 7.05 | 1.45x | |
| int8 GEMM, matrix engine, 64x512x64 | 7.42 (vector unit) | 172.5 | 23.2x | 177 with output stores, 204.8 load bound, 256 peak |
| int8 GEMM, matrix engine, 128x256x128 | 7.38 (vector unit) | 151.0 | 20.5x | 157 with output stores |
| int8 Conv2D, 12 shapes in total | 0.61 | 21.2 | 34.8x (15.6x to 136x per shape) | |

Every output is exact:
- GEMM is compared with NumPy int32 matrix products.
- Conv2D is compared with a NumPy model of TFLite's int8 per-channel convolution, which matches the TFLM reference kernel bit for bit (checked in the simulator on three cases).

## 1. The machine, measured

The tables below come from microbenchmarks (`kernels/microbench*.cc`, `kernels/vme_bench.cc`). Each one runs a loop body for two iteration counts and takes the difference, so the start-up and drain costs cancel. The register-transfer level (`hdl/verilog/rvv`) gives the structure; the microbenchmarks give the timing.

### Vector unit

| fact | value | where it matters |
|---|---|---|
| vector MAC units | 2, one 128-bit register per micro-op per cycle | int8 x int8 -> int16 products: 16 MAC/cycle |
| vector ALUs | 2 | the int16 -> int32 widening adds |
| dispatch | at most 3 micro-ops per cycle (DISPATCH3), 2 vector instructions decoded per cycle | the exact-int32 limit: 12 MAC/cycle |
| instruction issue | about 1.3 to 1.5 instructions per cycle, scalar ones included | instruction count is a first-order cost |
| MAC and ALU latency | 4 cycles; dispatch is in order and stalls on read-after-write | a dependent instruction must be about 8 micro-ops behind |
| vector load | about 2 cycles + 1 cycle per 16 bytes (m1: 3 cycles, m8: 10 cycles); a load in flight blocks the work behind it | few, large loads |
| strided vector load | 18 cycles for 16 bytes | avoid |
| scalar `lw` | 4 cycles latency | load operands one step ahead |
| `vsetvli` | about 0.5 cycles | small |
| reorder buffer | 16 micro-ops | |

### Matrix engine (VME)

| fact | value |
|---|---|
| one `vtmms` (int8, 16x16x4 into a 16x16 int32 tile) | every 4 cycles, back to back: 256 MAC/cycle |
| int32 accumulator tiles | only tiles 0, 4, 8, 12 (a 16x16 int32 tile spans four tile registers); other indices raise an illegal-instruction trap |
| operands | come from vector registers: the 4 k-rows of a 16-wide block at `v, v+2, v+4, v+6`; odd bases (`v9`, `v17`) work, so one 128-byte load holds two blocks |
| `vtse32`, one tile row to memory | 6 cycles (moving it to vector registers and storing: 7) |
| tile transpose (`vtle8` rows in, `vtse8` columns out) | about 130 cycles per 16x16 int8 block |

## 2. int8 GEMM on the vector unit

For an exact int32 result, the official kernel sums two int8 products in int16 (`vwmul` + `vwmacc`), then widens into int32 (`vwadd.wv`). That is 0.25 micro-ops per MAC. With 3 micro-ops per cycle it gives at most 12 MAC/cycle. The fastest instruction mix measured with no dependencies reaches 11.1.

| version | idea | 16x256x256 MAC/cycle |
|---|---|---|
| official | one GEMV per row of A, m4 instructions | 7.40 |
| v1 | 4x16 tile, B reused by 4 rows, m1 instructions | 2.85 |
| v2 | B packed, 2x32 tile, one m8 load per 4 k | 4.58 |
| v2, A read with `lw` | a 4-byte `memcpy` had been compiled into `vle8` + `vmv.x.s`, which waits for the vector pipeline | 6.91 |
| v2, k-loop in one asm block | | 7.16 |
| v3 | 1x64 tile, B packed in k-pairs, one whole-register load (`vl8re8`, no `vsetvli`) per pair | 7.85 |

The lesson came from the timing model. On this core, the number of instructions and the read-after-write distance matter more than reusing loaded data across rows. A tile that saves loads but needs more instructions loses.

For N <= 32 the 1x64 tile wastes half its lanes, so the dispatcher uses a 2x32 tile with one m4 load per k-pair shared by both rows: 1.45x the official kernel on 64x512x32.

Final comparison (all 32 shapes in `results/run17_final.txt`): 1.04 to 1.07x on large shapes, 1.45x for N = 32, up to 1.47x on small shapes with tails. GEMV with K <= 5 is slower (0.36 to 0.87x): at a few hundred MACs, the fixed cost of a tile dominates.

## 3. int8 GEMM on the matrix engine

Only four int32 accumulator tiles exist. The most reuse they allow is a 2x2 block of tiles, 32x32 of C. Each step of 4 k needs 128 bytes of A and 128 bytes of B for 4,096 MACs. A `vl8re8` loads 128 bytes in 10 cycles, so the stream is bound at 4,096 / 20 = **204.8 MAC/cycle**, 80% of the 256 peak.

Layout:
- Both operands are k-major in 32-wide panels: for each k, 32 bytes.
- One `vl8re8` then holds the low 16 rows at base `v` and the high 16 at `v+1`, which is exactly the operand layout of `vtmms`.

| step design | cycles per step | MAC/cycle |
|---|---|---|
| load A, load B, 4 `vtmms` | 26 | 157.5 |
| same, two register buffers | 26 | 157.5 |
| software pipelined: the next step's loads before this step's `vtmms` | 20 | 204.8 = the load bound |

A full block also writes 64 rows of int32 results (`vtse32`, 6 cycles each). That puts the bound at about 157 MAC/cycle for K = 256 and 177 for K = 512.

| MxKxN | official vector kernel | ours, matrix engine | speedup |
|---|---|---|---|
| 64x512x64 | 7.42 | 172.5 | 23.2x |
| 128x256x128 | 7.38 | 151.0 | 20.5x |
| 64x256x256 | 7.41 | 151.3 | 20.4x |
| 32x256x32 | 4.79 | 142.4 | 29.7x |

The kernel reaches 96 to 97% of the bound that includes the output stores.

**Small M (M <= 16).** A 32-row block leaves half the PE rows idle. A 16x64 block (the 4 tiles along N) is used instead:
- A16 layout: one 128-byte chunk holds two k-steps, so nothing loaded is padding.
- B groups rotate through 3 register buffers.

Results:
- 16x512x64: 130.9 MAC/cycle (32-row block: 91.5).
- 16x256x256: 118.5 MAC/cycle.
- GEMV 1x512x64: 9.0 MAC/cycle, 1.2x the official kernel.

**Packing A.** The matrix engine needs A k-major. A is transposed with the engine itself: `vtle8` loads 16 rows of a 16x16 block into a tile, and `vtse8` stores its 16 columns. This is 35x faster than scalar code (64x256: 8,346 cycles against 298,556).

Stale data in edge blocks cannot change the result:
- Rows past M only reach C rows that are never stored.
- Columns past K meet rows of B that are zero.

In a chain of layers, the previous layer can write its output column-wise (`vtse32` with column access), so A arrives k-major and needs no packing.

## 4. int8 Conv2D on the matrix engine

TFLite int8 per-channel Conv2D, NHWC, bit-exact with TFLM.

**Implicit im2col.** When the input has a multiple of 16 channels, each 16-wide block of the im2col matrix is 16 contiguous bytes of the input. The tile transpose therefore reads straight from the NHWC tensor, and no im2col buffer is built.

**Padding.** With padding, the input is first copied into a buffer whose border holds `-input_offset`. A padded position then contributes `(x + input_offset) * w = 0`, as in TFLite.

**Bias.** `input_offset * sum(w)` is folded into the bias, so the engine multiplies raw int8 values. The int32 sum before requantization is identical.

**Requantization.** The official vectorized `PostprocessAcc` does it.

**Timing.** Weight preparation (packing, weight sums, shift tables) is outside the timer, as the official kernel's weight repack is. Packing the activations, the GEMM and the requantization are inside.

| input x filter, stride, padding | MACs | official cycles | ours cycles | speedup | ours: pack / GEMM / requant |
|---|---|---|---|---|---|
| [1,10,10,48]x[48,4,4,48] s1 SAME | 3,686,400 | 1,578,351 | 101,369 | 15.6x | 54,231 / 33,171 / 13,853 |
| [1,10,10,48]x[48,4,4,48] s1 VALID | 1,806,336 | 903,672 | 53,206 | 17.0x | 29,553 / 16,622 / 6,917 |
| [1,10,10,48]x[16,4,4,48] s1 VALID | 602,112 | 1,311,602 | 41,032 | 32.0x | 29,553 / 8,232 / 3,133 |
| [1,10,10,16]x[48,4,4,16] s1 VALID | 602,112 | 1,300,985 | 25,814 | 50.4x | 12,401 / 6,382 / 6,917 |
| [1,10,10,48]x[48,4,4,48] s2 VALID | 589,824 | 288,759 | 15,612 | 18.5x | 7,429 / 5,640 / 2,429 |
| [1,8,8,32]x[32,4,4,32] s1 VALID | 409,600 | 759,619 | 15,647 | 48.5x | 10,457 / 3,049 / 2,027 |
| [1,8,8,16]x[48,4,4,16] s1 VALID | 307,200 | 888,881 | 13,187 | 67.4x | 6,169 / 3,251 / 3,653 |
| [1,10,10,16]x[16,3,3,16] s1 SAME | 230,400 | 3,563,719 | 26,127 | 136.4x | 15,876 / 3,893 / 6,244 |
| [1,10,10,16]x[16,4,4,16] s1 VALID | 200,704 | 495,287 | 18,760 | 26.4x | 12,401 / 3,112 / 3,133 |
| [1,8,8,16]x[16,3,3,16] s1 VALID | 82,944 | 1,470,906 | 10,767 | 136.6x | 6,398 / 1,915 / 2,340 |
| [1,8,8,8]x[16,3,3,8] s1 SAME | 73,728 | 1,491,102 | 80,320 | 18.6x | 74,796 / 1,362 / 4,048 |
| [1,10,10,16]x[16,4,4,16] s2 VALID | 65,536 | 169,430 | 6,311 | 26.8x | 3,109 / 1,968 / 1,120 |
| all 12 | 8,656,896 | 14,222,313 | 408,152 | 34.8x | |

The first nine shapes are the official conv test cases. The last three were added: SAME padding, and 8 input channels, which takes the explicit im2col path.

**The official kernel's speed by path.**
- Its specialized 4x4 path for 48 channels reaches about 2 MAC/cycle.
- Its other 4x4 paths reach 0.4 to 0.5.
- 3x3 filters fall back to a generic path at about 0.06.

**Where our time goes.** About half is packing the activations, a third the GEMM, the rest requantization. These layers have 16 to 100 output pixels, and the GEMM pads them to multiples of 32.

**Packing history.**
- v1: about 860 cycles per 16x16 block. Every asm statement clobbered memory, so the compiler reloaded global state for each row.
- v2: 500 cycles, with locals instead of globals.
- v3: about 150 to 190 cycles, with a padded input, the 16 input pointers in registers, and each block one unrolled sequence.

## 5. How it was measured

- **Model and inputs.**
  - Verilator model of `RvvCoreMiniHighmemAxi` (vector-unit GEMM) and `VmeCoreMiniHighmemAxi` (matrix engine): 1 MB instruction and 1 MB data memory, all buffers in data memory.
  - Inputs are random int8 in [-127, 127] for GEMM (the official test's range), and the official test's generators for Conv2D.
- **Same inputs, same core.** Official and ours run in the same program on the same inputs. For the matrix-engine runs, the official vector kernel runs on the same core.
- **Timing.**
  - `mcycle` is read before and after each call; the last store is fenced before the second read.
  - Weight packing is reported separately and not counted, as in the official tests.
  - Activation packing is counted wherever the kernel needs it.
- **Reference.** The Conv2D reference is NumPy: TFLite's integer math (SaturatingRoundingDoublingHighMul, rounding divide by a power of two, int32 wrap). In the simulator, it equals the TFLM `reference_integer_ops::ConvPerChannel` output on three cases. Running TFLM on every case would take hours: the RTL model simulates about 5,500 cycles per second.
- **Prediction before measurement.** Every run is in `docs/log.md` with its prediction written before it ran. Some predictions were wrong, and the log says why.

## 6. What is left

- Explicit im2col (input channels not a multiple of 16) is scalar: 74,796 of the 80,320 cycles of the IC = 8 case.
- Requantization could read tiles directly instead of a round trip through int32 memory.
- Fusing the activation packing into the previous layer's output (column-wise tile stores) would remove half the Conv2D time.
- The matrix-engine GEMM is bound by the 128-bit load path. Beyond that, only fewer bytes per MAC can help, for example int4 weights.
