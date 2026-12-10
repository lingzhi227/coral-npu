# Log

## 2026-12-09 setup
- Official repo: github.com/google-coral/coralnpu @ 1a274a0 (2026-12-09).
- Container: official `utils/coralnpu.dockerfile` (Debian trixie, Bazel 9.1.0, clang-19).
- Workstation: 36 cores, 31 GB.

### Hardware limits read from the RTL (hdl/verilog/rvv)
- VLEN = 128 bits. 2 vector MAC units (`NUM_MUL=2`), 2 ALUs, 2 LSU ports,
  1 permute/reduction unit. Each uop works on one 128-bit register.
- Dispatch: `DISPATCH3` is defined, so at most 3 uops dispatched per cycle in
  total, and at most 2 vector instructions decoded per cycle.
- So for int8 x int8 products:
  - `vwmul/vwmacc` e8 -> e16: 8 MACs per uop -> MAC-unit peak 16 MAC/cycle.
  - `vwmacc` e16 -> e32: 4 MACs per uop -> 8 MAC/cycle.
- Exact int32 accumulation (official scheme: two int8 products in int16, then
  `vwadd.wv` into int32) costs per lane per 2 MACs: 0.25 MAC uop + 0.25 ALU uop
  (+ loads). With 3 uops/cycle that is at most 12 MAC/cycle without loads,
  9.6 MAC/cycle if every B element is loaded once per use (GEMV).
- To be confirmed by microbenchmarks.

## Run 1: microbenchmarks (kernels/microbench.cc), prediction before running
Assumes 1 uop = one 128-bit register, 2 MAC uops/cycle, 2 ALU uops/cycle, 3 dispatched uops/cycle.
| benchmark | uops/iter | predicted cyc/iter | predicted rate |
|---|---|---|---|
| vwmul.vx e8m2 x4 | 16 | 8 | 16 MAC/cycle |
| vwmacc.vx e8m2 x4 | 16 | 8 | 16 MAC/cycle |
| vwadd.wv e16m2 x4 | 16 | 8 | 8 elem/cycle |
| vwmacc.vx e16m2 x4 | 16 | 8 | 8 MAC/cycle |
| vmacc.vx e8m4 x4 | 16 | 8 | 32 MAC/cycle |
| vle8.v m4 x4 | 16 | 16 (1 LSU uop/cycle) or 8 | 16 or 32 B/cycle |
| official body, no loads | 32 | 10.7 (dispatch) | 12 MAC/cycle |
| official body, with loads | 40 | 13.3 (dispatch) | 9.6 MAC/cycle |

### Run 1 results (microbench, verilator RvvCoreMiniHighmemAxi)
| benchmark | cyc/iter | rate | vs prediction |
|---|---|---|---|
| vwmul.vx e8m2 x4 | 8.00 | 16 MAC/c | as predicted |
| vwmacc.vx e8m2 x4 | 8.00 | 16 MAC/c | as predicted |
| vwadd.wv e16m2 x4 | 8.00 | 8 elem/c | as predicted |
| vwmacc.vx e16m2 x4 | 8.00 | 8 MAC/c | as predicted |
| vmacc.vx e8m4 x4 | 8.00 | 32 MAC/c | as predicted |
| vle8.v m4 x4 | 24.00 | 10.67 B/c | slower: 1.5 cycles per 16-byte load uop |
| official body, no loads | 13.00 | 9.85 MAC/c | predicted 10.7 cyc: +2.3 (2 vsetvli? chain?) |
| official body, with loads | 16.00 | 8.00 MAC/c | predicted 13.3 cyc: loads cost more |

Takeaways: MAC/ALU units run at 2 uops/cycle as the RTL says. Vector loads are
the surprise (0.67 uop/cycle). Next: measure vsetvli cost and load variants.

## Run 2: official vs ours v1 (4x16 tile), prediction
Ours v1 per k-pair: 2 load uops + 16 MAC + 16 ALU uops + 2 vsetvli for 128 MACs.
Expect about 13 cycles per k-pair (same overheads as the official body, but
loads are 2 uops instead of 8): about 9.5-10 MAC/cycle for M >= 4.
Official: about 8 MAC/cycle in its main loop, lower with tails.

### Run 2 results: official vs ours v1 (4x16 tile, m1 instructions)
| MxKxN | official MAC/c | ours v1 MAC/c | speedup |
|---|---|---|---|
| 1x64x512 | 7.08 | 6.42 | 0.91x |
| 1x512x64 | 7.39 | 6.76 | 0.91x |
| 4x64x512 | 7.08 | 2.79 | 0.39x |
| 16x256x256 | 7.40 | 2.85 | 0.39x |
| 64x256x256 | 7.41 | 2.85 | 0.39x |
All outputs exact (both kernels). Prediction was wrong: ours v1 needs ~45
cycles per k-pair (16 vector instructions), ~2.8 cycles per vector instruction.
The cost is per instruction, not per uop: small (m1) instructions are bad here.

### Run 3 results (microbench2)
| benchmark | cyc/iter | rate |
|---|---|---|
| tile4 k-pair compute, 2 vsetvli | 14.50 | 8.83 MAC/c |
| same, no vsetvli | 13.50 | 9.48 MAC/c |
| same, 4 vsetvli | 15.50 | 8.26 MAC/c |
| vle8 m1 x16 (same or sequential addresses) | 48.00 | 5.33 B/c (3 cycles per load) |
| vle8 m8 x2 | 20.00 | 12.8 B/c (10 cycles per load) |
| vle32 m4 x4 | 24.00 | 10.67 B/c (6 cycles per load) |
| 4 vle8 m1 + 8 independent vwmul m1 | 12.00 | MACs hidden under loads |
| vse32 m4 x4 | 28.00 | 9.14 B/c |
| lw x16 (same dest reg) | 64.00 | 4 cycles each (latency) |
| vlse8 m1 stride 64 | 144 per 8 | 18 cycles per strided load |
Model: a vector load costs about 2 cycles + 1 cycle per 16 bytes. vsetvli about
0.5 cycle. So: few, large loads; m1 loads are 3x worse per byte than m8.

## Run 4: ours v2 (packed B, 2x32 tile, m8 loads), prediction
Per 4 k-steps of a 2x32 tile: one m8 load (10 cycles, overlapped), 32 MAC uops,
32 ALU uops, 5 vsetvli: 72 uops, about 26 cycles per 256 MACs -> 9.5-10 MAC/c.
M == 1 (1x32 tile): 40 uops per 128 MACs, about 15 cycles -> 8.5 MAC/c.

### Run 4 results: v2 slower than official (4.58 vs 7.40 MAC/c on 16x256x256)
Disassembly (results/gemm_v2.dis): clang compiled the 4-byte `memcpy` that
reads A bundles into `vle8.v v1` + `vmv.x.s`: a vector load and a vector-to-
scalar move in every k-group. The move waits on the vector pipeline, so each
group serialised. v1 had the same problem (load_u32). Official code reads A
with a plain pointer cast (lw). Fix: inline `lw`.
Packing B with scalar code is slow (1.26M cycles for 256x256); it is a one-off
per weight matrix and is not in the kernel time. To be vectorised later.

## Run 5: v2 with lw bundles, prediction
16x256x256: 9.5-10 MAC/c (same model as run 4 prediction).

### Run 5 results: v2 with lw (16x256x256: 6.91 MAC/c, official 7.40)
### Runs 6-9: microbench3/4 (where do the cycles go?)
| body (per 4 k-steps of a 2x32 tile, 256 MACs) | cycles |
|---|---|
| two k-pairs, compute only | 26 (13 each = 9.85 MAC/c) |
| + one m8 load of the packed B group | 29 |
| + 2 lw + 6 srli (real asm body) | 30 |
| same 32 uops with no MAC->ALU dependency | 23 (11.5 per pair = 11.1 MAC/c) |
| real kernel loop (compiler loop around the asm) | 36 (from K=256 vs K=512) |
Software pipelining the widen (two temp sets) was slower (16 per pair):
more vsetvli and a longer accumulate chain. keep-vl vsetvli = same cost.
Per-tile fixed cost about 176 cycles (zero, stores, drain).

## Run 11: k-loop as one asm block, prediction
Loop cost should drop from 36 to about 31 cycles per group: 16x256x256 about
8 MAC/c (official 7.40).

### Run 11 results: asm k-loop, 2x32: 35 cycles/group (from 36); 16x256x256 7.16 MAC/c.
### Run 12: same body in a C loop with advancing pointers: 35.2 (fixed B too),
so the extra cost is loop/instruction overhead, not addresses.
### Run 13: timing model (microbench5)
| test | result |
|---|---|
| 16 independent m1 vadd / vmul / mixed | 12 cycles: about 1.33-1.5 instructions per cycle, scalar included |
| dependent vadd chain, vmacc chain | 4 cycles per instruction: ALU and MAC latency 4 |
| vmul -> vadd adjacent | 4 cycles per pair: in-order dispatch stalls on RAW |
| vmul x8 then vadd x8 | 12 cycles: no stall when 8 instructions apart |
| vle8 m8 then 16 independent vadd | 19 (load alone 10): long loads block work behind them |
Conclusion: instruction count is a first-order cost here (fetch/issue about
1.5 per cycle). v2 used 33 instructions per 256 MACs; official 1x64 uses 12 per 128.

## Run 14: v3 = 1x64 tile, B packed in k-pairs, whole-register load, prediction
About 9 instructions per 128 MACs, compute about 13 cycles (as official compute
body), load mostly overlapped: 8.5-9.5 MAC/c on large shapes (official 7.4).

### Run 14 results: v3 beats official on every shape tested (all exact)
| MxKxN | official | v3 | speedup |
|---|---|---|---|
| 1x512x64 | 7.39 | 7.73 | 1.05x |
| 16x256x256 | 7.40 | 7.86 | 1.06x |
| 2x512x64 | 7.37 | 7.83 | 1.06x |
| 3x64x33 | 2.17 | 3.67 | 1.69x |
| 4x4x33 | 0.99 | 1.50 | 1.52x |
| 4x5x97 | 1.85 | 2.41 | 1.30x |
| 1x5x97 | 1.84 | 1.61 | 0.88x |
16.5 cycles per k-pair vs 13 compute-only: the m8 load right before the vwmul is exposed.

## Run 15: v3b (two m4 loads one pair ahead), prediction
Loads hidden under the previous pair: about 13.5-14 cycles per pair, 9-9.5 MAC/c.

### Run 15 results: v3b (pipelined m4 loads) slower than v3 (16x256x256: 7.60 vs 7.82).
Loads in flight block dispatch of the uops behind them, so moving them between
compute instructions stalls compute too. Lesson: reduce load work per MAC.

## Run 16: v4 = 2x32, one m4 pair load shared by 2 rows, double-buffered B
Prediction: about 28-30 cycles per 256 MACs: 8.5-9 MAC/c on large shapes.

### Run 16 results: v4 (2x32 shared loads) 6.99 on 16x256x256 (v3 7.82), but
1.42x official on 2x512x32 where v3 wastes half its 64 lanes (0.81x).
So: dispatch by shape. N <= 32 -> v4, else v3. Packing vectorized.

## Run 17: final comparison, all official shapes + large, lz_gemm (dispatcher)

### Run 17 results (results/run17_final.txt), all outputs exact
- Large shapes (16..64 x 128..512 x 128..512): 7.69-7.88 MAC/c vs official
  7.08-7.41: 1.04-1.07x.
- N = 32 (16x512x32, 64x512x32): 7.03-7.05 vs 4.85: 1.45x.
- M = 4 small shapes: 0.98-1.47x (most 1.1-1.25x).
- M = 1 with K <= 5 (tens of MACs): 0.36-0.87x; fixed tile overhead dominates.
- Vectorized packing: 14.5K cycles for 256x256 (scalar was 1.25M).

## Where this stands against the hardware limit
| level | MAC/cycle | source |
|---|---|---|
| MAC units, int8 x int8 -> int16 (2 uops/cycle x 8) | 16 | RTL + run 1 (measured exactly) |
| exact int32, dispatch bound (3 uops/cycle, 0.25 uop/MAC) | 12 | RTL |
| best instruction mix measured, no dependencies | 11.1 | run 8 (s6) |
| ours, large shapes | 7.86 | run 17 (71% of 11.1) |
| official, large shapes | 7.41 | run 17 (67% of 11.1) |
The gap from 11.1 to 7.9: RAW stalls (latency 4, in-order dispatch), the B
load in front of each k-pair, and per-instruction cost (about 1.5 per cycle).

## VME (matrix engine) phase, 2026-12-09
Model: our `vme_highmem_model` (kernels/BUILD) built from the official
VmeCoreMiniHighmemAxi configuration (RVV + Zvt, 1 MB ITCM / 1 MB DTCM).
Geometry from RTL: TE=16, 64 PEs, PROCESS_DELAY 4: a 16x16x4 int8 vtmms in
4 cycles = 256 MAC/cycle. No official performance-level VME kernel exists
(only functional tests), so the baselines are the official RVV int8 matmul,
our RVV GEMM, and the hardware peak.

### Runs 18-20 (kernels/vme_bench.cc)
- Tiles 1-3, 5-7, ... are illegal for int32 accumulators (mcause 2 on vtzero 3):
  a 16x16 int32 tile spans 4 tile registers, so only 0, 4, 8, 12.
- int8 signed matmul correct for bases (v8, v16) and odd "half-hi" bases
  (v9, v17): one vl8re8 holds two 16-wide operand blocks.
| test | cycles | MAC/cycle |
|---|---|---|
| vtmms back to back (4, 2 or 1 tiles) | 4.00 each | 256 (peak) |
| 2x2 step: 2 vl8re8 + 4 vtmms | 26 per step | 157.5 |
| same, double-buffered registers | 26 per step | 157.5 |
| software pipelined (next loads before current vtmms) | 20 per step | 204.8 |
| loads only (4 x vl8re8) | 20 per step | 204.8 = load bound |
| pipelined with m4 loads | 24 per step | 170.7 |
| tile readback: vtmv.v.t + vse32 | 7 per row | |
| tile readback: vtse32 | 6 per row | |
Limit for a GEMM streamed from DTCM: 4 accumulator tiles -> best reuse is a
2x2 block (32x32 of C) -> 256 B per 4096 MACs -> 12.8 B/cycle load -> 204.8
MAC/cycle (80% of the PE peak).

## Run 21: VME GEMM, prediction
32x32 block = steps x 20 cycles + about 400 (zero, config, 64 vtse32 rows).
64x256x64: about 156 MAC/c; 64x512x64: about 177 MAC/c; about 20-24x the
official RVV kernel. A^T packing is reported separately.

### Run 21 results: VME GEMM (all outputs exact, incl. tails 33x70x45, 4x5x97)
| MxKxN | official RVV | our RVV | our VME | VME/official |
|---|---|---|---|---|
| 64x512x64 | 7.42 | 7.93 | 172.5 | 23.2x |
| 64x256x64 | 7.32 | 7.85 | 149.0 | 20.4x |
| 128x256x128 | 7.38 | 7.86 | 151.0 | 20.5x |
| 64x256x256 | 7.41 | 7.86 | 151.3 | 20.4x |
| 16x256x256 | 7.40 | 7.85 | 85.0 | 11.5x (half of the 32-row block idle) |
| 1x512x64 | 7.40 | 7.74 | 6.1 | 0.8x (GEMV: 1/32 of the rows used) |
Predictions (156 / 177 MAC/c for K=256 / 512) held: 149-151 / 172.5.
Bound including the 64 vtse32 rows per 32x32 block: K=256 about 157,
K=512 about 177, so the kernel is at 96-97% of what the LSU allows.
Scalar A^T packing was 40x the GEMM (298K cycles for 64x256).

### Run 22: A^T packing with the tile transpose path (vtle8 rows, vtse8 columns)
| A | scalar | VME transpose |
|---|---|---|
| 64x256 | 298,555 | 8,477 (35x) |
| 128x256 | 597,083 | 16,909 (35x) |
| 33x70 (mostly edges, scalar) | 67,161 | 18,149 |
In a layer chain the previous layer can write its output column-wise
(vtse32 column access), so A arrives k-major and needs no packing.

### Run 23: final VME comparison (results/run23_vme_final.txt)
Same as run 21, plus a fence at the end of the VME GEMM and a sentinel fill of
the packed-A buffer before the transpose packing: every output still exact, so
the transpose path writes every byte. GEMM cycles unchanged.
End to end with A packed by the tile transpose (B = weights, packed offline):
| MxKxN | official RVV | VME pack A + GEMM | speedup | + pack B too |
|---|---|---|---|---|
| 64x256x256 | 566,409 | 36,072 | 15.7x | 8.7x |
| 128x256x128 | 568,521 | 44,426 | 12.8x | 9.7x |
| 64x512x64 | 282,505 | 28,376 | 10.0x | 6.6x |

## Run 24: small-M path (M <= 16): 16x64 blocks, A16 layout (two k-steps per
128-byte chunk), B groups rotating through 3 register buffers. Prediction:
load bound about 164 MAC/c. Results (all exact, results/run24_small_m.txt):
| MxKxN | 32x32 path | small-M path | vs official |
|---|---|---|---|
| 16x256x256 | 85.0 | 118.5 | 16.0x |
| 16x512x64 | 91.5 | 130.9 | 17.6x |
| 8x256x128 | 44.9 | 64.2 | 8.7x |
| 1x512x64 | 6.1 | 9.0 | 1.2x (beats our RVV 7.74) |
In-loop about 27.8 cycles per step (bound 25); the 64 tile-row stores per block
cost the rest.

## Run 25: all A packing through the tile transpose, edges included
Rows >= M and columns >= K may hold stale bytes: they only reach C rows that
are never stored, or meet zero rows of B, so results stay exact (they are).
Packing cycles: 33x70 18,148 -> 2,201; 1x512 (A16) 75,296 -> 6,990;
8x256 (A16) 48,416 -> 4,079.

## Run 26: Conv2D on VME vs official optimized conv (sw/opt/litert-micro), bit-exact vs TFLM
Ours: implicit im2col (tile transpose reads 16-byte runs straight from the
NHWC input when IC % 16 == 0; padded positions read -input_offset), VME GEMM,
official PostprocessAcc for requant; input_offset * sum(w) folded into the bias.
Weight preparation outside the timer, as for the official repack.
Prediction for [1,10,10,48] x [48,4,4,48] stride 1 (49 px, K=768, OC=48):
pack about 25K, GEMM about 17K (64x64 padded: 57% of the blocks useful),
requant about 3K: about 45K cycles. Official not known yet.

### Runs 26-30: running the comparison
- Run 26: the first two cases were exact (official and VME). But the TFLM reference is
  scalar (about 14 cycles per MAC): 2.9M cycles for case 0. At about 5.5K
  simulated cycles per second the full set would take hours, and the Bazel
  1-hour test timeout would kill it.
- The reference moved to numpy, using the TFLite ConvPerChannel math (SRDHM, rounding
  divide by a power of two, int32 wrap). It was checked bit-exact against TFLM on cases 8 and 11;
  case 0 was already checked in run 26. Official and VME are compared to it.
- Run 27: the Bazel shard variables do not reach the cocotb process, so all 4
  shards ran the same cases, one after another. Replaced by CONV_CASES groups
  in separate Bazel output bases.
- Three extra output bases building at once (36 jobs each) ran the machine
  out of memory. At 20:17 the kernel OOM-killed the main Bazel server, and its
  stale process blocks that workspace. Now at most one build runs at a time
  (--jobs=16), and a memory guard (scripts/memguard.sh) stops the extra
  build when less than 3 GB is available.

### Runs 28 -> 31: activation packing for conv
- v2 (locals instead of globals): case 10 pack took 169K cycles (about 500 per 16x16 block).
- v3:
  - padded copy of the input (border = -input_offset), so all reads are in bounds;
  - the 16 input pointers stay in registers;
  - each block is one unrolled asm sequence.

| case | v1 pack | v3 pack | v3 total (pack+gemm+requant) |
|---|---|---|---|
| [1,10,10,16]x[16,4,4,16] | 55,486 | 12,401 | 18,760 |
| [1,10,10,48]x[48,4,4,48] SAME | 169,307 (v2) | 54,231 | 101,369 |

All 12 cases are exact against the numpy reference (results/run31_vme_conv_v3.txt).
The IC=8 case uses the scalar im2col fallback (74.8K pack); it still needs vectorizing.

### Run 30 + 31: Conv2D, official vs ours (official cycles from run 30, ours with v3 packing from run 31)
All outputs exact for both against the numpy reference; numpy == TFLM checked on cases 8 and 11.
| case (input x filter, stride, padding) | MACs | official cycles | ours cycles | official MAC/c | ours MAC/c | speedup | ours: pack / GEMM / requant |
|---|---|---|---|---|---|---|---|
| [1, 10, 10, 48]x[48, 4, 4, 48] s(1, 1) SAME | 3686400 | 1578351 | 101369 | 2.34 | 36.4 | 15.6x | 54231 / 33171 / 13853 |
| [1, 10, 10, 48]x[48, 4, 4, 48] s(1, 1) VALID | 1806336 | 903672 | 53206 | 2.00 | 33.9 | 17.0x | 29553 / 16622 / 6917 |
| [1, 10, 10, 48]x[16, 4, 4, 48] s(1, 1) VALID | 602112 | 1311602 | 41032 | 0.46 | 14.7 | 32.0x | 29553 / 8232 / 3133 |
| [1, 10, 10, 16]x[48, 4, 4, 16] s(1, 1) VALID | 602112 | 1300985 | 25814 | 0.46 | 23.3 | 50.4x | 12401 / 6382 / 6917 |
| [1, 10, 10, 48]x[48, 4, 4, 48] s(2, 2) VALID | 589824 | 288759 | 15612 | 2.04 | 37.8 | 18.5x | 7429 / 5640 / 2429 |
| [1, 8, 8, 32]x[32, 4, 4, 32] s(1, 1) VALID | 409600 | 759619 | 15647 | 0.54 | 26.2 | 48.5x | 10457 / 3049 / 2027 |
| [1, 8, 8, 16]x[48, 4, 4, 16] s(1, 1) VALID | 307200 | 888881 | 13187 | 0.35 | 23.3 | 67.4x | 6169 / 3251 / 3653 |
| [1, 10, 10, 16]x[16, 3, 3, 16] s(1, 1) SAME | 230400 | 3563719 | 26127 | 0.06 | 8.8 | 136.4x | 15876 / 3893 / 6244 |
| [1, 10, 10, 16]x[16, 4, 4, 16] s(1, 1) VALID | 200704 | 495287 | 18760 | 0.41 | 10.7 | 26.4x | 12401 / 3112 / 3133 |
| [1, 8, 8, 16]x[16, 3, 3, 16] s(1, 1) VALID | 82944 | 1470906 | 10767 | 0.06 | 7.7 | 136.6x | 6398 / 1915 / 2340 |
| [1, 8, 8, 8]x[16, 3, 3, 8] s(1, 1) SAME | 73728 | 1491102 | 80320 | 0.05 | 0.9 | 18.6x | 74796 / 1362 / 4048 |
| [1, 10, 10, 16]x[16, 4, 4, 16] s(2, 2) VALID | 65536 | 169430 | 6311 | 0.39 | 10.4 | 26.8x | 3109 / 1968 / 1120 |
| all 12 | 8656896 | 14222313 | 408152 | 0.61 | 21.2 | 34.8x | |
