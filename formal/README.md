# formal/: formal verification of two Coral NPU vector-backend blocks

Proofs with open-source tools on Google's [Coral NPU](https://github.com/google-coral/coralnpu) RTL (Apache-2.0),
commit `1a274a0`, read unchanged from `coralnpu/`. Tools: Yosys 0.72 with the yosys-slang SystemVerilog front end,
SymbiYosys 0.71 and the SMT solver Bitwuzla, all from the YosysHQ oss-cad-suite release of 2026-12-17.

Two shared building blocks of the RVV backend (`hdl/verilog/rvv/common/`) are covered:

- **`multi_fifo`**, the FIFO that takes up to M elements and gives up to N per cycle. In the default build it holds
  the vector ROB, the command and uop queues and every reservation station.
- **`arb_round_robin`**, the round-robin arbiter that sends the results of the divide and permute/reduce units to
  the ROB (and four floating-point result paths when ZVE32F is on).

Run everything (about 30 seconds):

    git clone https://github.com/google-coral/coralnpu.git && (cd coralnpu && git checkout 1a274a0)   # once
    PATH=/path/to/oss-cad-suite/bin:$PATH formal/run_all.sh          # or: formal/run_all.sh multi_fifo/uopq

`run_all.sh` first checks that the four RTL files under test are identical to upstream `1a274a0`
(`multi_fifo.sv`, `cdffr.sv`, `arb_round_robin.sv`, `edff.sv`).

## Method

- **k-induction** (`mode prove`) proves a property for every cycle of every run, with no bound. The base case checks
  the first k cycles after reset; the inductive step shows that from any state where all assertions held, they hold
  one cycle later. Every proof here closes with k = 1.
- **Cover** (`mode cover`) finds a trace from reset to a given situation: a full FIFO, M pushes and N pops in one
  cycle, a pop across the end of the array, the worst-case wait at the arbiter. A cover that is reached shows that
  the assumptions do not rule the situation out, so the properties about it are not vacuous.
- **One tracked element, chosen freely.** A free input picks one pushed element to follow. Since the solver may pick
  any of them, "the k-th element out is the k-th in" is proven for every k.
- **Each parameter set that the default build uses** is a task of its own: `multi_fifo` has 10, the arbiter 3
  (REQ_NUM 2, 3, 4). The element type is 8 bits here; the module never inspects the data, it only stores and moves
  it.
- **Negative checks.** Two tasks drop one assumption each and must fail, to show what that assumption protects and
  that the properties can fail at all.

## Results

All 28 tasks give their expected result (`formal/run_all.sh`, 2026-12-17). Each proof takes 0 to 9 seconds.

| block | parameter sets | properties | method, k / depth | result |
|---|---|---|---|---|
| multi_fifo | 10 (table below) | MF1-MF10, MF11 where it applies | k-induction, k = 1 | proven for all 10 |
| multi_fifo | 10 | covers C1-C7 (those a set can reach) | cover, depth 20 | all reached |
| multi_fifo | uop queue without A5 | MF7 | bmc, depth 12 | fails at step 2, as expected |
| multi_fifo | ALU station without A4 | MF2, MF4, MF5 | bmc, depth 12 | overflows: fails at step 4, as expected |
| arb_round_robin | REQ_NUM 2, 3, 4 | AR1-AR6 | k-induction, k = 1 | proven for all 3 |
| arb_round_robin | REQ_NUM 2, 3, 4 | covers C1-C2 | cover, depth 10 | all reached |

The `multi_fifo` parameter sets (DISPATCH3, no ZVE32F, no matrix engine):

| set | M | N | DEPTH | options | used for |
|---|---|---|---|---|---|
| rs8 | 3 | 2 | 8 | CHAOS_PUSH | ALU and MUL reservation stations, LSU map information |
| rs4n1 | 3 | 1 | 4 | CHAOS_PUSH | permute/reduce and divide reservation stations |
| rs4n2 | 3 | 2 | 4 | CHAOS_PUSH | LSU reservation station |
| cmdq | 4 | 2 | 8 | CHAOS_PUSH | command queue |
| lcmdq | 2 | 2 | 8 | CHAOS_PUSH | legal command queue |
| uopq | 6 | 3 | 16 | | uop queue |
| lsures | 2 | 2 | 4 | | LSU result queue |
| m1d2 | 1 | 1 | 2 | | per-unit result buffers |
| robinfo | 3 | 4 | 16 | CHAOS_PUSH, FULL_PUSH | ROB uop information |
| robvld | 3 | 4 | 16 | CHAOS_PUSH, FULL_PUSH, POP_CLEAR | ROB entry valid bits |

Assertions as written (an assertion inside a loop over lanes counts once): `multi_fifo` 13 for MF1-MF11 and 1
helper; `arb_round_robin` 6 for AR1-AR6 and 3 helpers. Covers: 7 and 2.

## multi_fifo

### Assumptions (the module's interface contract)

- **A1** reset in the first cycle.
- **A2** pops are contiguous from lane 0: lane j pops only if lane j-1 does. The backend checks this itself for its
  reservation stations (simulation assertions such as `PopFromAluRSQueue`).
- **A3** no pop beyond the content: lane i pops only when `almost_empty[i]` is low. This is the module's own
  `ASSERT_ON` underflow check.
- **A4** a lane pushes only when its `pushRdy` is high.
- **A5** without CHAOS_PUSH, pushes are contiguous from lane 0. The backend checks this for the uop queue
  (`PushToUopQueue`).

Everything else is free in every cycle: which lanes push and pop, the data, and `clear`.

### Properties

- **MF1** `entry_count` equals pushes minus pops since reset or the last `clear` (a `clear` also drops that cycle's
  pushes).
- **MF2** the FIFO never holds more than DEPTH elements.
- **MF3** `empty` and `almost_empty[i]` are exact: high exactly when at most 0 or i elements are held.
- **MF4** `full` and `almost_full[i]` are exact. With FULL_PUSH they count the same cycle's pops as already gone.
- **MF5** `pushRdy[k]` is high exactly when lane k's element fits after the elements of the lanes below it that push
  in the same cycle (with CHAOS_PUSH: only those that push; without it: all lanes below k).
- **MF6** `wptr - rptr` equals the number of elements, modulo DEPTH.
- **MF7** `fifo_data` is in age order: the tracked element is at the position equal to the number of elements ahead
  of it.
- **MF8** an element stays in the slot it was written to (write pointer at push time plus its place among that
  cycle's pushes) until it is popped. The ROB hands out its write pointer as the entry id of the next uop
  (`rob_entry_rob2dp = uop_wptr`).
- **MF9** the k-th element popped is the k-th pushed, on the lane equal to the number of elements popped before it in
  that cycle, for every k. Together with MF1: nothing is lost, duplicated or reordered, CHAOS_PUSH compaction
  included.
- **MF10** (POP_CLEAR) a position that holds no element reads as zero. In the ROB, where every element pushed into
  this FIFO is a 1, `fifo_data[i]` is therefore set exactly for the occupied entries.
- **MF11** (only where it applies: rs4n2) M pushes and N pops never happen in the same cycle. See below.

Covers: full (C1); M pushes and N pops in one cycle (C2, where possible); the tracked element popped on the last lane
(C3); `clear` with at least two elements held (C4); a CHAOS push with a hole below it (C5); a push into a full FIFO
while popping, with FULL_PUSH (C6); pops that cross the end of the array (C7, N > 1).

### Found

No bug. Two facts that the module's header does not state:

- **Without CHAOS_PUSH, pushes must be contiguous from lane 0 (A5).** The module writes lane j at `wptr + j` but
  advances `wptr` by the number of pushes. `uopq_nogap` pushes lanes 0-3 and 5 (lane 4 idle). The lane-5 element is
  written one slot past the end of the content and the next element to come out is a stale word (MF7 fails at
  step 2). The uop queue's producer meets A5; the backend asserts it in simulation (`PushToUopQueue`).
- **The LSU reservation station cannot take 3 and give 2 in the same cycle (MF11, proven).** With DEPTH 4 and no
  FULL_PUSH, 3 pushes need at most 1 element held, but 2 pops need at least 2. This is a throughput limit of that
  configuration, not an error.

## arb_round_robin

The requests and their data are free in every cycle; the only assumptions are reset in the first cycle (A1) and a
fixed tracked requester `ti` (A2). The specification keeps `last`, the requester granted last (REQ_NUM-1 after reset,
so requester 0 comes first).

- **AR1** at most one grant per cycle.
- **AR2** only requesters are granted.
- **AR3** if anyone requests, someone is granted (work-conserving).
- **AR4** `grantData` is the granted requester's data (zero when nobody is granted).
- **AR5** the grant is exactly the first requester after `last` in cyclic order: the arbiter matches its round-robin
  specification cycle for cycle.
- **AR6** a requester that keeps its request waits for at most REQ_NUM-1 grants to others. Cover C1 reaches
  REQ_NUM-1, so the bound is tight.

Helpers: the one-hot priority register points just after `last` (H1, H2); waiting time plus the distance from `last`
to `ti` stays below REQ_NUM (H3).

## What is not covered

- **Other parameter sets.** The matrix-engine (VME) and ZVE32F builds add `multi_fifo` sets (the Zvt reservation
  station, the floating-point station) that are not proven here. Neither is ASYNC_RSTN off or DATAOUT_REG on (the
  default build uses neither).
- **The surroundings.** The proofs take the contract (A2-A5) as given. They do not show that the decoder, dispatch
  and the ROB meet it: those rely on the backend's own simulation assertions. Likewise not shown here: that the ROB
  uses `fifo_data` and the entry ids correctly, and that a requester at the arbiter keeps its request until granted.
- **Data width.** The element is 8 bits; the module's logic does not depend on the element type.
- **Reset in mid-run.** Reset happens in the first cycle only; `clear` is free at any time.
- **The rest of the core**, timing, and liveness over infinite runs. AR6 is a bounded-wait property stated as a
  safety property and proven for all time.

## Files

| file | what |
|---|---|
| `run_all.sh` | checks the upstream RTL, runs every task, prints result, expected result and time |
| `multi_fifo/multi_fifo_fv.sv` | harness: assumptions, MF1-MF11, covers |
| `multi_fifo/multi_fifo.sby` | the 10 parameter sets: proofs, covers, the two negative checks |
| `arb_round_robin/arb_fv.sv` | harness: specification, AR1-AR6, helpers, covers |
| `arb_round_robin/arb.sby` | REQ_NUM 2, 3, 4: proofs and covers |

The harnesses are Apache-2.0, like the Coral NPU RTL they check.
