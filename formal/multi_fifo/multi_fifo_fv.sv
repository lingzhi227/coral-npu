// SPDX-License-Identifier: Apache-2.0
//
// Formal harness for multi_fifo (coralnpu/hdl/verilog/rvv/common/multi_fifo.sv): the FIFO of the Coral NPU vector
// backend that takes up to M elements and gives up to N per cycle. In the default build it holds the vector ROB, the
// command and uop queues and every reservation station. SymbiYosys; read with yosys-slang. IDs match formal/README.md.
//
// The module is instantiated unchanged, with the parameters of one of its uses (multi_fifo.sby). Every input is free in
// every cycle under these assumptions, which are the module's interface contract:
//   A1  reset (rst_n low) in the first cycle, then high;
//   A2  pops are contiguous from lane 0: pop[j] only with pop[j-1] (the backend asserts this for its RS pops);
//   A3  no pop beyond the content: pop[i] only when !almost_empty[i] (the module's own ASSERT_ON check);
//   A4  a lane pushes only when it is ready: push[k] only with pushRdy[k];
//   A5  without CHAOS_PUSH, pushes are contiguous from lane 0.
// Two tasks drop one assumption each and must FAIL: uopq_nogap (A5) and rs8_noready (A4).
// The element type is 8 bits here; the module never looks at the data, it only stores and moves it.
`default_nettype none
module multi_fifo_fv #(
  parameter int M          = 3,
  parameter int N          = 2,
  parameter int DEPTH      = 8,
  parameter bit CHAOS_PUSH = 1'b1,
  parameter bit FULL_PUSH  = 1'b0,
  parameter bit POP_CLEAR  = 1'b0
)(
  input  wire           clk,
  input  wire [M-1:0]   push,
  input  wire [M*8-1:0] din,
  input  wire [N-1:0]   pop,
  input  wire           clear,
  input  wire           tag,            // track the element pushed now on lane tl (the first time only)
  input  wire [7:0]     tl
);
  localparam int DB = $clog2(DEPTH);
  typedef logic [7:0] T;

  // ---------------------------------------------------------------------------------------- reset (A1)
  logic init = 1'b1;
  always_ff @(posedge clk) init <= 1'b0;
  wire rst_n = !init;

  // ---------------------------------------------------------------------------------------- the FIFO
  T [M-1:0]       datain;
  logic [M-1:0]   pushRdy, almost_full;
  logic           full, empty;
  logic [N-1:0]   almost_empty;
  T [N-1:0]       dataout;
  T [DEPTH-1:0]   fifo_data;
  logic [DB-1:0]  wptr, rptr;
  logic [DB:0]    entry_count;
  assign datain = din;

  multi_fifo #(
    .T(T), .M(M), .N(N), .DEPTH(DEPTH), .POP_CLEAR(POP_CLEAR), .ASYNC_RSTN(1'b1), .CHAOS_PUSH(CHAOS_PUSH),
    .FULL_PUSH(FULL_PUSH)
  ) dut (
    .clk, .rst_n, .push, .pushRdy, .datain, .full, .almost_full, .pop, .dataout, .empty, .almost_empty,
    .clear, .fifo_data, .wptr, .rptr, .entry_count);

  // ---------------------------------------------------------------------------------------- counts
  function automatic int ones_below(input logic [M-1:0] v, input int k);   // set bits of v below bit k
    int s;
    s = 0;
    for (int j = 0; j < M; j++) if (j < k && v[j]) s++;
    return s;
  endfunction
  wire [7:0] npush = 8'($countones(push));
  wire [7:0] npop  = 8'($countones(pop));

  // ---------------------------------------------------------------------------------------- assumptions (A2-A5)
  always_comb
    if (!init) begin
      for (int j = 1; j < N; j++) assume (!pop[j] || pop[j - 1]);                       // A2
      for (int i = 0; i < N; i++) assume (!(pop[i] && almost_empty[i]));                 // A3
`ifndef NOREADY_OK
      for (int k = 0; k < M; k++) assume (!push[k] || pushRdy[k]);                       // A4
`endif
`ifndef NOGAP_OK
      if (!CHAOS_PUSH) for (int j = 1; j < M; j++) assume (!push[j] || push[j - 1]);     // A5
`endif
      assume (tl < M);
    end

  // ---------------------------------------------------------------------------------------- reference count
  // elements held: pushes minus pops since reset or the last clear (a clear also drops that cycle's pushes)
  logic [7:0] cnt;
  always_ff @(posedge clk)
    if (init || clear) cnt <= '0;
    else               cnt <= cnt + npush - npop;
  wire [7:0] cnt_now = FULL_PUSH ? cnt - npop : cnt;   // the room a push may use this cycle

  // ---------------------------------------------------------------------------------------- the tracked element
  // trk: chosen; tin: still in the FIFO; td: its data; ahead: elements before it; tslot: the slot it was given
  logic          trk, tin;
  T              td;
  logic [7:0]    ahead;
  logic [DB-1:0] tslot;
  wire [7:0]     lane_pos = 8'(ones_below(push, int'(tl)));   // its place among this cycle's pushes
  wire           tag_now  = !init && !clear && tag && !trk && push[tl];
  always_ff @(posedge clk)
    if (init) begin
      trk <= 1'b0; tin <= 1'b0; td <= '0; ahead <= '0; tslot <= '0;
    end else if (tag_now) begin
      trk <= 1'b1; tin <= 1'b1; td <= datain[tl];
      ahead <= cnt - npop + lane_pos;
      tslot <= DB'(wptr + DB'(lane_pos));
    end else if (tin) begin
      if (clear)              tin <= 1'b0;
      else if (ahead < npop)  tin <= 1'b0;
      else                    ahead <= ahead - npop;
    end

  // ---------------------------------------------------------------------------------------- properties
  always_comb
    if (!init) begin
      MF1_count:    assert (32'(entry_count) == 32'(cnt));
      MF2_capacity: assert (cnt <= DEPTH);
      MF3_empty:    assert (empty == (cnt == 0));
      for (int i = 0; i < N; i++) assert (almost_empty[i] == (cnt <= i));                       // MF3_almost_empty
      MF4_full:     assert (full == (cnt_now == DEPTH));
      for (int i = 0; i < M; i++) assert (almost_full[i] == (32'(cnt_now) + i >= DEPTH));       // MF4_almost_full
      // MF5: a lane is ready exactly when its element fits after those of the lanes below it
      for (int k = 0; k < M; k++)
        assert (pushRdy[k] == (32'(cnt_now) + (CHAOS_PUSH ? ones_below(push, k) : k) + 1 <= DEPTH));   // MF5_ready
      MF6_pointers: assert (DB'(wptr - rptr) == DB'(cnt));
      if (tin) begin
        MF7_in_view: assert (ahead < cnt && fifo_data[ahead[DB:0]] == td);   // fifo_data is in age order
        MF8_slot:    assert (DB'(rptr + DB'(ahead)) == tslot);              // it stays in the slot it was given
        // MF9: the k-th element popped is the k-th pushed (k arbitrary through tag)
        if (!clear && ahead < npop) MF9_in_order: assert (dataout[ahead[DB:0]] == td);
      end
      if (POP_CLEAR)   // MF10: a position that holds no element reads as zero
        for (int i = 0; i < DEPTH; i++) if (i >= cnt) assert (fifo_data[i] == '0);       // MF10_cleared
      H1_tracked: assert (trk || !tin);
    end

  // ---------------------------------------------------------------------------------------- reachability
  // (generate blocks: a cover that a parameter set makes impossible is not elaborated)
  always_comb
    if (!init) begin
      C1_full:       cover (cnt == DEPTH);
      C3_last_lane:  cover (tin && !clear && ahead == N - 1 && npop == N);
      C4_clear_busy: cover (clear && cnt >= 2);
    end
  if (N > 1) begin : g_c7
    always_comb if (!init) C7_wrap_pop: cover (32'(rptr) + 32'(npop) > DEPTH);   // pops that cross the end of the array
  end
  // Full rate both ways in one cycle (M pushes, N pops) needs room for M while N are held. Without FULL_PUSH the room
  // test ignores the same cycle's pops, so a depth below M + N cannot do it: then it is proven impossible (MF11).
  if (FULL_PUSH || DEPTH >= M + N) begin : g_c2
    always_comb if (!init) C2_max_rate: cover (npush == M && npop == N);
  end else begin : g_mf11
    always_comb if (!init) MF11_no_full_rate: assert (!(npush == M && npop == N));
  end
  if (CHAOS_PUSH && M > 1) begin : g_c5
    always_comb if (!init) C5_gap_push: cover (!push[0] && push[M - 1]);   // a push with a hole below it
  end
  if (FULL_PUSH) begin : g_c6
    always_comb if (!init) C6_push_full: cover (cnt == DEPTH && npush != 0 && npop != 0);
  end
endmodule
