// SPDX-License-Identifier: Apache-2.0
//
// Formal harness for arb_round_robin (coralnpu/hdl/verilog/rvv/common/arb_round_robin.sv), the round-robin arbiter
// of the Coral NPU vector backend (results of the divide and permute/reduce units to the ROB; four floating-point
// result paths when ZVE32F is on). SymbiYosys; read with yosys-slang. IDs match formal/README.md.
//
// The module is instantiated unchanged. Requests and request data are free in every cycle; the only assumptions are
//   A1  reset (rst_n low) in the first cycle, then high;
//   A2  ti, the tracked requester, is arbitrary but fixed for the run.
`default_nettype none
module arb_fv #(
  parameter int REQ_NUM = 2
)(
  input  wire                 clk,
  input  wire [REQ_NUM-1:0]   req,
  input  wire [REQ_NUM*8-1:0] rdata,
  input  wire [7:0]           ti
);
  typedef logic [7:0] T;

  logic init = 1'b1;
  always_ff @(posedge clk) init <= 1'b0;
  wire rst_n = !init;

  logic [7:0] ti_q;
  always_ff @(posedge clk) ti_q <= ti;
  always_comb begin
    assume (ti < REQ_NUM);
    if (!init) assume (ti == ti_q);
  end

  T [REQ_NUM-1:0]     reqData;
  logic [REQ_NUM-1:0] grant;
  T                   grantData;
  assign reqData = rdata;
  arb_round_robin #(.REQ_NUM(REQ_NUM), .T(T)) dut (.grant, .grantData, .req, .reqData, .clk, .rst_n);

  // ---------------------------------------------------------------------------------------- specification
  // last: the requester granted last (REQ_NUM-1 after reset, so requester 0 comes first). The next grant goes to the
  // first requester after it in cyclic order.
  logic [7:0] last;
  function automatic int idx(input logic [REQ_NUM-1:0] g);
    int r;
    r = 0;
    for (int i = 0; i < REQ_NUM; i++) if (g[i]) r = i;
    return r;
  endfunction
  function automatic logic [REQ_NUM-1:0] rr_pick(input logic [REQ_NUM-1:0] r, input int l);
    for (int k = 1; k <= REQ_NUM; k++) begin
      int i;
      i = (l + k) % REQ_NUM;
      if (r[i]) return REQ_NUM'(1) << i;
    end
    return '0;
  endfunction
  always_ff @(posedge clk)
    if (init)           last <= 8'(REQ_NUM - 1);
    else if (grant != 0) last <= 8'(idx(grant));

  // wait: grants to others since requester ti started its current, unbroken request
  logic [7:0] wait_n;
  always_ff @(posedge clk)
    if (init || !req[ti] || grant[ti]) wait_n <= '0;
    else if (grant != 0)               wait_n <= wait_n + 1'b1;
  wire [7:0] ahead_n = 8'((int'(ti) - int'(last) - 1 + 2 * REQ_NUM) % REQ_NUM);   // requesters served before ti

  always_comb
    if (!init) begin
      AR1_one:      assert ($onehot0(grant));
      AR2_req:      assert ((grant & ~req) == '0);
      AR3_work:     assert (req == '0 || grant != '0);
      AR4_data:     assert (grantData == (grant != '0 ? reqData[idx(grant)] : T'(0)));
      AR5_rr:       assert (grant == rr_pick(req, int'(last)));
      AR6_bounded:  assert (wait_n <= REQ_NUM - 1);
      // helpers
      H1_prio:      assert (dut.prio == REQ_NUM'(1) << ((int'(last) + 1) % REQ_NUM));
      H2_last:      assert (last < REQ_NUM);
      if (req[ti] && wait_n != 0) H3_wait: assert (32'(wait_n) + 32'(ahead_n) <= REQ_NUM - 1);
      C1_tight:     cover (req[ti] && wait_n == REQ_NUM - 1);
      C2_all:       cover (req == '1);
    end
endmodule
