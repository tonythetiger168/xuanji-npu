// SPDX-License-Identifier: Apache-2.0
// pyuvm 環境的頂層 (npu_vec_eng): 時脈在 SV 內產生, 其餘埠直接引出。
`timescale 1ns/1ps
module vec_eng_top #(parameter int NV = 8) (
  input  logic         rst_n, test_en,
  input  logic         cmd_valid,
  output logic         cmd_ready,
  input  logic [25:0]  cmd_line,
  input  logic [15:0]  cmd_n,
  output logic         done, derr, busy,
  output logic         rd_req,
  output logic [25:0]  rd_line,
  input  logic         rd_gnt,
  input  logic [511:0] rd_data,
  output logic         wr_req,
  output logic [25:0]  wr_line,
  output logic [511:0] wr_data,
  input  logic         wr_gnt
);
  logic clk = 1'b0;
  always #5 clk = ~clk;
  npu_vec_eng #(.NV(NV)) dut (.*);
endmodule
