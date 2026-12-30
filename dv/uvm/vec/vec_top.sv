// SPDX-License-Identifier: Apache-2.0
// pyuvm 環境的頂層 (npu_vec): 時脈在 SV 內產生 (ICG 衍生時脈與 clk 同一排程), 引出暫存器寫入埠
// (we / wd, 供 monitor 在 fire 拍比對寫入值)。
`timescale 1ns/1ps
module vec_top #(parameter int NV = 8) (
  input  logic         rst_n, test_en,
  input  logic         ins_valid,
  output logic         ins_ready,
  input  logic [76:0]  ins,
  output logic         err,
  input  logic         err_clr,
  output logic         rd_req,
  output logic [25:0]  rd_line,
  input  logic         rd_gnt,
  input  logic [511:0] rd_data,
  output logic         wr_req,
  output logic [25:0]  wr_line,
  output logic [511:0] wr_data,
  input  logic         wr_gnt,
  output logic         mon_we,
  output logic [511:0] mon_wd
);
  logic clk = 1'b0;
  always #5 clk = ~clk;
  npu_vec #(.NV(NV)) dut (.clk, .rst_n, .test_en, .ins_valid, .ins_ready, .ins(npu_vec_pkg::npu_vec_ins_t'(ins)), .err, .err_clr,
                          .rd_req, .rd_line, .rd_gnt, .rd_data, .wr_req, .wr_line, .wr_data, .wr_gnt);
  assign mon_we = dut.we;
  assign mon_wd = dut.wd;
endmodule
