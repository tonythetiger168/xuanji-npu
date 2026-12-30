// SPDX-License-Identifier: Apache-2.0
// pyuvm 環境的頂層: 時脈在 SV 內產生 (與 SV 測試平台相同的排程; npu_mma 的列級 ICG 衍生時脈
// 由 Python 經 VPI 寫入時脈時, 會與 clk 上的正反器產生競爭), 其餘埠直接引出給 cocotb 驅動 / 監看。
`timescale 1ns/1ps
module gemm_cu_top #(parameter int N = 8, localparam int RP = (N == 32) ? 2 : 1) (
  input  logic  rst_n,
  input  logic  test_en,
  input  logic  cmd_valid,
  output logic  cmd_ready,
  input  logic [25:0] cmd_a_line,
  input  logic [25:0] cmd_b_line,
  input  logic [25:0] cmd_c_line,
  input  logic [15:0] cmd_k,
  input  logic  cmd_a_signed,
  input  logic  cmd_b_signed,
  input  logic  cmd_acc,
  input  logic  cmd_mx,
  input  logic  cmd_fp,
  input  logic  cmd_bf,
  input  logic [25:0] cmd_s_line,
  input  logic [7:0] cmd_tag,
  input  logic [15:0] cmd_nt,
  input  logic [25:0] cmd_b_ts,
  input  logic [25:0] cmd_c_ts,
  input  logic  cmd_spm,
  input  logic  cmd_cv,
  input  logic [31:0] cmd_xb,
  input  logic [19:0] cmd_rp,
  input  logic [23:0] cmd_cp,
  input  logic [2:0] cmd_kh,
  input  logic [2:0] cmd_kw,
  input  logic  cmd_s2,
  input  logic [15:0] cmd_ntx,
  input  logic [1:0] cmd_of,
  input  logic  cmd_ot,
  input  logic [25:0] cmd_os_line,
  output logic  done,
  input  logic  done_ready,
  output logic [7:0] done_tag,
  output logic  busy,
  output logic  feeding,
  output logic [RP-1:0] rd_req,
  output logic [RP-1:0][25:0] rd_line,
  input  logic [RP-1:0] rd_gnt,
  input  logic [RP-1:0][511:0] rd_data,
  output logic  wr_req,
  output logic [25:0] wr_line,
  output logic [511:0] wr_data,
  input  logic  wr_gnt
);
  logic clk = 1'b0;
  always #5 clk = ~clk;
  npu_gemm_cu #(.N(N)) dut (.*);
endmodule
