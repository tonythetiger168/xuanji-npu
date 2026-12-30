// SPDX-License-Identifier: Apache-2.0
// npu_vec 的 SVA: L2 交握 (只有 LD / ST 發請求、讀寫不同時、ready 跟隨 grant)、暫存器檔只在寫入該暫存器的拍改變
// (clock gating 安全)、err 黏著且只因非法指令設定、TOPK 結果降序; 功能 coverage (每個 op / 格式 / part / SFU 函式 / 等待 /
// TOPK 的替換個數與同值)。
// 以 bind 掛到 DUT, .* 連接同名訊號。以未閘控的 clk 取樣。
module npu_vec_sva
  import npu_vec_pkg::*;
#(parameter int NV = 8) (
  input logic clk, rst_n, test_en,
  input logic ins_valid, ins_ready, err, err_clr,
  input npu_vec_ins_t ins,
  input logic rd_req, rd_gnt, wr_req, wr_gnt,
  input logic illegal, fire, we,
  input logic st_stg, stg_we, rng_we,                   // v6.3.19: ST 半個 line 存入暫存 / RNG 狀態寫入
  input logic st_bad, stg_v, stg_use,                   // ST 後半沒有對應的前半 / 暫存有效 / 後半用掉暫存
  input logic [25:0] stg_ln,
  input logic [2:0] stg_fn,
  input logic [255:0] stg,
  input logic [VL-1:0][31:0] rs,
  input logic [NV-1:0][VL-1:0][31:0] vr,
  input logic [VL-1:0][63:0] ka, kb, ky                 // TOPK 的排序鍵 (候選 / 目前 / 結果)
);
  default clocking cb @(posedge clk); endclocking
  default disable iff (!rst_n);

  // TB 端的約定: 指令在 ready 之前保持
  m_hold: assume property (ins_valid && !ins_ready |=> ins_valid && $stable(ins));

  a_rd_ld:   assert property (rd_req |-> ins_valid && ins.op == VOP_LD && !illegal);
  a_wr_st:   assert property (wr_req |-> ins_valid && ins.op == VOP_ST && !illegal && !st_stg && !st_bad);
  a_wr_all:  assert property (ins_valid && ins.op == VOP_ST && !illegal && !st_stg && !st_bad |-> wr_req);
  // ST 後半只寫入同一 line / fn 的有效前半; 暫存用一次就失效; 不合法的後半設 err
  a_half_ok: assert property (wr_req && ins.fn >= 3'd3 |-> stg_v && stg_ln == ins.line && stg_fn == ins.fn);
  a_bad_def: assert property (st_bad == (ins.fn >= 3'd3 && ins.part[0] && !(stg_v && stg_ln == ins.line && stg_fn == ins.fn)));
  a_stg_v1:  assert property (stg_we |=> stg_v);
  a_stg_v0:  assert property ((stg_use || err_clr) && !stg_we |=> !stg_v);
  a_stg_vk:  assert property (!stg_we && !stg_use && !err_clr |=> stg_v == $past(stg_v));
  c_stg_clr: cover property (stg_v && err_clr && !stg_we);          // 新命令開始時清掉前一個命令留下的前半
  a_bad_err: assert property (fire && ins.op == VOP_ST && !illegal && st_bad |=> err);
  // 半個 line 的暫存: 只在 part[0] = 0 的 ST fn 3..5 被接受的拍改變; RNG 狀態只在 RAND / SEED (或 reset) 改變
  a_stg:     assert property (!stg_we |=> $stable(stg));
  a_stg_we:  assert property (stg_we |-> fire && !illegal && ins.op == VOP_ST && ins.fn >= 3'd3 && !ins.part[0]);
  a_rng:     assert property (!rng_we |=> $stable(rs));
  a_rng_we:  assert property (rng_we |-> fire && !illegal && ins.op == VOP_RNG && ins.fn <= 3'd1);
  a_rd_wr:   assert property (!(rd_req && wr_req));
  a_rdy_rd:  assert property (rd_req |-> ins_ready == rd_gnt);
  a_rdy_wr:  assert property (wr_req |-> ins_ready == wr_gnt);
  a_rdy_alu: assert property (ins_valid && !rd_req && !wr_req |-> ins_ready);
  a_err_set: assert property (fire && illegal |=> err);
  a_err_stk: assert property (err && !err_clr |=> err);
  a_err_clr: assert property (err_clr && !(fire && (illegal || ins.op == VOP_ST && st_bad)) |=> !err);
  a_err_why: assert property (!err ##1 err |-> $past(fire && (illegal || ins.op == VOP_ST && st_bad)));
  c_err_clr: cover property (err && err_clr);
  a_we:      assert property (we |-> fire && !illegal && ins.op != VOP_NOP && ins.op != VOP_ST &&
                                  !(ins.op == VOP_RNG && ins.fn == 3'd1));
  for (genvar r = 0; r < NV; r++) begin : g_r
    a_reg_stable: assert property (!(we && ins.vd == 3'(r)) |=> $stable(vr[r]));
  end

  c_rd_wait: cover property (rd_req && !rd_gnt);
  c_wr_wait: cover property (wr_req && !wr_gnt);
  c_back:    cover property (fire ##1 fire ##1 fire);          // 連續發射
  c_err:     cover property (fire && illegal && err);          // 已有 err 時再遇到非法指令
  c_te_we:   cover property (test_en && we);
  c_stg_wr:  cover property (stg_we ##1 (fire && ins.op == VOP_ST && ins.fn >= 3'd3 && ins.part[0] && !illegal));  // 典型的兩半
  // 不合法的後半: 沒有前半 (reset 後 / 已用掉) / line 不同 / fn 不同; 後半等 grant 時暫存保持
  c_bad_nov: cover property (fire && ins.op == VOP_ST && !illegal && st_bad && !stg_v);
  c_bad_ln:  cover property (fire && ins.op == VOP_ST && !illegal && st_bad && stg_v && stg_ln != ins.line);
  c_bad_fn:  cover property (fire && ins.op == VOP_ST && !illegal && st_bad && stg_v && stg_ln == ins.line && stg_fn != ins.fn);
  c_half_wt: cover property (wr_req && !wr_gnt && ins.fn >= 3'd3);
  c_rng_seq: cover property (rng_we && ins.fn == 3'd0 ##1 rng_we && ins.fn == 3'd0);      // 連續 RAND

  // TOPK: 結果降序; 結果中來自候選 (va) 的個數; 候選與目前的前 16 同值 (由索引決定先後)
  wire is_tk = fire && !illegal && ins.op == VOP_TOPK;
  logic [4:0] tk_na;
  logic       tk_tie, tk_dup;
  always_comb begin
    tk_na = '0; tk_tie = 1'b0; tk_dup = 1'b0;
    for (int i = 0; i < VL; i++) begin
      for (int j = 0; j < VL; j++) begin
        if (ky[i] == ka[j]) begin tk_na = tk_na + 5'd1; break; end
      end
      for (int j = 0; j < VL; j++) if (ka[i][63:32] == kb[j][63:32]) tk_tie = 1'b1;
      for (int j = i + 1; j < VL; j++) if (ka[i][63:32] == ka[j][63:32]) tk_dup = 1'b1;
    end
  end
  for (genvar i = 1; i < VL; i++) begin : g_tk
    a_tk_sorted: assert property (is_tk |-> ky[i-1] >= ky[i]);
  end
  c_tk_tie:  cover property (is_tk && ins.fn[0] && tk_tie);    // 候選與目前的值相同
  c_tk_dup:  cover property (is_tk && ins.fn[0] && tk_dup);    // 候選彼此同值

  covergroup cg_ins @(posedge clk iff (rst_n && fire));
    cp_op:   coverpoint ins.op iff (!illegal) { bins op[] = {[VOP_NOP:VOP_RNG]}; }
    cp_fma:  coverpoint ins.fn iff (!illegal && ins.op == VOP_FMA) { bins f[] = {[0:3]}; }
    cp_cmp:  coverpoint ins.fn iff (!illegal && ins.op == VOP_CMP) { bins f[] = {[0:6]}; }
    cp_rng:  coverpoint ins.fn iff (!illegal && ins.op == VOP_RNG) { bins f[] = {[0:2]}; }
    // ST 的版面: BF16 planar / FP8 的組大小 G (imm[1:0]); FP8 的比例對應 (imm[2]); 半個 line 的前 / 後半
    cp_st_g: coverpoint ins.imm[1:0] iff (!illegal && ins.op == VOP_ST && ins.fn inside {2, 3, 4}) { bins g[] = {[0:3]}; }
    cp_q8m:  coverpoint ins.imm[2]   iff (!illegal && ins.op == VOP_ST && ins.fn inside {3, 4}) { bins m[] = {[0:1]}; }
    cp_half: coverpoint {ins.fn, ins.part[0]} iff (!illegal && ins.op == VOP_ST && ins.fn >= 3) {
      bins h[] = {[6:11]};                               // fn 3..5 × part[0] 0 / 1
    }
    cp_ld:   coverpoint ins.fn iff (!illegal && ins.op == VOP_LD) { bins f[] = {[0:6]}; }
    cp_st:   coverpoint ins.fn iff (!illegal && ins.op == VOP_ST) { bins f[] = {[0:5]}; }
    cp_sfu:  coverpoint ins.fn iff (!illegal && ins.op == VOP_SFU) { bins f[] = {[0:5]}; }
    cp_tk:   coverpoint ins.fn iff (!illegal && ins.op == VOP_TOPK) { bins f[] = {[0:1]}; }
    // 結果中來自候選的個數: 0 (全部保留) / 部分 / 16 (全部換掉)
    cp_tk_na: coverpoint tk_na iff (!illegal && ins.op == VOP_TOPK) { bins none = {0}; bins some = {[1:15]}; bins all = {16}; }
    // 每種寬度的每個 part (32 bit 格式不看 part)
    cp_p16:  coverpoint ins.part[0]   iff (!illegal && ins.op == VOP_LD && ins.fn inside {1, 2}) { bins p[] = {[0:1]}; }
    cp_p8:   coverpoint ins.part[1:0] iff (!illegal && ins.op == VOP_LD && ins.fn inside {4, 5}) { bins p[] = {[0:3]}; }
    cp_p4:   coverpoint ins.part      iff (!illegal && ins.op == VOP_LD && ins.fn == 6) { bins p[] = {[0:7]}; }
    cp_scale: coverpoint ins.imm[7:0] iff (!illegal && ins.op == VOP_LD && ins.fn >= 4) {
      bins zero = {0}; bins low = {[1:126]}; bins one = {127}; bins high = {[128:254]}; bins nan = {255};
    }
    cp_vd:   coverpoint ins.vd iff (we) { bins r[] = {[0:NV-1]}; }
    cp_ill:  coverpoint ins.op iff (illegal) {             // 每類非法編碼 (op 15 / 各 op 的非法 fn)
      bins op = {15}; bins ld = {VOP_LD}; bins st = {VOP_ST}; bins sfu = {VOP_SFU}; bins tk = {VOP_TOPK};
      bins fma = {VOP_FMA}; bins cmp = {VOP_CMP}; bins rng = {VOP_RNG};
    }
  endgroup
  cg_ins u_cg = new;
endmodule

bind npu_vec npu_vec_sva #(.NV(NV)) u_sva (.*);
