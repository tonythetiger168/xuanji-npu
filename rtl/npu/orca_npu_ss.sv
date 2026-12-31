// SPDX-License-Identifier: Apache-2.0
// Xuanji (原 ORCA v6.3) - NPU Subsystem (v6.3.9: 由舊 AI tile 以 npu_core 重建)
`include "npu_pkg.sv"

// orca_npu_ss: 命令佇列 + 分派 (等待旗標) + npu_core (GEMM) + npu_dma (外部記憶體 <-> L2, 載入時解碼) + 完成合併。
//
// 命令 (npu_tile_cmd_t, cmd_valid / cmd_ready): 依序進 QD 項佇列, 依序分派 —
//   GEMM → npu_core (可多個同時在不同 CU 執行); DMA_LD / DMA_ST → npu_dma_mc (NDC 個通道, 最多 NDC 個同時執行);
//   VEC → 向量引擎 (一次一個); KV / MOE → LLM 引擎 npu_llm_eng (一次一個, v6.3.13; 欄位見 docs/npu_llm.md);
//   NOP、K = 0 的 GEMM / VEC → 直接完成 (L2 不變)。DMA 的 line 數 k = 0 時也立即完成。
//   XCMD (op 7, v6.3.18; docs/npu_next.md §1): 隊首是 XCMD 且可分派時, 經 host L2 埠 (第三級仲裁 u_harb3) 讀命令的 a 指向的
//   64 B 描述子, 依 xop 分派: XGEMM → npu_core (多 tile + scratchpad; K = 0 或卷積參數不合法 → NOP);
//   XDMA → npu_dma_mc (3D / 轉置; 不合法 → NOP); 未知 xop → NOP。描述子讀進 xd 後才分派, 分派時出隊; 等待旗標規則照舊。
//   DMA 與向量引擎以 npu_l2_arb2 共用一個埠, 再與 LLM 引擎以第二個 npu_l2_arb2 共用 npu_core 的 host L2 埠。VEC 命令執行中遇到非法指令時 vec_err 一拍脈衝
//   (與該命令的完成同時進入完成槽)。
//   wt = 1 的命令在先前所有命令「完成」(結果已寫入 L2 / 外部記憶體, 且其完成已移入輸出暫存) 後才分派;
//   wt = 0 的命令可與先前的命令同時執行 — 軟體須保證兩者存取的 L2 / 外部區域不重疊, 否則以 wt 分隔。
//   隊首等待時後面的命令也等待 (依序分派)。
// 完成 (cpl_valid / cpl_ready + cpl_id): 輸出暫存, 等待 ready 期間保持; 來源 (GEMM / DMA / NOP)
//   (GEMM / DMA / VEC / NOP / LLM) round-robin 進入。完成順序不保證與命令順序相同 (wt 只約束分派)。irq = cpl_valid (level)。
// 外部記憶體埠: 見 npu_dma (64 B line, 讀回應依序且無回壓)。
//   NXP (v6.3.17, 外部埠加寬): 1 = 所有 DMA 通道共用一組外部埠 (64 B/拍); NDC = 每個 DMA 通道各一組外部埠與一條自己的
//   L2 host 路徑 (npu_core 的 host 埠 j), 總頻寬 NDC × 64 B/拍 (例: NDC = NXP = 4 時 1.25 GHz 下 320 GB/s)。
//   埠 0 仍與向量引擎 / LLM 引擎共用 host 埠 0; 埠 j >= 1 只屬於 DMA 通道 j。各埠的讀回應依該埠的請求順序。
// 效能計數: npu_core 的 perf_busy / perf_steps 直通。
// 低功耗: DMA 每個通道一個 ICG (閒置停止時脈); 向量引擎、LLM 引擎各一個 ICG; npu_core 內每個 CU 一個 ICG。
module orca_npu_ss
  import npu_pkg::*;
#(
  parameter int TILE_ID = 0,
  parameter int N     = 8,              // 產品組態 (見 rtl/npu/npu_products.sv; 預設 N=8)
  parameter int NCU   = 4,
  parameter int NB    = 4,
  parameter int DEPTH = 1024,
  parameter int QD    = 8,              // tile 命令佇列深度 (2 的冪)
  parameter int OUT   = 64,             // 每個 DMA 通道的在途上限 (見 npu_products.sv: NPU-0 32 / NPU-1 64 / 其餘 128)
  parameter int NDC   = 2,              // DMA 通道數 (v6.3.13, npu_dma_mc; 不同通道的 DMA 命令可同時執行)
  parameter int NXP   = 1,              // 外部記憶體埠數 (v6.3.17): 1 (共用) 或 NDC (每個 DMA 通道一組)
  // LLM 引擎 (v6.3.13, npu_llm_eng): KV 頁管理 — 實體頁數、序列數、每序列區塊數、每區塊 token 數、共享參考計數寬度;
  // MoE — expert 數上限、位置寬度 (每個命令的項目數 < 2^MOE_PW)、token 數寬度 (每個命令 < 2^MOE_TW 個 token)
  parameter int KV_NP = 256, KV_NSEQ = 16, KV_NSLOT = 64, KV_BS = 16, KV_RW = 3,
  parameter int MOE_NEXP = 64, MOE_PW = 14, MOE_TW = 12
)(
  input  logic clk, rst_n,
  input  logic test_en,
  input  logic xcmd_en,                 // v6.3.18: 1 = op 7 為 XCMD; 0 (APB 重置值) = op 7 為舊的保留命令 (當 NOP, 不讀描述子)
  // 命令
  input  logic          cmd_valid,
  output logic          cmd_ready,
  input  npu_tile_cmd_t cmd,
  // 完成
  output logic        cpl_valid,
  input  logic        cpl_ready,
  output logic [7:0]  cpl_id,
  output logic        irq,
  output logic        busy,
  output logic        vec_err,          // 一拍: 剛完成的 VEC 命令遇到非法指令
  // 外部記憶體 (NXP 組; 每組的讀回應依該組的請求順序)
  output logic [NXP-1:0]        m_rd_req,
  output logic [NXP-1:0][31:0]  m_rd_addr,
  input  logic [NXP-1:0]        m_rd_gnt,
  input  logic [NXP-1:0]        m_rd_rvalid,
  input  logic [NXP-1:0][511:0] m_rd_rdata,
  output logic [NXP-1:0]        m_wr_req,
  output logic [NXP-1:0][31:0]  m_wr_addr,
  output logic [NXP-1:0][511:0] m_wr_data,
  input  logic [NXP-1:0]        m_wr_gnt,
  // 效能計數
  input  logic         perf_wr,
  input  logic [47:0]  perf_wdata_busy, perf_wdata_steps,
  output logic [47:0]  perf_busy, perf_steps
);
  localparam int QW = $clog2(QD);
  if ((1 << QW) != QD || QD < 2) begin : g_bad
    $error("orca_npu_ss: QD 須為 2 的冪且 >= 2");
  end
  if (NXP != 1 && NXP != NDC) begin : g_bad_nxp
    $error("orca_npu_ss: NXP 須為 1 或 NDC");
  end

  // ---------------- 命令佇列 ----------------
  npu_tile_cmd_t [QD-1:0] q;
  logic [QW-1:0] q_rd, q_wr;
  logic [QW:0]   q_cnt;
  assign cmd_ready = (q_cnt != (QW+1)'(QD));
  wire q_push = cmd_valid && cmd_ready;
  wire q_hv   = (q_cnt != '0);
  npu_tile_cmd_t head;
  assign head = q[q_rd];

  // ---------------- 分派 ----------------
  // oc: 已分派、完成尚未移入輸出暫存的命令數。上限: npu_core 容量 CCAP (佇列 + 每個 CU 最多持有 3 個命令與 1 個待回報
  //     + 輸出暫存; v6.3.12 命令重疊) + DMA + NOP + VEC + LLM (SVA a_oc_bound)
  localparam int CQD = 4;                // npu_core 命令佇列深度
  localparam int CCAP = CQD + 4 * NCU + 1;
  localparam int OC_MAX = CCAP + NDC + 3;
  if (OC_MAX > 255) begin : g_bad_ncu
    $error("orca_npu_ss: 在途命令上限 OC_MAX 超過 8-bit 命令 ID (NCU 過大, 見 npu_products.sv)");
  end
  localparam int OCW = $clog2(OC_MAX + 1);
  logic [OCW-1:0] oc;
  logic       nop_cv, vec_cv, llm_cv;    // NOP / VEC / LLM 完成槽 (DMA 的完成槽在 npu_dma_mc 內, 每個通道一個)
  logic [7:0] nop_id, vec_id, llm_id;
  logic       l_busy;
  logic       c_cmd_ready, d_cmd_ready, v_cmd_ready;
  wire go     = q_hv && (!head.wt || oc == '0);
  // ---------------- XCMD 描述子 (v6.3.18) ----------------
  // x_st: X_IDLE → (隊首 XCMD 且 go) X_RD: 讀描述子 (請求保持到 grant) → X_RDY: xd 有效, 分派 (出隊時回到 X_IDLE)
  typedef enum logic [1:0] { X_IDLE = 2'd0, X_RD = 2'd1, X_RDY = 2'd2 } xst_t;
  xst_t x_st;
  logic [511:0] xd;
  logic         x_rd_gnt;
  // XCMD_CTL.EN: X_IDLE 時直接用 xcmd_en 判斷佇列頭的 op 7, 離開 X_IDLE 的同一拍存進 x_en_r, 之後到命令出隊都用存下的值
  // (讀描述子中途改設定不影響這個命令; 前一個 XCMD 執行中關掉 EN, 已排隊的下一個 op 7 依新值當 NOP, 不會先送出描述子讀取)
  logic x_en_r;
  wire  x_en   = (x_st == X_IDLE) ? xcmd_en : x_en_r;
  wire  h_x    = head.op == NPU_OP_XCMD && x_en;
  wire  x_rdy  = h_x && x_st == X_RDY;
  wire [3:0]  x_op = xd[3:0];
  wire        x_ver = xd[7:4] == NPU_XD_VER || xd[7:4] == NPU_XD_VER2;   // 描述子版本 1 / 2 以外 → NOP
  wire [15:0] x_k  = xd[31:16];
  // 卷積 (xd[15] = cv): w8 = xb; w9[19:0] = rp; w10[23:0] = cp; w11: [3:0] Kh [7:4] Kw [9:8] S [25:10] ntx; Kh / Kw 須 1..7、S 須 1 / 2
  wire [3:0]  x_kh = xd[352 +: 4], x_kw = xd[356 +: 4];
  wire [1:0]  x_s  = xd[360 +: 2];
  wire  x_cv_ok = x_kh != '0 && x_kh <= 4'd7 && x_kw != '0 && x_kw <= 4'd7 && (x_s == 2'd1 || x_s == 2'd2);
  // v6.3.19 輸出格式 (描述子版本 2 才有: w12[1:0] of, w12[2] 版面 ot, w13[25:0] FP8 輸出比例 line; 版本 1 的這些位元是保留位元, 不解讀)
  //   of ≠ 0 須 N >= 8 且不累加 (w0[10] = 0), 否則 NOP
  wire        x_v2 = xd[7:4] == NPU_XD_VER2;
  wire [1:0]  x_of = x_v2 ? xd[384 +: 2] : 2'd0;
  wire [25:0] x_os = x_v2 ? xd[416 +: 26] : 26'd0;
  wire  x_of_ok = x_of == 2'd0 || (N >= 8 && !xd[10]);
  wire  x_gemm = x_ver && x_op == NPU_XOP_GEMM && x_k != '0 && (!xd[15] || x_cv_ok) && x_of_ok;
  // XDMA: w0 [8] st [10:9] fmt [11] tr; w1 = L2; w2 = 外部; w3 = {n1, n0}; w4 = es1; w5[15:0] = n2; w6 = es2; w7 / w8 = ls1 / ls2
  //   總 line 數 n0·n1·n2 (各 0 視為 1) 須 <= 65535; 轉置另需 n2 = 1、n1 為 N 的倍數, 且 fmt 改作元素大小 (0 / 1 / 2 =
  //   1 / 2 / 4 byte, 3 不合法; 轉置不解碼); 不合法 → NOP
  wire [15:0] x_n0 = (xd[96 +: 16] == '0) ? 16'd1 : xd[96 +: 16];
  wire [15:0] x_n1 = (xd[112 +: 16] == '0) ? 16'd1 : xd[112 +: 16];
  wire [15:0] x_n2 = (xd[160 +: 16] == '0) ? 16'd1 : xd[160 +: 16];
  wire [47:0] x_nt = 48'(32'(x_n0) * 32'(x_n1)) * 48'(x_n2);
  wire  x_tr   = xd[11];
  wire  x_dma  = x_ver && x_op == NPU_XOP_DMA && x_nt <= 48'd65535 &&
                 (!x_tr || (xd[10:9] != 2'd3 && x_n2 == 16'd1 && (x_n1 % 16'(N)) == '0));
  // K = 0 的 GEMM 不送 npu_core (CU 要求 K >= 1), 與 NOP 相同只回報完成 (C 不變); XCMD 在描述子讀到後決定
  wire h_nop  = head.op == NPU_OP_NOP || (head.op == NPU_OP_XCMD && !x_en) || (x_rdy && !x_gemm && !x_dma) ||
               ((head.op == NPU_OP_GEMM || head.op == NPU_OP_VEC) && head.k == '0);
  wire g_core = go && (head.op == NPU_OP_GEMM || (x_rdy && x_gemm)) && !h_nop;
  wire g_dma  = go && (head.op == NPU_OP_DMA_LD || head.op == NPU_OP_DMA_ST || (x_rdy && x_dma));
  wire g_vec  = go && head.op == NPU_OP_VEC && !h_nop && !vec_cv;
  wire g_nop  = go && h_nop && !nop_cv;
  // LLM 引擎: 閒置 (含 done 那一拍不算閒置) 且完成槽空時才分派, 所以槽中的 id 不會被下一個命令覆蓋
  wire g_llm  = go && (head.op == NPU_OP_KV || head.op == NPU_OP_MOE) && !llm_cv && !l_busy;
  wire d_take = g_dma && d_cmd_ready;
  wire v_take = g_vec && v_cmd_ready;
  wire q_pop  = (g_core && c_cmd_ready) || d_take || v_take || g_nop || g_llm;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      x_st <= X_IDLE; xd <= '0; x_en_r <= 1'b0;
    end else begin
      if (x_st == X_IDLE) x_en_r <= xcmd_en;
      unique case (x_st)
        X_IDLE: if (go && h_x) x_st <= X_RD;
        X_RD:   if (x_rd_gnt) begin xd <= h_rd_data; x_st <= X_RDY; end   // 描述子只在 grant 拍載入
        default: if (q_pop) x_st <= X_IDLE;            // X_RDY (2'd3 不會出現)
      endcase
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      q <= '0; q_rd <= '0; q_wr <= '0; q_cnt <= '0;
    end else begin
      if (q_push) begin q[q_wr] <= cmd; q_wr <= q_wr + 1'b1; end
      if (q_pop) q_rd <= q_rd + 1'b1;
      q_cnt <= q_cnt + (QW+1)'(q_push) - (QW+1)'(q_pop);
    end
  end

  // ---------------- npu_core ----------------
  logic         c_cpl_valid, c_cpl_ready, c_busy;
  logic [7:0]   c_cpl_id;
  // host 埠 0 (DMA 埠 0 + 向量引擎 + LLM 引擎 經仲裁); hh_* = npu_core 的 NXP 個 host 埠 (埠 j >= 1 = DMA 埠 j)
  logic         h_rd_req, h_rd_gnt, h_wr_req, h_wr_gnt;
  logic [25:0]  h_rd_line, h_wr_line;
  logic [511:0] h_rd_data, h_wr_data;
  logic [NXP-1:0]        hh_rd_req, hh_rd_gnt, hh_wr_req, hh_wr_gnt;
  logic [NXP-1:0][25:0]  hh_rd_line, hh_wr_line;
  logic [NXP-1:0][511:0] hh_rd_data, hh_wr_data;
  assign hh_rd_req[0] = h_rd_req;  assign hh_rd_line[0] = h_rd_line;  assign h_rd_gnt = hh_rd_gnt[0];  assign h_rd_data = hh_rd_data[0];
  assign hh_wr_req[0] = h_wr_req;  assign hh_wr_line[0] = h_wr_line;  assign hh_wr_data[0] = h_wr_data;  assign h_wr_gnt = hh_wr_gnt[0];

  // GEMM 命令欄位: 一般 GEMM 取自命令 (ext[0] 累加、ext[1] MX + ext[27:2] 比例 line、ext[28] / ext[29] FP8 / BF16);
  // XGEMM 取自描述子 (w0: [8] sa [9] sb [10] acc [11] mx [12] fp [13] bf [14] spm [31:16] K; w1..w4 = A / B / C / 比例 line;
  // w5 = nt; w6 / w7 = B / C 的 tile 位移; [15] cv 時 w8..w11 = 卷積參數; w12 / w13 = 輸出格式 / FP8 輸出比例 line)
  npu_core #(.N(N), .NCU(NCU), .NB(NB), .DEPTH(DEPTH), .QD(CQD), .NH(NXP)) u_core (
    .clk(clk), .rst_n(rst_n), .test_en(test_en),
    .cmd_valid(g_core), .cmd_ready(c_cmd_ready), .cmd_id(head.id),
    .cmd_a_line(h_x ? xd[32 +: 26] : head.a), .cmd_b_line(h_x ? xd[64 +: 26] : head.b),
    .cmd_c_line(h_x ? xd[96 +: 26] : head.c), .cmd_k(h_x ? x_k : head.k),
    .cmd_a_signed(h_x ? xd[8] : head.sa), .cmd_b_signed(h_x ? xd[9] : head.sb),
    .cmd_acc(h_x ? xd[10] : head.ext[0]), .cmd_mx(h_x ? xd[11] : head.ext[1]),
    .cmd_s_line(h_x ? xd[128 +: 26] : head.ext[27:2]),
    .cmd_fp(h_x ? xd[12] : head.ext[28]), .cmd_bf(h_x ? xd[13] : head.ext[29]),
    .cmd_nt(h_x ? xd[160 +: 16] : 16'd0), .cmd_b_ts(h_x ? xd[192 +: 26] : 26'd0),
    .cmd_c_ts(h_x ? xd[224 +: 26] : 26'd0), .cmd_spm(h_x && xd[14]),
    .cmd_cv(h_x && xd[15]), .cmd_xb(xd[256 +: 32]), .cmd_rp(xd[288 +: 20]), .cmd_cp(xd[320 +: 24]),
    .cmd_kh(x_kh[2:0]), .cmd_kw(x_kw[2:0]), .cmd_s2(x_s[1]), .cmd_ntx(xd[362 +: 16]),
    .cmd_of(h_x ? x_of : 2'd0), .cmd_ot(xd[386]),   /* 版面只在 of ≠ 0 (版本 2) 時有作用 */ .cmd_os_line(x_os),
    .cpl_valid(c_cpl_valid), .cpl_ready(c_cpl_ready), .cpl_id(c_cpl_id),
    .h_rd_req(hh_rd_req), .h_rd_line(hh_rd_line), .h_rd_gnt(hh_rd_gnt), .h_rd_data(hh_rd_data),
    .h_wr_req(hh_wr_req), .h_wr_line(hh_wr_line), .h_wr_data(hh_wr_data), .h_wr_gnt(hh_wr_gnt),
    .busy(c_busy),
    .perf_wr(perf_wr), .perf_wdata_busy(perf_wdata_busy), .perf_wdata_steps(perf_wdata_steps),
    .perf_busy(perf_busy), .perf_steps(perf_steps));

  // ---------------- DMA (多通道) ----------------
  // DMA 的 NXP 個 L2 埠: 埠 0 (d_*) 進 host 仲裁, 埠 j >= 1 直接接 npu_core 的 host 埠 j
  logic         d_rd_req, d_rd_gnt, d_wr_req, d_wr_gnt;
  logic [25:0]  d_rd_line, d_wr_line;
  logic [511:0] d_wr_data, a_rd_data;         // a_rd_data: 經仲裁器的 host 讀資料
  logic [NXP-1:0]        dd_rd_req, dd_rd_gnt, dd_wr_req, dd_wr_gnt;
  logic [NXP-1:0][25:0]  dd_rd_line, dd_wr_line;
  logic [NXP-1:0][511:0] dd_rd_data, dd_wr_data;
  assign d_rd_req = dd_rd_req[0];  assign d_rd_line = dd_rd_line[0];  assign dd_rd_gnt[0] = d_rd_gnt;  assign dd_rd_data[0] = a_rd_data;
  assign d_wr_req = dd_wr_req[0];  assign d_wr_line = dd_wr_line[0];  assign d_wr_data = dd_wr_data[0];  assign dd_wr_gnt[0] = d_wr_gnt;
  for (genvar j = 1; j < NXP; j++) begin : g_hp
    assign hh_rd_req[j] = dd_rd_req[j];  assign hh_rd_line[j] = dd_rd_line[j];  assign dd_rd_gnt[j] = hh_rd_gnt[j];
    assign dd_rd_data[j] = hh_rd_data[j];
    assign hh_wr_req[j] = dd_wr_req[j];  assign hh_wr_line[j] = dd_wr_line[j];  assign hh_wr_data[j] = dd_wr_data[j];
    assign dd_wr_gnt[j] = hh_wr_gnt[j];
  end
  logic         d_busy, d_cpl_valid, d_cpl_ready;
  logic [7:0]   d_cpl_id;
  // DMA 命令欄位: b[15:0] = 2D 每列 line 數 (間接: 每項 line 數), b[17:16] = 載入時解碼格式, b[18] = 間接 (v6.3.13, npu_dma),
  // c = 2D 列距 (間接: 位址表的 L2 line)。每個通道各有 ICG (在 npu_dma_mc 內)。
  // XDMA (v6.3.18): 欄位取自描述子, 間接不使用
  npu_xdma_t x_xd;
  assign x_xd = '{x: h_x, tr: h_x && x_tr, tes: (h_x && x_tr) ? xd[10:9] : 2'd0, n1: h_x ? xd[112 +: 16] : '0, es1: h_x ? xd[128 +: 32] : '0, es2: h_x ? xd[192 +: 32] : '0,
                  ls1: h_x ? xd[224 +: 26] : '0, ls2: h_x ? xd[256 +: 26] : '0};
  npu_dma_mc #(.NDC(NDC), .OUT(OUT), .NP(NXP), .TN(N)) u_dma (
    .clk(clk), .rst_n(rst_n), .test_en(test_en),
    .cmd_valid(g_dma), .cmd_ready(d_cmd_ready), .cmd_id(head.id),
    .cmd_st(h_x ? xd[8] : head.op == NPU_OP_DMA_ST), .cmd_fmt(h_x ? (x_tr ? 2'd0 : xd[10:9]) : head.b[17:16]),
    .cmd_ext(h_x ? xd[64 +: 32] : head.ext), .cmd_l2(h_x ? xd[32 +: 26] : head.a), .cmd_n(h_x ? x_nt[15:0] : head.k),
    .cmd_cols(h_x ? xd[96 +: 16] : head.b[15:0]), .cmd_stride(head.c),
    .cmd_ind(!h_x && head.b[18]), .cmd_list(head.c), .cmd_xd(x_xd),
    .cpl_valid(d_cpl_valid), .cpl_ready(d_cpl_ready), .cpl_id(d_cpl_id), .busy(d_busy),
    .h_rd_req(dd_rd_req), .h_rd_line(dd_rd_line), .h_rd_gnt(dd_rd_gnt), .h_rd_data(dd_rd_data),
    .h_wr_req(dd_wr_req), .h_wr_line(dd_wr_line), .h_wr_data(dd_wr_data), .h_wr_gnt(dd_wr_gnt),
    .m_rd_req(m_rd_req), .m_rd_addr(m_rd_addr), .m_rd_gnt(m_rd_gnt),
    .m_rd_rvalid(m_rd_rvalid), .m_rd_rdata(m_rd_rdata),
    .m_wr_req(m_wr_req), .m_wr_addr(m_wr_addr), .m_wr_data(m_wr_data), .m_wr_gnt(m_wr_gnt));

  // ---------------- 向量引擎 ----------------
  logic         v_rd_req, v_rd_gnt, v_wr_req, v_wr_gnt, v_done, v_derr, v_busy;
  logic [25:0]  v_rd_line, v_wr_line;
  logic [511:0] v_wr_data;
  npu_vec_eng u_vec (
    .clk(clk), .rst_n(rst_n), .test_en(test_en),        // 引擎內部有 ICG
    .cmd_valid(g_vec), .cmd_ready(v_cmd_ready), .cmd_line(head.a), .cmd_n(head.k),
    .done(v_done), .derr(v_derr), .busy(v_busy),
    .rd_req(v_rd_req), .rd_line(v_rd_line), .rd_gnt(v_rd_gnt), .rd_data(a_rd_data),
    .wr_req(v_wr_req), .wr_line(v_wr_line), .wr_data(v_wr_data), .wr_gnt(v_wr_gnt));
  assign vec_err = v_done && v_derr;

  // ---------------- LLM 引擎 (KV / MOE) ----------------
  logic         l_rd_req, l_rd_gnt, l_wr_req, l_wr_gnt, l_done, l_cmd_ready;
  logic [25:0]  l_rd_line, l_wr_line;
  logic [511:0] l_wr_data;
  npu_llm_eng #(.NP(KV_NP), .NSEQ(KV_NSEQ), .NSLOT(KV_NSLOT), .BS(KV_BS), .RW(KV_RW),
                .NEXP(MOE_NEXP), .PW(MOE_PW), .TW(MOE_TW)) u_llm (
    .clk(clk), .rst_n(rst_n), .test_en(test_en),        // 引擎內部有 ICG
    .cmd_valid(g_llm), .cmd_ready(l_cmd_ready), .cmd_op(head.op == NPU_OP_MOE),
    .cmd_a(head.a), .cmd_b(head.b), .cmd_c(head.c), .cmd_ext(head.ext), .cmd_k(head.k),
    .done(l_done), .busy(l_busy),
    .rd_req(l_rd_req), .rd_line(l_rd_line), .rd_gnt(l_rd_gnt), .rd_data(a_rd_data),
    .wr_req(l_wr_req), .wr_line(l_wr_line), .wr_data(l_wr_data), .wr_gnt(l_wr_gnt));

  // host 埠: DMA (0) 與向量引擎 (1) 先合併 (u_harb), 再與 LLM 引擎 (1) 合併 (u_harb2)。兩級都遵守「請求 / 位址 / 資料
  // 保持到 grant」(第一級等待時鎖定選擇), 所以可以串接; 讀資料兩級都直接廣播。
  logic         p_rd_req, p_rd_gnt, p_wr_req, p_wr_gnt;
  logic [25:0]  p_rd_line, p_wr_line;
  logic [511:0] p_wr_data;
  npu_l2_arb2 u_harb (
    .clk(clk), .rst_n(rst_n),
    .rd_req({v_rd_req, d_rd_req}), .rd_line({v_rd_line, d_rd_line}), .rd_gnt({v_rd_gnt, d_rd_gnt}), .rd_data(a_rd_data),
    .wr_req({v_wr_req, d_wr_req}), .wr_line({v_wr_line, d_wr_line}), .wr_data({v_wr_data, d_wr_data}),
    .wr_gnt({v_wr_gnt, d_wr_gnt}),
    .m_rd_req(p_rd_req), .m_rd_line(p_rd_line), .m_rd_gnt(p_rd_gnt), .m_rd_data(h_rd_data),
    .m_wr_req(p_wr_req), .m_wr_line(p_wr_line), .m_wr_data(p_wr_data), .m_wr_gnt(p_wr_gnt));
  logic         r_rd_req, r_rd_gnt, r_wr_req, r_wr_gnt;
  logic [25:0]  r_rd_line, r_wr_line;
  logic [511:0] r_wr_data;
  npu_l2_arb2 u_harb2 (
    .clk(clk), .rst_n(rst_n),
    .rd_req({l_rd_req, p_rd_req}), .rd_line({l_rd_line, p_rd_line}), .rd_gnt({l_rd_gnt, p_rd_gnt}), .rd_data(),
    .wr_req({l_wr_req, p_wr_req}), .wr_line({l_wr_line, p_wr_line}), .wr_data({l_wr_data, p_wr_data}),
    .wr_gnt({l_wr_gnt, p_wr_gnt}),
    .m_rd_req(r_rd_req), .m_rd_line(r_rd_line), .m_rd_gnt(r_rd_gnt), .m_rd_data(h_rd_data),
    .m_wr_req(r_wr_req), .m_wr_line(r_wr_line), .m_wr_data(r_wr_data), .m_wr_gnt(r_wr_gnt));
  // v6.3.18: 第三級 = XCMD 描述子讀取 (只讀; 寫入埠直通)
  logic x_wr_gnt_unused;
  npu_l2_arb2 u_harb3 (
    .clk(clk), .rst_n(rst_n),
    .rd_req({x_st == X_RD, r_rd_req}), .rd_line({head.a, r_rd_line}), .rd_gnt({x_rd_gnt, r_rd_gnt}), .rd_data(),
    .wr_req({1'b0, r_wr_req}), .wr_line({26'd0, r_wr_line}), .wr_data({512'd0, r_wr_data}),
    .wr_gnt({x_wr_gnt_unused, r_wr_gnt}),
    .m_rd_req(h_rd_req), .m_rd_line(h_rd_line), .m_rd_gnt(h_rd_gnt), .m_rd_data(h_rd_data),
    .m_wr_req(h_wr_req), .m_wr_line(h_wr_line), .m_wr_data(h_wr_data), .m_wr_gnt(h_wr_gnt));

  // ---------------- 完成合併 ----------------
  // 來源 0 = npu_core, 1 = DMA, 2 = NOP, 3 = VEC, 4 = LLM; 輸出暫存空出 (或本拍被接受) 時從上次選中者的下一個開始找
  localparam int NSRC = 5;
  logic [NSRC-1:0] src_v, sel;
  logic [2:0] last;
  assign src_v = {llm_cv, vec_cv, nop_cv, d_cpl_valid, c_cpl_valid};
  wire load = (src_v != '0) && (!cpl_valid || cpl_ready);
  always_comb begin
    sel = '0;
    for (int i = NSRC - 1; i >= 0; i--) begin           // 由遠到近, 最後寫入者 = 最近的有效來源
      automatic int s = (int'(last) + 1 + i) % NSRC;
      if (src_v[s]) sel = NSRC'(1 << s);
    end
  end
  assign c_cpl_ready = load && sel[0];
  assign d_cpl_ready = load && sel[1];
  assign irq  = cpl_valid;
  assign busy = q_hv || (oc != '0) || cpl_valid || c_busy || d_busy || v_busy || l_busy;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      oc <= '0; nop_cv <= 1'b0; vec_cv <= 1'b0; llm_cv <= 1'b0; nop_id <= '0; vec_id <= '0; llm_id <= '0;
      cpl_valid <= 1'b0; cpl_id <= '0; last <= 3'(NSRC - 1);
    end else begin
      oc <= oc + OCW'(q_pop) - OCW'(load);
      if (g_nop) begin nop_cv <= 1'b1; nop_id <= head.id; end
      else if (load && sel[2]) nop_cv <= 1'b0;
      if (v_take) vec_id <= head.id;
      if (v_done) vec_cv <= 1'b1;
      else if (load && sel[3]) vec_cv <= 1'b0;
      if (g_llm) llm_id <= head.id;
      if (l_done) llm_cv <= 1'b1;
      else if (load && sel[4]) llm_cv <= 1'b0;
      if (load) begin
        cpl_valid <= 1'b1;
        cpl_id    <= sel[0] ? c_cpl_id : sel[1] ? d_cpl_id : sel[2] ? nop_id : sel[3] ? vec_id : llm_id;
        last      <= sel[0] ? 3'd0 : sel[1] ? 3'd1 : sel[2] ? 3'd2 : sel[3] ? 3'd3 : 3'd4;
      end else if (cpl_ready) cpl_valid <= 1'b0;
    end
  end
`ifdef FORMAL
  // ---------------- 形式驗證 (formal/orca_npu_ss: npu_core / DMA / 向量引擎以遵守介面契約的替身取代; 模擬時不編入) ----------------
  initial assume (!rst_n);
  logic f_past;
  initial f_past = 1'b0;
  always @(posedge clk) f_past <= 1'b1;
  // 命令守恆: 接受 = 佇列中 + 已分派; 已分派 = 未完成 (oc) + 已載入輸出; 已載入 = 已輸出 + 輸出暫存中
  logic [7:0] f_acc, f_disp, f_load, f_out, f_cin, f_cout, f_din, f_dout;
  always @(posedge clk or negedge rst_n)
    if (!rst_n) begin f_acc <= 0; f_disp <= 0; f_load <= 0; f_out <= 0; f_cin <= 0; f_cout <= 0; f_din <= 0; f_dout <= 0; end
    else begin
      f_acc  <= f_acc  + 8'(q_push);
      f_disp <= f_disp + 8'(q_pop);
      f_load <= f_load + 8'(load);
      f_out  <= f_out  + 8'(cpl_valid && cpl_ready);
      f_cin  <= f_cin  + 8'(g_core && c_cmd_ready);
      f_cout <= f_cout + 8'(c_cpl_valid && c_cpl_ready);
      f_din  <= f_din  + 8'(d_take);
      f_dout <= f_dout + 8'(d_cpl_valid && d_cpl_ready);
    end
  // 分派到 NOP / VEC / LLM 的命令 id
  logic [7:0] f_nop_id, f_vec_id, f_llm_id;
  always @(posedge clk) begin
    if (g_nop)  f_nop_id <= head.id;
    if (v_take) f_vec_id <= head.id;
    if (g_llm)  f_llm_id <= head.id;
  end
  wire [7:0] f_core_pend = f_cin - f_cout;
  wire [7:0] f_dma_pend  = f_din - f_dout;
  // npu_core 的介面契約 (stub 內部也成立; 以 tile 自己的計數重述, 讓歸納不從不可達狀態出發):
  //   容量 CCAP 滿時不收命令; 只在有未回報命令時回報完成
  always @(*) if (rst_n) begin
    assume (!c_cmd_ready || f_core_pend < 8'(CCAP));
    assume (!c_cpl_valid || f_core_pend != 0);
    // npu_dma_mc 的契約 (npu_dma_mc 本身另外形式證明): 最多 NDC 個未回報命令
    assume (!d_cmd_ready || f_dma_pend < 8'(NDC));
    assume (!d_cpl_valid || f_dma_pend != 0);
    assume (d_busy || f_dma_pend == 0 || d_cpl_valid);
  end
  always @(*) if (rst_n) begin
    assert (f_core_pend <= 8'(CCAP) && f_dma_pend <= 8'(NDC));
    assert (q_cnt <= (QW+1)'(QD));
    assert (q_wr == q_rd + q_cnt[QW-1:0]);                       // 佇列指標與計數一致 (歸納用)
    assert (cmd_ready == (q_cnt != (QW+1)'(QD)));
    assert (8'(f_acc - f_disp) == 8'(q_cnt));
    assert (8'(f_disp - f_load) == 8'(oc));
    assert (8'(f_load - f_out) == 8'(cpl_valid));
    // 未完成數 = npu_core 內 + DMA / VEC / LLM (執行中或完成待回報) + NOP 完成待回報; 不超過上限
    assert (8'(oc) == f_core_pend + f_dma_pend + 8'(nop_cv) + 8'(v_busy || vec_cv) + 8'(l_busy || llm_cv));
    assert (!(v_busy && vec_cv) && !(l_busy && llm_cv));
    // DMA / NOP 完成槽的 id 在整個佔用期間等於分派時的 id (不被後來的命令覆蓋)
    if (nop_cv) assert (nop_id == f_nop_id);
    if (v_busy || vec_cv) assert (vec_id == f_vec_id);
    if (l_busy || llm_cv) assert (llm_id == f_llm_id);
    assert (int'(oc) <= OC_MAX);
    // 分派
    assert ($onehot0({g_core, g_dma, g_vec, g_nop, g_llm}));
    if (g_vec) assert (head.k != '0);
    if (x_rdy && !x_gemm && !x_dma) assert (h_nop);             // XCMD: 未知 xop / K = 0 / 不合法的卷積 / 不合法的 XDMA → NOP
    if (q_pop && h_x) assert (x_st == X_RDY);                   // XCMD 只在描述子讀到後分派
    if (q_hv && head.op == NPU_OP_XCMD && !x_en) assert (h_nop);   // XCMD_CTL.EN = 0: op 7 = 舊的 NOP
    if (x_st != X_IDLE) assert (q_hv && head.op == NPU_OP_XCMD && x_en_r);   // 讀描述子 / 等分派期間, 佇列頭一直是啟用中的 XCMD (EN 切換不會讓它變 NOP)
    if (g_llm) assert (!h_nop);
    if (q_pop && head.wt) assert (oc == '0);
    if (g_core) assert ((h_x ? x_k : head.k) != '0);             // XGEMM 的 K 在描述子
    if (q_hv && (!head.wt || oc == '0) &&
        ((head.op == NPU_OP_GEMM && !h_nop && c_cmd_ready) ||
         ((head.op == NPU_OP_DMA_LD || head.op == NPU_OP_DMA_ST) && d_cmd_ready) ||
         (head.op == NPU_OP_VEC && !h_nop && !vec_cv && v_cmd_ready) || (h_nop && !nop_cv) ||
         ((head.op == NPU_OP_KV || head.op == NPU_OP_MOE) && !llm_cv && !l_busy)))
      assert (q_pop);
    // 完成合併: 選一個有效來源, 確切 round-robin, 輸出暫存空時必載入; id 來自對應來源
    if (load) begin
      assert ($onehot(sel) && (sel & ~src_v) == '0);
      if (sel[2]) assert (nop_id == f_nop_id);
      if (sel[3]) assert (vec_id == f_vec_id);
      if (sel[4]) assert (llm_id == f_llm_id);
    end
    if (src_v != '0 && !cpl_valid) assert (load);
    assert (irq == cpl_valid);
    if (!busy) assert (!q_hv && oc == '0 && !cpl_valid && !c_busy && !d_busy && !v_busy);
    assert (!vec_err || v_done);
  end
  // 確切 round-robin: 上次選中者之後第一個有效來源
  // 上次選中者: 由檢查器自己從 sel 記錄 (不用 RTL 的 last, 否則與被檢查的邏輯循環)
  logic [2:0] f_last;
  always @(posedge clk or negedge rst_n)
    if (!rst_n) f_last <= 3'd4;
    else if (load) f_last <= sel[0] ? 3'd0 : sel[1] ? 3'd1 : sel[2] ? 3'd2 : sel[3] ? 3'd3 : 3'd4;
  always @(*) if (rst_n) assert (last == f_last && f_last <= 3'd4);  // RTL 的指標必須追蹤實際選中者
  function automatic logic [2:0] f_nx(logic [2:0] x, int d); return 3'((int'(x) + d) % 5); endfunction   // 5 個來源, 模 5
  wire [2:0] f_s0 = f_nx(f_last, 1), f_s1 = f_nx(f_last, 2), f_s2 = f_nx(f_last, 3), f_s3 = f_nx(f_last, 4);
  always @(*) if (rst_n && load) begin
    if (src_v[f_s0]) begin assert (sel[f_s0]); end
    else if (src_v[f_s1]) begin assert (sel[f_s1]); end
    else if (src_v[f_s2]) begin assert (sel[f_s2]); end
    else if (src_v[f_s3]) begin assert (sel[f_s3]); end
  end
  always @(posedge clk) if (f_past && rst_n && $past(rst_n)) begin
    if ($past(cpl_valid && !cpl_ready)) assert (cpl_valid && cpl_id == $past(cpl_id));
    if ($past(load && sel[0])) assert (cpl_id == $past(c_cpl_id));
    if ($past(load && sel[1])) assert (cpl_id == $past(d_cpl_id));
    if ($past(load && sel[2])) assert (cpl_id == $past(nop_id));
    if ($past(load && sel[3])) assert (cpl_id == $past(vec_id));
    if ($past(load && sel[4])) assert (cpl_id == $past(llm_id));
  end
  always @(*) if (rst_n) begin
    cover (int'(oc) == OC_MAX);
    cover (src_v == 5'b11111 && cpl_valid && !cpl_ready);
    cover (q_hv && head.wt && oc != '0);
    cover (cmd_valid && !cmd_ready);
  end
`endif
endmodule : orca_npu_ss
