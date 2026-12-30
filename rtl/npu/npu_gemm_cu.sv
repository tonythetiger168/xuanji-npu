// SPDX-License-Identifier: Apache-2.0
// Xuanji (原 ORCA v6.3) - NPU GEMM 計算單元 (v6.3.12)
`include "npu_pkg.sv"

// npu_gemm_cu: 一個 GEMM 命令 = 從 L2 讀 A / B, 經 npu_mma 計算, 把 C 寫回 L2。
//
// L2 版面 (64 B line, SPL = 64/N 個 k 步 / line, RPL = max(1, 16/N) 列 / C line; N = 32 時一列 C 佔 CPR = 2 個 line):
//   A: a_line*64 + k*N + i     = A[i][k]   (第 k 欄連續 N byte)
//   B: b_line*64 + k*N + j     = B[k][j]   (第 k 列連續 N byte)
//   C: c_line*64 + (i*N + j)*4 = C[i][j]   (INT32 列優先; 溢位時模 2^32 環繞, 不飽和)
//   位址以 64 B line 為單位 (L2 位元組位址 = {line, 6'b0})。
// L2 介面: 讀為組合式 (rd_data 與 rd_gnt 同拍有效), 寫在 wr_gnt 拍完成; 等待 grant 時請求保持。
//
// v6.3.8: 預取 + 雙緩衝。取線器 (fetcher) 與餵入器 (feeder) 解耦: PF 項 {A line, B line} 緩衝,
//   A / B 各自一條取線軌 (各自的剩餘 line 數、寫入指標與已填項數), 餵入器每拍從緩衝頭取一個 k 步
//   (該項 A 與 B 都已到齊才可取)。緩衝暫時為空 (grant 不足) 時 in_valid=0, npu_mma 支援空拍。
//   RP 個 L2 讀取埠: N <= 16 時 RP = 1, A / B 輪流共用 (每 SPL 步 2 次讀取, SPL >= 4, 有餘裕), PF = 2;
//   N = 32 時每 2 步就要 1 個 A line + 1 個 B line, 單一埠每拍都得拿到 grant 才不掉速, 任何 bank 衝突都損失
//   頻寬 → RP = 2 (A 埠 + B 埠, 各自每 2 拍讀 1 次) 且 PF = 4 吸收衝突。
// v6.3.12: 命令重疊。輸入端 (取線器 + 餵入器, fst) 與輸出端 (寫回器, wst) 分開: 最後一個 k 步餵入後輸入端
//   立刻回到閒置並可接受下一個命令, 寫回器同時把前一個 tile 的 C 寫回 (npu_mma tile 管線化)。
//   命令的 {C line, tag} 依序經過三段: 輸入端 (c_cmd) → 等待輸出 (c_pend, 最後一步餵入時移入) → 寫回器 (c_ptr),
//   所以一個 CU 最多同時持有 3 個命令。完成: done (保持到 done_ready) + done_tag, 依接受順序。
// v6.3.14: 累加模式 (cmd_acc = 1): C += A × B。寫回器在寫每個 C line 之前先讀出 L2 中舊的 line (W_RD), 逐 32 bit
//   相加 (模 2^32) 後寫回; 用途: K 切塊 (同一個 C 分多個命令累加)、殘差相加。讀舊 C 走讀取埠 0 (與取線器共用):
//   寫回器優先, 但已發出、尚未拿到 grant 的請求一律保持到 grant (L2 介面規則), 兩邊都不會被撤回。
//   軟體規則不變: 一個命令的 C 區不可與在途命令的 A / B / C 區重疊 (同一個 C 的累加命令須等前一個完成, wt = 1)。
// v6.3.15: MX 區塊比例 (cmd_mx = 1, OCP MX 的 E8M0 共用比例; LLM 的 MXINT8 / MXFP4 / W4A8 分組量化):
//   C[i][j] (FP32) = float(Σ_k A[i][k]·B[k][j]) × 2^(sa[i] + sb[j] - 254)   (cmd_acc = 1 時再加上舊的 C, FP32)
//   比例 line (cmd_s_line, 64 B): byte i = sa[i] (A 的第 i 列), byte 32 + j = sb[j] (B 的第 j 欄)。一個命令 = 一個 K 區塊
//   (通常 K = 32), 軟體以累加模式把各區塊的 FP32 結果加總。寫回器取得命令後先讀比例 line (W_SC, 讀取埠 0, 同 W_RD 的
//   共用規則), 寫回時每個 lane: INT32 → FP32 (RNE) → 乘 2 的冪 (指數相加; 溢位 → ±inf, 小於最小正規數 → ±0;
//   任一比例 = 0xFF (E8M0 NaN) → qNaN) → 累加時 FP32 加法 (fp_add: DAZ / FTZ / RNE)。
// v6.3.16: 浮點格式 (cmd_fp = 1: FP8 E4M3 / E5M2 (cmd_a_signed / cmd_b_signed = 1 選 E5M2) 或 cmd_bf = 1: BF16 byte-planar;
//   語意見 npu_pe_mac): npu_mma 直接產生 FP32 的 C。寫回器: 累加時舊的 C 以 FP32 相加 (fp_add); MX 時不做 INT32 → FP32
//   轉換, 直接把 FP32 乘上比例 (MXFP8; inf / NaN 保持不變)。
// v6.3.18: 多 tile 命令 + CU scratchpad (docs/npu_next.md §2)。一個命令算 nt 個輸出 tile (cmd_nt, 0 視為 1):
//   tile t 的 B = cmd_b_line + t × cmd_b_ts, C = cmd_c_line + t × cmd_c_ts, A 對所有 tile 相同。輸入端在 tile 的最後一個
//   k 步餵入後進入 F_NXT 一拍 (npu_mma start + 載入下一個 tile 的指標), 寫回器依序寫各 tile 的 C, 只有最後一個 tile
//   寫完才 done。cmd_spm = 1 且 A 的 line 數 al = ceil(K / SPL) <= SPM_L 時: tile 0 的每個 A line 在 grant 拍同時寫進
//   scratchpad (spm[第幾個 line]), tile 1 起 A 改從 scratchpad 讀 (同步讀, 發出後下一拍進緩衝; 不佔 L2 讀取埠);
//   al > SPM_L 時每個 tile 都從 L2 讀 A (結果相同)。scratchpad 只在一個命令內有效。CU 仍最多持有 3 個命令。
// v6.3.18: 卷積 (cmd_cv = 1, docs/npu_next.md §3)。B 不從 L2 讀 B line, 改由特徵圖 X (CHW, 每列連續, byte 位址
//   X[c][y][x] = xb + c·cp + y·rp + x) 產生: tile t (oy = t / ntx, ox0 = (t % ntx)·N) 的 B[k][j] = X[c][oy·S + kh][(ox0 + j)·S + kw],
//   k = (c·Kh + kh)·Kw + kw。每個 (c, kh) 讀一次視窗 (起點 xb + c·cp + (oy·S + kh)·rp + ox0·S, 寬 W = (N - 1)·S + Kw byte,
//   1..3 個 line, 經 B 的讀取軌) 進 wl, 再一次移位進位移器 wsh (byte 0 對齊視窗起點); 之後每拍產生一個 k 步
//   (byte j = wsh[j·S]) 並把 wsh 右移 1 byte, 寫進 B 緩衝的空槽, 湊滿 SPL 步 (或 tile 的最後一步) 算一項。
//   一個 tile 共產生 K 步 (K 不是 Kw 的倍數時最後一個視窗只用前段)。RP = 1 時 A / B 的讀取以優先權交替
//   (視窗讀取比 B line 多, 不能嚴格輪流), 未拿到 grant 的請求保持。
// v6.3.19 (訓練 N2): 輸出格式 (cmd_of, docs/npu_next.md §1 XGEMM w12 / w13): 0 = 照舊 (INT32 / FP32); 1 = BF16 byte-planar;
//   2 / 3 = FP8 E4M3 / E5M2 (E8M0 比例)。值 = 本來要寫回的 FP32 (整數命令先 INT32 → FP32, MX 時已乘比例), 再轉成輸出格式:
//   BF16 = fp_narrow (RNE, DAZ, NaN → 0x7FC0); FP8 = fp_small_enc (與向量 ST fn3 / fn4 相同: q = x / 2^(s - 127) 飽和到最大有限值,
//   比例 0xFF 或 NaN → NaN 碼)。版面 (cmd_ot): 0 = GEMM 的 B 版面 (C[i][j] = B[k = i][j], 列優先), 1 = A 版面 (C[i][j] = A[i][k = j]);
//   BF16 的元素 k 佔第 2k / 2k+1 步 (低 / 高位元組, 與 cmd_bf 輸入相同)。FP8 的比例 line (cmd_os_line): B 版面用 byte 32 + j (每欄),
//   A 版面用 byte i (每列) — 與 MX 比例 line 同格式。輸出佔 N²·2 / N² byte (BF16 / FP8) = N²/32 / N²/64 個 line, 從 C line 起連續。
//   寫回器: (FP8: W_SO 讀輸出比例 line) → 每個 C line 在 W_WR 轉換後存進 ob (不寫 L2), tile 的最後一個 line 之後 W_OB 依序寫出。
//   輸出格式 ≠ 0 時忽略累加 (cmd_acc)。N = 4 不支援 (一個 tile 不到一個 line; cmd_of 忽略)。
// 低功耗: 緩衝只在讀取 grant 拍更新; npu_mma 列級 clock gating (test_en 強制開啟)。
module npu_gemm_cu
  import npu_pkg::*;
#(parameter int N = 8,
  parameter int SPM_L = 32 * N,             // scratchpad line 數 (A 的 K 上限 = SPM_L × SPL = 2048)
  localparam int RP = (N == 32) ? 2 : 1     // L2 讀取埠數 (npu_core 依同一公式接線)
)(
  input  logic clk, rst_n,
  input  logic test_en,
  // 命令
  input  logic        cmd_valid,
  output logic        cmd_ready,
  input  logic [25:0] cmd_a_line, cmd_b_line, cmd_c_line,   // 64 B line 位址
  input  logic [15:0] cmd_k,                 // K 步數, 須 >= 1 (SVA 假設)
  input  logic        cmd_a_signed, cmd_b_signed,
  input  logic        cmd_acc,               // 1: C += A × B (寫回前讀舊的 C)
  input  logic        cmd_mx,                // 1: MX 區塊比例, C 為 FP32 (見上)
  input  logic        cmd_fp, cmd_bf,        // v6.3.16: 1 = 浮點 (FP8, cmd_bf = 1 時 BF16), C 為 FP32
  input  logic [25:0] cmd_s_line,            // MX: 比例 line
  input  logic [7:0]  cmd_tag,               // 命令標籤, 完成時由 done_tag 帶回
  input  logic [15:0] cmd_nt,                // v6.3.18: tile 數 (0 = 1)
  input  logic [25:0] cmd_b_ts, cmd_c_ts,    // v6.3.18: 每個 tile 的 B / C line 位移
  input  logic        cmd_spm,               // v6.3.18: A 放進 scratchpad, tile 1 起重用
  input  logic        cmd_cv,                // v6.3.18: 卷積 (隱式 im2col: B 由特徵圖的列視窗產生, 見下)
  input  logic [31:0] cmd_xb,                // 卷積: 特徵圖起點的 L2 byte 位址
  input  logic [19:0] cmd_rp,                // 卷積: 列距 (byte)
  input  logic [23:0] cmd_cp,                // 卷積: 通道距 (byte)
  input  logic [2:0]  cmd_kh, cmd_kw,        // 卷積: 核高 / 核寬 (1..7, SVA 假設)
  input  logic        cmd_s2,                // 卷積: 1 = 步距 2, 0 = 步距 1
  input  logic [15:0] cmd_ntx,               // 卷積: 每個輸出列的 tile 數 (0 視為 1)
  input  logic [1:0]  cmd_of,                // v6.3.19: 輸出格式 (0 照舊, 1 BF16 planar, 2 E4M3, 3 E5M2; N = 4 忽略)
  input  logic        cmd_ot,                // v6.3.19: 輸出版面 (0 = B 版面 / 列優先, 1 = A 版面)
  input  logic [25:0] cmd_os_line,           // v6.3.19: FP8 輸出的比例 line
  output logic        done,                  // 一個命令的 C 已全部寫回 (保持到 done_ready)
  input  logic        done_ready,
  output logic [7:0]  done_tag,
  output logic        busy,                  // 持有任一命令 (輸入端 / 等待輸出 / 寫回 / 等待完成握手)
  output logic        feeding,               // 本拍餵入一個 k 步 (效能計數: N*N 個 MAC)
  // L2 主介面 (讀取埠 p: RP = 1 時 A / B 共用埠 0; RP = 2 時埠 0 = A, 埠 1 = B)
  output logic [RP-1:0]         rd_req,
  output logic [RP-1:0][25:0]   rd_line,
  input  logic [RP-1:0]         rd_gnt,
  input  logic [RP-1:0][511:0]  rd_data,
  output logic         wr_req,
  output logic [25:0]  wr_line,
  output logic [511:0] wr_data,
  input  logic         wr_gnt
);
  localparam int SPL = 64 / N;                   // 每個 line 的 k 步數
  localparam int RPL = (N >= 16) ? 1 : 16 / N;   // 每個 C line 的列數
  localparam int CPR = (N > 16) ? 2 : 1;         // 每列 C 佔的 line 數 (N = 32: 2)
  localparam int SW  = $clog2(SPL);
  localparam int RW  = $clog2(N);
  localparam int PF  = (RP == 2) ? 4 : 2;        // 預取緩衝項數
  localparam int PW  = $clog2(PF);
  if (N != 4 && N != 8 && N != 16 && N != 32) begin : g_bad_n
    $error("npu_gemm_cu: N 須為 4 / 8 / 16 / 32");
  end

  // 輸入端: F_IDLE / F_RUN; 寫回器: (MX: W_SC 讀比例 line) → W_OUT 收集一個 line → (累加: W_RD 讀舊的 line) → W_WR 寫回
  typedef enum logic [1:0] { F_IDLE = 2'd0, F_RUN = 2'd1, F_NXT = 2'd2 } fst_t;   // F_NXT: 開始同一命令的下一個 tile
  typedef enum logic [2:0] { W_IDLE = 3'd0, W_OUT = 3'd1, W_WR = 3'd2, W_DONE = 3'd3, W_RD = 3'd4, W_SC = 3'd5,
                             W_SO = 3'd6, W_OB = 3'd7 } wst_t;   // W_SO: 讀 FP8 輸出比例 line; W_OB: 寫出轉換後的輸出
  fst_t fst;
  wst_t wst;
  logic [25:0] a_ptr, b_ptr, c_ptr;
  logic [25:0] c_cmd, c_pend;                // 輸入端 / 等待輸出的 C line
  logic [7:0]  t_cmd, t_pend, t_w;           // 輸入端 / 等待輸出 / 寫回器的 tag
  logic        x_cmd, x_pend, x_w;           // 輸入端 / 等待輸出 / 寫回器的累加旗標
  logic        p_cmd, p_pend, p_w;           // 輸入端 / 等待輸出 / 寫回器的浮點旗標 (C 為 FP32)
  logic        f_pend, f_w;                  // 等待輸出 / 寫回器的 tile 是命令的最後一個 (寫完才 done)
  logic [15:0] t_left;                       // 輸入端: 目前 tile 之後還有幾個 tile
  logic [25:0] a_base, b_base, bts, cts;     // 命令的 A 起點、目前 tile 的 B 起點、B / C tile 位移
  logic [15:0] k_cmd;                        // 命令的 K
  logic        sa_r, sb_r, fp_r, bf_r;       // 命令的格式 (F_NXT 時送 npu_mma)
  logic        u_spm, a_spm;                 // 命令使用 scratchpad / 本 tile 的 A 來自 scratchpad
  localparam int SIW = (SPM_L > 1) ? $clog2(SPM_L) : 1;
  logic [511:0]  spm [SPM_L];                // scratchpad (單埠: tile 0 只寫, tile 1 起只讀)
  logic [SIW-1:0] s_idx;                     // 本 tile 下一個 A line 在 scratchpad 的位置
  logic          s_rq, s_inf;                // scratchpad 讀取發出 / 讀取在途 (資料在 s_q)
  logic [511:0]  s_q;
  logic        m_cmd, m_pend, m_w;           // 輸入端 / 等待輸出 / 寫回器的 MX 旗標
  logic [25:0] s_cmd, s_pend, s_w;           // 輸入端 / 等待輸出 / 寫回器的比例 line
  logic [N-1:0][7:0] sc_a, sc_b;             // MX: 寫回器目前命令的比例 (只在 W_SC 的 grant 拍更新)
  localparam int LW = (N * N > 16) ? $clog2(N * N / 16) : 1;
  logic [LW-1:0] w_ln;                       // 寫回器目前的 C line (相對於命令的第一個 line)
  logic [511:0] o_line;                      // 累加: 讀出的舊 C line (只在 W_RD 的 grant 拍更新)
  logic        w_rq, w_sel, w_gnt, lk_f;     // 寫回器的讀取請求 / 佔用埠 0 / grant; 取線器在埠 0 上未拿到 grant 的請求
  logic        pend;                         // 有一個已餵完、尚未開始寫回的 tile
  logic        lr;                           // 寫回器目前的 line 含最後一列
  logic [15:0] k_left;                       // 尚未餵入的 k 步數
  localparam int FW = $clog2((65535 + SPL - 1) / SPL + 1);
  logic [FW-1:0] fa, fb;                     // A / B 尚未讀取的 line 數 (最多 ceil(65535/SPL))
  logic [SW-1:0] step;                       // 緩衝頭 line 內的 k 步
  logic [PF-1:0][511:0] buf_a, buf_b;        // PF 項緩衝
  logic [PW-1:0] wa, wb, rptr;               // A / B 寫入指標、讀取 (餵入) 指標
  logic [PW:0]   a_cnt, b_cnt;                     // A / B 已填入、尚未取用的項數 (0..PF)
  logic          have;                       // 緩衝頭的 A 與 B 都已到齊
  logic          a_req, b_req, a_gnt, b_gnt; // 各取線軌的請求 / grant
  logic [511:0]  a_dat, b_dat;               // 各取線軌讀到的 line
  logic [511:0] c_line, c_line_n;
  // 卷積
  localparam int WB = (N - 1) * 2 + 7;       // 視窗最大 byte 數 (S = 2, Kw = 7)
  logic        cv_r, s2_r;
  logic [2:0]  kh_r, kw_r, khc;              // 核高 / 核寬 / 目前視窗的 kh
  logic [19:0] rp_r;
  logic [23:0] cp_r;
  logic [15:0] ntx_r, tx;                    // 每列 tile 數 / 目前 tile 在列內的位置
  logic [31:0] rowb, tb, cb, xa;             // 目前輸出列 (ox0 = 0) / 目前 tile / 目前通道 / 目前視窗的起點 byte 位址
  logic [15:0] kf_left, kg_left;             // 尚未讀視窗涵蓋的 k 步數 / 尚未產生的 k 步數
  localparam int NL  = (N == 32) ? 3 : 2;    // 視窗最多跨的 line 數 (W - 1 + 63 < 128 除非 N = 32)
  localparam int NLW = (NL > 2) ? 2 : 1;
  logic [NL-1:0][511:0] wl;                  // 視窗 line (wl[0] = 起點所在的 line)
  logic [NLW-1:0] rl;                        // 下一個要讀的視窗 line
  logic        f_ok;                         // 視窗已讀齊, 等移入位移器
  logic [WB*8-1:0] wsh;                      // 位移器: byte 0 = 目前 kw 的 j = 0
  logic [2:0]  g_left;                       // 位移器還要產生的 k 步數
  logic [SW-1:0] bs;                         // 產生中的 B 項內的 k 步
  logic        cv_rq, cv_gv, cv_mv, cv_push; // 視窗讀取請求 / 產生一步 / 移入位移器 / 產生的項完成
  logic [25:0] cv_ln;                        // 視窗讀取的 line
  logic [N-1:0][7:0] cv_vec;                 // 產生的 B 向量
  logic [25:0] b_ln;                         // B 讀取軌的 line
  logic [511:0] wr_d;                        // 本次寫回的 line
  // 輸出格式 (v6.3.19)
  localparam bit OFE = (N >= 8);             // 支援輸出格式轉換
  localparam logic [1:0] OFM = OFE ? 2'b11 : 2'b00;   // cmd_of 的遮罩 (N = 4: 一律 0)
  localparam int OLW = (N >= 8) ? $clog2(N * N / 32) : 1;
  logic [1:0]  of_cmd, of_pend, of_w;        // 輸入端 / 等待輸出 / 寫回器的輸出格式
  logic        ot_cmd, ot_pend, ot_w;        // 輸出版面
  logic [25:0] os_cmd, os_pend, os_w;        // FP8 輸出比例 line
  logic [N-1:0][7:0] so_a, so_b;             // FP8 輸出比例 (只在 W_SO 的 grant 拍更新)
  logic [OLW-1:0] o_ln;                      // W_OB: 目前寫出的輸出 line
  wire  o_w  = (of_w != 2'd0);               // 寫回器的 tile 要轉換輸出格式
  wire  o8_w = of_w[1], o8_pend = of_pend[1];
  wire  o_last = o8_w ? (o_ln == OLW'(N * N / 64 - 1)) : (o_ln == OLW'(N * N / 32 - 1));
  logic [15:0][15:0] ob_v;                   // 本 C line 16 個元素轉換後的值 (BF16, 或 FP8 在低位元組)
  logic [511:0] ob_line;                     // W_OB 寫出的 line

  // ---------------- npu_mma ----------------
  logic mma_start, mma_busy, mma_in_idle, mma_in_valid, mma_in_ready, mma_in_last, mma_out_valid, mma_out_ready;
  logic [N-1:0][7:0] a_vec, b_vec;
  logic [RW-1:0] mma_out_row;
  logic [N-1:0][31:0] mma_out_vec;

  assign mma_start     = ((fst == F_IDLE) && cmd_valid) || (fst == F_NXT);
  assign have          = (a_cnt != '0) && (b_cnt != '0);
  assign mma_in_valid  = (fst == F_RUN) && have;
  assign mma_in_last   = (k_left == 16'd1);
  assign a_vec         = buf_a[rptr][step * N * 8 +: N * 8];
  assign b_vec         = buf_b[rptr][step * N * 8 +: N * 8];
  assign mma_out_ready = (wst == W_OUT);

  wire nx = (fst == F_NXT);
  npu_mma #(.N(N)) u_mma (
    .clk(clk), .rst_n(rst_n), .test_en(test_en),
    .start(mma_start), .a_signed(nx ? sa_r : cmd_a_signed), .b_signed(nx ? sb_r : cmd_b_signed),
    .fp(nx ? fp_r : cmd_fp), .bf(nx ? bf_r : cmd_bf), .busy(mma_busy), .in_idle(mma_in_idle),
    .in_valid(mma_in_valid), .in_ready(mma_in_ready), .in_last(mma_in_last),
    .a_vec(a_vec), .b_vec(b_vec),
    .out_valid(mma_out_valid), .out_ready(mma_out_ready), .out_row(mma_out_row), .out_vec(mma_out_vec));

  // ---------------- L2 存取 ----------------
  assign cmd_ready = (fst == F_IDLE);
  assign busy      = (fst != F_IDLE) || pend || (wst != W_IDLE);
  assign done      = (wst == W_DONE);
  assign done_tag  = t_w;
  // 取線軌請求: 還有 line 要讀且該軌緩衝有空槽
  wire run = (fst == F_RUN);
  // scratchpad: tile 0 在 A 的 grant 拍寫入; tile 1 起有空槽 (含在途的一個) 就讀
  assign s_rq = run && a_spm && (fa != '0) && ((a_cnt + (PW+1)'(s_inf)) != (PW+1)'(PF));
  wire   s_we = a_gnt && u_spm && !a_spm;
  always_ff @(posedge clk) if (s_we) spm[s_idx] <= a_dat;
  // 埠 0: 寫回器的讀取 (累加) 優先, 但取線器已發出而未拿到 grant 的請求 (lk_f) 先完成。寫回器的請求自然保持:
  //   它在 W_RD 期間一直請求, 而它佔用埠時取線器沒有發出請求, lk_f 不會出現。
  logic        f_rq0;                        // 取線器在埠 0 的請求
  logic [25:0] f_ln0;
  wire         g0f = rd_gnt[0] && !w_sel;    // 埠 0 的 grant 屬於取線器
  assign w_rq  = (wst == W_RD) || (wst == W_SC) || (wst == W_SO);
  wire [25:0]  w_line = (wst == W_SC) ? s_w : (wst == W_SO) ? os_w : c_ptr;   // 寫回器讀取的 line
  assign w_sel = w_rq && !lk_f;
  assign w_gnt = rd_gnt[0] && w_sel;
  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) lk_f <= 1'b0;
    else        lk_f <= f_rq0 && !w_sel && !rd_gnt[0];
  if (RP == 2) begin : g_rp2
    // A 埠 (埠 0, 與寫回器的讀取共用) / B 埠 (埠 1) 各自獨立
    assign a_req = run && !a_spm && (fa != '0) && (a_cnt != (PW+1)'(PF));
    assign b_req = cv_r ? cv_rq : run && (fb != '0) && (b_cnt != (PW+1)'(PF));
    assign f_rq0 = a_req; assign f_ln0 = a_ptr;
    assign rd_req  = {b_req, w_sel || a_req};
    assign rd_line = {b_ln, w_sel ? w_line : a_ptr};
    assign a_gnt = g0f; assign b_gnt = rd_gnt[1];
    assign a_dat = rd_data[0]; assign b_dat = rd_data[1];
  end else begin : g_rp1
    // 單一埠: A、B 輪流 (f_b); 讀 B 時對應的 A 已在緩衝 (b_cnt < a_cnt <= PF), 不會溢位。
    // A 來自 scratchpad 時埠只讀 B (有空槽就讀)
    // 卷積: A 可讀且 (上次讀的是 A 以外 / B 不需讀) 時讀 A, 否則讀視窗; 未拿到 grant 的請求 (lk_f) 維持原選擇
    logic f_b;                               // 0: 下一次讀 A, 1: 下一次讀 B (卷積: 優先讀 B)
    logic sel_q;                             // 上一拍的選擇
    wire  a_rq1 = run && !a_spm && (fa != '0) && (a_cnt != (PW+1)'(PF));
    wire  sel_b = !cv_r ? (a_spm || f_b) : lk_f ? sel_q : (cv_rq && (f_b || !a_rq1));
    assign a_req = a_rq1 && (cv_r ? !sel_b : !f_b);
    assign b_req = cv_r ? (cv_rq && sel_b) : run && (fb != '0) && (a_spm ? (b_cnt != (PW+1)'(PF)) : f_b);
    assign f_rq0 = a_req || b_req; assign f_ln0 = sel_b ? b_ln : a_ptr;
    assign rd_req  = w_sel || f_rq0;
    assign rd_line = w_sel ? w_line : f_ln0;
    assign a_gnt = g0f && !sel_b; assign b_gnt = g0f && sel_b;
    assign a_dat = rd_data[0]; assign b_dat = rd_data[0];
    always_ff @(posedge clk or negedge rst_n)
      if (!rst_n) begin f_b <= 1'b0; sel_q <= 1'b0; end
      else begin
        sel_q <= sel_b;
        if (mma_start) f_b <= 1'b0;
        else if (g0f) f_b <= cv_r ? !sel_b : ~f_b;
      end
  end
  // ---------------- 卷積: 視窗讀取 + 位移器 ----------------
  localparam int WW = $clog2(WB + 1), EW = $clog2(63 + WB);
  wire [WW-1:0] cv_w = (s2_r ? WW'(2 * (N - 1)) : WW'(N - 1)) + WW'(kw_r);  // 視窗寬 W (byte)
  wire [EW-1:0] cv_e = EW'(xa[5:0]) + EW'(cv_w) - EW'(1);                  // 視窗最後一個 byte 相對於 wl[0] 的位置
  wire [NLW-1:0] cv_nl = cv_e[EW-1:6];                                     // 視窗 line 數 - 1
  assign cv_rq   = run && cv_r && (kf_left != '0) && !f_ok;
  assign cv_ln   = xa[31:6] + 26'(rl);
  assign b_ln    = cv_r ? cv_ln : b_ptr;
  assign cv_gv   = run && cv_r && (g_left != '0) && (b_cnt != (PW+1)'(PF));
  assign cv_mv   = run && f_ok && (g_left == '0 || (cv_gv && g_left == 3'd1));
  assign cv_push = cv_gv && (bs == SW'(SPL - 1) || kg_left == 16'd1);
  for (genvar j = 0; j < N; j++) begin : g_cvec
    assign cv_vec[j] = s2_r ? wsh[16 * j +: 8] : wsh[8 * j +: 8];
  end
  wire [NL*512-1:0] cv_sh = wl >> {xa[5:0], 3'b0};
  wire [20:0] cv_rs = s2_r ? {rp_r, 1'b0} : {1'b0, rp_r};                  // 一個輸出列的輸入列距 (S·rp)
  wire        cv_wrap = (17'(tx) + 17'd1 >= 17'(ntx_r));                  // 目前 tile 是輸出列的最後一個
  wire [31:0] cv_tb = cv_wrap ? rowb + 32'(cv_rs) : tb + (s2_r ? 32'(2 * N) : 32'(N));   // 下一個 tile 的起點
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      cv_r <= 1'b0; s2_r <= 1'b0; kh_r <= '0; kw_r <= '0; khc <= '0; rp_r <= '0; cp_r <= '0; ntx_r <= '0; tx <= '0;
      rowb <= '0; tb <= '0; cb <= '0; xa <= '0; kf_left <= '0; kg_left <= '0; wl <= '0; rl <= '0; f_ok <= 1'b0;
      wsh <= '0; g_left <= '0; bs <= '0;
    end else if (fst == F_IDLE && cmd_valid) begin
      cv_r <= cmd_cv; s2_r <= cmd_s2; kh_r <= cmd_kh; kw_r <= cmd_kw; rp_r <= cmd_rp; cp_r <= cmd_cp; ntx_r <= cmd_ntx;
      tx <= '0; rowb <= cmd_xb; tb <= cmd_xb; cb <= cmd_xb; xa <= cmd_xb; khc <= '0;
      kf_left <= cmd_k; kg_left <= cmd_k; rl <= '0; f_ok <= 1'b0; g_left <= '0; bs <= '0;
    end else if (fst == F_NXT) begin
      tx <= cv_wrap ? '0 : tx + 1'b1;
      if (cv_wrap) rowb <= rowb + 32'(cv_rs);
      tb <= cv_tb; cb <= cv_tb; xa <= cv_tb; khc <= '0;
      kf_left <= k_cmd; kg_left <= k_cmd; rl <= '0; f_ok <= 1'b0; g_left <= '0; bs <= '0;
    end else begin
      // 視窗讀取 (B 讀取軌的 grant)
      if (b_gnt && cv_r) begin
        wl[rl] <= b_dat;
        if (rl == cv_nl) begin rl <= '0; f_ok <= 1'b1; end else rl <= rl + 1'b1;
      end
      // 產生
      if (cv_gv) begin
        wsh <= wsh >> 8; g_left <= (kg_left == 16'd1) ? '0 : g_left - 1'b1; kg_left <= kg_left - 1'b1;
        bs <= cv_push ? '0 : bs + 1'b1;
      end
      // 移入位移器 (優先於產生的右移), 下一個視窗: kh + 1, 或下一個通道
      if (cv_mv) begin
        wsh <= cv_sh[WB*8-1:0]; f_ok <= 1'b0;
        g_left <= (kf_left < 16'(kw_r)) ? 3'(kf_left) : kw_r;
        kf_left <= (kf_left < 16'(kw_r)) ? '0 : kf_left - 16'(kw_r);
        if (khc + 1'b1 >= kh_r) begin khc <= '0; cb <= cb + 32'(cp_r); xa <= cb + 32'(cp_r); end
        else begin khc <= khc + 1'b1; xa <= xa + 32'(rp_r); end
      end
    end
  end

  // 輸出格式 ≠ 0: W_WR 只把轉換結果存進 ob (不寫 L2, 視同立即完成), W_OB 寫出
  assign wr_req    = (wst == W_WR && !o_w) || (wst == W_OB);
  wire   w_ack     = (wst == W_WR) && (o_w || wr_gnt);   // W_WR 的一個 line 完成
  assign wr_line   = c_ptr;
  // 累加: 逐 32 bit 相加 (模 2^32)
  logic [15:0][31:0] wr_sum;
  for (genvar e = 0; e < 16; e++) begin : g_sum
    assign wr_sum[e] = wr_d[32 * e +: 32] + o_line[32 * e +: 32];
  end
  // MX: lane e = C 的第 w_ln*16 + e 個元素 (列優先) → 列 i = idx / N, 欄 j = idx % N
  logic [15:0][31:0] wr_mx;
  for (genvar e = 0; e < 16; e++) begin : g_mx
    // 索引不另設 wire (低 4 bit 是每個 lane 的常數, 會成為無法翻轉的 toggle 點)
    wire [7:0]  ea = sc_a[RW'({w_ln, 4'(e)} >> RW)], eb = sc_b[RW'({w_ln, 4'(e)})];
    logic [31:0] fi, f, gs, g, y;
    fp_from_int u_cvt (.a(wr_d[32 * e +: 32]), .y(fi));
    assign f = p_w ? wr_d[32 * e +: 32] : fi;                  // 浮點命令: 已是 FP32 (0 / 正規數 / inf / NaN)
    // 乘 2^(ea + eb - 254): 指數相加, 範圍外 → ±inf / ±0; 0 / inf / NaN 不變
    wire signed [10:0] be = signed'(11'(f[30:23])) + signed'(11'(ea)) + signed'(11'(eb)) - 11'sd254;
    always_comb begin
      if (ea == 8'hFF || eb == 8'hFF)            gs = 32'h7FC0_0000;
      else if (f[30:23] == '0 || f[30:23] == '1) gs = f;
      else if (be > 11'sd254)                    gs = {f[31], 8'hFF, 23'd0};
      else if (be < 11'sd1)                      gs = {f[31], 31'd0};
      else                                       gs = {f[31], be[7:0], f[22:0]};
    end
    assign g = m_w ? gs : f;
    fp_add #(.E(8), .M(23)) u_add (.a(o_line[32 * e +: 32]), .b(g), .y(y));
    assign wr_mx[e] = x_w ? y : g;
    if (OFE) begin : g_of
      // 輸出格式轉換: BF16 (低 / 高位元組) 或 FP8 (只用 ob_lo)
      wire [7:0]  so = ot_w ? so_a[RW'({w_ln, 4'(e)} >> RW)] : so_b[RW'({w_ln, 4'(e)})];
      logic [15:0] h;
      logic [7:0]  q4, q5;
      fp_narrow #(.E(8), .MI(23), .MO(7)) u_bf (.a(g), .y(h));
      fp_small_enc #(.E(4), .M(3), .BIAS(7),  .KMAX(8),  .MAXC(7'h7E), .NANC(8'h7F)) u_e4 (.x(g), .scale(so), .y(q4));
      fp_small_enc #(.E(5), .M(2), .BIAS(15), .KMAX(15), .MAXC(7'h7B), .NANC(8'h7E)) u_e5 (.x(g), .scale(so), .y(q5));
      assign ob_v[e] = !o8_w ? h : {8'h00, of_w[0] ? q5 : q4};
    end
  end
  assign wr_data   = (wst == W_OB) ? ob_line : (m_w || p_w) ? wr_mx : x_w ? wr_sum : wr_d;
  if (OFE) begin : g_ob
    // ob: tile 的輸出影像 (2·N² byte, 依輸出版面排好; W_OB 依序取 line)。元素 (i, j) → (r, c) = 版面 A ? (j, i) : (i, j);
    //   BF16: 低位元組在 2rN + c, 高位元組在 2rN + N + c; FP8: rN + c。只在 W_WR 存入 (無 reset: 寫出前必已存滿)
    localparam int OBW = $clog2(2 * N * N);
    logic [2*N*N-1:0][7:0] ob;
    always_ff @(posedge clk)
      if (w_ack && o_w)
        for (int e = 0; e < 16; e++) begin
          logic [RW-1:0] i, j, r, c;
          {i, j} = {w_ln, 4'(e)};
          r = ot_w ? j : i; c = ot_w ? i : j;
          if (o8_w) ob[OBW'(r) * OBW'(N) + OBW'(c)] <= ob_v[e][7:0];
          else begin
            ob[OBW'(r) * OBW'(2 * N) + OBW'(c)]     <= ob_v[e][7:0];
            ob[OBW'(r) * OBW'(2 * N) + OBW'(N + c)] <= ob_v[e][15:8];
          end
        end
    assign ob_line = ob[64 * o_ln +: 64];
  end else begin : g_no_ob
    assign ob_v = '0;
    assign ob_line = '0;
    /* verilator lint_off UNUSEDSIGNAL */
    wire no_of = ^{ot_w, so_a, so_b, ob_v};  // N = 4: 不支援輸出格式, 這些暫存器不使用
    /* verilator lint_on UNUSEDSIGNAL */
  end

  // npu_mma 在輸入 RUN 時就緒, 除了最後一步要等前一個 tile 輸出完 (a_feed_ready)
  wire feed = mma_in_valid && mma_in_ready;
  wire feed_last = feed && mma_in_last;
  assign feeding = feed;
  wire pop  = feed && (step == SW'(SPL - 1) || mma_in_last);
  wire push = cv_r ? cv_push : b_gnt;        // 一項的 B 到齊 (RP = 1 時即完成一項; 卷積: 產生完一項)
  wire out_fire = mma_out_valid && mma_out_ready;
  // 寫回器取得下一個 tile: 有等待輸出的 tile 且寫回器閒置或本拍完成握手
  // v6.3.18: 或非最後 tile 的最後一個 line 寫完 (t_end; 直接接著寫下一個 tile, 不經 W_IDLE)
  logic w_fin;                               // 本拍寫的是 tile 的最後一個 line
  //   輸出格式 ≠ 0 時 tile 的最後一個 line 在 W_OB 寫出
  wire t_end = !f_w && ((w_ack && w_fin && !o_w) || (wst == W_OB && wr_gnt && o_last));
  wire take = pend && (wst == W_IDLE || (wst == W_DONE && done_ready) || t_end);

  // C line 組裝: 每列寫入 line 中的位置; 湊滿 RPL 列後寫回
  wst_t o_nxt;                               // W_OUT 輸出握手後的狀態 (湊滿一個 C line: 累加先讀舊值, 否則寫回)
  wst_t w_nxt;                               // W_WR 拿到 grant 後的狀態
  wst_t w_end;                               // tile 的最後一個 line 寫完: 命令的最後一個 tile → 完成, 否則下一個 tile 或閒置
  wst_t w_st0;                               // 寫回器取得 tile 後的第一個狀態: MX 先讀比例, FP8 輸出先讀輸出比例
  assign w_st0 = m_pend ? W_SC : o8_pend ? W_SO : W_OUT;
  // W_WR 結束 tile 時 (輸出格式 = 0): 等待輸出的 tile 若不是命令的最後一個之後的 tile, 就是同一命令的下一個 tile (格式相同),
  // 不會需要讀 FP8 輸出比例 → 不經 W_SO (SVA a_of_same); W_OB 結束 tile 時用 w_end_o
  wst_t w_end_o;
  assign w_end   = f_w ? W_DONE : !pend ? W_IDLE : m_pend ? W_SC : W_OUT;
  assign w_end_o = f_w ? W_DONE : !pend ? W_IDLE : w_st0;
  if (CPR > 1) begin : g_cw
    // N = 32: 一列 C = 2 個 line; 前半存在 c_line, 後半存在 c_hi, 依序寫回 (c_hi 只有此組態才有)
    logic [511:0] c_hi;
    logic         c_half;                    // 0: 寫前半, 1: 寫後半
    // mma_out_vec 是 [N-1:0][31:0] 二維 packed: 索引選的是元素 (每個 32 bit), 不是位元
    assign c_line_n = mma_out_vec[N/2-1:0];
    assign o_nxt    = x_w ? W_RD : W_WR;
    // 前半寫完: 寫後半 (累加時先讀後半的舊值); 後半寫完: 下一列或完成
    assign w_nxt    = c_half ? (lr ? w_end : W_OUT) : (x_w ? W_RD : W_WR);
    assign w_fin    = c_half && lr;
    assign wr_d     = c_half ? c_hi : c_line;
    always_ff @(posedge clk or negedge rst_n)
      if (!rst_n) begin c_hi <= '0; c_half <= 1'b0; end
      else if (out_fire) begin c_hi <= mma_out_vec[N-1:N/2]; c_half <= 1'b0; end   // 只在輸出拍更新
      else if (w_ack) c_half <= ~c_half;
  end else if (RPL == 1) begin : g_c1
    assign c_line_n = mma_out_vec;
    assign o_nxt    = x_w ? W_RD : W_WR;
    assign w_nxt    = lr ? w_end : W_OUT;
    assign w_fin    = lr;
    assign wr_d     = c_line;
  end else begin : g_cn
    localparam int CW = $clog2(RPL);
    wire [CW-1:0] slot = mma_out_row[CW-1:0];
    always_comb begin
      c_line_n = c_line;
      c_line_n[slot * N * 32 +: N * 32] = mma_out_vec;
    end
    assign o_nxt   = (slot != CW'(RPL - 1)) ? W_OUT : x_w ? W_RD : W_WR;
    assign w_nxt    = lr ? w_end : W_OUT;
    assign w_fin    = lr;
    assign wr_d     = c_line;
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      fst <= F_IDLE; wst <= W_IDLE; a_ptr <= '0; b_ptr <= '0; c_ptr <= '0; k_left <= '0; fa <= '0; fb <= '0;
      step <= '0; buf_a <= '0; buf_b <= '0; wa <= '0; wb <= '0; rptr <= '0; a_cnt <= '0; b_cnt <= '0;
      c_line <= '0; c_cmd <= '0; c_pend <= '0; t_cmd <= '0; t_pend <= '0; t_w <= '0; pend <= 1'b0; lr <= 1'b0;
      x_cmd <= 1'b0; x_pend <= 1'b0; x_w <= 1'b0; o_line <= '0; p_cmd <= 1'b0; p_pend <= 1'b0; p_w <= 1'b0;
      m_cmd <= 1'b0; m_pend <= 1'b0; m_w <= 1'b0; s_cmd <= '0; s_pend <= '0; s_w <= '0; sc_a <= '0; sc_b <= '0; w_ln <= '0;
      f_pend <= 1'b0; f_w <= 1'b0; t_left <= '0; a_base <= '0; b_base <= '0; bts <= '0; cts <= '0; k_cmd <= '0;
      sa_r <= 1'b0; sb_r <= 1'b0; fp_r <= 1'b0; bf_r <= 1'b0; u_spm <= 1'b0; a_spm <= 1'b0; s_idx <= '0; s_inf <= 1'b0; s_q <= '0;
      of_cmd <= '0; of_pend <= '0; of_w <= '0; ot_cmd <= 1'b0; ot_pend <= 1'b0; ot_w <= 1'b0; os_cmd <= '0; os_pend <= '0; os_w <= '0;
      so_a <= '0; so_b <= '0; o_ln <= '0;
    end else begin
      // 取線器 (緩衝只在 grant 拍寫入)
      if (a_gnt) begin buf_a[wa] <= a_dat; wa <= wa + 1'b1; a_ptr <= a_ptr + 1'b1; fa <= fa - 1'b1; end
      if (s_inf) begin buf_a[wa] <= s_q; wa <= wa + 1'b1; end                    // scratchpad 讀出的 A line 進緩衝
      if (s_rq) begin s_q <= spm[s_idx]; fa <= fa - 1'b1; end
      if (a_gnt || s_rq) s_idx <= s_idx + 1'b1;
      s_inf <= s_rq;
      if (b_gnt && !cv_r) begin buf_b[wb] <= b_dat; wb <= wb + 1'b1; b_ptr <= b_ptr + 1'b1; fb <= fb - 1'b1; end
      if (cv_gv) buf_b[wb][bs * N * 8 +: N * 8] <= cv_vec;                     // 卷積: 寫進空槽 wb 的第 bs 步
      if (cv_push) wb <= wb + 1'b1;
      // 餵入器
      if (feed) begin
        k_left <= k_left - 1'b1;
        step   <= pop ? '0 : step + 1'b1;
      end
      if (pop) rptr <= rptr + 1'b1;
      a_cnt <= a_cnt + (PW+1)'(a_gnt || s_inf) - (PW+1)'(pop);
      b_cnt <= b_cnt + (PW+1)'(push) - (PW+1)'(pop);
      // 輸入端
      unique case (fst)
        F_IDLE: if (cmd_valid) begin
          a_ptr <= cmd_a_line; b_ptr <= cmd_b_line; c_cmd <= cmd_c_line; t_cmd <= cmd_tag;
          x_cmd <= cmd_acc && ((cmd_of & OFM) == 2'd0);                   // 輸出格式 ≠ 0: 忽略累加
          of_cmd <= cmd_of & OFM; ot_cmd <= cmd_ot; os_cmd <= cmd_os_line;
          m_cmd <= cmd_mx; s_cmd <= cmd_s_line; p_cmd <= cmd_fp;
          k_left <= cmd_k; fa <= FW'((32'(cmd_k) + SPL - 1) / SPL); fb <= FW'((32'(cmd_k) + SPL - 1) / SPL);
          step <= '0; wa <= '0; wb <= '0; rptr <= '0; a_cnt <= '0; b_cnt <= '0;
          t_left <= (cmd_nt == '0) ? '0 : cmd_nt - 1'b1;
          a_base <= cmd_a_line; b_base <= cmd_b_line; bts <= cmd_b_ts; cts <= cmd_c_ts; k_cmd <= cmd_k;
          sa_r <= cmd_a_signed; sb_r <= cmd_b_signed; fp_r <= cmd_fp; bf_r <= cmd_bf;
          u_spm <= cmd_spm && ((32'(cmd_k) + SPL - 1) / SPL <= SPM_L); a_spm <= 1'b0; s_idx <= '0;
          fst <= F_RUN;
        end
        F_RUN: if (feed_last) fst <= (t_left != '0) ? F_NXT : F_IDLE;
        // 下一個 tile: A 重讀 (或改從 scratchpad), B / C 前進一個 tile 位移
        F_NXT: begin
          a_ptr <= a_base; b_ptr <= b_base + bts; b_base <= b_base + bts; c_cmd <= c_cmd + cts;
          k_left <= k_cmd; fa <= FW'((32'(k_cmd) + SPL - 1) / SPL); fb <= FW'((32'(k_cmd) + SPL - 1) / SPL);
          step <= '0; wa <= '0; wb <= '0; rptr <= '0; a_cnt <= '0; b_cnt <= '0;
          t_left <= t_left - 1'b1; a_spm <= u_spm; s_idx <= '0;
          fst <= F_RUN;
        end
      endcase                                // 2'd3 不使用
      // 等待輸出: 最後一步餵入時移入 (此時 npu_mma 輸出端閒置 → 前一個 tile 已被寫回器取走, pend = 0)
      if (feed_last) begin c_pend <= c_cmd; t_pend <= t_cmd; x_pend <= x_cmd; m_pend <= m_cmd; p_pend <= p_cmd; s_pend <= s_cmd; f_pend <= (t_left == '0); pend <= 1'b1;
                       of_pend <= of_cmd; ot_pend <= ot_cmd; os_pend <= os_cmd; end
      else if (take) pend <= 1'b0;
      // 寫回器
      // 取下一個 tile 只發生在 W_IDLE / W_DONE (wst 轉移寫在各自的 case 項, 狀態機的弧與實際可達的轉移一致)
      if (take) begin c_ptr <= c_pend; t_w <= t_pend; x_w <= x_pend; m_w <= m_pend; p_w <= p_pend; s_w <= s_pend; f_w <= f_pend; w_ln <= '0;
                  of_w <= of_pend; ot_w <= ot_pend; os_w <= os_pend; end
      unique case (wst)
        W_IDLE: if (take) wst <= w_st0;
        W_SC: if (w_gnt) begin
          for (int i = 0; i < N; i++) begin sc_a[i] <= rd_data[0][8 * i +: 8]; sc_b[i] <= rd_data[0][256 + 8 * i +: 8]; end
          wst <= o8_w ? W_SO : W_OUT;
        end
        W_SO: if (w_gnt) begin
          for (int i = 0; i < N; i++) begin so_a[i] <= rd_data[0][8 * i +: 8]; so_b[i] <= rd_data[0][256 + 8 * i +: 8]; end
          wst <= W_OUT;
        end
        W_OUT: if (out_fire) begin
          c_line <= c_line_n; lr <= (mma_out_row == RW'(N - 1));
          wst <= o_nxt;
        end
        W_RD: if (w_gnt) begin o_line <= rd_data[0]; wst <= W_WR; end
        W_WR: if (w_ack) begin
          if (!t_end) w_ln <= w_ln + 1'b1;                                      // t_end: take 已載入下一個 tile 的 C
          if (!t_end && !o_w) c_ptr <= c_ptr + 1'b1;                          // 輸出格式 ≠ 0: C line 位址留給 W_OB
          wst <= (o_w && w_fin) ? W_OB : w_nxt;
        end
        W_OB: if (wr_gnt) begin
          o_ln <= o_last ? '0 : o_ln + 1'b1;
          if (!t_end) c_ptr <= c_ptr + 1'b1;
          if (o_last) wst <= w_end_o;
        end
        W_DONE: if (take) wst <= w_st0; else if (done_ready) wst <= W_IDLE;
      endcase
    end
  end
endmodule : npu_gemm_cu
