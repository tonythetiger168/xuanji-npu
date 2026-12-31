// SPDX-License-Identifier: Apache-2.0
//=============================================================================
// npu_gemm_cu — constrained-random TB
//   L2 行為模型 (64 B line, 組合式讀取) + 隨機 rd_gnt / wr_gnt 延遲 (模擬與其他 L2 使用者的仲裁);
//   每個命令隨機 K (含 >= 32768 的長命令, 累加器模 2^32 環繞)、有號性、A / B / C line 位址 (互不重疊;
//   高位元隨機 — 模型只解碼低 15 bit), 以整數 GEMM 參考模型比對寫回的 C, 並檢查 C 區以外沒有被寫。
//   命令之間隨機間隔, 偶爾在運算中途 reset。v6.3.14: 約 1/3 的命令為累加 (C += A × B, 舊的 C = 隨機背景值)。
//   v6.3.15: 約 1/3 的命令為 MX (FP32 C, E8M0 比例 line; 參考函式 dv/npu/npu_mx_ref.svh): 比例多在 2^±27 內,
//   偶爾極端值 (溢位 / FTZ) 與 0xFF (NaN); 累加時舊的 C 多為與結果量級相近的 FP32, 偶爾任意位元 (NaN / inf / 次正規)。
//   v6.3.16: 約 1/3 的命令為浮點 (FP8 E4M3 / E5M2 混合, 或 BF16 byte-planar; 參考 dv/npu/npu_fp_ref.svh), 可與 MX / 累加並用。
//   v6.3.12 命令重疊: 命令一受理就準備下一個 (CU 最多同時持有 3 個), 每個命令放在獨立的 slot 區域;
//   done_ready 隨機回壓; 完成依受理順序並以 tag 比對。長命令 (K >= 32768) 用整個記憶體, 串行執行。
//   v6.3.18 多 tile + scratchpad: 約 1/3 的命令 nt = 2..NTM (B / C 的 tile 位移隨機, 含 bts = 0 與 B tile 互相重疊), 其中約一半
//   spm = 1; 串行的多 tile 命令含 K = 2048 / 2049 與 > 2048 (A 超過 scratchpad 容量, 退回每 tile 讀 L2)。參考值逐 tile 從記憶體讀
//   A / B 計算; 寫回位址須落在某個 tile 的 C 區。
//   v6.3.18 卷積 (cv = 1): 約 1/5 的命令。隨機 Kh / Kw (1..7)、S (1 / 2)、Cin、nt、ntx、列距 / 通道距 (含 < 64 與非 64 的倍數) 與
//   特徵圖的 byte 起點 (視窗跨 1 / 2 / 3 個 line), 偶爾 K 不是 Kh·Kw 的倍數 (最後一個視窗只用前段); 參考值為直接卷積
//   (逐 k 從記憶體的特徵圖取 B[k][j]), 可與 spm / acc / mx / fp 並用。
//   v6.3.19 輸出格式 (N >= 8): 約 1/3 的命令 of = 1..3 (BF16 planar / FP8 E4M3 / E5M2), 版面 ot 隨機; 參考 = 本來的 FP32 結果
//   (整數非 MX 先 INT32 → FP32) 轉換後依版面排列 (BF16: 直接 RNE; FP8: 以實數找最近的碼, RNE, 飽和)。FP8 的輸出比例多依
//   每列 / 每欄的最大值選 (落在可表示範圍), 偶爾隨機 / 0xFF。of ≠ 0 時 cmd_acc 隨機但參考不累加 (CU 忽略); N = 4 時 cmd_of 隨機 (忽略)。
// plusargs: +seed=N  +cmds=N (預設 200)
//=============================================================================
`include "npu_fp_ref.svh"
`include "npu_of_ref.svh"
module npu_gemm_cu_tb #(parameter int N = 8);
  localparam int RP = (N == 32) ? 2 : 1;         // CU 讀取埠數 (與 npu_gemm_cu 相同公式)
  localparam int KMAX = 65535;
  localparam int AMAX = (KMAX * N + 63) / 64;    // A / B 各最多佔的 line 數 (N=16: 16384, N=32: 32768)
  localparam int LW = (N == 32) ? 17 : 16, LINES = 1 << LW;   // 模型只解碼低 LW bit
  localparam int CL = (4 * N * N + 63) / 64;     // C 佔的 line 數
  localparam int RS = (N == 32) ? 43600 : 21800; // 每塊區域的 line 數 (>= AMAX + 2, 三塊 <= LINES)
  logic clk = 1'b0, rst_n = 1'b0, test_en = 1'b0;
  logic cmd_valid = 1'b0, cmd_ready, done, feeding, busy;
  logic done_ready = 1'b1;
  logic [7:0] cmd_tag = '0, done_tag;
  logic [25:0] cmd_a_line = '0, cmd_b_line = '0, cmd_c_line = '0;
  logic [15:0] cmd_k = 16'd1;
  logic cmd_a_signed = 1'b0, cmd_b_signed = 1'b0, cmd_acc = 1'b0, cmd_mx = 1'b0, cmd_fp = 1'b0, cmd_bf = 1'b0;
  logic [25:0] cmd_s_line = '0;
  logic [15:0] cmd_nt = '0;
  logic [25:0] cmd_b_ts = '0, cmd_c_ts = '0;
  logic cmd_spm = 1'b0;
  logic cmd_cv = 1'b0, cmd_s2 = 1'b0;
  logic [31:0] cmd_xb = '0;
  logic [19:0] cmd_rp = '0;
  logic [23:0] cmd_cp = '0;
  logic [2:0]  cmd_kh = 3'd1, cmd_kw = 3'd1;
  logic [15:0] cmd_ntx = '0;
  logic [1:0]  cmd_of = '0;
  logic        cmd_ot = 1'b0;
  logic [25:0] cmd_os_line = '0;
  localparam int NTM = 6;                        // 多 tile 命令的 tile 數上限
  localparam int SPM_L = 32 * N;                 // DUT 的 scratchpad line 數 (預設值)
  logic [RP-1:0] rd_req, rd_gnt;
  logic wr_req, wr_gnt;
  logic [RP-1:0][25:0] rd_line;
  logic [25:0] wr_line;
  logic [RP-1:0][511:0] rd_data;
  logic [511:0] wr_data;
  always #5 clk = ~clk;

  npu_gemm_cu #(.N(N)) dut (.*);

  // ---------------- L2 模型 ----------------
  logic [511:0] mem [LINES];
  int gnt_pct = 100;                           // 每拍給 grant 的機率 (%)
  logic [RP-1:0] rg;                           // 每個讀取埠各自隨機 grant
  logic wg;
  // 定向段 (dir_lk, 命令 DIR0 .. DIR0+DIRN-1; 命令 2 是 scratchpad 溢出的定向命令): 埠 0 先不給取線器 grant, 等寫回器進入讀取狀態 (W_RD / W_SC / W_SO) 且 lk_f
  // (取線器的請求先佔埠 0) 時才給: 這拍的 rd_gnt[0] 屬於取線器, 寫回器必須留在原狀態 (a_w_rd_gnt)。最多扣 300 拍。
  localparam int DIRN = 24, DIR0 = 3;
  bit dir_lk = 1'b0;
  int dmode = -1;                              // 定向段命令種類: 0 = MX (W_SC), 1 = 累加 (W_RD), 2 = FP8 輸出 (W_SO, N >= 8)
  int unsigned d_hold = 0, n_lkg[8] = '{default: 0};
  wire w_rds = (dut.wst == 3'd4) || (dut.wst == 3'd5) || (dut.wst == 3'd6);   // W_RD / W_SC / W_SO
  always @(negedge clk) begin
    for (int p = 0; p < RP; p++) rg[p] = ($urandom_range(99, 0) < gnt_pct);
    wg = ($urandom_range(99, 0) < gnt_pct);
    if (dir_lk) begin
      if (dut.lk_f && w_rds) begin rg[0] = 1'b1; d_hold = 0; end
      else if (dut.f_rq0 && !w_rds && (dut.pend || dut.wst == 3'd1) && d_hold < 300) begin rg[0] = 1'b0; d_hold++; end   // 寫回器即將進入讀取狀態: 有等待的 tile 或正在收集輸出 (W_OUT)
      else begin rg[0] = 1'b1; d_hold = 0; end
    end
  end
  always @(posedge clk) if (rst_n && dir_lk && dut.lk_f && w_rds && rd_gnt[0]) n_lkg[dut.wst]++;
  assign rd_gnt  = rd_req & rg;
  assign wr_gnt  = wr_req && wg;
  for (genvar p = 0; p < RP; p++) begin : g_rd
    assign rd_data[p] = mem[rd_line[p][LW-1:0]];
  end
  always @(posedge clk) if (rst_n && wr_gnt) mem[wr_line[LW-1:0]] <= wr_data;

  // ---------------- 參考模型與檢查 ----------------
  localparam int SL = 1024;                    // 重疊命令的 slot 大小 (line): A / B 各 <= KO*N/64 + 1, C = CL
  localparam int KO = 600;                     // 重疊命令的 K 上限
  localparam int NSLOT = 8;                    // slot 輪用 (在途命令最多 3 + 1 個 < NSLOT)
  typedef struct {
    logic [25:0] a, b, c, s;                   // s: MX 比例 line
    int          k;
    bit          sa, sb, acc, mx, fp, bf, serial, whole;   // whole: 用整個記憶體 (長命令); fp / bf: 浮點格式
    logic [7:0]  tag;
    int          nt;                           // v6.3.18: tile 數 (>= 1; 送出時 1 隨機送 0 或 1)
    logic [25:0] bts, cts;
    bit          spm;
    bit          cv, s2;                       // v6.3.18: 卷積
    logic [31:0] xb;
    logic [19:0] rp;
    logic [23:0] cp;
    int          kh, kw, ntx;
    logic [31:0] C [NTM][N][N];
    int          of, of_drv;                   // v6.3.19: 輸出格式 (有效值; N = 4 時為 0) / 送到埠上的值
    bit          ot, acc_drv;                  // 輸出版面 / 送到埠上的 cmd_acc
    logic [25:0] os;                           // FP8 輸出比例 line
    logic [7:0]  O [NTM][2*N*N];               // 輸出格式 ≠ 0 的預期位元組
  } rec_t;
  rec_t q [$];                                 // 已受理、尚未完成握手 (依受理順序)
  rec_t cur;                                   // 正在送出的命令
  bit f_spm = 0;                                 // 定向命令: 強制 spm = 1
  int unsigned n_fp = 0, n_bf = 0, n_mt = 0, n_spm = 0, n_fb = 0, n_bovl = 0, n_cv = 0, n_cv_s2 = 0, n_cv_tr = 0;
  int unsigned n_win[3] = '{0, 0, 0};
  int unsigned n_of[4] = '{0, 0, 0, 0}, n_ot = 0, n_osat = 0, n_onan = 0, n_osub = 0;   // 輸出格式統計                // 卷積視窗跨 1 / 2 / 3 個 line 的次數 (參考模型統計)
  int unsigned seed, ncmds, n_ok = 0, n_rst = 0, n_err = 0, n_ovl = 0, n_three = 0, n_dwait = 0;
  logic [7:0] A[N][KMAX], B[KMAX][N];

  function automatic int ur(int lo, int hi); return lo + int'($urandom_range(hi - lo, 0)); endfunction
  function automatic logic [7:0] pick(int mode);
    case (mode)
      1: case (ur(0, 4)) 0: return 8'h00; 1: return 8'h7F; 2: return 8'h80; 3: return 8'hFF; default: return 8'($urandom()); endcase
      2: return (ur(0, 5) == 0) ? 8'($urandom()) : 8'h00;
      3: return (ur(0, 3) != 0) ? 8'h00 : (ur(0, 1) == 0) ? 8'h01 : 8'hFF;   // 稀疏 0 / ±1: 部分和常為 ±1 (MX 轉換的指數 127)
      4: return (ur(0, 7) != 0) ? 8'hFF : 8'($urandom());   // 接近最大的無號值: 中長 K 時部分和 > 2^23 (FP32 尾數最低位有效)
      default: return 8'($urandom());
    endcase
  endfunction
  function automatic void put8(int unsigned line, int unsigned off, logic [7:0] v);   // off: line 起算的 byte 偏移
    mem[(line + off / 64) % LINES][(off % 64) * 8 +: 8] = v;
  endfunction
  function automatic logic [7:0] get8(int unsigned line, int unsigned off);
    return mem[(line + off / 64) % LINES][(off % 64) * 8 +: 8];
  endfunction
  function automatic logic [31:0] get32(int unsigned line, int unsigned off);
    return mem[(line + off / 64) % LINES][(off % 64) * 8 +: 32];
  endfunction
  function automatic logic [7:0] pick_sc();                                 // E8M0 比例
    case (ur(0, 15))
      0: return 8'(ur(0, 30));
      1: return 8'(ur(225, 254));
      2: return (ur(0, 3) == 0) ? 8'hFF : 8'(ur(0, 254));
      default: return 8'(ur(100, 154));
    endcase
  endfunction
  function automatic logic [31:0] pick_old();                               // 累加的舊 C (FP32)
    return (ur(0, 3) == 0) ? $urandom() : {1'($urandom()), 8'(ur(110, 175)), 23'($urandom())};
  endfunction

  // 準備一個命令: 寫入 A / B、背景垃圾, 算出參考 C。serial: 長命令, 用整個記憶體的三塊區域;
  // 否則放在 slot 區域 (A / B / C 在 slot 內的順序隨機)
  function automatic void make_cmd(int k, bit serial, int slot, int unsigned t, bit mt);
    int mode = ur(0, 4), fmode = ur(0, 2);
    int al;                                    // A / B 各佔的 line 數
    bit mem_ref;                               // 參考值從記憶體讀 (B tile 互相重疊時陣列不再代表記憶體)
    int perm = ur(0, 5);
    int ra = (perm < 2) ? 0 : (perm < 4) ? 1 : 2;
    int rb = (ra + 1 + perm % 2) % 3, rc = 3 - ra - rb;
    int base[3];
    longint s;
    logic [7:0] av[], bv[];
    // 多 tile: tile 數與位移; 放不下時減少 tile 數或 K
    cur.nt = 1; cur.bts = 26'($urandom()); cur.cts = 26'($urandom()); cur.spm = 1'($urandom());
    cur.cv = 0; cur.s2 = 1'($urandom()); cur.xb = $urandom(); cur.rp = 20'($urandom()); cur.cp = 24'($urandom());
    cur.kh = ur(1, 7); cur.kw = ur(1, 7); cur.ntx = ur(0, 65535);
    if (mt) begin
      int room, need;
      cur.nt = ur(2, NTM);
      room = serial ? RS - 2 : SL - 2;
      if (!serial) begin
        // slot: A | B tiles | C tiles | 比例 line
        while (1) begin
          al = (k * N + 63) / 64;
          need = al + cur.nt * (al + 3) + cur.nt * (CL + 2);
          if (need <= room) break;
          if (cur.nt > 2) cur.nt--; else k = (k > 1) ? k / 2 : 1;
        end
      end
      al = (k * N + 63) / 64;
      case (ur(0, 7))
        0: cur.bts = '0;                                         // 所有 tile 同一個 B
        1: cur.bts = (al > 1) ? 26'(ur(1, al - 1)) : 26'(al);    // B tile 互相重疊
        default: cur.bts = 26'(al + ur(0, 3));
      endcase
      cur.cts = 26'(CL + ur(0, 2));
      cur.spm = (k >= SPM_L * (64 / N) - 64) ? (ur(0, 3) != 0) : (ur(0, 1) == 0);   // 容量邊界附近多用 scratchpad
      if (f_spm) cur.spm = 1'b1;
    end
    al = (k * N + 63) / 64;
    mem_ref = mt && (cur.bts < 26'(al));
    if (mt && !serial) begin
      cur.a = {(26-LW)'($urandom()), LW'(slot * SL)};
      cur.b = {(26-LW)'($urandom()), LW'(slot * SL + al + 1)};
      cur.c = {(26-LW)'($urandom()), LW'(slot * SL + al + 1 + cur.nt * (al + 3))};
      cur.s = {(26-LW)'($urandom()), LW'(slot * SL + SL - 1)};
      cur.os = {(26-LW)'($urandom()), LW'(slot * SL + SL - 2)};
    end else if (serial) begin
      for (int r = 0; r < 3; r++) base[r] = RS * r;
      cur.a = {(26-LW)'($urandom()), LW'(ur(base[ra], base[ra] + RS - 2 - al))};
      cur.b = {(26-LW)'($urandom()), LW'(ur(base[rb], base[rb] + RS - 2 - al - (cur.nt - 1) * int'(cur.bts)))};
      cur.c = {(26-LW)'($urandom()), LW'(ur(base[rc], base[rc] + RS - 2 - CL - (cur.nt - 1) * int'(cur.cts)))};
      cur.s = {(26-LW)'($urandom()), LW'(base[rc] + RS - 1)};
      cur.os = {(26-LW)'($urandom()), LW'(base[rc] + RS - 2)};
    end else begin
      // slot 內: A / B 各 (SL - CL) / 2 line (先後隨機), C 在最後 CL line
      bit sw = 1'($urandom());
      cur.a = {(26-LW)'($urandom()), LW'(slot * SL + (sw ? (SL - CL) / 2 : 0))};
      cur.b = {(26-LW)'($urandom()), LW'(slot * SL + (sw ? 0 : (SL - CL) / 2))};
      cur.c = {(26-LW)'($urandom()), LW'(slot * SL + SL - CL)};
      cur.s = {(26-LW)'($urandom()), LW'(slot * SL + SL - CL - 1)};
      cur.os = {(26-LW)'($urandom()), LW'(slot * SL + SL - CL - 2)};
    end
    cur.k = k; cur.sa = 1'($urandom()); cur.sb = 1'($urandom()); cur.acc = (ur(0, 2) == 0); cur.mx = (ur(0, 1) == 0); cur.fp = (ur(0, 2) == 0); cur.bf = (ur(0, 1) == 0);   // bf 在整數命令也隨機 (應被忽略)
    if (cur.fp && k > KO) fmode = 0;                                  // 長命令: 有限值 (少 NaN / inf)
    cur.of_drv = (ur(0, 2) == 0) ? ur(1, 3) : 0; cur.of = (N >= 8) ? cur.of_drv : 0; cur.ot = 1'($urandom());
    cur.acc_drv = cur.acc; if (cur.of != 0) cur.acc = 0;                // 輸出格式 ≠ 0: CU 忽略累加
    if (dmode >= 0) begin                                             // 定向段: 指定命令種類
      cur.mx = (dmode == 0); cur.acc = (dmode == 1); cur.of_drv = (dmode == 2) ? 2 : 0; cur.of = (N >= 8) ? cur.of_drv : 0; cur.acc_drv = cur.acc;
    end
    cur.serial = serial; cur.whole = serial; cur.tag = 8'(t);
    for (int l = 0; l < al + 1; l++) begin mem[(cur.a[LW-1:0] + l) % LINES] = {16{$urandom()}}; mem[(cur.b[LW-1:0] + l) % LINES] = {16{$urandom()}}; end
    for (int tt = 0; tt < cur.nt; tt++) for (int l = 0; l < CL; l++) mem[(cur.c[LW-1:0] + tt * cur.cts + l) % LINES] = {16{$urandom()}};
    mem[cur.s[LW-1:0]] = {16{$urandom()}};
    if (cur.mx) begin
      for (int i = 0; i < N; i++) begin put8(cur.s[LW-1:0], i, pick_sc()); put8(cur.s[LW-1:0], 32 + i, pick_sc()); end
    end
    if ((cur.mx || cur.fp) && cur.acc)
      for (int tt = 0; tt < cur.nt; tt++)
        for (int e = 0; e < N * N; e++) mem[(cur.c[LW-1:0] + tt * cur.cts + e / 16) % LINES][(e % 16) * 32 +: 32] = pick_old();
    for (int kk = 0; kk < k; kk++) for (int i = 0; i < N; i++) begin
      if (!cur.fp) begin A[i][kk] = pick(mode); B[kk][i] = pick(mode); end
      else if (!cur.bf) begin A[i][kk] = fpr_pick8(cur.sa, fmode); B[kk][i] = fpr_pick8(cur.sb, fmode); end
      else if (kk % 2 == 0) begin                                       // BF16: 第 kk / kk+1 步 = 元素的低 / 高位元組
        {A[i][(kk + 1) % KMAX], A[i][kk]} = fpr_pick16(fmode); {B[(kk + 1) % KMAX][i], B[kk][i]} = fpr_pick16(fmode);
      end
    end
    for (int kk = 0; kk < k; kk++) for (int i = 0; i < N; i++) begin
      put8(cur.a[LW-1:0], kk * N + i, A[i][kk]); put8(cur.b[LW-1:0], kk * N + i, B[kk][i]);
    end
    // 其他 tile 的 B (bts = 0 時共用 tile 0 的 B)
    if (cur.bts != '0)
      for (int tt = 1; tt < cur.nt; tt++) begin
        int unsigned bl = cur.b[LW-1:0] + tt * cur.bts;
        for (int l = 0; l < al + 1; l++) if (!mem_ref || l >= al) mem[(bl + l) % LINES] = {16{$urandom()}};
        for (int kk = 0; kk < k; kk++) for (int i = 0; i < N; i++) begin
          if (!cur.fp) put8(bl, kk * N + i, pick(mode));
          else if (!cur.bf) put8(bl, kk * N + i, fpr_pick8(cur.sb, fmode));
          else if (kk % 2 == 0) begin
            logic [15:0] v = fpr_pick16(fmode);
            put8(bl, kk * N + i, v[7:0]); if (kk + 1 < k) put8(bl, (kk + 1) * N + i, v[15:8]);
          end
        end
      end
    av = new[k]; bv = new[k];
    if (cur.mx && ur(0, 3) == 0) for (int i = 0; i < N; i++) begin   // 邊界: 對角元素 C[i][i] 縮放後的指數落在溢位 / 下溢邊界
      logic [7:0] ea, eb;
      logic [31:0] p;
      for (int kk = 0; kk < k; kk++) begin av[kk] = A[i][kk]; bv[kk] = B[kk][i]; end
      p = fpr_dot(k, av, bv, cur.sa, cur.sb, cur.fp, cur.bf);
      if (cur.fp ? mx_edge_sc_f(p, (ur(0, 1) == 0) ? ur(-1, 2) : ur(253, 256), ea, eb)
                 : mx_edge_sc(p, (ur(0, 1) == 0) ? ur(-1, 2) : ur(253, 256), ea, eb)) begin
        put8(cur.s[LW-1:0], i, ea); put8(cur.s[LW-1:0], 32 + i, eb);
      end
    end
    for (int tt = 0; tt < cur.nt; tt++)
      for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) begin
        int unsigned bl = cur.b[LW-1:0] + tt * cur.bts, cl = cur.c[LW-1:0] + tt * cur.cts;
        if (tt == 0 && !mem_ref) for (int kk = 0; kk < k; kk++) begin av[kk] = A[i][kk]; bv[kk] = B[kk][j]; end
        else for (int kk = 0; kk < k; kk++) begin av[kk] = get8(cur.a[LW-1:0], kk * N + i); bv[kk] = get8(bl, kk * N + j); end
        cur.C[tt][i][j] = fpr_elem(cur.fp, fpr_dot(k, av, bv, cur.sa, cur.sb, cur.fp, cur.bf), cur.mx, 8'(get32(cur.s[LW-1:0], i)),
                                   8'(get32(cur.s[LW-1:0], 32 + j)), cur.acc, get32(cl, 4 * (i * N + j)));
      end
    if (mt) begin n_mt++; n_bovl += mem_ref; if (cur.spm) begin if (al <= SPM_L) n_spm++; else n_fb++; end end
  endfunction

  function automatic logic [7:0] getb(longint unsigned a);                    // 特徵圖 byte (位址只解碼低 LW + 6 bit)
    return mem[(a / 64) % LINES][(a % 64) * 8 +: 8];
  endfunction
  // 卷積命令 (slot 版面: A | 特徵圖 | C tiles | 比例 line)
  function automatic void make_conv(int slot, int unsigned t);
    int mode = ur(0, 4), fmode = ur(0, 2);
    int S, cin, k, al, oym, wx, xoff, room, xl, kk0;
    longint unsigned xb0;
    logic [7:0] av[], bv[];
    make_cmd(1, 0, slot, t, 0);                // 先取得一般欄位 (格式、tag、比例 line 等), 再改成卷積
    cur.cv = 1; cur.s2 = 1'($urandom()); S = cur.s2 ? 2 : 1;
    cur.kh = ur(1, 7); cur.kw = ur(1, 7);
    if (ur(0, 3) == 0) begin cur.kh = 7; cur.kw = 7; end
    if (ur(0, 3) == 0) cur.kw = 1;
    cur.nt = ur(1, NTM); cur.ntx = ur(1, 3);
    cin = ur(1, 600 / (cur.kh * cur.kw) + 1);
    while (1) begin
      oym = (cur.nt - 1) / cur.ntx;
      wx = (cur.ntx * N - 1) * S + cur.kw;
      cur.rp = 20'((ur(0, 2) == 0) ? wx : wx + ur(1, 80));
      cur.cp = 24'((oym * S + cur.kh) * int'(cur.rp) + ((ur(0, 1) == 0) ? 0 : ur(1, 200)));
      k = cin * cur.kh * cur.kw;
      if (k > 600) k = 600;
      al = (k * N + 63) / 64;
      xl = (64 + cin * int'(cur.cp) + 63) / 64 + 1;
      room = SL - 2 - (al + 1) - cur.nt * (CL + 2);
      if (xl <= room) break;
      if (cin > 1) cin = cin / 2; else if (cur.nt > 1) cur.nt--; else if (cur.ntx > 1) cur.ntx--; else break;
    end
    k = cin * cur.kh * cur.kw;
    if (ur(0, 7) == 0 && cur.kh * cur.kw > 1) begin k = k - ur(1, cur.kh * cur.kw - 1); n_cv_tr++; end   // K 不是 Kh·Kw 的倍數
    if (k < 1) k = 1;
    al = (k * N + 63) / 64;
    xoff = ur(0, 63);
    cur.k = k;
    cur.a = {(26-LW)'($urandom()), LW'(slot * SL)};
    xb0 = longint'(slot * SL + al + 1) * 64 + xoff;
    cur.xb = {(32-LW-6)'($urandom()), (LW+6)'(xb0)};
    cur.c = {(26-LW)'($urandom()), LW'(slot * SL + al + 1 + xl)};
    cur.cts = 26'(CL + ur(0, 2));
    cur.os = {(26-LW)'($urandom()), LW'(slot * SL + SL - 1)};   // 卷積的 slot 只用到 SL - 3
    cur.spm = (ur(0, 1) == 0);
    if (cur.fp && cur.bf && k % 2 == 1 && k > 1) begin k--; cur.k = k; al = (k * N + 63) / 64; end
    // A (重寫, 一般版面) 與特徵圖 (隨機值)
    for (int l = 0; l < al + 1; l++) mem[(cur.a[LW-1:0] + l) % LINES] = {16{$urandom()}};
    for (int kk = 0; kk < k; kk++) for (int i = 0; i < N; i++)
      put8(cur.a[LW-1:0], kk * N + i, !cur.fp ? pick(mode) : !cur.bf ? fpr_pick8(cur.sa, fmode) : 8'($urandom()));
    for (int l = 0; l < xl; l++) mem[(slot * SL + al + 1 + l) % LINES] = {16{$urandom()}};
    if (!cur.fp)
      for (longint unsigned a = xb0; a < xb0 + longint'(cin) * cur.cp; a++)
        mem[(a / 64) % LINES][(a % 64) * 8 +: 8] = pick(mode);
    else if (!cur.bf)
      for (longint unsigned a = xb0; a < xb0 + longint'(cin) * cur.cp; a++)
        mem[(a / 64) % LINES][(a % 64) * 8 +: 8] = fpr_pick8(cur.sb, fmode);
    for (int tt = 0; tt < cur.nt; tt++) for (int l = 0; l < CL; l++) mem[(cur.c[LW-1:0] + tt * cur.cts + l) % LINES] = {16{$urandom()}};
    if ((cur.mx || cur.fp) && cur.acc)
      for (int tt = 0; tt < cur.nt; tt++)
        for (int e = 0; e < N * N; e++) mem[(cur.c[LW-1:0] + tt * cur.cts + e / 16) % LINES][(e % 16) * 32 +: 32] = pick_old();
    // 視窗跨 line 數 (統計)
    for (int tt = 0; tt < cur.nt; tt++) for (int w = 0; w < cin * cur.kh; w++) begin
      longint unsigned wa = xb0 + longint'(w / cur.kh) * cur.cp + longint'((tt / cur.ntx) * S + w % cur.kh) * cur.rp
                            + longint'((tt % cur.ntx) * N * S);
      n_win[((wa % 64) + (N - 1) * S + cur.kw - 1) / 64]++;
    end
    // 參考: 直接卷積
    av = new[k]; bv = new[k];
    for (int tt = 0; tt < cur.nt; tt++)
      for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) begin
        int unsigned cl = cur.c[LW-1:0] + tt * cur.cts;
        for (int kk = 0; kk < k; kk++) begin
          int kw_ = kk % cur.kw, kh_ = (kk / cur.kw) % cur.kh, c_ = kk / (cur.kw * cur.kh);
          av[kk] = get8(cur.a[LW-1:0], kk * N + i);
          bv[kk] = getb(xb0 + longint'(c_) * cur.cp + longint'((tt / cur.ntx) * S + kh_) * cur.rp
                        + longint'(((tt % cur.ntx) * N + j) * S + kw_));
        end
        cur.C[tt][i][j] = fpr_elem(cur.fp, fpr_dot(k, av, bv, cur.sa, cur.sb, cur.fp, cur.bf), cur.mx, 8'(get32(cur.s[LW-1:0], i)),
                                   8'(get32(cur.s[LW-1:0], 32 + j)), cur.acc, get32(cl, 4 * (i * N + j)));
      end
    n_cv++; n_cv_s2 += cur.s2;
  endfunction

  // 命令準備完成後: 寫 FP8 輸出比例 line, 算出各 tile 的預期輸出位元組
  function automatic void set_of();
    logic [31:0] v [N][N];
    logic [7:0] so [N];
    int emax = (cur.of == 3) ? 15 : 8;
    if (cur.of == 0) return;
    n_of[cur.of]++; n_ot += cur.ot;
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) v[i][j] = (!cur.fp && !cur.mx) ? mx_i2f(cur.C[0][i][j]) : cur.C[0][i][j];
    mem[cur.os[LW-1:0]] = {16{$urandom()}};
    // 比例: 依 tile 0 的每列 (A 版面) / 每欄 (B 版面) 最大值, 加小擾動; 偶爾隨機 (含 0xFF)
    for (int x = 0; x < N; x++) begin
      int amx = 0;
      for (int y = 0; y < N; y++) begin
        logic [31:0] w = cur.ot ? v[x][y] : v[y][x];
        if (w[30:23] != 8'hFF && int'(w[30:23]) > amx) amx = w[30:23];
      end
      if (ur(0, 7) == 0 || amx == 0) so[x] = pick_sc();
      else so[x] = 8'((amx - emax + ur(-3, 3) < 0) ? 0 : (amx - emax + ur(-3, 3) > 254) ? 254 : amx - emax + ur(-3, 3));
      put8(cur.os[LW-1:0], cur.ot ? x : 32 + x, so[x]);
    end
    for (int tt = 0; tt < cur.nt; tt++)
      for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) begin
        logic [31:0] w = (!cur.fp && !cur.mx) ? mx_i2f(cur.C[tt][i][j]) : cur.C[tt][i][j];
        int cls;
        if (cur.of == 1) begin
          logic [15:0] h = ofr_bf16(w);
          cur.O[tt][ofr_pos(N, i, j, cur.ot, 0, 1)] = h[7:0]; cur.O[tt][ofr_pos(N, i, j, cur.ot, 1, 1)] = h[15:8];
        end else begin
          cur.O[tt][ofr_pos(N, i, j, cur.ot, 0, 0)] = ofr_f8(w, so[cur.ot ? i : j], cur.of == 3, cls);
          n_osat += (cls == 1); n_onan += (cls == 2); n_osub += (cls == 3);
        end
      end
  endfunction

  function automatic void check_done();
    if (q.size() == 0) begin $display("ERROR: done without outstanding command"); n_err++; return; end
    if (done_tag !== q[0].tag) begin $display("ERROR: done_tag %h expected %h", done_tag, q[0].tag); n_err++; end
    if (q[0].of != 0) begin
      for (int tt = 0; tt < q[0].nt; tt++)
        for (int b = 0; b < ((q[0].of == 1) ? 2 * N * N : N * N); b++)
          if (get8(q[0].c[LW-1:0] + tt * q[0].cts, b) !== q[0].O[tt][b]) begin
            if (n_err < 20) $display("MISMATCH of=%0d ot=%0d k=%0d nt=%0d t=%0d mx=%0d fp=%0d bf=%0d cv=%0d byte %0d dut=%h ref=%h",
                                     q[0].of, q[0].ot, q[0].k, q[0].nt, tt, q[0].mx, q[0].fp, q[0].bf, q[0].cv, b,
                                     get8(q[0].c[LW-1:0] + tt * q[0].cts, b), q[0].O[tt][b]);
            n_err++;
          end
    end else
    for (int tt = 0; tt < q[0].nt; tt++)
      for (int i = 0; i < N; i++) for (int j = 0; j < N; j++)
        if (get32(q[0].c[LW-1:0] + tt * q[0].cts, 4 * (i * N + j)) !== q[0].C[tt][i][j]) begin
          if (n_err < 20) $display("MISMATCH cv=%0d kh=%0d kw=%0d s2=%0d ntx=%0d k=%0d nt=%0d t=%0d spm=%0d sa=%0d sb=%0d acc=%0d mx=%0d fp=%0d bf=%0d C[%0d][%0d] dut=%h ref=%h",
                                   q[0].cv, q[0].kh, q[0].kw, q[0].s2, q[0].ntx, q[0].k, q[0].nt, tt, q[0].spm,
                                   q[0].sa, q[0].sb, q[0].acc, q[0].mx, q[0].fp, q[0].bf, i, j,
                                   get32(q[0].c[LW-1:0] + tt * q[0].cts, 4 * (i * N + j)), q[0].C[tt][i][j]);
          n_err++;
        end
    n_fp += q[0].fp; n_bf += q[0].fp && q[0].bf;
    void'(q.pop_front()); n_ok++;
  endfunction

  // 命令的 K: 依序 = 長命令兩個 (隨機 >= 32768、KMAX), 之後短 / 中 / 單步混合
  function automatic int pick_k(int unsigned t);
    if (t == 0) return ur(32768, KMAX);
    if (t == 1) return KMAX;
    return (ur(0, 5) == 0) ? 1 : (ur(0, 3) == 0) ? ur(60, 300) : (ur(0, 15) == 0) ? ur(301, KO) : ur(1, 70);
  endfunction

  initial begin
    int unsigned t = 0, cyc = 0, slot = 0, gap = 0, dr_hold = 0, last_cyc = 0;
    bit has = 0;
    if (!$value$plusargs("seed=%d", seed)) seed = 1;
    if (!$value$plusargs("cmds=%d", ncmds)) ncmds = 200;
    void'($urandom(seed));
    repeat (3) @(posedge clk); #1 rst_n = 1'b1;
    while ((t < ncmds + 2 || has || q.size() != 0) && n_err <= 30) begin
      // ---- 驅動 (posedge 後 #1) ----
      // 長命令執行中不準備下一個 (它用整個記憶體)
      if (!has && t < ncmds + 2 && gap == 0 && !(q.size() != 0 && q[$].whole)) begin
        int k;                                         // initial 內帶初值的區域變數是 static: 分開賦值
        int lk_miss;
        bit serial;
        bit mt;
        k = pick_k(t);
        // 定向段: 命令 DIR0 .. DIR0+DIRN-1 輪流 MX / 累加 / FP8 輸出; 之後若還有狀態沒命中, 延長 (最多到 DIR0+4*DIRN) 並只出缺的種類
        lk_miss = (n_lkg[5] == 0) ? 0 : (N >= 8 && n_lkg[6] == 0) ? 2 : (n_lkg[4] == 0) ? 1 : -1;
        dir_lk = (t >= DIR0) && (t < DIR0 + DIRN || (t < DIR0 + 4 * DIRN && lk_miss >= 0));
        dmode = !dir_lk ? -1 : (t >= DIR0 + DIRN) ? lk_miss : (N < 8 && (t - DIR0) % 3 == 2) ? 0 : (t - DIR0) % 3;
        mt = (t >= 2) && (ur(0, 2) == 0);
        // 串行多 tile: K 含 scratchpad 容量邊界 (2048 / 2049) 與超過容量
        f_spm = (t == 2);
        if (t == 2) begin mt = 1; k = SPM_L * (64 / N) + ur(1, 64); end   // 定向: 第 3 個命令一定是 A 超過 scratchpad 容量的串行多 tile (spm = 1)
        else if (mt && ur(0, 2) == 0) case (ur(0, 3))
          0: k = SPM_L * (64 / N); 1: k = SPM_L * (64 / N) + 1; default: k = ur(SPM_L * (64 / N) - 64, 3000);
        endcase
        if (mt && k > 3000) mt = 0;
        if (dir_lk && k > KO) k = KO;                   // 定向段不串行: 長命令 (用整個記憶體) 縮短
        serial = !dir_lk && ((k > KO) || (ur(0, 9) == 0));          // 長命令或偶爾串行 (等前面全部完成)
        if (!serial || q.size() == 0) begin
          if (t >= 3 && !dir_lk && ur(0, 4) == 0) make_conv(slot, t);
          else make_cmd(k, k > KO, slot, t, mt);
          set_of();
          cur.serial = serial;
          slot = (slot + 1) % NSLOT; t++; has = 1;
          test_en = (ur(0, 3) == 0);
          gnt_pct = (ur(0, 2) == 0) ? 100 : ur(20, 90);
        end
      end else if (gap != 0) gap--;
      cmd_valid = has && !(cur.serial && q.size() != 0);
      cmd_a_line = cmd_valid ? cur.a : 26'($urandom()); cmd_b_line = cmd_valid ? cur.b : 26'($urandom());
      cmd_c_line = cmd_valid ? cur.c : 26'($urandom()); cmd_k = cmd_valid ? 16'(cur.k) : 16'($urandom());
      cmd_a_signed = cmd_valid ? cur.sa : 1'($urandom()); cmd_b_signed = cmd_valid ? cur.sb : 1'($urandom());
      cmd_tag = cmd_valid ? cur.tag : 8'($urandom()); cmd_acc = cmd_valid ? cur.acc_drv : 1'($urandom());
      cmd_mx = cmd_valid ? cur.mx : 1'($urandom()); cmd_s_line = cmd_valid ? cur.s : 26'($urandom());
      cmd_fp = cmd_valid ? cur.fp : 1'($urandom()); cmd_bf = cmd_valid ? cur.bf : 1'($urandom());
      cmd_nt = cmd_valid ? ((cur.nt == 1) ? 16'($urandom_range(1, 0)) : 16'(cur.nt)) : 16'($urandom());
      cmd_b_ts = cur.bts; cmd_c_ts = cur.cts; cmd_spm = cmd_valid ? cur.spm : 1'($urandom());
      cmd_cv = cmd_valid ? cur.cv : 1'($urandom()); cmd_xb = cur.xb; cmd_rp = cur.rp; cmd_cp = cur.cp;
      cmd_kh = 3'(cur.kh); cmd_kw = 3'(cur.kw); cmd_s2 = cur.s2;
      cmd_ntx = cmd_valid ? 16'(cur.ntx) : 16'($urandom());
      cmd_of = cmd_valid ? 2'(cur.of_drv) : 2'($urandom()); cmd_ot = cmd_valid ? cur.ot : 1'($urandom());
      cmd_os_line = cmd_valid ? cur.os : 26'($urandom());
      if (dr_hold != 0) begin done_ready = 1'b0; dr_hold--; end
      else begin done_ready = (ur(0, 9) != 0); if (ur(0, 49) == 0) dr_hold = ur(1, 40); end
      // ---- 邊沿前取樣握手 (#2: 避開 negedge 的 grant 亂數) ----
      #2;
      if (wr_req && wr_gnt) begin
        bit in_c;                                 // 宣告的初始值在 Verilator 中只設一次 (static), 每次另行清除
        in_c = 0;
        if (q.size() != 0) for (int tt = 0; tt < q[0].nt; tt++)
          if (wr_line >= q[0].c + 26'(tt) * q[0].cts &&
              wr_line < q[0].c + 26'(tt) * q[0].cts + 26'((q[0].of == 0) ? CL : (q[0].of == 1) ? N * N / 32 : N * N / 64)) in_c = 1;
        if (!in_c) begin $display("ERROR: write outside C region line=%h", wr_line); n_err++; end
      end
      if (done && !done_ready) n_dwait++;
      if (done && done_ready) begin check_done(); last_cyc = cyc; end
      if (cmd_valid && cmd_ready) begin
        if (q.size() != 0) n_ovl++;
        q.push_back(cur); has = 0; gap = (!dir_lk && ur(0, 3) == 0) ? ur(1, 4) : 0;
        if (q.size() == 3) n_three++;
      end
      @(posedge clk); #1; cyc++;
      // 偶爾在運算中途 reset: 丟棄在途命令
      if (q.size() != 0 && !q[0].whole && !dir_lk && ur(0, 1999) == 0) begin
        rst_n = 1'b0; cmd_valid = 1'b0; repeat (ur(1, 3)) @(posedge clk); #1 rst_n = 1'b1; n_rst++;
        if (!cmd_ready || busy || done) begin $display("ERROR: not idle after reset"); n_err++; end
        q.delete(); has = 0;
      end
      if (cyc - last_cyc > 40 * (KMAX + 3 * N) + 400) begin $display("ERROR: timeout"); n_err++; break; end
    end
    repeat (2) @(posedge clk);
    if (busy) begin $display("ERROR: busy at end"); n_err++; end
    $display("GEMMCU: out fmt bf16/e4m3/e5m2 %0d/%0d/%0d (A layout %0d; fp8 sat %0d nan %0d sub %0d)", n_of[1], n_of[2], n_of[3], n_ot, n_osat, n_onan, n_osub);
    if (N >= 8 && ncmds >= 100 && (n_of[1] == 0 || n_of[2] == 0 || n_of[3] == 0 || n_ot == 0 || n_osat == 0 || n_osub == 0)) begin
      $display("ERROR: output format cases not exercised"); n_err++;
    end
    $display("GEMMCU: conv %0d (S=2 %0d, K truncated %0d; windows over 1/2/3 lines %0d/%0d/%0d)", n_cv, n_cv_s2, n_cv_tr, n_win[0], n_win[1], n_win[2]);
    $display("GEMMCU: seed=%0d cmds_ok=%0d (fp %0d bf16 %0d; multi-tile %0d: spm %0d spm-fallback %0d B-overlap %0d) resets=%0d overlapped=%0d three=%0d done_wait=%0d errors=%0d",
             seed, n_ok, n_fp, n_bf, n_mt, n_spm, n_fb, n_bovl, n_rst, n_ovl, n_three, n_dwait, n_err);
    if (ncmds >= 100 && (n_mt == 0 || n_spm == 0 || n_fb == 0)) begin $display("ERROR: no multi-tile / scratchpad command"); n_err++; end
    if (ncmds >= 100 && (n_cv == 0 || n_cv_s2 == 0 || n_win[1] == 0 || (N == 32 && n_win[2] == 0))) begin
      $display("ERROR: convolution cases not exercised"); n_err++;
    end
    if (n_ovl == 0 || n_three == 0) begin $display("ERROR: no overlap exercised"); n_err++; end
    $display("GEMMCU: directed port-0 lock grants (fetcher grant while writer waits) W_RD/W_SC/W_SO %0d/%0d/%0d", n_lkg[4], n_lkg[5], n_lkg[6]);
    if (ncmds >= DIR0 + DIRN && (n_lkg[4] == 0 || n_lkg[5] == 0 || (N >= 8 && n_lkg[6] == 0))) begin
      $display("ERROR: directed lk_f sequence not hit"); n_err++;
    end
    if (n_err == 0) $display("TB PASS"); else $display("TB FAIL");
    $finish;
  end
endmodule
