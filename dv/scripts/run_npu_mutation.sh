#!/bin/bash
# NPU 檢查器的 mutation 測試 (每個產品組態): 每個 mutant 在 RTL 植入一個錯誤, 對應的 CRV + SVA 必須抓到 (killed)。
# 存活的 mutant 代表檢查器有漏洞 (或是等價 mutant, 須說明)。
#   npu_mma / npu_gemm_cu 的 mutant 以各自的 TB (該組態的 N) 執行; npu_l2_xbar / npu_core 的 mutant 以 npu_core_tb 執行。
# 用法: dv/scripts/run_npu_mutation.sh <npu0|npu1|npu4|all> [count=120]
set -uo pipefail
cd "$(dirname "$0")/../.."
. dv/scripts/npu_cfg.sh
CFG=${1:-npu1}; NT=${2:-120}
if [ "$CFG" = all ]; then
  rc=0; for c in npu0 npu1 npu4; do bash "$0" $c "$NT" || rc=1; done; exit $rc
fi
npu_cfg "$CFG" || exit 1
M=build/npu_mut_$CFG; rm -rf "$M"; mkdir -p "$M"
echo "##### NPU mutation $CFG: N=$N NCU=$NCU NB=$NB"
PM=rtl/npu/npu_pe_mac.sv MMA=rtl/npu/npu_mma.sv CU=rtl/npu/npu_gemm_cu.sv XB=rtl/npu/npu_l2_xbar.sv CORE=rtl/npu/npu_core.sv
surv=0; nk=0; nt=0
mut() {   # name file old new
  local n=$1 f=$2
  [ -n "${ONLY:-}" ] && ! [[ $n =~ ^(${ONLY})$ ]] && return   # ONLY=<regex>: 只跑名稱符合的 mutant (分段 / 續跑)
  python3 - "$3" "$4" "$M/$n.sv" "$f" <<'PY' || { echo "$n: pattern not found"; surv=1; return; }
import sys
o, nw, out, f = sys.argv[1:5]
s = open(f).read()
if o not in s: sys.exit(1)
open(out, 'w').write(s.replace(o, nw, 1))
PY
  local pm=$PM mma=$MMA cu=$CU xb=$XB core=$CORE top args
  case $f in
    $PM) pm=$M/$n.sv ;; $MMA) mma=$M/$n.sv ;; $CU) cu=$M/$n.sv ;; $XB) xb=$M/$n.sv ;; $CORE) core=$M/$n.sv ;;
  esac
  local src="rtl/common/npu_pkg.sv rtl/common/clock_gate.sv rtl/fp/fp_from_int.sv rtl/fp/fp_add.sv rtl/fp/fp_narrow.sv rtl/fp/fp_small_enc.sv $pm $mma dv/npu/npu_mma_sva.sv"
  case $f in
    $PM)  top=npu_pe_mac_tb; src="rtl/fp/fp_add.sv $pm dv/npu/npu_pe_mac_tb.sv"; args="+n=200000" ;;   # 單元測試 (FP8 / INT8 窮舉)
    $MMA) top=npu_mma_tb; src="$src dv/npu/npu_mma_tb.sv"; args="+tiles=$((NT * 2))" ;;
    $CU)  top=npu_gemm_cu_tb; src="$src $cu dv/npu/npu_gemm_cu_sva.sv dv/npu/npu_gemm_cu_tb.sv"; args="+cmds=$NT" ;;
    *)    top=npu_core_tb; args="+cmds=$NT"
          src="$src $cu dv/npu/npu_gemm_cu_sva.sv $xb dv/npu/npu_l2_xbar_sva.sv $core dv/npu/npu_core_sva.sv dv/npu/npu_core_tb.sv" ;;
  esac
  nt=$((nt + 1))
  verilator --binary --timing -j "${JOBS:-4}" --output-groups 64 --assert -Wno-fatal -Wno-lint -Wno-style \
    $([ $top != npu_pe_mac_tb ] && echo "-GN=$N") $([ $top = npu_core_tb ] && echo "-GNCU=$NCU -GNB=$NB -GDEPTH=$DEPTH") --Mdir "$M/$n.obj" -Irtl/common -Idv/npu \
    $src --top-module $top > "$M/$n.build" 2>&1 || { echo "$n: BUILD FAIL"; rm -rf "$M/$n.obj"; surv=1; return; }
  "$M/$n.obj/V$top" +seed=7 $args > "$M/$n.log" 2>&1
  # 全 0 上電通過時, 再以隨機上電狀態 (未 reset 的儲存為隨機值) 執行
  for r in 2 3; do
    grep -q "TB PASS" "$M/$n.log" && ! grep -q "Assertion failed" "$M/$n.log" \
      && "$M/$n.obj/V$top" +seed=$((7 + r)) $args +verilator+rand+reset+2 +verilator+seed+$r > "$M/$n.log" 2>&1
  done
  rm -rf "$M/$n.obj"                       # 每個 mutant 的建置目錄數百 MB: 用完即刪
  if grep -q "TB PASS" "$M/$n.log" && ! grep -q "Assertion failed" "$M/$n.log"; then
    echo "$n: SURVIVED"; surv=1
  else
    nk=$((nk + 1)); echo "$n: killed ($(grep -m1 -oE 'MISMATCH|u_sva\.[A-Za-z_.0-9\[\]]*|ERROR: [a-z_ ]*' "$M/$n.log"))"
  fi
}
# ---- npu_pe_mac (v6.3.16 浮點乘加) ----
mut pm_e4_bias    $PM "- 10'sd10;" "- 10'sd9;"                                                        # E4M3 偏置錯
mut pm_e5_sub     $PM "((v[6:2] == '0) ? 10'sd1 : 10'(signed'({5'b0, v[6:2]}))) - 10'sd17;" "10'(signed'({5'b0, v[6:2]})) - 10'sd17;"  # E5M2 次正規指數錯
mut pm_e4_sub     $PM "d.m = {4'd0, v[6:3] != '0, v[2:0]};" "d.m = {4'd0, 1'b1, v[2:0]};"                   # E4M3 次正規當正規
mut pm_e4_nan     $PM "d.nan = (v[6:0] == 7'h7F);" "d.nan = (v[6:3] == 4'hF);"                           # E4M3 把 448 以上當 NaN
mut pm_e5_inf     $PM "d.inf = (v[6:2] == 5'h1F) && (v[1:0] == '0);" "d.inf = 1'b0;"                         # E5M2 無 inf (inf 當 NaN 以外的數)
mut pm_bf_daz     $PM "d.z = (w[14:7] == 8'd0);" "d.z = 1'b0;"                                           # BF16 次正規未 DAZ
mut pm_bf_lo      $PM "logic [15:0] w = hi ? {v, lo} : {8'h00, v};" "logic [15:0] w = {v, lo};"            # BF16 低位元組步驟的運算元錯
mut pm_bf_sel     $PM "if (bf16) begin" "if (1'b0) begin"                                                # BF16 當 FP8
mut pm_sub_e5     $PM "end else if (e5) begin" "end else if (1'b0) begin"                                # E5M2 當 E4M3
mut pm_sign       $PM "wire        ps = da.s ^ db.s;" "wire        ps = da.s;"                              # 乘積符號錯
mut pm_inf0       $PM "(da.inf && db.z) || " ""                                                         # inf × 0 未產生 NaN
mut pm_ovf        $PM "else if (pe > 11'sd254)" "else if (pe > 11'sd255)"                                # 乘積溢位邊界錯
mut pm_unf        $PM "else if (pe < 11'sd1)" "else if (pe < 11'sd0)"                                    # 乘積下溢邊界錯
mut pm_lz         $PM "for (int i = 0; i < 16; i++) if (pm[i]) lz = 4'(i);" "for (int i = 0; i < 15; i++) if (pm[i]) lz = 4'(i);"   # 前導 1 偵測少一位
mut pm_first      $PM "assign sum = !fp ? isum : first ? {p, 8'h00} : fsum;" "assign sum = !fp ? isum : fsum;"         # 浮點 first 未重新開始 (加上舊 acc)
mut pm_fp_sel     $PM "assign sum = !fp ? isum : first ? {p, 8'h00} : fsum;" "assign sum = isum;"                      # 浮點用整數路徑
# ---- npu_mma ----
mut gate_no_own   $MMA "assign row_act[r] = a_tok_edge[r] || (|tok_q[r]);" "assign row_act[r] = a_tok_edge[r] || (|tok_q[r][N-2:0]);"  # 閘控未涵蓋最右 PE 的殘留 token
mut gate_no_edge  $MMA "assign row_act[r] = a_tok_edge[r] || (|tok_q[r]);" "assign row_act[r] = (|tok_q[r]);"     # 閘控未涵蓋左邊緣進入的 token
mut drain_short   $MMA "localparam int DRAIN = 2 * N - 1;" "localparam int DRAIN = 2 * N - 3;"             # 排空不足
mut no_sext_a     $PM "wire signed [8:0]  ax = {sa & a[7], a};" "wire signed [8:0]  ax = {1'b0, a};"
mut no_sext_b     $PM "wire signed [8:0]  bx = {sb & b[7], b};" "wire signed [8:0]  bx = {b[7], b};"
mut no_clr        $PM "(first ? 32'd0 : acc)" "(acc)"                                                # 新 tile 不清累加器
mut row_no_ready  $MMA "if (ost == O_OUT && out_ready) out_row" "if (ost == O_OUT) out_row"                   # 忽略回壓
mut skew_b        $MMA "assign b_edge[i] = b_sr[i-1];" "assign b_edge[i] = (i > 1) ? b_sr[i-2] : b_vec[i];" # B skew 少一拍
mut sign_latch    $MMA "sa: sgn_a, sb: sgn_b" "sa: a_signed, sb: sgn_b"                                         # 有號性未在 start 鎖存
mut data_no_tok   $MMA "if (t_in) begin                        // 資料只在有 token 時更新
            a_q[r][c] <= a_in; b_q[r][c] <= b_in;" "if (t_in) begin
            a_q[r][c] <= a_in;"                                                                               # B 資料不前進
mut acc_trunc     $PM "acc) + 32'(iprod)" "acc) + 32'(iprod[15:0])"                                     # 乘積截斷
mut start_busy    $MMA "if (go) begin ist <= I_RUN;" "if (start) begin ist <= I_RUN;"                           # 輸入端忙碌時接受 start
mut last_early    $MMA "O_IDLE:  if (fire_last) ost <= O_DRAIN;" "O_IDLE:  if (in_valid && in_last) ost <= O_DRAIN;"  # in_last 未握手即排空
mut res_no_last   $MMA "if (f_in.l) res[r][c] <= sum;" "res[r][c] <= sum;"                                      # 結果暫存被下一個 tile 覆蓋
mut no_last_stall $MMA "assign in_ready  = (ist == I_RUN) && !(in_last && ost != O_IDLE);" "assign in_ready  = (ist == I_RUN);"  # 前一個 tile 未輸出完就收最後一步
mut fl_no_skew    $MMA "fl_q[r][c] <= f_in;" "fl_q[r][c] <= fl_in;"                                              # 旗標未隨 token 傳遞
mut mma_fp_lat   $MMA "m_fp <= fp; m_bf <= fp && bf;" "m_fp <= fp; m_bf <= bf;"                            # BF16 旗標未受 fp 約束 (整數命令誤入 BF16)
mut mma_hb_tog   $MMA "hb <= m_bf && !hb;" "hb <= m_bf;"                                                 # BF16 高 / 低位元組不交替
mut mma_hb_rst   $MMA "m_fp <= fp; m_bf <= fp && bf; hb <= 1'b0;" "m_fp <= fp; m_bf <= fp && bf;"         # 新 tile 未從低位元組開始 (奇數步後錯位)
# (BF16 奇數步的最後一個低位元組步驟不更新 acc 是等價的: 結果取自同一拍的 sum, acc 之後不再使用; RTL 因此不把 last 列入 mac)
mut mma_lo_f     $MMA ".first(f_in.h ? f_lo : f_in.f)" ".first(f_in.f)"                                # BF16 first 遺失 (累加上一個 tile)
mut mma_lo_lat   $MMA "else begin a_lo <= a_in; b_lo <= b_in; f_lo <= f_in.f; end" "else begin a_lo <= a_in; f_lo <= f_in.f; end"   # B 的低位元組未鎖存
mut first_stuck   $MMA "        first <= 1'b0;" "        first <= first;"                                        # 每一步都清累加器
# (列 ICG 拿掉 !rst_n 是等價 mutant: reset 期間 row_act = 0 表示本列 token 已全 0, 資料暫存只在有 token 時使用, 累加器由
#  token 的 first 旗標清除; 仍保留 !rst_n 以符合共用規則。CU 層級的 ICG 同理, 見 npu_core 段落)
# ---- npu_gemm_cu ----
mut cu_aptr_stuck $CU "a_ptr <= a_ptr + 1'b1; fa <= fa - 1'b1; end" "a_ptr <= a_ptr; fa <= fa - 1'b1; end"   # A line 指標不前進
mut cu_pop_early  $CU "wire pop  = feed && (step == SW'(SPL - 1) || mma_in_last);" "wire pop  = feed && (step == SW'(SPL - 2) || mma_in_last);"  # 提早換 line
mut cu_wr_early   $CU "W_WR: if (w_ack) begin" "W_WR: if (w_ack || wr_req) begin"                         # 未拿到寫入 grant 就結束該 line
# ---- 累加 (v6.3.14) ----
mut cu_acc_nosum  $CU "(wst == W_OB) ? ob_line : (m_w || p_w) ? wr_mx : x_w ? wr_sum : wr_d;" "(wst == W_OB) ? ob_line : (m_w || p_w) ? wr_mx : wr_d;"   # 累加命令不加舊值
mut cu_acc_pend   $CU "x_pend <= x_cmd;" "x_pend <= cmd_acc;"                                                     # 累加旗標取自埠上 (下一個命令)
mut cu_acc_lock   $CU "assign w_sel = w_rq && !lk_f;" "assign w_sel = w_rq;"                                       # 搶走取線器未完成的請求
mut cu_acc_skiprd $CU "          wst <= o_nxt;" "          wst <= (o_nxt == W_RD) ? W_WR : o_nxt;"             # 累加不讀舊值 (o_line 為上一次的)
mut cu_acc_rdgnt  $CU "W_RD: if (w_gnt) begin" "W_RD: if (rd_gnt[0]) begin"                                         # 把取線器的 grant 當成自己的
mut cu_acc_fb     $CU "else if (g0f) f_b <= cv_r ? !sel_b : ~f_b;" "else if (rd_gnt[0]) f_b <= cv_r ? !sel_b : ~f_b;"                               # 寫回器的 grant 也切換 A / B
mut cu_acc_line   $CU "assign rd_line = w_sel ? w_line : f_ln0;" "assign rd_line = f_ln0;"                           # 讀舊值的位址錯
# 浮點命令 (v6.3.16)
mut cu_fp_pend    $CU "p_pend <= p_cmd;" "p_pend <= cmd_fp;"                                                   # 浮點旗標取自埠上 (下一個命令)
mut cu_fp_wr      $CU "(wst == W_OB) ? ob_line : (m_w || p_w) ? wr_mx : x_w ? wr_sum : wr_d;" "(wst == W_OB) ? ob_line : m_w ? wr_mx : x_w ? wr_sum : wr_d;"   # 浮點累加用整數加法
mut cu_fp_cvt     $CU "assign f = p_w ? wr_d[32 * e +: 32] : fi;" "assign f = fi;"                              # 浮點結果又做 INT → FP 轉換
mut cu_fp_infnan  $CU "else if (f[30:23] == '0 || f[30:23] == '1) gs = f;" "else if (f[30:23] == '0) gs = f;"    # MX 縮放 inf / NaN
mut cu_fp_bf      $CU ".bf(nx ? bf_r : cmd_bf)," ".bf(nx ? bf_r : 1'b0),"                                    # BF16 旗標未傳到 npu_mma
# MX 區塊比例 (v6.3.15)
mut cu_mx_off     $CU "assign g = m_w ? gs : f;" "assign g = f;"                                         # MX 命令不乘比例
mut cu_mx_pend    $CU "m_pend <= m_cmd;" "m_pend <= cmd_mx;"                                                   # MX 旗標取自埠上 (下一個命令)
mut cu_mx_spend   $CU "s_pend <= s_cmd;" "s_pend <= cmd_s_line;"                                               # 比例 line 取自埠上
mut cu_mx_nosc    $CU "W_IDLE: if (take) wst <= w_st0;" "W_IDLE: if (take) wst <= W_OUT;"                         # 閒置後的 MX / FP8 輸出命令不讀比例
# 多 tile + scratchpad (v6.3.18)
mut cu_spm_idx    $CU "always_ff @(posedge clk) if (s_we) spm[s_idx] <= a_dat;" "always_ff @(posedge clk) if (s_we) spm[s_idx + 1'b1] <= a_dat;"   # SPM 位址差一
mut cu_spm_nowr   $CU "wire   s_we = a_gnt && u_spm && !a_spm;" "wire   s_we = 1'b0;"                          # tile 0 不寫 SPM
mut cu_spm_l2     $CU "t_left <= t_left - 1'b1; a_spm <= u_spm;" "t_left <= t_left - 1'b1; a_spm <= 1'b0;"        # tile 1 起仍讀 L2 (效能 mutant, SVA a_spm_used / cover)
mut cu_spm_cap    $CU "u_spm <= cmd_spm && ((32'(cmd_k) + SPL - 1) / SPL <= SPM_L);" "u_spm <= cmd_spm;"          # A 超過容量仍用 SPM
mut cu_bts        $CU "b_ptr <= b_base + bts; b_base <= b_base + bts;" "b_ptr <= b_base + bts; b_base <= b_base;"   # B tile 位移不累加
mut cu_cts        $CU "c_cmd <= c_cmd + cts;" "c_cmd <= c_cmd;"                                                 # C tile 位移不累加
mut cu_early_done $CU "assign w_end   = f_w ? W_DONE" "assign w_end   = 1'b1 ? W_DONE"                               # 最後 tile 前就 done
mut cu_nxt_aptr   $CU "a_ptr <= a_base; b_ptr <= b_base + bts;" "b_ptr <= b_base + bts;"                         # F_NXT 不重載 A 指標
mut cu_tend_ptr   $CU "if (!t_end && !o_w) c_ptr <= c_ptr + 1'b1;" "if (!o_w) c_ptr <= c_ptr + 1'b1;"            # t_end 拍仍前進 C 指標 (蓋掉下一個 tile 的起點)
mut cu_tleft      $CU "F_RUN: if (feed_last) fst <= (t_left != '0) ? F_NXT : F_IDLE;" "F_RUN: if (feed_last) fst <= (t_left > 16'd1) ? F_NXT : F_IDLE;"   # 少算一個 tile
# 卷積 (v6.3.18)
mut cu_cv_s2      $CU "assign cv_vec[j] = s2_r ? wsh[16 * j +: 8] : wsh[8 * j +: 8];" "assign cv_vec[j] = wsh[8 * j +: 8];"   # 步距 2 取錯 byte
mut cu_cv_rp      $CU "else begin khc <= khc + 1'b1; xa <= xa + 32'(rp_r); end" "else begin khc <= khc + 1'b1; xa <= xa; end"   # kh 換列不加列距
mut cu_cv_cp      $CU "begin khc <= '0; cb <= cb + 32'(cp_r); xa <= cb + 32'(cp_r); end" "begin khc <= '0; cb <= cb; xa <= cb; end"   # 換通道不加通道距
mut cu_cv_row     $CU "if (cv_wrap) rowb <= rowb + 32'(cv_rs);" "if (cv_wrap) rowb <= rowb;"                    # 換輸出列不加 S·列距
mut cu_cv_nl      $CU "if (rl == cv_nl) begin rl <= '0; f_ok <= 1'b1; end" "if (1'b1) begin rl <= '0; f_ok <= 1'b1; end"   # 跨 line 的視窗只讀第一個 line
mut cu_cv_shift   $CU "wsh <= wsh >> 8; g_left" "wsh <= wsh; g_left"                                               # 位移器不右移
mut cu_cv_trunc   $CU "g_left <= (kf_left < 16'(kw_r)) ? 3'(kf_left) : kw_r;" "g_left <= kw_r;"                     # K 截斷不處理
mut cu_cv_tx      $CU "tb + (s2_r ? 32'(2 * N) : 32'(N));" "tb + 32'(N);"                                        # 同列下一個 tile 的起點不乘 S
mut cu_mx_nosc2   $CU "W_DONE: if (take) wst <= w_st0;" "W_DONE: if (take) wst <= W_OUT;"       # 連續命令時不讀比例 (用上一個的)
mut cu_mx_scgnt   $CU "W_SC: if (w_gnt) begin" "W_SC: if (rd_gnt[0]) begin"                                     # 把取線器的 grant 當成比例讀取
[ $N -ge 8 ] && mut cu_of_sognt   $CU "W_SO: if (w_gnt) begin" "W_SO: if (rd_gnt[0]) begin"                                     # 把取線器的 grant 當成讀 FP8 輸出比例
mut cu_mx_line    $CU "w_line = (wst == W_SC) ? s_w : (wst == W_SO) ? os_w : c_ptr;" "w_line = (wst == W_SO) ? os_w : c_ptr;"   # 比例 line 位址錯
mut cu_mx_sb      $CU "sc_b[i] <= rd_data[0][256 + 8 * i +: 8];" "sc_b[i] <= rd_data[0][8 * i +: 8];"           # sb 取錯 byte
mut cu_mx_ij      $CU "sc_a[RW'({w_ln, 4'(e)} >> RW)], eb = sc_b[RW'({w_ln, 4'(e)})];" "sc_a[RW'({w_ln, 4'(e)})], eb = sc_b[RW'({w_ln, 4'(e)} >> RW)];"  # 列 / 欄比例對調
# (take 時 w_ln 不歸零是等價 mutant: 每個命令恰好寫 N*N/16 個 line, w_ln 為 log2 寬, 寫完自然回到 0; 中途 reset 也清除)
mut cu_mx_bias    $CU "- 11'sd254;" "- 11'sd253;"                                                              # 指數偏差錯
mut cu_mx_nan     $CU "if (ea == 8'hFF || eb == 8'hFF)" "if (ea == 8'hFF)"                                     # sb = NaN 未處理
mut cu_mx_ovf     $CU "else if (be > 11'sd254)" "else if (be > 11'sd255)"                                      # 溢位邊界錯 (指數 255 → NaN 樣式)
mut cu_mx_unf     $CU "else if (be < 11'sd1)" "else if (be < 11'sd0)"                                          # 下溢邊界錯 (指數 0 → 非正規)
mut cu_mx_zero    $CU "else if (f[30:23] == '0 || f[30:23] == '1) gs = f;" "else if (f[30:23] == '1) gs = f;"   # 部分和 0 被縮放成非 0
mut cu_mx_acc     $CU "assign wr_mx[e] = x_w ? y : g;" "assign wr_mx[e] = g;"                                   # MX 累加不加舊值
mut cu_pend_tag   $CU "c_pend <= c_cmd; t_pend <= t_cmd;" "c_pend <= c_cmd; t_pend <= cmd_tag;"                  # tag 取自埠上 (下一個命令) 而非本命令
mut cu_take_early $CU "(wst == W_DONE && done_ready)" "(wst == W_DONE)"                                       # 完成未握手就換下一個 tile
mut cu_done_noack $CU "else if (done_ready) wst <= W_IDLE;" "else wst <= W_IDLE;"                           # 完成不等握手
mut cu_lr         $CU "lr <= (mma_out_row == RW'(N - 1));" "lr <= (mma_out_row == RW'(N - 2));"                   # 提早完成
mut cu_take_cmd   $CU "if (take) begin c_ptr <= c_pend;" "if (take) begin c_ptr <= c_cmd;"                        # 寫回器取錯 C 位址
mut cu_busy_pend  $CU "assign busy      = (fst != F_IDLE) || pend || (wst != W_IDLE);" "assign busy      = (fst != F_IDLE) || (wst != W_IDLE);"  # busy 漏掉等待輸出
mut cu_last       $CU "assign mma_in_last   = (k_left == 16'd1);" "assign mma_in_last   = (k_left == 16'd2);"  # 少一個 k 步
mut cu_fleft      $CU "fa <= FW'((32'(cmd_k) + SPL - 1) / SPL);" "fa <= FW'((32'(cmd_k) + SPL - 1) / SPL + 1);"   # A 多讀一個 line (帳目錯)
mut cu_bsel       $CU "assign b_vec         = buf_b[rptr][step * N * 8 +: N * 8];" "assign b_vec         = buf_b[wb][step * N * 8 +: N * 8];"  # 讀錯緩衝槽
mut cu_have       $CU "assign have          = (a_cnt != '0) && (b_cnt != '0);" "assign have          = (a_cnt != '0);"  # B 未到齊就餵入
# 輸出格式 (v6.3.19, BF16 planar / FP8; N >= 8)
if [ $N -ge 8 ]; then
  mut of_ot       $CU "r = ot_w ? j : i; c = ot_w ? i : j;" "r = i; c = j;"                                              # A 版面不轉置
  mut of_bf_swap  $CU "ob[OBW'(r) * OBW'(2 * N) + OBW'(c)]     <= ob_v[e][7:0];" "ob[OBW'(r) * OBW'(2 * N) + OBW'(c)]     <= ob_v[e][15:8];"   # BF16 低位元組放錯
  mut of_so_sel   $CU "wire [7:0]  so = ot_w ? so_a[" "wire [7:0]  so = !ot_w ? so_a["                                     # FP8 比例列 / 欄用反
  mut of_so_byte  $CU "so_b[i] <= rd_data[0][256 + 8 * i +: 8]; end" "so_b[i] <= rd_data[0][8 * i +: 8]; end"            # 欄比例取錯 byte
  mut of_e45      $CU "{8'h00, of_w[0] ? q5 : q4}" "{8'h00, of_w[0] ? q4 : q5}"                                          # E4M3 / E5M2 選反
  mut of_nol      $CU "wire  o_last = o8_w ? (o_ln == OLW'(N * N / 64 - 1))" "wire  o_last = 1'b0 ? (o_ln == OLW'(N * N / 64 - 1))"   # FP8 寫出 BF16 的 line 數
  mut of_noso     $CU "assign w_st0 = m_pend ? W_SC : o8_pend ? W_SO : W_OUT;" "assign w_st0 = m_pend ? W_SC : W_OUT;"   # FP8 不讀輸出比例 (非 MX)
  mut of_sc_so    $CU "wst <= o8_w ? W_SO : W_OUT;" "wst <= W_OUT;"                                                      # MX 之後不讀輸出比例
  mut of_acc      $CU "x_cmd <= cmd_acc && ((cmd_of & OFM) == 2'd0);" "x_cmd <= cmd_acc;"                                 # 輸出格式仍累加
  mut of_wrl2     $CU "assign wr_req    = (wst == W_WR && !o_w) || (wst == W_OB);" "assign wr_req    = (wst == W_WR) || (wst == W_OB);"   # W_WR 仍寫 L2 (FP32)
  mut of_pend     $CU "of_pend <= of_cmd;" "of_pend <= cmd_of;"                                                           # 輸出格式取自埠上 (下一個命令)
  mut of_ot_pend  $CU "ot_pend <= ot_cmd;" "ot_pend <= cmd_ot;"                                                           # 版面取自埠上
  mut of_os_pend  $CU "os_pend <= os_cmd;" "os_pend <= cmd_os_line;"                                                      # 輸出比例 line 取自埠上
  mut of_obptr    $CU "          if (!t_end) c_ptr <= c_ptr + 1'b1;" "          if (1'b0) c_ptr <= c_ptr + 1'b1;"         # W_OB 不前進 line 位址
  mut of_tend     $CU " || (wst == W_OB && wr_gnt && o_last)" ""                                                          # 多 tile: W_OB 寫完不接下一個 tile
  mut of_ln_rst   $CU "o_ln <= o_last ? '0 : o_ln + 1'b1;" "o_ln <= o_ln + 1'b1;"                                          # 輸出 line 計數不歸零
  mut of_wack     $CU "wire   w_ack     = (wst == W_WR) && (o_w || wr_gnt);" "wire   w_ack     = (wst == W_WR) && wr_gnt;"   # 轉換時仍等寫入 grant (卡死)
  mut of_src      $CU "u_bf (.a(g), .y(h));" "u_bf (.a(f), .y(h));"                                                       # BF16 轉換用未乘 MX 比例的值
  mut of_sel      $CU "assign wr_data   = (wst == W_OB) ? ob_line :" "assign wr_data   = 1'b0 ? ob_line :"                 # W_OB 寫出 FP32
else
  mut of_n4       $CU "of_cmd <= cmd_of & OFM;" "of_cmd <= cmd_of;"                                                # Nano 未忽略輸出格式
fi
if [ $N -eq 32 ]; then   # 雙讀取埠 (RP = 2) 與一列兩個 C line
  mut cu_no_rgnt  $CU "assign a_gnt = g0f; assign b_gnt = rd_gnt[1];" "assign a_gnt = rd_req[0] && !w_sel; assign b_gnt = rd_gnt[1];"  # A 埠不等讀取 grant
  mut cu_overflow $CU "assign a_req = run && !a_spm && (fa != '0) && (a_cnt != (PW+1)'(PF));" "assign a_req = run && !a_spm && (fa != '0);"  # A 緩衝滿仍預取
  mut cu_b_full   $CU "assign b_req = cv_r ? cv_rq : run && (fb != '0) && (b_cnt != (PW+1)'(PF));" "assign b_req = cv_r ? cv_rq : run && (fb != '0);"  # B 緩衝滿仍預取
  mut cu_hi_half  $CU "else if (out_fire) begin c_hi <= mma_out_vec[N-1:N/2];" "else if (out_fire) begin c_hi <= mma_out_vec[N/2-1:0];"  # 後半列放錯 (曾犯的錯)
  mut cu_one_half $CU "assign w_nxt    = c_half ? (lr ? w_end : W_OUT) : (x_w ? W_RD : W_WR);" "assign w_nxt    = lr ? w_end : W_OUT;"                     # 每列只寫前半
else                     # 單一讀取埠, A / B 輪流
  mut cu_no_rgnt  $CU "assign a_gnt = g0f && !sel_b; assign b_gnt = g0f && sel_b;" "assign a_gnt = rd_req[0] && !w_sel && !sel_b; assign b_gnt = rd_req[0] && !w_sel && sel_b;"  # 不等讀取 grant
  mut cu_overflow $CU "wire  a_rq1 = run && !a_spm && (fa != '0) && (a_cnt != (PW+1)'(PF));" "wire  a_rq1 = run && !a_spm && (fa != '0);"  # 緩衝滿仍預取 (覆蓋未用的 line)
  mut cu_alt      $CU "else if (g0f) f_b <= cv_r ? !sel_b : ~f_b;" "else if (rd_req[0] && !w_sel) f_b <= cv_r ? !sel_b : ~f_b;"               # 未 grant 就換軌
fi
[ $N -lt 16 ] && mut cu_slot $CU "c_line_n[slot * N * 32 +: N * 32] = mma_out_vec;" "c_line_n[0 +: N * 32] = mma_out_vec;"  # C 列放錯位置 (N=16 每列一個 line, 不適用)
# ---- npu_l2_xbar ----
mut xb_two_gnt    $XB "assign rd_gnt[m]  = rd_req[m] && rd_bv[rb] && rd_bm[rb] == MW'(m);" "assign rd_gnt[m]  = rd_req[m] && rd_bv[rb];"  # 同 bank 多個讀 grant
mut xb_no_rr      $XB "if (rd_bv[b]) rd_rr[b] <= rd_bm[b];" "if (1'b0) rd_rr[b] <= rd_bm[b];"               # 固定優先權 (可能飢餓)
mut xb_no_wrr     $XB "if (wr_bv[b]) wr_rr[b] <= wr_bm[b];" "if (1'b0) wr_rr[b] <= wr_bm[b];"               # 寫入固定優先權
mut xb_row        $XB "function automatic logic [DW-1:0] row_of(logic [25:0] l);  return DW'(npu_l2_row(l, BW, DW)); endfunction" "function automatic logic [DW-1:0] row_of(logic [25:0] l);  return DW'(npu_l2_row(l >> 1, BW, DW)); endfunction"  # bank 列位址錯
mut xb_wr_any     $XB "assign wr_gnt[m]  = wr_req[m] && wr_bv[wb] && wr_bm[wb] == WW'(m);" "assign wr_gnt[m]  = wr_req[m];"  # 寫入不仲裁
mut xb_ls_nowait  $XB "if (rd_rq[b] || wr_rq[b]) begin ls[b] <= 1'b0; wk[b] <= KW'(LS_WAKE); end" "if (rd_rq[b] || wr_rq[b]) begin ls[b] <= 1'b0; wk[b] <= '0; end"  # 喚醒不等 SRAM
mut xb_ls_nowake  $XB "if (rd_rq[b] || wr_rq[b]) begin ls[b] <= 1'b0; wk[b] <= KW'(LS_WAKE); end" "if (1'b0) begin ls[b] <= 1'b0; wk[b] <= KW'(LS_WAKE); end"  # 睡了不醒 (死結)
mut xb_ls_rdidle  $XB "else if (rd_rq[b] || wr_rq[b]) idle[b] <= '0;" "else if (wr_rq[b]) idle[b] <= '0;"  # 讀取中仍計閒置 (存取中睡著)
mut xb_ls_rdy     $XB "assign b_rdy[b]   = !ls[b] && wk[b] == '0;" "assign b_rdy[b]   = wk[b] == '0;"   # 睡眠中仍給 grant
mut xb_ls_early   $XB "else if (idle[b] == IW'(LS_IDLE - 1)) begin" "else if (idle[b] == IW'(LS_IDLE - 2)) begin"  # 提早睡
# ---- npu_core ----
# (CU 的 ICG 拿掉 !rst_n 在硬體上是等價 mutant: CU / npu_mma 的每個 flop 都是非同步 reset, reset 不需要時脈。
#  v6.3.12 之前會被抓到, 是因為 Verilator 中 rst_n 從 0 開始時沒有 negedge 事件, 非同步 reset 只在 reset 期間有時脈沿時
#  才生效 — 隨機上電狀態下結果看運氣 (NPU-0 存活、舊 X1 / NPU-4 抓到)。仍保留 !rst_n 以符合共用規則, mutant 移除)
mut core_cpl_hold  $CORE "wire cpl_load = (cpl_pend != '0) && (!cpl_valid || cpl_ready);" "wire cpl_load = (cpl_pend != '0);"  # 完成輸出不保持
mut core_gate      $CORE "assign cu_en[i] = cu_busy[i] || cu_v[i];" "assign cu_en[i] = cu_busy[i];"              # 閘控未涵蓋分派拍
mut core_dack      $CORE "assign cu_dack    = ~cpl_pend;" "assign cu_dack    = '1;"                              # 待回報槽未空就接受完成 (遺失)
[ $NCU -gt 1 ] && mut core_idle_1st  $CORE "assign cu_cand    = (cu_idle != '0) ? cu_idle : cu_free;" "assign cu_cand    = cu_free;"  # 不優先閒置 CU (NCU = 1 時等價)
mut core_fp        $CORE ".cmd_fp(head.fp)," ".cmd_fp(head.mx),"                                # 浮點旗標傳錯
[ $N -ge 8 ] && mut core_of  $CORE ".cmd_ot(head.ot)," ".cmd_ot(1'b0),"                         # 輸出版面未傳到 CU
[ $N -ge 8 ] && mut core_os  $CORE "of: cmd_of, ot: cmd_ot, os: cmd_os_line}" "of: cmd_of, ot: cmd_ot, os: cmd_s_line}"   # FP8 輸出比例 line 用成 MX 比例 line
mut core_mx        $CORE ".cmd_mx(head.mx)," ".cmd_mx(1'b0),"                                       # MX 旗標未傳到 CU
mut core_sl        $CORE ".cmd_s_line(head.sl)," ".cmd_s_line(head.c),"                               # 比例 line 傳錯
mut core_q_full    $CORE "assign cmd_ready = (q_cnt != (QW+1)'(QD));" "assign cmd_ready = 1'b1;"                # 佇列滿仍收命令
mut core_tag       $CORE "cpl_tag[i] <= cu_dtag[i];" "cpl_tag[i] <= cu_dtag[i] ^ 8'h01;"                       # 完成 id 錯
mut core_perf_wr   $CORE "perf_busy <= perf_wdata_busy; perf_steps <= perf_wdata_steps;" "perf_busy <= perf_wdata_busy; perf_steps <= perf_steps;"  # 計數器寫入無效
mut core_nt        $CORE ".cmd_nt(head.nt)," ".cmd_nt(16'd1),"                                       # tile 數未傳到 CU (v6.3.18)
mut core_spm       $CORE ".cmd_spm(head.spm)," ".cmd_spm(1'b0),"                                    # scratchpad 旗標未傳 (效能 mutant)
mut core_cv        $CORE ".cmd_cv(head.cv)," ".cmd_cv(1'b0),"                                       # 卷積旗標未傳到 CU
mut core_xb        $CORE ".cmd_xb(head.xb)," ".cmd_xb(head.xb + 32'd64),"                            # 特徵圖位址傳錯
[ $NCU -gt 1 ] && mut core_perf_multi $CORE "perf_steps <= perf_steps + 48'(\$countones(cu_feed));" "perf_steps <= perf_steps + 48'(|cu_feed);"  # 多 CU 同拍只計一次 (NCU=1 等價, 不適用)
echo "=== $CFG: $nk / $nt mutants killed"
[ "$surv" -eq 0 ] || exit 1
