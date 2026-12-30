#!/bin/bash
# NPU 向量核 mutation 測試: 每個 mutant 在 RTL 植入一個錯誤, 以 seed 1 (含窮舉解碼) 與 seed 2 的指令串執行 npu_vec_tb,
# 必須失敗 (資料不符或 SVA 失敗)。
# 用法: dv/scripts/run_vec_mutation.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
M=build/vec_mut; rm -rf $M; mkdir -p $M
python3 dv/vec/gen_vec_vectors.py $M/v1 1 6000 > /dev/null
python3 dv/vec/gen_vec_vectors.py $M/v2 2 6000 > /dev/null
FILES="rtl/common/npu_pkg.sv rtl/common/clock_gate.sv rtl/fp/fp_add.sv rtl/fp/fp_mul.sv rtl/fp/fp_narrow.sv rtl/fp/fp_widen.sv rtl/fp/sfu.sv
       rtl/fp/fp_max.sv rtl/fp/fp_small_dec.sv rtl/fp/fp_mx_scale.sv rtl/fp/fp_from_int.sv rtl/fp/fp_fma.sv rtl/fp/fp_small_enc.sv
       rtl/npu/npu_vec.sv"
nk=0; nt=0; surv=0
mut() {   # name file old new
  local n=$1 f=$2
  [ -n "${ONLY:-}" ] && ! [[ $n =~ ^(${ONLY})$ ]] && return   # ONLY=<regex>: 只跑名稱符合的 mutant
  python3 - "$3" "$4" "$M/$n.sv" "$f" <<'PY' || { echo "$n: pattern not found"; surv=1; return; }
import sys
o, nw, out, f = sys.argv[1:5]
s = open(f).read()
if s.count(o) != 1: sys.exit(1)
open(out, 'w').write(s.replace(o, nw, 1))
PY
  nt=$((nt + 1))
  local src=""; for x in $FILES; do [ "$x" = "$f" ] && src="$src $M/$n.sv" || src="$src $x"; done
  verilator --binary --timing -j "${JOBS:-4}" --assert -Wno-fatal -Wno-lint -Wno-style -Irtl/common -Irtl/fp --Mdir $M/$n.obj \
    $src dv/vec/npu_vec_sva.sv dv/vec/npu_vec_tb.sv --top-module npu_vec_tb > $M/$n.build 2>&1 \
    || { echo "$n: BUILD FAIL"; rm -rf $M/$n.obj; surv=1; return; }
  local why=""
  for v in v1 v2; do
    (cd $M && ./$n.obj/Vnpu_vec_tb +vec=$v +seed=5 > $n.$v.log 2>&1)
    if ! grep -q "TB PASS" $M/$n.$v.log || grep -q "Assertion failed" $M/$n.$v.log; then
      why="$v: $(grep -m1 -oE 'MISMATCH [a-z]+|u_sva\.[A-Za-z_.0-9\[\]]*' $M/$n.$v.log)"; break
    fi
  done
  rm -rf $M/$n.obj
  if [ -z "$why" ]; then echo "$n: SURVIVED"; surv=1; else nk=$((nk + 1)); echo "$n: killed ($why)"; fi
}
V=rtl/npu/npu_vec.sv D=rtl/fp/fp_small_dec.sv S=rtl/fp/fp_mx_scale.sv I=rtl/fp/fp_from_int.sv X=rtl/fp/fp_max.sv
# ---- npu_vec: 解碼 / 交握 / 寫回 / 格式選擇 ----
mut vec_ill_op   $V "wire illegal = (ins.op > VOP_RNG) ||" "wire illegal = 1'b0 ||"                           # op 15 不報錯
mut vec_ill_ld   $V "(ins.op == VOP_LD && ins.fn == 3'd7) ||" ""                                                # LD fn 7 當合法
mut vec_ill_st   $V "(ins.op == VOP_ST && ins.fn > 3'd5)" "(ins.op == VOP_ST && ins.fn > 3'd6)"                 # ST fn 6 當合法
mut vec_ill_sfu  $V "(ins.op == VOP_SFU && ins.fn > 3'd5)" "(ins.op == VOP_SFU && ins.fn > 3'd6)"               # SFU fn 6 當合法
mut vec_rdy_ld   $V "assign ins_ready = is_ld ? rd_gnt" "assign ins_ready = is_ld ? 1'b1"                       # 不等讀取 grant
mut vec_rdy_st   $V "is_st ? wr_gnt : 1'b1;" "is_st ? 1'b1 : 1'b1;"                                             # 不等寫入 grant
mut vec_we_st    $V "ins.op != VOP_NOP && ins.op != VOP_ST &&" "ins.op != VOP_NOP &&"                          # ST 也寫暫存器
mut vec_err      $V "    else if (err_clr)          err <= 1'b0;" "    else                       err <= 1'b0;"   # err 不黏著 (每拍清除)
mut vec_part16   $V "rd_data[256 * ins.part[0] +: 256]" "rd_data[256 * ins.part[1] +: 256]"                      # 16 bit 格式 part 選錯
mut vec_part4    $V "rd_data[64 * ins.part +: 64]" "rd_data[64 * ins.part[1:0] +: 64]"                           # FP4 part 少一位
mut vec_sub      $V "b[i][31] ^ (ins.op == VOP_SUB)" "b[i][31]"                                                  # SUB 不取負
mut vec_mx_sel   $V "3'd5:    d_mx = {d_e5, 1'b0};" "3'd5:    d_mx = d_e4;"                                      # E5M2 用 E4M3 解碼
mut vec_fp16     $V ".BIAS(15), .SP(0)) u_h" ".BIAS(15), .SP(1)) u_h"                                             # FP16 特殊值規則錯
mut vec_int      $V "3'd3:    ld_v[i] = d_i;" "3'd3:    ld_v[i] = rd_data[32*i +: 32];"                         # INT32 不轉換
mut vec_tree_s   $V ".a(ts[2*k]), .b(ts[2*k+1])" ".a(ts[2*k]), .b(ts[2*k])"                                      # 歸約和取錯節點
mut vec_tree_m   $V ".a(tm[2*k]), .b(tm[2*k+1])" ".a(tm[2*k+1]), .b(tm[2*k+1])"                                  # 歸約 max 取錯節點
mut vec_gate     $V ".en(we && ins.vd == 3'(r))" ".en(we && ins.vd == 3'(r) && ins.op != VOP_SPLAT)"              # clock gate 漏開 (SPLAT 寫不進)
mut vec_st_bf    $V ".a(b[i]), .y(st_bf[VL+i])" ".a(a[i]), .y(st_bf[VL+i])"                                       # BF16 儲存的後半取錯
mut vec_st_fmt   $V "      3'd0:    wr_data = 512'(a);" "      3'd0:    wr_data = 512'(st_bf);"                  # FP32 儲存成 BF16
mut vec_ill_tk   $V "(ins.op == VOP_TOPK && ins.fn > 3'd1)" "(ins.op == VOP_TOPK && ins.fn > 3'd2)"               # TOPK fn 2 當合法
mut vec_ill_tkop $V "wire illegal = (ins.op > VOP_RNG) ||" "wire illegal = (ins.op > VOP_CMP) ||"                # RNG 當非法
mut vec_tk_fn    $V "VOP_TOPK: wd = ins.fn[0] ? tk_i : tk_v;" "VOP_TOPK: wd = tk_v;"                              # 索引指令寫值
mut vec_tk_base  $V "~(ins.imm + 32'(i))" "~(ins.imm)"                                                            # 候選索引沒加 lane
mut vec_tk_tie   $V "~(ins.imm + 32'(i))" "(ins.imm + 32'(i))"                                                    # 同值時索引大者在前
mut vec_tk_cur   $V "~c[i]};" "~b[i]};"                                                                           # 目前的索引表取錯暫存器
mut vec_tk_vd    $V "c = vr[RW'(ins.vd)];" "c = vr[RW'(ins.va)];"                                                  # 索引表讀錯埠
mut vec_tk_neg   $V "a[i][31] ? ~a[i] : {1'b1, a[i][30:0]}" "{~a[i][31], a[i][30:0]}"                              # 負數當 sign-magnitude 比較
mut vec_tk_dec   $V "ky[i][63] ? {1'b0, ky[i][62:32]}" "ky[i][63] ? {1'b1, ky[i][62:32]}"                          # 鍵還原成值時符號錯
mut vec_tk_dir   $V "localparam bit DN = ((i >> p) & 1) == 0;" "localparam bit DN = 1'b1;"                      # 每段都降序
mut vec_tk_merge $V "(as[i] > bs[N-1-i]) ? as[i] : bs[N-1-i]" "(as[i] > bs[i]) ? as[i] : bs[i]"                    # 合併前沒有反轉 b
mut vec_rsum     $V "VOP_RSUM: wd = {VL{ts[2*VL-2]}};" "VOP_RSUM: wd = {VL{ts[2*VL-3]}};"                         # 歸約少最後一層
# ---- npu_vec 訓練指令 (v6.3.19) ----
mut tr_ill_fma   $V "(ins.op == VOP_FMA && ins.fn > 3'd3)" "(ins.op == VOP_FMA && ins.fn > 3'd4)"               # FMA fn 4 當合法
mut tr_ill_cmp   $V "(ins.op == VOP_CMP && ins.fn > 3'd6)" "(ins.op == VOP_CMP && ins.fn > 3'd7)"               # CMP fn 7 當合法
mut tr_ill_rng   $V "(ins.op == VOP_RNG && ins.fn > 3'd2)" "(ins.op == VOP_RNG && ins.fn > 3'd3)"               # RNG fn 3 當合法
mut tr_stg       $V "wire st_stg  = st_half && !ins.part[0];" "wire st_stg  = st_half && ins.part[0];"           # 前 / 後半顛倒
mut tr_half_fn   $V "wire st_half = ins.fn >= 3'd3;" "wire st_half = ins.fn >= 3'd4;"                             # E4M3 當整個 line
mut tr_seed_we   $V " && !(ins.op == VOP_RNG && ins.fn == 3'd1);" ";"                                             # SEED 也寫 vd
mut tr_rng_we    $V "ins.op == VOP_RNG && ins.fn <= 3'd1;" "ins.op == VOP_RNG && ins.fn == 3'd0;"                 # SEED 不設定狀態
mut tr_fma_np    $V ".np(ins.fn[1]), .nc(ins.fn[0])" ".np(ins.fn[0]), .nc(ins.fn[1])"                             # 取負的位元對調
mut tr_fma_c     $V ".b(b[i]), .c(c[i])," ".b(b[i]), .c(b[i]),"                                                   # 加數取錯暫存器
mut tr_lt_neg    $V "az[31] ? (az[30:0] > bz[30:0])" "az[31] ? (az[30:0] < bz[30:0])"                             # 負數比較方向錯
mut tr_lt_sign   $V "(az[31] != bz[31]) ? az[31]" "(az[31] != bz[31]) ? bz[31]"                                   # 異號時方向錯
mut tr_cmp_daz   $V "wire [31:0] az = (a[i][30:23] == '0) ? 32'd0 : a[i];" "wire [31:0] az = a[i];"            # 比較未 DAZ (−0 ≠ +0)
mut tr_cmp_nan   $V "wire c_eq = !nan_ab && az == bz;" "wire c_eq = az == bz;"                                    # NaN == NaN
mut tr_le        $V "(c_lt || c_eq) ? 32'h3F80_0000" "(c_lt) ? 32'h3F80_0000"                                      # LE 當 LT
mut tr_sel       $V "(c[i][30:0] != '0) ? a[i] : b[i]" "(c[i] != '0) ? a[i] : b[i]"                                # −0 當真
mut tr_abs       $V "3'd4:    cmp_v[i] = {1'b0, a[i][30:0]};" "3'd4:    cmp_v[i] = a[i];"                         # ABS 不清符號
mut tr_min_nan   $V "(mn == 32'h7FC0_0000) ? mn :" "1'b0 ? mn :"                                                   # MIN 的 NaN 變 −qNaN
mut tr_mxsc_clp  $V "xs[8] ? 8'h00 : xs[7:0]" "xs[7:0]"                                                           # MX 比例沒有下限
mut tr_mxsc_ff   $V "(a[i][30:23] == 8'hFF) ? 8'hFF :" "1'b0 ? 8'hFF :"                                           # inf / NaN 的比例不是 NaN
mut tr_sr_carry  $V "rng_v[i] = {a[i][31], sr_t[30:16], 16'd0};" "rng_v[i] = {a[i][31], a[i][30:23], sr_t[22:16], 16'd0};"  # 隨機捨入不進位到指數
mut tr_sr_daz    $V "else if (a[i][30:23] == '0) rng_v[i]" "else if (1'b0) rng_v[i]"                               # 次正規未 DAZ
mut tr_sr_bits   $V "{15'd0, b[i][15:0]}" "{15'd0, b[i][31:16]}"                                                   # 亂數取錯位元
mut tr_xs        $V "t = x ^ (x << 13);" "t = x ^ (x << 12);"                                                     # xorshift 位移錯
mut tr_seed_k    $V "rs[i] <= ((a[i] ^ K) == '0) ? K : a[i] ^ K;" "rs[i] <= (a[i] == '0) ? K : a[i];"             # 種子不混入 lane 常數
mut tr_seed_zero $V "rs[i] <= ((a[i] ^ K) == '0) ? K : a[i] ^ K;" "rs[i] <= a[i] ^ K;"                             # 種子為 0 時卡在 0
mut tr_rng_rst   $V "if (!rst_n)                 rs[i] <= K;" "if (!rst_n)                 rs[i] <= ~K;"         # reset 值錯
mut tr_rcg       $V ".en(rng_we || !rst_n)" ".en(rng_we)"                                                          # reset 期間 RNG 時脈關閉
mut tr_pl_hi     $V "+ G + e % G) +: 8] = st_bf[e][15:8];" "+ G + e % G) +: 8] = st_bf[e][7:0];"                 # 高位元組放成低位元組
mut tr_pl_grp    $V "assign st_pl[gc][8 * (2 * G * (e / G) + e % G) +: 8]" "assign st_pl[gc][8 * (G * (e / G) + e % G) +: 8]"  # 組間距少一倍
mut tr_pl_sel    $V "3'd2:    wr_data = st_pl[ins.imm[1:0]];" "3'd2:    wr_data = st_pl[0];"                     # 組大小固定
mut tr_q8_idx    $V "2'd1:    sc = cb[e % 8];" "2'd1:    sc = cb[e % 4];"                                            # 比例索引錯
mut tr_q8_con    $V "if (ins.imm[2])            sc = cb[0];" "if (ins.imm[2])            sc = cb[1];"              # 共用比例取錯位元組
mut tr_q8_fmt    $V "(ins.fn == 3'd3) ? 256'(h_e4) : (ins.fn == 3'd4) ? 256'(h_e5)" "(ins.fn == 3'd3) ? 256'(h_e5) : (ins.fn == 3'd4) ? 256'(h_e4)"  # E4M3 / E5M2 對調
mut tr_b8        $V "assign h_b8[e] = x[7:0];" "assign h_b8[e] = x[15:8];"                                          # 位元組打包取錯位元
mut tr_half_ord  $V "default: wr_data = {half, stg};" "default: wr_data = {stg, half};"                            # 兩半顛倒
mut tr_stg_gate  $V "clock_gate u_scg (.clk(clk), .en(stg_we)," "clock_gate u_scg (.clk(clk), .en(1'b0),"         # 暫存的時脈不開
mut tr_half_v    $V "!(stg_v && stg_ln == ins.line && stg_fn == ins.fn)" "!(1'b1 && stg_ln == ins.line && stg_fn == ins.fn)"   # 後半不看有效位元
mut tr_half_ln   $V "!(stg_v && stg_ln == ins.line && stg_fn == ins.fn)" "!(stg_v && stg_fn == ins.fn)"                       # 不比 line
mut tr_half_fn   $V "!(stg_v && stg_ln == ins.line && stg_fn == ins.fn)" "!(stg_v && stg_ln == ins.line)"                     # 不比 fn
mut tr_half_use  $V "else if (stg_use || err_clr) stg_v <= 1'b0;" "else if (err_clr) stg_v <= 1'b0;"                           # 前半可用多次
mut tr_half_clr  $V "else if (stg_use || err_clr) stg_v <= 1'b0;" "else if (stg_use) stg_v <= 1'b0;"                           # 新命令不清除
mut tr_half_rst  $V "if (!rst_n)       stg_v <= 1'b0;" "if (!rst_n)       stg_v <= 1'b1;"                                       # reset 後有效
mut tr_half_err  $V "else if (fire && (illegal || (ins.op == VOP_ST && st_bad))) err" "else if (fire && illegal) err"           # 不合法的後半不設 err
mut tr_half_wr   $V "&& !st_stg && !st_bad;" "&& !st_stg;"                                                                   # 不合法的後半照樣寫入
mut tr_half_tag  $V "begin stg <= half; stg_ln <= ins.line; stg_fn <= ins.fn; end" "begin stg <= half; stg_fn <= ins.fn; end"  # 不記 line
# ---- fp_fma / fp_small_enc (以 fma_tb 執行) ----
python3 dv/vec/gen_fma_vectors.py $M/f1 1 40000 > /dev/null
mut_f() {   # name file old new
  local n=$1 f=$2
  python3 - "$3" "$4" "$M/$n.sv" "$f" <<'PY' || { echo "$n: pattern not found"; surv=1; return; }
import sys
o, nw, out, f = sys.argv[1:5]
s = open(f).read()
if s.count(o) != 1: sys.exit(1)
open(out, 'w').write(s.replace(o, nw, 1))
PY
  nt=$((nt + 1))
  local src="rtl/fp/fp_fma.sv rtl/fp/fp_small_enc.sv"; src=${src/$f/$M/$n.sv}
  verilator --binary --timing -j "${JOBS:-4}" --assert -Wno-fatal -Wno-lint -Wno-style --Mdir $M/$n.obj \
    $src dv/vec/fma_tb.sv --top-module fma_tb > $M/$n.build 2>&1 || { echo "$n: BUILD FAIL"; rm -rf $M/$n.obj; surv=1; return; }
  (cd $M && ./$n.obj/Vfma_tb +vec=f1 > $n.log 2>&1)
  rm -rf $M/$n.obj
  if grep -q "TB PASS" $M/$n.log; then echo "$n: SURVIVED"; surv=1
  else nk=$((nk + 1)); echo "$n: killed ($(grep -m1 -oE 'MISMATCH [a-z]+' $M/$n.log))"; fi
}
F=rtl/fp/fp_fma.sv Q=rtl/fp/fp_small_enc.sv
mut_f fma_jam    $F "align = t[W+47:48] | W'(t[47:0] != '0);" "align = t[W+47:48];"                              # 掉出視窗的位元沒併成 sticky
mut_f fma_far    $F "align = {{(W-1){1'b0}}, x != '0};" "align = '0;"                                              # 相距很遠的項整個丟掉
mut_f fma_rne    $F "25'(g && (st || m24[0]))" "25'(g)"                                                             # 平手不偶數化
mut_f fma_sticky $F "wire         st  = nm[W-26:1] != '0;" "wire         st  = nm[W-26:2] != '0;"                # sticky 少一位
mut_f fma_zsign  $F "y = {sp && sc, 31'd0};" "y = {sp || sc, 31'd0};"                                               # x − x 得 −0
mut_f fma_infinf $F "(inf_p && ic && sp != sc)" "(1'b0)"                                                           # inf − inf 不是 NaN
mut_f fma_ftz    $F "< 10'd203;" "< 10'd202;"                                                                       # FTZ 邊界錯一個
mut_f fma_ovf    $F "else if (be >= 10'd255)" "else if (be >= 10'd256)"                                            # 溢位邊界錯一個
mut_f fma_tsel   $F "wire [9:0]  T = (zp || (!zc && 10'(tc) > tp))" "wire [9:0]  T = ((!zc && 10'(tc) > tp))"        # 乘積為 0 時仍以乘積定視窗
mut_f fma_carry  $F "10'(L) + 10'(m) + 10'(mr[24]) - 10'd202;" "10'(L) + 10'(m) - 10'd202;"                          # 捨入進位不加指數
mut_f fma_sub    $F "wire          rs  = !sub ? sp : p_ge ? sp : sc;" "wire          rs  = sp;"                        # 減法結果符號錯
mut_f fma_daz    $F "wire za = ea == '0, zb = eb == '0, zc = ec == '0;" "wire za = 1'b0, zb = eb == '0, zc = ec == '0;"  # a 未 DAZ
mut_f enc_sat    $Q "else if (e == 8'hFF || (e != '0 && sat))" "else if (e == 8'hFF)"                               # 指數過大未飽和 (碼溢位)
# (sat 門檻改成 KMAX + 1 是等價 mutant: k = KMAX + 1 的碼必定 > MAXC, 由碼的比較飽和)
mut_f enc_sub    $Q ": (dsh > 10'd40) ? 6'd40 : 6'(dsh);" ": (dsh > 10'd40) ? 6'd40 : 6'(dsh - 10'd1);"           # 次正規少移一位
mut_f enc_tie    $Q "(M+2)'(g && (st || q[0]))" "(M+2)'(g && st)"                                                  # 平手捨去
mut_f enc_maxc   $Q "else if (code > CW'(MAXC))                     y = {s, MAXC};" ""                              # 捨入超過最大值不飽和
mut_f enc_nan    $Q "if (scale == 8'hFF || (e == 8'hFF && f != '0)) y = NANC;" "if (e == 8'hFF && f != '0) y = NANC;"  # 比例 NaN 未處理
mut_f enc_inf    $Q "else if (e == 8'hFF || (e != '0 && sat))       y = {s, MAXC};" "else if (e != '0 && sat)       y = {s, MAXC};"  # inf 未飽和
mut_f enc_daz    $Q "else if (e == '0)                              y = {s, 7'd0};" ""                              # 次正規輸入未 DAZ
mut_f enc_bias   $Q "localparam logic [9:0] KMIN = 10'(512 + 1 - BIAS);" "localparam logic [9:0] KMIN = 10'(512 - BIAS);"  # 最小正規指數偏一
# ---- fp_small_dec ----
mut dec_sub_exp  $D "8'(128 - BIAS) - 8'(sh)" "8'(127 - BIAS) - 8'(sh)"                                          # 次正規指數錯
mut dec_sub_frac $D "M'(fr << sh)" "M'(fr << (sh - 1))"                                                          # 次正規尾數少移一位
mut dec_norm_exp $D "8'(ex) + 8'(127 - BIAS)" "8'(ex) + 8'(128 - BIAS)"                                          # 正規指數偏一
mut dec_e4_nan   $D "(ex == '1 && fr == '1) ? QN" "(ex == '1) ? QN"                                               # E4M3 把 448 等當 NaN
mut dec_inf      $D "((fr != '0) ? QN : {s, 8'hFF, M'(0)})" "QN"                                                  # IEEE inf 變 NaN
mut dec_zero     $D "if (ex == '0 && fr == '0) yv = {s, 8'd0, M'(0)};" "if (ex == '0 && fr == '0) yv = '0;"      # -0 變 +0
# ---- fp_mx_scale ----
mut sc_nan       $S "if (scale == 8'hFF)            y = QN;" "if (1'b0)            y = QN;"                      # 比例 NaN 未處理
mut sc_ovf       $S "else if (be > 10'sd254)" "else if (be > 10'sd255)"                                           # 溢位邊界錯一個
mut sc_ftz       $S "else if (be < 10'sd1)" "else if (be < 10'sd0)"                                               # FTZ 邊界錯一個
mut sc_bias      $S "- 10'sd127;" "- 10'sd126;"                                                                   # 比例偏一
mut sc_special   $S "else if (e == 8'hFF || e == '0) y = x;" "else if (e == 8'hFF) y = x;"                       # 0 被縮放 (FTZ 判斷錯)
# ---- fp_from_int ----
mut int_tie      $I "((|n[6:1]) || n[8])" "(|n[6:1])"                                                            # 平手不偶數化
mut int_carry    $I "8'(158 - lz) + 8'(q[23])" "8'(158 - lz)"                                                    # 捨入進位不加指數
mut int_abs      $I "wire [31:0] m = s ? -a : a;" "wire [31:0] m = s ? ~a : a;"                                  # 負數絕對值少 1
mut int_sticky   $I "(|n[6:1])" "(|n[6:2])"                                                                      # sticky 少一位
# ---- fp_max ----
mut max_zero     $X "(ad[31] != bd[31]) ? !ad[31]" "(ad[31] != bd[31]) ? ad[31]"                                  # 異號時取負者
mut max_neg      $X "(ad[31] ? (ad[30:0] < bd[30:0])" "(ad[31] ? (ad[30:0] > bd[30:0])"                          # 負數比較方向錯
mut max_daz      $X "wire [31:0] ad = (a[30:23] == '0) ? {a[31], 31'd0} : a;" "wire [31:0] ad = a;"              # 次正規數未 DAZ
mut max_nan      $X "(nan_a || nan_b)" "(nan_a)"                                                                 # b 為 NaN 未處理
# ---- npu_vec_eng (以引擎 TB 執行: 多命令程式, 隨機 grant) ----
python3 dv/vec/gen_eng_vectors.py $M/e1 1 60 > /dev/null
python3 dv/vec/gen_eng_vectors.py $M/e2 2 60 > /dev/null
mut_e() {   # name old new
  local n=$1
  python3 - "$2" "$3" "$M/$n.sv" rtl/npu/npu_vec_eng.sv <<'PY' || { echo "$n: pattern not found"; surv=1; return; }
import sys
o, nw, out, f = sys.argv[1:5]
s = open(f).read()
if s.count(o) != 1: sys.exit(1)
open(out, 'w').write(s.replace(o, nw, 1))
PY
  nt=$((nt + 1))
  verilator --binary --timing -j "${JOBS:-4}" --assert -Wno-fatal -Wno-lint -Wno-style -Irtl/common -Irtl/fp --Mdir "$M/$n.obj" \
    $FILES dv/vec/npu_vec_sva.sv "$M/$n.sv" dv/vec/npu_vec_eng_sva.sv dv/vec/npu_vec_eng_tb.sv --top-module npu_vec_eng_tb \
    > "$M/$n.build" 2>&1 || { echo "$n: BUILD FAIL"; rm -rf "${M:?}/${n:?}.obj"; surv=1; return; }
  local why=""
  for v in e1 e2; do
    (cd "$M" && "./$n.obj/Vnpu_vec_eng_tb" +vec=$v +seed=3 +gnt_p=60 > "$n.$v.log" 2>&1)
    if ! grep -q "TB PASS" "$M/$n.$v.log" || grep -q "Assertion failed" "$M/$n.$v.log"; then
      why="$v: $(grep -m1 -oE 'MISMATCH [a-z]+|ERROR: [a-z ]+|u_sva\.[A-Za-z_.0-9\[\]]*' "$M/$n.$v.log")"; break
    fi
  done
  if [ -z "$why" ]; then   # 隨機上電狀態 (未 reset 的儲存為隨機值)
    (cd "$M" && "./$n.obj/Vnpu_vec_eng_tb" +vec=e1 +seed=4 +gnt_p=60 +verilator+rand+reset+2 +verilator+seed+2 > "$n.rand.log" 2>&1)
    if ! grep -q "TB PASS" "$M/$n.rand.log" || grep -q "Assertion failed" "$M/$n.rand.log"; then
      why="random power-up: $(grep -m1 -oE 'MISMATCH [a-z]+|ERROR: [a-z ]+|u_sva\.[A-Za-z_.0-9\[\]]*' "$M/$n.rand.log")"
    fi
  fi
  rm -rf "${M:?}/${n:?}.obj"
  if [ -z "$why" ]; then echo "$n: SURVIVED"; surv=1; else nk=$((nk + 1)); echo "$n: killed ($why)"; fi
}
mut_e eng_hold    "wire  f_sel  = f_pend || (f_want && !v_rd_req);" "wire  f_sel  = f_want && !v_rd_req;"            # 預取請求不保持 (曾犯的錯)
# (取指優先於 npu_vec 的讀取 = 等價 mutant: npu_vec 的 LD 等待中時取指條件不會改變, 不會換主端, 只改先後)
mut_e eng_slot    "  assign ins = npu_vec_ins_t'(fb[fr][128 * slot +: 77]);" "  assign ins = npu_vec_ins_t'(fb[fr][128 * slot +: 76]);"  # 指令少一位
mut_e eng_nf      "nf <= (nf > 16'd4) ? nf - 16'd4 : '0;" "nf <= (nf > 16'd4) ? nf - 16'd3 : '0;"                 # 剩餘取指數錯
mut_e eng_pc      "fv[fw] <= 1'b1; fw <= !fw; pc <= pc + 26'd1;" "fv[fw] <= 1'b1; fw <= !fw; pc <= pc + 26'd2;"   # 取指位址跳過
mut_e eng_fw      "fv[fw] <= 1'b1; fw <= !fw; pc <= pc + 26'd1;" "fv[fw] <= 1'b1; pc <= pc + 26'd1;"              # 寫入緩衝不輪換
mut_e eng_done    "  wire  last = fire && ni == 16'd1;" "  wire  last = fire && ni == 16'd2;"                       # 少執行一個指令
mut_e eng_errclr  ".err(v_err), .err_clr(start)," ".err(v_err), .err_clr(1'b0),"                                  # 命令開始不清 err
mut_e eng_ready   "  assign cmd_ready = !act && !done;" "  assign cmd_ready = !act;"                                # done 拍又接受命令
mut_e eng_gate    "  wire  en = act || cmd_valid || done;" "  wire  en = act || cmd_valid;"                       # done 拍時脈關閉
mut_e eng_vgnt    "  assign v_rd_gnt = !f_sel && v_rd_req && rd_gnt;" "  assign v_rd_gnt = v_rd_req && rd_gnt;"     # 取指的 grant 也給 npu_vec
mut_e eng_icg_rst ".en(en || !rst_n)" ".en(en)"                                                   # reset 期間時脈關閉 (隨機上電時不清除)
echo "=== vec mutation: $nk / $nt mutants killed"
[ $surv -eq 0 ] && [ $nk -eq $nt ]
