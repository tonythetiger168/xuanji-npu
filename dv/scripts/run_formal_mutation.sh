#!/bin/bash
# 形式驗證的 mutation 檢查: 每個 mutant 在 RTL 植入一個錯誤, 證明必須失敗 (FAIL 或 UNKNOWN = 歸納找到反例);
# 若 mutant 仍「證明通過」, 代表性質太弱或證明是空的。
# 需求同 run_formal.sh (z3 >= 4.12: 舊版 4.8 在此問題上會當掉)
set -uo pipefail
cd "$(dirname "$0")/../.."
export LANG=C.UTF-8 LC_ALL=C.UTF-8
# 每次執行一個新的目錄 (mktemp 獨佔建立, 並行執行不會共用; 不刪前一次的證據); 跑完才把 latest 原子地指過來
if [ -z "${SELFTEST:-}" ]; then
mkdir -p build/formal_mut
M=$(mktemp -d "build/formal_mut/$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse HEAD 2>/dev/null || echo nogit)$(git diff --quiet 2>/dev/null || echo -dirty).XXXXXX") || exit 2
GEN=$(basename $M)
fi
[ -z "${SELFTEST:-}" ] && { echo "generation $GEN"; echo "commit $(git rev-parse HEAD 2>/dev/null)"; echo "argv $0 $*"; echo "ONLY=${ONLY:-} BMC_DEPTH=${BMC_DEPTH:-}";
  for t in sby sv2v yosys-abc yowasp-yosys z3; do echo "tool $t $(command -v $t) $(sha256sum $(command -v $t) 2>/dev/null | cut -d' ' -f1)"; done
  echo "depth policy: BMC depth npu_dma / npu_ss_dma ${BMC_DEPTH:-8} (ind_nohold 10), other blocks ${BMC_OTHER:-10}, prove-error fallback ${BMC_PLAIN:-12};"
  echo "  depth 16 / 30 configurations of earlier runs: baseline NOT_RUN (timed out at 30 min), nothing here is claimed at those depths"; } > $M/receipt.txt
nk=0; nt=0; surv=0; nu=0
declare -A BASE                          # 實際用到的 BMC 設定 (區塊|define|深度|extra): 最後逐一跑無 mutant 的基準
mut() {   # block rtl name old new
  local b=$1 f=$2 n=$1.$3                 # 名稱加區塊前綴 (不同區塊可用同名 mutant, 工作目錄不互相覆蓋)
  [ -n "${ONLY:-}" ] && [ "$b" != "$ONLY" ] && return   # ONLY=<區塊>: 只跑該區塊的 mutant
  python3 - "$4" "$5" "$M/$n.sv" "$f" <<'PY' || { nt=$((nt + 1)); mkdir -p $M/$n; record "$n" PATTERN_NOT_FOUND "mutation pattern not in RTL"; return; }
import sys
o, nw, out, f = sys.argv[1:5]
s = open(f).read()
if o not in s: sys.exit(1)
open(out, 'w').write(s.replace(o, nw, 1))
PY
  nt=$((nt + 1)); mkdir -p $M/$n
  local extra=""; [ -f formal/$b/stubs.sv ] && extra=formal/$b/stubs.sv   # 子模組契約替身
  [ "$b" = orca_npu_ss ] && extra="$extra rtl/npu/npu_l2_arb2.sv"           # 真的仲裁器 (不是替身)
  [ "$b" = npu_dma_mc ] && extra="$extra rtl/npu/npu_rr_lock.sv"           # 真的埠選擇器
  [ "$b" = npu_ss_regs ] && extra="$extra rtl/common/ret_shadow.sv"   # retention 影子
  sv2v -DFORMAL -DFORMAL_TOP_$b -E Assert -Irtl/common rtl/common/npu_pkg.sv $extra $M/$n.sv > $M/$n/$b.v
  cp formal/$b/$b.sby $M/$n/
  (cd $M/$n && echo "sby argv: sby -f $b.sby prove (sv2v -DFORMAL -DFORMAL_TOP_$b -E Assert rtl/common/npu_pkg.sv $extra $n.sv)" > argv.txt; timeout 1800 sby -f $b.sby prove > sby.log 2>&1; echo "sby rc $?" >> argv.txt)
  # 嚴格分類 (每個 mutant 一個結果, 寫進 $M/receipt.txt, 含原始 log 的 sha256):
  #   killed      = prove 的 basecase 反例 (DONE FAIL), 或 BMC 找到埠層級 / 原設定的反例
  #   UNKNOWN     = 只有歸納失敗、BMC 在深度內沒有反例 → 不算 kill (non-pass)
  #   SURVIVED    = prove 通過
  #   INCONCLUSIVE= 逾時 / 工具錯誤 (non-pass)
  local st why log=$M/$n/sby.log
  if grep -qE "DONE \(FAIL" $log && ! [[ "$b" =~ ^(npu_l2_xbar|npu_ss_dma|npu_dma|npu_rr_lock|npu_dma_mc)$ ]]; then
    local tr; tr=$(ls $M/$n/${b}_prove/engine_*/trace*.vcd 2>/dev/null | head -1)
    if [ -n "$tr" ] && [ -s "$tr" ]; then st=killed; why="prove basecase counterexample (${tr#$M/})"
    else st=INCONCLUSIVE; why="prove FAIL but no counterexample trace file"; fi
  elif grep -qE "DONE \((FAIL|UNKNOWN)" $log; then
    # 歸納失敗 (或含輔助不變式的區塊): 以 BMC 確認真的反例。輔助不變式引用內部狀態的區塊拿掉輔助不變式, 只看埠層級性質
    local def=""; [[ "$b" =~ ^(npu_l2_xbar|npu_ss_dma|npu_dma|npu_rr_lock|npu_dma_mc)$ ]] && def="-DFORMAL_NO_HELPER"
    sv2v -DFORMAL -DFORMAL_TOP_$b $def -E Assert -Irtl/common rtl/common/npu_pkg.sv $extra $M/$n.sv > $M/$n/bmc_$b.v
    local d=${BMC_OTHER:-10}; [[ "$b" =~ ^(npu_ss_dma|npu_dma)$ ]] && d=${BMC_DEPTH:-8}
    BASE["$b|$def|$d|$extra|$f"]=1
    abc_bmc $M/$n $b $d; st=$BMC_ST; why=$BMC_WHY
    [ "$st" = nocex ] && { st=UNKNOWN; why="induction only; BMC depth $d found no counterexample"; }
  elif grep -q "DONE (PASS" $log; then st=SURVIVED; why="prove PASS"
  else
    BASE["$b||${BMC_PLAIN:-12}|$extra|$f"]=1
    abc_bmc_plain $M/$n $b ${BMC_PLAIN:-12}; st=$BMC_ST; why="prove timeout/error; $BMC_WHY"
    [ "$st" = nocex ] && st=INCONCLUSIVE
  fi
  record "$n" "$st" "$why"
}
# BMC: 用 sby 產生 AIGER 模型後直接跑 yosys-abc bmc3 (yowasp sby 的 abc 引擎在讀見證對照表時會當掉, 不用它的結果)
abc_run() {   # dir depth -> BMC_ST (killed / nocex / INCONCLUSIVE), BMC_WHY
  local dir=$1 d=$2 aig
  aig=$(ls $dir/*_bmc/model/design_aiger.aig 2>/dev/null | head -1)
  if [ -n "$aig" ] && [ ! -s "$aig" ] && [ -f "${aig%.aig}.ys" ]; then
    # AIGER 後端拒絕 x / z 常數 ('Design contains x or z bits'): 換成自由輸入 (setundef -anyseq, 過度近似; 基準檢查確認不會因此出現假反例)
    local md; md=$(dirname "$aig")
    sed 's/^write_aiger/setundef -anyseq\nwrite_aiger/; s/design_aiger\./design_aigfix./g' "${aig%.aig}.ys" > $md/fix.ys
    (cd $md && timeout 1800 yowasp-yosys -q fix.ys > fix.log 2>&1; echo "yosys(fix x/z -> anyseq) rc $?" >> ../../argv.txt)
    aig=$md/design_aigfix.aig
  fi
  if [ -z "$aig" ] || [ ! -s "$aig" ]; then BMC_ST=INCONCLUSIVE; BMC_WHY="no AIGER model (sby error, see bmc.log)"; return; fi
  rm -f $dir/cex.aiw
  echo "abc argv: yosys-abc -c 'read_aiger $aig; fold; strash; bmc3 -F $d -v; write_cex -a -t $dir/cex.aiw'" >> $dir/argv.txt
  timeout 1800 yosys-abc -c "read_aiger $aig; fold; strash; bmc3 -F $d -v; write_cex -a -t $dir/cex.aiw" > $dir/abc.log 2>&1
  local rc=$?; echo "abc rc $rc" >> $dir/argv.txt
  classify_abc $dir/abc.log $rc $d
  if [ "$BMC_ST" = killed ]; then   # 反例必須能在另一個 ABC 行程裡, 對同一個 AIGER 模型讀回並重放成功
    timeout 600 yosys-abc -c "read_aiger $aig; fold; strash; read_cex $dir/cex.aiw" > $dir/replay.log 2>&1; local rr=$?
    echo "abc replay argv: yosys-abc -c 'read_aiger $aig; fold; strash; read_cex $dir/cex.aiw' rc $rr" >> $dir/argv.txt
    if [ ! -s $dir/cex.aiw ] || [ $rr -ne 0 ] || ! grep -q "Counter-example verification succeeded" $dir/replay.log; then
      BMC_ST=INCONCLUSIVE; BMC_WHY="BMC reported a counterexample but witness cex.aiw missing or replay failed (replay.log)"
    else BMC_WHY="$BMC_WHY, replayed"; fi
  fi
}
# ABC 結果分類 (也供離線自我測試): 反例 / 跑滿 d 拍且 rc = 0 才算沒有反例 / 其餘 (工具錯誤、逾時、提早結束) 都不算
classify_abc() {   # log rc depth -> BMC_ST, BMC_WHY
  local log=$1 rc=$2 d=$3
  if [ "$rc" -eq 0 ] && grep -qE "Output [0-9]+ of miter .* was asserted in frame [0-9]+" $log; then
    BMC_ST=killed; BMC_WHY="BMC counterexample ($(grep -oE 'frame [0-9]+' $log | head -1), witness cex.aiw)"
  elif [ "$rc" -eq 0 ] && grep -qE "^No output asserted in $d frames\." $log; then
    BMC_ST=nocex; BMC_WHY="no counterexample in all $d frames"
  elif [ "$rc" -eq 0 ] && grep -qE "^Explored all reachable states after completing [0-9]+ frames\." $log && ! grep -q "was asserted" $log; then
    BMC_ST=nocex; BMC_WHY="all reachable states explored ($(grep -oE 'completing [0-9]+ frames' $log | head -1)), no counterexample"
  else BMC_ST=INCONCLUSIVE; BMC_WHY="abc rc=$rc, no counterexample and depth $d not completed (abc.log)"; fi
}
abc_bmc() {   # dir block depth: 用 bmc_<block>.v (可能拿掉輔助不變式)
  local dir=$1 b=$2 d=$3
  sed 's/^prove: mode prove/prove: mode bmc/; s/^prove: depth [0-9]*/prove: depth 1/; s/^smtbmc z3/abc bmc3/' formal/$b/$b.sby \
    | sed "s/^$b.v\$/bmc_$b.v/; s/^read_verilog -sv -formal $b.v/read_verilog -sv -formal bmc_$b.v/" > $dir/bmc.sby
  (cd $dir && rm -rf bmc_bmc bmc_prove && timeout 1800 sby -f bmc.sby prove > bmc.log 2>&1; echo "sby(bmc model) rc $?" >> argv.txt; mv -T bmc_prove bmc_bmc 2>/dev/null)
  abc_run $dir $d
}
abc_bmc_plain() { local dir=$1 b=$2; cp $dir/$b.v $dir/bmc_$b.v; abc_bmc $dir $b $3; }
# manifest: 相對路徑 + 完整 sha256, 先寫到目錄外的暫存檔再搬進來 (不含 manifest 自己); 排除暫存檔
mkman() {   # rel-dir [extra rel files...] -> <rel-dir>/manifest.txt, 印出其 sha256
  local d=$1; shift; local t; t=$(mktemp "$M/.man.XXXXXX")
  ( cd $M && { for f in "$@"; do [ -f "$f" ] && sha256sum "$f"; done
               find "$d" -type f ! -name manifest.txt ! -name '*.tmp' ! -name '.man.*' ! -path '*/src/*' -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum; } ) > $t
  mv -f $t $M/$d/manifest.txt; sha256sum $M/$d/manifest.txt | cut -d' ' -f1
}
record() {   # name status reason: 每個 mutant 的檔案清單 + 完整 sha256 寫進 <name>/manifest.txt, 收據記 manifest 的 sha256
  local h; h=$(mkman "$1" "$1.sv")
  printf '%-34s %-17s %s  manifest-sha256:%s\n' "$1" "$2" "$3" "$h" >> $M/receipt.txt
  echo "$1: $2 ($3)"
  case $2 in killed) nk=$((nk + 1)) ;; UNKNOWN) nu=$((nu + 1)); surv=1 ;; *) surv=1 ;; esac
}
# 離線自我測試 (SELFTEST=1, 函式定義之後才執行): ABC 結果分類的負向 / 正向樣本, 不跑任何工具
if [ -n "${SELFTEST:-}" ]; then
  T=$(mktemp -d /tmp/fmut_selftest.XXXXXX); bad=0   # 只用獨立的暫存目錄, 不碰 build/formal_mut
  chk() { printf '%s\n' "$1" > $T/l; classify_abc $T/l $2 $3; [ "$BMC_ST" = "$4" ] && echo "selftest ok: $5" || { echo "selftest FAIL: $5 -> $BMC_ST"; bad=1; }; }
  chk "Output 0 of miter \"x\" was asserted in frame 3. Time = 0.1 sec" 0 8 killed "counterexample"
  chk "No output asserted in 8 frames. Resource limit reached (conf limit 0). Time = 30 sec" 0 8 nocex "full depth, no counterexample"
  chk "No output asserted in 5 frames. Time = 30 sec" 0 8 INCONCLUSIVE "stopped early (5 of 8 frames)"
  chk "No output asserted in 8 frames." 124 8 INCONCLUSIVE "timeout rc"
  chk "Cannot open input file" 0 8 INCONCLUSIVE "tool error"
  chk "" 1 8 INCONCLUSIVE "empty log"
  chk "Explored all reachable states after completing 2 frames.  Time = 70 sec" 0 12 nocex "state space exhausted before depth"
  chk "Explored all reachable states after completing 2 frames." 124 12 INCONCLUSIVE "exhausted but rc != 0"
  # manifest: 正向 (剛寫好要驗得過、不含自己), 負向 (改內容 / 刪檔都要驗不過)
  M=$T; mkdir -p $T/m/sub; echo a > $T/m/x.log; echo b > $T/m/sub/cex.aiw; mkman m > /dev/null
  vm() { (cd $T && sha256sum --quiet --strict -c m/manifest.txt > /dev/null 2>&1); }
  vm && echo "selftest ok: fresh manifest verifies" || { echo "selftest FAIL: fresh manifest"; bad=1; }
  grep -q "manifest.txt" $T/m/manifest.txt && { echo "selftest FAIL: manifest lists itself"; bad=1; } || echo "selftest ok: manifest excludes itself"
  echo c > $T/m/x.log; vm && { echo "selftest FAIL: modified file not detected"; bad=1; } || echo "selftest ok: modified file detected"
  echo a > $T/m/x.log; rm $T/m/sub/cex.aiw; vm && { echo "selftest FAIL: missing file not detected"; bad=1; } || echo "selftest ok: missing file detected"
  rm -rf "$T"; exit $bad
fi
D=rtl/npu/npu_ss_dma.sv
mut npu_ss_dma $D done_early  "assign done      = act && (wr == n);" "assign done      = act && (iss == n);"
mut npu_ss_dma $D outst_over  "wire can_iss = act && (iss != n) && (outst != (OW+1)'(OUT));" "wire can_iss = act && (iss != n);"
mut npu_ss_dma $D no_rd_qual  "wire iss_ok = st ? (h_rd_req && h_rd_gnt) : (m_rd_req && m_rd_gnt);" "wire iss_ok = st ? (h_rd_req && h_rd_gnt) : m_rd_gnt;"
mut npu_ss_dma $D waddr_iss   "wire e_step = st ? pop : iss_ok;" "wire e_step = iss_ok;"
mut npu_ss_dma $D wrap_off    "wire e_wrap = (cols != '0) && (col == cols - 1'b1);" "wire e_wrap = (cols != '0) && (col == cols);"
mut npu_ss_dma $D stride_cols "if (e_wrap) begin col <= '0; erow <= erow + 32'(stride); end" "if (e_wrap) begin col <= '0; erow <= erow + 32'(cols); end"
mut npu_ss_dma $D fifo_ptr    "if (pop)  f_rd <= f_rd + 1'b1;" "if (pop && !push)  f_rd <= f_rd + 1'b1;"
mut npu_ss_dma $D pushd_wrong "wire [DW-1:0] push_d = st ? h_rd_data : m_rd_rdata;" "wire [DW-1:0] push_d = st ? h_rd_data : h_rd_data;"
# npu_dma (v6.3.13): npu_ss_dma 的代表性 mutant + 載入時解碼
E=rtl/npu/npu_dma.sv
mut npu_dma $E done_early   "assign done      = act && (wr == n);" "assign done      = act && (iss == n);"
mut npu_dma $E outst_over   "wire can_iss = act && (iss != n) && (outst != (OW+1)'(OUT)) && (st || e_v);" "wire can_iss = act && (iss != n) && (st || e_v);"
mut npu_dma $E stride_cols  "if (e_wrap) begin col <= '0; erow <= erow + 32'(stride); end" "if (e_wrap) begin col <= '0; erow <= erow + 32'(cols); end"
mut npu_dma $E mx_tab       "8'd4, 8'd6, 8'd8, 8'd12}" "8'd4, 8'd5, 8'd8, 8'd12}"
mut npu_dma $E mx_top       "8'd4, 8'd6, 8'd8, 8'd12}" "8'd4, 8'd6, 8'd8, 8'd16}"
mut npu_dma $E i4_nosext    "return (f == 2'd1) ? {{4{x[3]}}, x} :" "return (f == 2'd1) ? {4'd0, x} :"
mut npu_dma $E u4_sext      "(f == 2'd2) ? {4'd0, x} :" "(f == 2'd2) ? {{4{x[3]}}, x} :"
mut npu_dma $E mx_nosign    "(x[3] ? 8'(-m) : m);" "(m);"
mut npu_dma $E nib_order    "wire [DW/2-1:0] f_sel = half ? f_head[DW-1:DW/2] : f_head[DW/2-1:0];" "wire [DW/2-1:0] f_sel = half ? f_head[DW/2-1:0] : f_head[DW-1:DW/2];"
mut npu_dma $E pop_first    "wire pop    = w_fire && (!dec || half);" "wire pop    = w_fire;"
mut npu_dma $E half_addr    ": dec ? (l2 + 26'({wr, half})) : (l2 + 26'(wr));" ": dec ? (l2 + 26'(wr) + 26'(half)) : (l2 + 26'(wr));"
mut npu_dma $E dec_st       "dec <= !cmd_st && (cmd_fmt != 2'd0);" "dec <= (cmd_fmt != 2'd0);"
mut npu_dma $E half_noflip  "if (dec && w_fire) half <= ~half;" "if (dec && pop) half <= ~half;"
# 間接 gather / scatter (v6.3.13)。ind_nl 只造成停住 (位址表最後一個 line 沒讀, 安全性質不違反), 由 subsystem mutation 的 watchdog 抓
mut npu_dma $E ind_skip_val   "wire        e_skip = ind && (e_val == 32'hFFFF_FFFF);" "wire        e_skip = ind && (e_val == 32'hFFFF_FFFE);"
mut npu_dma $E ind_skip_nowait "wire ld_skip = can_iss && !st && e_skip && (pend_rd == '0);" "wire ld_skip = can_iss && !st && e_skip;"
mut npu_dma $E ind_addr_col   "wire [31:0] e_addr = ind ? (ext + e_val + 32'(col)) :" "wire [31:0] e_addr = ind ? (ext + e_val) :"
mut npu_dma $E ind_list_line  "assign h_rd_line = sel_l ? (list + 26'(lf)) :" "assign h_rd_line = sel_l ? (l2 + 26'(lf)) :"
mut npu_dma $E ind_lfree      "wire l_free = ind && e_next && (ent == EW'(EPL - 1));" "wire l_free = ind && e_step && (ent == EW'(EPL - 1));"
mut npu_dma $E ind_lslot      "lb[lbv[lh] ? lo : lh] <= h_rd_data;" "lb[lh] <= h_rd_data;"
mut npu_dma $E ind_stskip     ": (st_wv && !e_skip);" ": (st_wv);"
mut npu_dma $E ind_skip_data  "ld_skip ? '0 : m_rd_rdata;" "ld_skip ? m_rd_rdata : m_rd_rdata;"
mut npu_dma $E ind_noev       "&& (st || e_v);" "&& 1'b1;"
mut npu_dma $E ind_cw0        "wire e_wrap = ind ? (col == ((cols == '0) ? 16'd0 : cols - 1'b1))" "wire e_wrap = ind ? (col == ((cols == '0) ? 16'd1 : cols - 1'b1))"
mut npu_dma $E ind_lbv_full   "wire l_need  = act && ind && (lf != nl) && (lbv != 2'b11);" "wire l_need  = act && ind && (lf != nl);"
# 等 grant 時換請求種類: ST 的資料讀取等待中、位址表緩衝空出一項時才出現 (BMC 要 16 拍)
BMC_DEPTH=10 mut npu_dma $E ind_nohold "wire sel_l   = hp ? hp_l : l_need;" "wire sel_l   = l_need;"
# npu_rr_lock / npu_dma_mc (v6.3.13 多通道 DMA)
R=rtl/npu/npu_rr_lock.sv
mut npu_rr_lock $R nolock      "assign sel     = lock ? own : pick;" "assign sel     = pick;"
mut npu_rr_lock $R gnt_all     "assign gnt     = m_gnt ? sel : '0;" "assign gnt     = m_gnt ? req : '0;"
mut npu_rr_lock $R no_last     "if (out_req && m_gnt)" "if (1'b0)"
mut npu_rr_lock $R lock_gnt    "lock <= out_req && !m_gnt;" "lock <= out_req;"
mut npu_rr_lock $R rr_order    "automatic int s = (int'(last) + 1 + i) % NM;" "automatic int s = (int'(last) + i) % NM;"
C=rtl/npu/npu_dma_mc.sv
mut npu_dma_mc $C take_two     "if (c_free[i]) c_take = NDC'(1) << i;" "if (c_free[i]) c_take = c_take | (NDC'(1) << i);"
mut npu_dma_mc $C take_novalid "if (!cmd_valid) c_take = '0;" "if (1'b0) c_take = '0;"
mut npu_dma_mc $C free_cv      "wire [NDC-1:0] c_free = c_ready & ~cv;" "wire [NDC-1:0] c_free = c_ready;"
mut npu_dma_mc $C tag_ch       "if (m_rd_rvalid[0]) c_mrd_rv[t_head] = 1'b1;" "if (m_rd_rvalid[0]) c_mrd_rv[0] = 1'b1;"
mut npu_dma_mc $C tag_push     "wire t_push = m_rd_req[0] && m_rd_gnt[0];" "wire t_push = m_rd_req[0];"
mut npu_dma_mc $C tag_in       "for (int i = 0; i < NDC; i++) if (s_mrd[i]) t_in = CW'(i);" "for (int i = 0; i < NDC; i++) if (c_mrd_req[i]) t_in = CW'(i);"
mut npu_dma_mc $C hrd_line     "if (s_hrd[i]) h_rd_line[0] = c_hrd_line[i];" "if (c_hrd_req[i]) h_rd_line[0] = c_hrd_line[i];"
mut npu_dma_mc $C mwr_data     "if (s_mwr[i]) begin m_wr_addr[0] = c_mwr_addr[i]; m_wr_data[0] = c_mwr_data[i]; end" "if (s_mwr[i]) m_wr_addr[0] = c_mwr_addr[i]; m_wr_data[0] = c_mwr_data[0];"
mut npu_dma_mc $C cpl_id       "for (int i = 0; i < NDC; i++) if (c_sel[i]) cpl_id = c_id[i];" "for (int i = 0; i < NDC; i++) if (cv[i]) cpl_id = c_id[i];"
mut npu_dma_mc $C cv_clr       "else if (c_pop && c_sel[i]) cv[i] <= 1'b0;" "else if (c_pop) cv[i] <= 1'b0;"
mut npu_dma_mc $C id_take      "if (c_take[i]) c_id[i] <= cmd_id;" "if (cmd_valid) c_id[i] <= cmd_id;"
mut npu_ss_dma $D wr_no_hold  "assign m_wr_req  = act && f_nempty && st;" "assign m_wr_req  = act && f_nempty && st && !iss[0];"
T=rtl/npu/orca_npu_ss.sv
mut orca_npu_ss $T wt_ignored  "wire go     = q_hv && (!head.wt || oc == '0);" "wire go     = q_hv;"
mut orca_npu_ss $T oc_no_dec   "oc <= oc + OCW'(q_pop) - OCW'(load);" "oc <= oc + OCW'(q_pop);"
mut orca_npu_ss $T oc_early    "oc <= oc + OCW'(q_pop) - OCW'(load);" "oc <= oc + OCW'(q_pop) - OCW'(load || d_cpl_valid);"
mut orca_npu_ss $T dma_slot    "assign d_cpl_ready = load && sel[1];" "assign d_cpl_ready = load;"
mut orca_npu_ss $T k0_to_core  "((head.op == NPU_OP_GEMM || head.op == NPU_OP_VEC) && head.k == '0)" "1'b0"
mut orca_npu_ss $T cpl_no_hold "wire load = (src_v != '0) && (!cpl_valid || cpl_ready);" "wire load = (src_v != '0);"
mut orca_npu_ss $T cpl_fixed   "last      <= sel[0] ? 3'd0 : sel[1] ? 3'd1 : sel[2] ? 3'd2 : sel[3] ? 3'd3 : 3'd4;" "last      <= 3'd4;"
mut orca_npu_ss $T dma_id      "sel[1] ? d_cpl_id :" "sel[1] ? c_cpl_id :"
mut orca_npu_ss $T q_full      "assign cmd_ready = (q_cnt != (QW+1)'(QD));" "assign cmd_ready = 1'b1;"
mut orca_npu_ss $T nop_id      "if (g_nop) begin nop_cv <= 1'b1; nop_id <= head.id; end" "if (g_nop) begin nop_cv <= 1'b1; end"
X=rtl/npu/npu_l2_xbar.sv
mut npu_l2_xbar $X rr_frozen   "if (rd_bv[b]) rd_rr[b] <= rd_bm[b];" "if (1'b0) rd_rr[b] <= rd_bm[b];"
mut npu_l2_xbar $X fixed_prio  "rot = {rq, rq} >> ((int'(rr) + 1) % NM);" "rot = {rq, rq} >> 0;"
mut npu_l2_xbar $X no_bank_chk "for (int i = 0; i < NM; i++) rq[i] = req[i] && bank_of(line[i]) == BW'(b);" "for (int i = 0; i < NM; i++) rq[i] = req[i];"
# (拿掉 wr_gnt 的 wr_req 條件是等價 mutant: wr_bm 只會是有請求者; 改測 grant 不比對得主)
mut npu_l2_xbar $X gnt_all     "assign rd_gnt[m]  = rd_req[m] && rd_bv[rb] && rd_bm[rb] == MW'(m);" "assign rd_gnt[m]  = rd_req[m] && rd_bv[rb];"
mut npu_l2_xbar $X wdata_m0    "if (wr_bv[b]) mem[b][row_of(wr_line[wr_bm[b]])] <= wr_data[wr_bm[b]];" "if (wr_bv[b]) mem[b][row_of(wr_line[wr_bm[b]])] <= wr_data[0];"
mut npu_l2_xbar $X rdata_bank0 "assign rd_data[m] = mem[rb][row_of(rd_line[m])];" "assign rd_data[m] = mem[0][row_of(rd_line[m])];"
mut npu_l2_xbar $X row_bits    "function automatic logic [DW-1:0] row_of(logic [25:0] l);  return DW'(npu_l2_row(l, BW, DW)); endfunction" "function automatic logic [DW-1:0] row_of(logic [25:0] l);  return DW'(npu_l2_row(l, BW, DW)) & ~DW'(1); endfunction"   # 列位元 0 卡在 0 (兩個 line 別名; 原本的 l[0 +: DW] 在 (bank, 低位元) 下仍一對一, 是等價 mutant)
mut npu_l2_xbar $X ls_nowait   "if (rd_rq[b] || wr_rq[b]) begin ls[b] <= 1'b0; wk[b] <= KW'(LS_WAKE); end" "if (rd_rq[b] || wr_rq[b]) begin ls[b] <= 1'b0; wk[b] <= '0; end"
mut npu_l2_xbar $X ls_nowake   "if (rd_rq[b] || wr_rq[b]) begin ls[b] <= 1'b0; wk[b] <= KW'(LS_WAKE); end" "if (1'b0) begin ls[b] <= 1'b0; wk[b] <= KW'(LS_WAKE); end"
mut npu_l2_xbar $X ls_rdidle   "else if (rd_rq[b] || wr_rq[b]) idle[b] <= '0;" "else if (wr_rq[b]) idle[b] <= '0;"
mut npu_l2_xbar $X ls_rdy      "assign b_rdy[b]   = !ls[b] && wk[b] == '0;" "assign b_rdy[b]   = wk[b] == '0;"
mut npu_l2_xbar $X ls_early    "else if (idle[b] == IW'(LS_IDLE - 1)) begin" "else if (idle[b] == IW'(LS_IDLE - 2)) begin"
mut npu_l2_xbar $X rr_rot2     "m = MW'((int'(rr) + 1 + f) % NM);" "m = MW'((int'(rr) + f) % NM);"
C=rtl/npu/npu_core.sv
mut npu_core $C idle_first    "assign cu_cand    = (cu_idle != '0) ? cu_idle : cu_free;" "assign cu_cand    = cu_free;"
mut npu_core $C not_ready     "assign cu_free    = cu_ready;" "assign cu_free    = cu_ready | cu_done;"
mut npu_core $C multi_disp    "assign first_free = cu_cand & (~cu_cand + 1'b1);" "assign first_free = cu_cand;"
mut npu_core $C q_full        "assign cmd_ready = (q_cnt != (QW+1)'(QD));" "assign cmd_ready = 1'b1;"
mut npu_core $C cpl_no_hold   "wire cpl_load = (cpl_pend != '0) && (!cpl_valid || cpl_ready);" "wire cpl_load = (cpl_pend != '0);"
mut npu_core $C dack_always   "assign cu_dack    = ~cpl_pend;" "assign cu_dack    = '1;"
mut npu_core $C tag_from_head "else if (cu_done[i] && !cpl_pend[i]) cpl_tag[i] <= cu_dtag[i];" "else if (cu_done[i] && !cpl_pend[i]) cpl_tag[i] <= head.id;"
mut npu_core $C pend_noclear  "cpl_pend <= (cpl_pend & ~(cpl_load ? cpl_oh : '0)) | (cu_done & ~cpl_pend);" "cpl_pend <= cpl_pend | (cu_done & ~cpl_pend);"
mut npu_core $C rr_frozen     "else if (cpl_load) cpl_last <= cpl_oh;" "else if (1'b0) cpl_last <= cpl_oh;"
mut npu_core $C busy_no_cpl   "assign busy = (|cu_busy) || (|cpl_pend) || cpl_valid || q_head_v;" "assign busy = (|cu_busy) || (|cpl_pend) || q_head_v;"
mut npu_core $C busy_no_cu    "assign busy = (|cu_busy) || (|cpl_pend) || cpl_valid || q_head_v;" "assign busy = (|cpl_pend) || cpl_valid || q_head_v;"
V=rtl/npu/npu_vec.sv
mut npu_vec $V rdy_no_gnt   "assign ins_ready = is_ld ? rd_gnt" "assign ins_ready = is_ld ? 1'b1"
mut npu_vec $V st_writes    "ins.op != VOP_NOP && ins.op != VOP_ST &&" "ins.op != VOP_NOP &&"
mut npu_vec $V err_nostick  "    else if (err_clr)          err <= 1'b0;" "    else                       err <= 1'b0;"   # err 不黏著 (下一拍就清掉)
mut npu_vec $V ill_st       "(ins.op == VOP_ST && ins.fn > 3'd5)" "(ins.op == VOP_ST && ins.fn > 3'd6)"
mut npu_vec $V rd_line      "assign rd_line   = ins.line;" "assign rd_line   = ins.line ^ 26'd1;"
mut npu_vec $V reg_all      "if (we && ins.vd == 3'(r)) q <= wd;" "if (we) q <= wd;"
mut npu_vec $V st_illegal   "wire is_st = ins_valid && !illegal && ins.op == VOP_ST && !st_stg && !st_bad;" "wire is_st = ins_valid && ins.op == VOP_ST && !st_stg && !st_bad;"
mut npu_vec $V ill_topk     "(ins.op == VOP_TOPK && ins.fn > 3'd1)" "(ins.op == VOP_TOPK && ins.fn > 3'd2)"
# v6.3.19 訓練指令: 非法 fn 當合法、半個 line 的暫存 ST 也寫 L2、SEED 寫 vd、op 15 當合法
mut npu_vec $V ill_fma      "(ins.op == VOP_FMA && ins.fn > 3'd3)" "(ins.op == VOP_FMA && ins.fn > 3'd4)"
mut npu_vec $V ill_rng      "(ins.op == VOP_RNG && ins.fn > 3'd2)" "(ins.op == VOP_RNG && ins.fn > 3'd3)"
mut npu_vec $V stg_writes   "wire is_st = ins_valid && !illegal && ins.op == VOP_ST && !st_stg && !st_bad;" "wire is_st = ins_valid && !illegal && ins.op == VOP_ST && !st_bad;"
mut npu_vec $V half_nobad   "wire is_st = ins_valid && !illegal && ins.op == VOP_ST && !st_stg && !st_bad;" "wire is_st = ins_valid && !illegal && ins.op == VOP_ST && !st_stg;"   # 沒有前半的後半也寫入
mut npu_vec $V half_nov     "!(stg_v && stg_ln == ins.line && stg_fn == ins.fn)" "!(stg_ln == ins.line && stg_fn == ins.fn)"   # 不看有效位元
mut npu_vec $V half_noerr   "else if (fire && (illegal || (ins.op == VOP_ST && st_bad))) err" "else if (fire && illegal) err"   # 不合法的後半不設 err
mut npu_vec $V seed_writes  " && !(ins.op == VOP_RNG && ins.fn == 3'd1);" ";"
mut npu_vec $V ill_op15     "wire illegal = (ins.op > VOP_RNG) ||" "wire illegal = 1'b0 ||"
# npu_topk (TOPK 的 bitonic 網路; 0-1 原理, W = 1)
mut npu_topk $V dir          "localparam bit DN = ((i >> p) & 1) == 0;" "localparam bit DN = 1'b1;"   # 每段都降序 (不再形成 bitonic 序列)
# (整個方向顛倒 = 等價 mutant: a、b 都升序時 c 仍是 bitonic, 最後的降序合併照樣正確)
mut npu_topk $V merge_rev    "(as[i] > bs[N-1-i]) ? as[i] : bs[N-1-i]" "(as[i] > bs[i]) ? as[i] : bs[i]"          # 合併前沒有反轉 b
mut npu_topk $V merge_short  "assign y = t[LG];" "assign y = t[LG-1];"                                              # 少最後一層合併
mut npu_topk $V sort_short   "if (m == 0) begin : g_a assign as = s[NS]; end" "if (m == 0) begin : g_a assign as = s[NS-1]; end"   # a 少最後一層排序
R=rtl/npu/npu_ss_regs.sv
mut npu_ss_regs rtl/npu/npu_ss_regs.sv no_restore "      if (ret_restore) r_ien <= ien_ret;" ""
mut npu_ss_regs rtl/npu/npu_ss_regs.sv rest_lost_wr "      if (ret_restore) r_ien <= ien_ret;" "      if (ret_restore && !wr) r_ien <= ien_ret;"
mut npu_ss_regs rtl/npu/npu_ss_regs.sv save_always "ret_shadow #(.W(4)) u_ret_ien (.clk_aon, .por_n, .save(ret_save)," "ret_shadow #(.W(4)) u_ret_ien (.clk_aon, .por_n, .save(1'b1),"
mut npu_ss_regs $R push_full  "wire           push   = push_req && !q_full;" "wire           push   = push_req;"
mut npu_ss_regs $R head_wrong "assign cmd       = q[q_rd[CW-1:0]];" "assign cmd       = q[q_wr[CW-1:0]];"
mut npu_ss_regs $R ovf_no_w1c "ovf  <= (ovf  && !(w1c && pstrb[0] && pwdata[1]))" "ovf  <= (ovf)"
mut npu_ss_regs $R irq_nomask "assign irq = |(ist & r_ien);" "assign irq = |ist;"
mut npu_ss_regs $R slverr_none "assign pslverr = acc && !hit;" "assign pslverr = 1'b0;"
mut npu_ss_regs $R cpl_on_wr  "assign cpl_ready = rd && wa == A_CPL_POP;" "assign cpl_ready = acc && wa == A_CPL_POP;"
mut npu_ss_regs $R strobe     "return (old & ~m) | (nw & m);" "return nw;"
A2=rtl/npu/npu_l2_arb2.sv
mut npu_l2_arb2 $A2 nolock    "wire  r_sel  = r_lock ? r_own : r_pick;" "wire  r_sel  = r_pick;"
mut npu_l2_arb2 $A2 gnt_both  "assign rd_gnt    = {m_rd_gnt && r_sel, m_rd_gnt && !r_sel} & rd_req;" "assign rd_gnt    = {m_rd_gnt, m_rd_gnt} & rd_req;"
mut npu_l2_arb2 $A2 wdata     "assign m_wr_data = wr_data[w_sel];" "assign m_wr_data = wr_data[0];"
mut npu_l2_arb2 $A2 fixed     "wire  w_pick = (wr_req == 2'b11) ? !w_last : wr_req[1];" "wire  w_pick = wr_req[1];"
E=rtl/npu/npu_vec_eng.sv
mut npu_vec_eng $E hold       "wire  f_sel  = f_pend || (f_want && !v_rd_req);" "wire  f_sel  = f_want && !v_rd_req;"
mut npu_vec_eng $E slot_off   "  assign ins = npu_vec_ins_t'(fb[fr][128 * slot +: 77]);" "  assign ins = npu_vec_ins_t'(fb[!fr][128 * slot +: 77]);"
mut npu_vec_eng $E pc_skip    "fv[fw] <= 1'b1; fw <= !fw; pc <= pc + 26'd1;" "fv[fw] <= 1'b1; fw <= !fw; pc <= pc + 26'd2;"
mut npu_vec_eng $E done_early "  wire  last = fire && ni == 16'd1;" "  wire  last = fire && ni == 16'd2;"
mut npu_vec_eng $E rdy_done   "  assign cmd_ready = !act && !done;" "  assign cmd_ready = !act;"
mut orca_npu_ss $T vec_no_wait "wire g_vec  = go && head.op == NPU_OP_VEC && !h_nop && !vec_cv;" "wire g_vec  = go && head.op == NPU_OP_VEC && !h_nop;"
mut orca_npu_ss $T vec_rr      "automatic int s = (int'(last) + 1 + i) % NSRC;" "automatic int s = (int'(last) + 1 + i) % (NSRC - 1);"
mut orca_npu_ss $T llm_slot    "&& !llm_cv && !l_busy;" "&& !l_busy;"
mut orca_npu_ss $T llm_id      "if (g_llm) llm_id <= head.id;" "if (l_done) llm_id <= head.id;"
mut orca_npu_ss $T llm_sel     "sel[3] ? vec_id : llm_id;" "sel[3] ? vec_id : vec_id;"
mut orca_npu_ss $T x_en_idle   "  wire  x_en   = (x_st == X_IDLE) ? xcmd_en : x_en_r;" "  wire  x_en   = x_en_r;"   # v6.3.18: 已排隊 op 7 用舊 EN (取代 llm_rsvd: op 7 不再是保留 op)
mut orca_npu_ss $T x_off_nop   "(head.op == NPU_OP_XCMD && !x_en) ||" "1'b0 ||"
mut orca_npu_ss $T llm_clr     "else if (load && sel[4]) llm_cv <= 1'b0;" "else if (load) llm_cv <= 1'b0;"
mut orca_npu_ss $T vec_oc      "if (v_take) vec_id <= head.id;" "if (g_vec) vec_id <= head.id;"
# 基準: 每個實際用過的 BMC 設定 (區塊 × 輔助不變式 × 深度 × 檔案) 在不植入錯誤時必須跑滿深度且沒有反例, 否則該設定下的 BMC kill 不可信
nb=0
for key in "${!BASE[@]}"; do
  IFS='|' read -r b def d extra f <<< "$key"; nb=$((nb + 1))
  bd=$M/base.$b.${def:+nohelper.}d$d; mkdir -p $bd
  sv2v -DFORMAL -DFORMAL_TOP_$b $def -E Assert -Irtl/common rtl/common/npu_pkg.sv $extra $f > $bd/bmc_$b.v || { echo "baseline $b: sv2v FAIL"; surv=1; }
  abc_bmc $bd $b $d
  if [ "$BMC_ST" = nocex ]; then st=baseline-ok; else st=baseline-FAIL; surv=1; fi
  echo "baseline $b ${def:-with-helpers} depth $d: $st ($BMC_WHY)"
  printf '%-34s %-17s %s  manifest-sha256:%s\n' "$(basename $bd)" "$st" "$BMC_WHY" "$(mkman "$(basename $bd)")" >> $M/receipt.txt
done
# 證據檢查: 每份 manifest 都要 sha256sum -c 通過, 且收據記的 manifest 雜湊要對得上
mbad=0
for mf in $M/*/manifest.txt; do
  (cd $M && sha256sum --quiet --strict -c "${mf#$M/}" > /dev/null 2>&1) || { echo "evidence FAIL: ${mf#$M/} does not verify"; mbad=1; }
  grep -q "manifest-sha256:$(sha256sum $mf | cut -d' ' -f1)" $M/receipt.txt || { echo "evidence FAIL: receipt hash for ${mf#$M/}"; mbad=1; }
done
[ "$mbad" -eq 0 ] && echo "evidence: all manifests verify" >> $M/receipt.txt || { echo "evidence FAIL" >> $M/receipt.txt; surv=1; }
ln -sfn "$GEN" build/formal_mut/.latest.$$ && mv -Tf build/formal_mut/.latest.$$ build/formal_mut/latest   # 跑完才發佈
if [ "$nt" -eq 0 ]; then echo "=== formal mutation: NOT_RUN (no mutant matched ONLY=${ONLY:-})"; echo "result NOT_RUN" >> $M/receipt.txt; exit 2; fi
scope=FULL; [ -n "${ONLY:-}" ] && scope="PARTIAL (ONLY=$ONLY)"
echo "result $scope killed $nk / $nt, UNKNOWN $nu, baselines $nb, exit $([ "$surv" -eq 0 ] && echo 0 || echo 1)" >> $M/receipt.txt
echo "=== formal mutation [$scope]: $nk / $nt mutants killed ($nu UNKNOWN = induction only, not counted as killed); $nb BMC baselines; receipt: $M/receipt.txt"
[ "$surv" -eq 0 ] || exit 1
