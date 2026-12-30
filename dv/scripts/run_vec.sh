#!/bin/bash
# NPU 向量核 (rtl/npu/npu_vec.sv) 驗證: 多個 seed 的受約束隨機指令串 (seed 1 另含 FP8 / FP4 碼 × 全部比例、
# 16 bit 碼的窮舉解碼) + kernel 程式 (softmax / LayerNorm / RMSNorm / GELU / SiLU, vec_kernels.py), 期望值來自
# dv/vec/vec_ref.py; coverage (line / branch / expr / toggle 套用 dv/vec/waivers.txt 後 100%, covergroup + SVA cover 100%)。
#   rtl/fp 的 fp_add / fp_mul / sfu / fp_narrow / fp_widen 在 run_fp.sh 收斂, 這裡只統計新的元件。
# 需求: Verilator >= 5.052, Python 3 + numpy
# FSM coverage 以 pyslang 抽狀態機 (dv/scripts/gen_fsm_cov.py)。
# 用法: dv/scripts/run_vec.sh [seeds=4] [n_ins=6000]
set -euo pipefail
cd "$(dirname "$0")/../.."
NS=${1:-4}; NI=${2:-6000}
B=build/vec_cov; rm -rf "$B"; mkdir -p "$B"
# FSM coverage (state / arc): pyslang 抽出 npu_vec / npu_vec_eng 的狀態機, 產生 bind SVA cover (同 run_npu_cov.sh);
# 目前兩者都沒有 case 式狀態機 (控制由計數器 / 旗標組成), 抽出 0 個時 FSM coverage 為空 (報告列出 0 個)
python3 dv/scripts/gen_fsm_cov.py -I rtl/common rtl/common/npu_pkg.sv rtl/common/npu_vec_pkg.sv rtl/common/clock_gate.sv \
  rtl/npu/npu_vec.sv rtl/npu/npu_vec_eng.sv --top npu_vec_eng --split -o "$B" --json "$B/fsm.json" > "$B/fsm.txt"
FSMV=$(ls "$B"/fsm_npu_vec.sv 2>/dev/null || true); FSME="$FSMV $(ls "$B"/fsm_npu_vec_eng.sv 2>/dev/null || true)"
echo "FSM: $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(len(d), 'state machine(s)', ' '.join(d))" "$B/fsm.json")"
FP="rtl/fp/fp_add.sv rtl/fp/fp_mul.sv rtl/fp/fp_narrow.sv rtl/fp/fp_widen.sv rtl/fp/sfu.sv rtl/fp/fp_max.sv rtl/fp/fp_small_dec.sv rtl/fp/fp_mx_scale.sv rtl/fp/fp_from_int.sv rtl/fp/fp_fma.sv rtl/fp/fp_small_enc.sv"
verilator --binary --timing -j "${JOBS:-4}" --assert --coverage -Wno-fatal -Wno-lint -Wno-style -Irtl/common -Irtl/fp --Mdir "$B/obj" \
  rtl/common/npu_pkg.sv rtl/common/clock_gate.sv $FP rtl/npu/npu_vec.sv dv/vec/npu_vec_sva.sv dv/vec/npu_vec_tb.sv $FSMV \
  --top-module npu_vec_tb > "$B/build.log" 2>&1 || { tail -20 "$B/build.log"; echo "BUILD FAIL"; exit 1; }
verilator --binary --timing -j "${JOBS:-4}" --assert --coverage -Wno-fatal -Wno-lint -Wno-style -Irtl/common -Irtl/fp --Mdir "$B/eobj" \
  rtl/common/npu_pkg.sv rtl/common/clock_gate.sv $FP rtl/npu/npu_vec.sv dv/vec/npu_vec_sva.sv rtl/npu/npu_vec_eng.sv \
  dv/vec/npu_vec_eng_sva.sv dv/vec/npu_vec_eng_tb.sv $FSME --top-module npu_vec_eng_tb > "$B/build_eng.log" 2>&1 \
  || { tail -20 "$B/build_eng.log"; echo "BUILD FAIL eng"; exit 1; }
verilator --binary --timing -j "${JOBS:-4}" --assert --coverage -Wno-fatal -Wno-lint -Wno-style --Mdir "$B/fobj" \
  rtl/fp/fp_fma.sv rtl/fp/fp_small_enc.sv dv/vec/fma_tb.sv --top-module fma_tb > "$B/build_fma.log" 2>&1 \
  || { tail -20 "$B/build_fma.log"; echo "BUILD FAIL fma"; exit 1; }
fail=0
run() {   # 名稱 base plusargs...  (EXE 預設 obj/Vnpu_vec_tb)
  local n=$1 v=$2; shift 2
  if (cd "$B" && ./${EXE:-obj/Vnpu_vec_tb} +vec=$v "$@" +verilator+coverage+file+cov_$n.dat > $n.log 2>&1) && grep -q "TB PASS" "$B/$n.log" \
     && ! grep -q "Assertion failed" "$B/$n.log"; then
    echo "PASS $n  $(grep -m1 -E '^(VEC|VECENG):' "$B/$n.log")"
  else
    echo "FAIL $n"; grep -m5 -E "MISMATCH|Assertion|ERROR" "$B/$n.log" || true; fail=1
  fi
}
for ((s = 1; s <= NS; s++)); do
  python3 dv/vec/gen_vec_vectors.py "$B/v$s" $s "$NI" > /dev/null
  run s$s v$s +seed=$s
done
# fp_fma / fp_small_enc 單元向量 (v6.3.19): 每個 seed 10 萬筆 FMA + 256 個比例 × 80 個 FP8 編碼
for ((s = 1; s <= NS; s++)); do
  python3 dv/vec/gen_fma_vectors.py "$B/f$s" $s 100000 > /dev/null
  if (cd "$B" && ./fobj/Vfma_tb +vec=f$s +verilator+coverage+file+cov_fma_s$s.dat > fma_s$s.log 2>&1) && grep -q "TB PASS" "$B/fma_s$s.log"; then
    echo "PASS fma_s$s  $(grep -m1 '^FMA:' "$B/fma_s$s.log")"
  else
    echo "FAIL fma_s$s"; grep -m5 MISMATCH "$B/fma_s$s.log" || true; fail=1
  fi
done
python3 dv/vec/vec_kernels.py "$B" | tee "$B/kernels.txt" || fail=1
for k in $(awk '/^KERNEL/ {print $2}' "$B/kernels.txt"); do
  run k_$k k_$k +seed=3
  run perf_$k k_$k +perf
done
# 向量引擎 (取指 / 預取 / 與 LD 共用讀取埠 / 命令完成): 多個命令的程式, 隨機 grant
for ((s = 1; s <= NS; s++)); do
  python3 dv/vec/gen_eng_vectors.py "$B/e$s" $s 60 > /dev/null
  EXE=eobj/Vnpu_vec_eng_tb run eng_s$s e$s +seed=$s +gnt_p=$((30 + 20 * s))
done
EXE=eobj/Vnpu_vec_eng_tb run eng_perf e1 +perf
# 上電時未 reset 的儲存為隨機值
for r in 1 2; do EXE=eobj/Vnpu_vec_eng_tb run eng_rand$r e$r +seed=$((r + 50)) +gnt_p=50 +verilator+rand+reset+2 +verilator+seed+$r; done
echo "=== RTL structural coverage (line / branch / expr / toggle / fsm)"
python3 dv/scripts/cov_report.py "$B"/cov_*.dat --by-module --rtl "^(rtl/(npu/npu_vec(_eng)?|fp/(fp_max|fp_small_dec|fp_mx_scale|fp_from_int|fp_fma|fp_small_enc))\.sv|$B/fsm_)" \
  --expect rtl/npu/npu_vec.sv --expect rtl/npu/npu_vec_eng.sv --expect rtl/fp/fp_max.sv --expect rtl/fp/fp_small_dec.sv --expect rtl/fp/fp_mx_scale.sv --expect rtl/fp/fp_from_int.sv \
  --expect rtl/fp/fp_fma.sv --expect rtl/fp/fp_small_enc.sv \
  --waivers dv/vec/waivers.txt --require 100 --list "${LIST:-40}" || fail=1
echo "=== functional coverage (covergroup) + SVA cover (user)"
python3 dv/scripts/cov_report.py "$B"/cov_*.dat --by-module --rtl '^dv/vec/(npu_vec(_eng)?_sva|fma_tb)' --types covergroup,user \
  --expect dv/vec/npu_vec_sva.sv --expect dv/vec/npu_vec_eng_sva.sv --expect dv/vec/fma_tb.sv --waivers dv/vec/waivers.txt --require 100 --list "${LIST:-40}" || fail=1
[ "$fail" -eq 0 ] && echo "##### vec PASS" || { echo "##### vec FAIL"; exit 1; }
