#!/bin/bash
# npu_vec / npu_vec_eng 的 pyuvm (UVM) 回歸 + coverage: cocotb 2.1 + pyuvm 5.0 + Verilator 5.052 (dv/uvm/vec/test_vec.py)。
#   預測器: dv/vec/vec_ref.py; 刺激: dv/vec/gen_vec_vectors.make / vec_kernels / gen_eng_vectors.make (與 SV 測試平台共用)。
#   SVA / 功能 coverage: dv/vec/npu_vec_sva.sv、npu_vec_eng_sva.sv (bind); FSM: gen_fsm_cov.py (pyslang)。
#   報告: line / branch / expr / toggle / fsm + covergroup + SVA cover, 套用 dv/vec/waivers.txt, 要求 100%。
# 需求: pip install cocotb==2.1.* pyuvm==5.0.* pyslang==12.1.0 numpy
# 用法: dv/scripts/run_uvm_vec.sh [seeds=4] [n_ins=6000] [eng_cmds=60]   (RESUME=1: 保留建置)
set -euo pipefail
cd "$(dirname "$0")/../.."
NS=${1:-4}; NI=${2:-6000}; NC=${3:-60}
B=$PWD/build/uvm_vec; [ "${RESUME:-0}" = 1 ] || rm -rf "$B"; mkdir -p "$B"; [ "${REPORT_ONLY:-0}" = 1 ] || rm -f "$B"/cov_*.dat
PKG="rtl/common/npu_pkg.sv rtl/common/npu_vec_pkg.sv rtl/common/clock_gate.sv"
FP="rtl/fp/fp_add.sv rtl/fp/fp_mul.sv rtl/fp/fp_narrow.sv rtl/fp/fp_widen.sv rtl/fp/sfu.sv rtl/fp/fp_max.sv rtl/fp/fp_small_dec.sv rtl/fp/fp_mx_scale.sv rtl/fp/fp_from_int.sv rtl/fp/fp_fma.sv rtl/fp/fp_small_enc.sv"
python3 dv/scripts/gen_fsm_cov.py -I rtl/common $PKG rtl/npu/npu_vec.sv rtl/npu/npu_vec_eng.sv --top npu_vec_eng --split -o "$B/fsm_new" --json "$B/fsm.json" > "$B/fsm.txt"
for f in "$B"/fsm_new/fsm_*.sv; do [ -e "$f" ] || continue; cmp -s "$f" "$B/${f##*/}" || cp "$f" "$B/"; done   # 內容沒變不覆寫 (RESUME 時不觸發重建)
FSMV=$(ls "$B"/fsm_npu_vec.sv 2>/dev/null || true); FSME="$FSMV $(ls "$B"/fsm_npu_vec_eng.sv 2>/dev/null || true)"
echo "FSM: $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(len(d), 'state machine(s)', ' '.join(d))" "$B/fsm.json")"
export UVM_B="$B" UVM_NS="$NS" UVM_NI="$NI" UVM_NC="$NC" \
  UVM_SRC_V="$PKG $FP rtl/npu/npu_vec.sv dv/vec/npu_vec_sva.sv $FSMV dv/uvm/vec/vec_top.vlt dv/uvm/vec/vec_top.sv" \
  UVM_SRC_E="$PKG $FP rtl/npu/npu_vec.sv dv/vec/npu_vec_sva.sv rtl/npu/npu_vec_eng.sv dv/vec/npu_vec_eng_sva.sv $FSME dv/uvm/vec/vec_eng_top.vlt dv/uvm/vec/vec_eng_top.sv"
fail=0

PYTHONPATH=$PWD/dv/uvm/vec${PYTHONPATH:+:$PYTHONPATH} REPORT_ONLY=${REPORT_ONLY:-0} python3 - <<'PYEOF' || fail=1
import os, re, sys
from cocotb_tools.runner import Verilator


class V(Verilator):
    # runner 預設 --public-flat-rw 讓全設計 public: ICG 衍生時脈會與 clk 上的正反器競爭; 改由 *.vlt 只公開頂層
    def _build_command(self):
        from pathlib import Path
        from cocotb_tools.runner import outdated
        exe = Path(self.build_dir) / self.hdl_toplevel
        if os.environ.get('RESUME') == '1' and exe.exists() and not outdated(exe, [s.value for s in self._sources + self._verilog_sources]):
            return []                                  # RESUME: 原始碼沒有比執行檔新就不重建 (runner 的 Verilator 一律重建)
        cmds = super()._build_command()
        cmds[0] = [a for a in cmds[0] if a != '--public-flat-rw']
        return cmds


e = os.environ
b, ns, ni, nc = e['UVM_B'], int(e['UVM_NS']), int(e['UVM_NI']), int(e['UVM_NC'])
args = ['--assert', '--coverage', '-Wno-fatal', '-Wno-lint', '-Wno-style', '-j', e.get('JOBS', '4'), '--timing', '-CFLAGS', '-O1']
rv, re_ = V(), V()
rv.build(sources=e['UVM_SRC_V'].split(), hdl_toplevel='vec_top', includes=['rtl/common', 'rtl/fp'], build_dir=b + '/sim_v',
         waves=False, always=False, build_args=args)
re_.build(sources=e['UVM_SRC_E'].split(), hdl_toplevel='vec_eng_top', includes=['rtl/common', 'rtl/fp'], build_dir=b + '/sim_e',
          waves=False, always=False, build_args=args)
runs = []
for s in range(1, ns + 1):
    runs.append((rv, 'vec_top', 'VecTest', 's%d' % s, {'SEED': s, 'NINS': ni, 'KERNELS': int(s == 1)}, []))
for s in range(1, ns + 1):
    runs.append((re_, 'vec_eng_top', 'VecEngTest', 'eng_s%d' % s, {'SEED': s, 'NCMD': nc, 'GNT_P': 30 + 20 * s}, []))
runs.append((re_, 'vec_eng_top', 'VecEngTest', 'eng_perf', {'SEED': 1, 'NCMD': nc, 'PERF': 1}, []))
for r_ in (1, 2):
    runs.append((rv, 'vec_top', 'VecTest', 'rand%d' % r_, {'SEED': r_ + 50, 'NINS': ni // 2}, ['+verilator+rand+reset+2', '+verilator+seed+%d' % r_]))
    runs.append((re_, 'vec_eng_top', 'VecEngTest', 'eng_rand%d' % r_, {'SEED': r_, 'NCMD': nc, 'GNT_P': 50},
                 ['+verilator+rand+reset+2', '+verilator+seed+%d' % r_]))
only = e.get('ONLY')
if e.get('REPORT_ONLY') == '1':
    sys.exit(0)
bad = 0
for r, top, tc, name, env, pa in runs:
    if only and not re.fullmatch(only, name):
        continue
    log = '%s/%s.log' % (b, name)
    sd = b + ('/sim_v' if top == 'vec_top' else '/sim_e')
    try:
        r.test(test_module='test_vec', testcase=tc, hdl_toplevel=top, build_dir=sd, test_dir=sd,
               plusargs=pa + ['+verilator+coverage+file+%s/cov_%s.dat' % (b, name)], results_xml='%s/%s.xml' % (b, name),
               extra_env={k: str(v) for k, v in env.items()}, log_file=log)
    except BaseException as x:
        print('runner:', x)
    t = open(log, errors='replace').read() if os.path.exists(log) else ''
    ok = 'TB PASS' in t and 'Assertion failed' not in t and 'FAIL=0' in t and os.path.exists('%s/cov_%s.dat' % (b, name))
    m = re.search(r'UVMVEC(ENG)?:.*', t)
    print(('PASS ' if ok else 'FAIL ') + name + '  ' + (m.group(0) if m else ''), flush=True)
    if not ok:
        bad = 1
        print('\n'.join([l for l in t.splitlines() if re.search('MISMATCH|Assertion|ERROR|Error|Traceback', l)][:8]) or t[-1500:])
sys.exit(bad)
PYEOF
# cocotb 以絕對路徑編譯: coverage 檔內的路徑改成相對於 repo (與 SV 測試平台的報告、waiver 一致)
for f in "$B"/cov_*.dat; do sed -i "s#$PWD/##g" "$f"; done
echo "=== RTL structural coverage (line / branch / expr / toggle / fsm)"
python3 dv/scripts/cov_report.py "$B"/cov_*.dat --by-module --rtl "^(rtl/(npu/npu_vec(_eng)?|fp/(fp_max|fp_small_dec|fp_mx_scale|fp_from_int|fp_fma|fp_small_enc))\.sv|${B#$PWD/}/fsm_)" \
  --expect rtl/npu/npu_vec.sv --expect rtl/npu/npu_vec_eng.sv --expect rtl/fp/fp_max.sv --expect rtl/fp/fp_small_dec.sv --expect rtl/fp/fp_mx_scale.sv \
  --expect rtl/fp/fp_from_int.sv --expect rtl/fp/fp_fma.sv --expect rtl/fp/fp_small_enc.sv \
  --waivers dv/vec/waivers.txt --require 100 --list "${LIST:-40}" || fail=1
echo "=== functional coverage (covergroup) + SVA cover (user)"
python3 dv/scripts/cov_report.py "$B"/cov_*.dat --by-module --rtl '^dv/vec/npu_vec(_eng)?_sva' --types covergroup,user \
  --expect dv/vec/npu_vec_sva.sv --expect dv/vec/npu_vec_eng_sva.sv --waivers dv/vec/waivers.txt --require 100 --list "${LIST:-40}" || fail=1
[ "$fail" -eq 0 ] && echo "##### uvm vec PASS" || { echo "##### uvm vec FAIL"; exit 1; }
