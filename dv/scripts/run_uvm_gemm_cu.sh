#!/bin/bash
# npu_gemm_cu 的 pyuvm (UVM) 回歸 + coverage: cocotb 2.1 + pyuvm 5.0 + Verilator 5.052 (dv/uvm/gemm_cu/test_gemm_cu.py)。
#   SVA / 功能 coverage: dv/npu/npu_gemm_cu_sva.sv (bind, 與 SV 測試平台共用); FSM: dv/scripts/gen_fsm_cov.py (pyslang) 產生的 cover。
#   報告: line / branch / expr / toggle / fsm_state / fsm_arc + covergroup + SVA cover, 套用 dv/npu/waivers.txt + waivers_<cfg>.txt。
# 需求: pip install cocotb==2.1.* pyuvm==5.0.* pyslang==12.1.0
# 用法: dv/scripts/run_uvm_gemm_cu.sh <npu0|npu1|npu4|...> [seeds=4] [cmds=120]   (RESUME=1: 保留建置, 原始碼未變不重建)
set -euo pipefail
cd "$(dirname "$0")/../.."
. dv/scripts/npu_cfg.sh
CFG=${1:-npu1}; NS=${2:-4}; NC=${3:-120}
npu_cfg "$CFG"
B=$PWD/build/uvm_gemm_cu_$CFG; [ "${RESUME:-0}" = 1 ] || rm -rf "$B"; mkdir -p "$B"; rm -f "$B"/cov_*.dat
RTL="rtl/common/npu_pkg.sv rtl/common/clock_gate.sv rtl/fp/fp_from_int.sv rtl/fp/fp_add.sv rtl/fp/fp_narrow.sv rtl/fp/fp_small_enc.sv
     rtl/npu/npu_pe_mac.sv rtl/npu/npu_mma.sv rtl/npu/npu_gemm_cu.sv"
python3 dv/scripts/gen_fsm_cov.py -I rtl/common $RTL --top npu_gemm_cu -GN=$N --split -o "$B/fsm_new" --json "$B/fsm.json" > "$B/fsm.txt"
for f in "$B"/fsm_new/fsm_*.sv; do [ -e "$f" ] || continue; cmp -s "$f" "$B/${f##*/}" || cp "$f" "$B/"; done   # 內容沒變不覆寫 (RESUME 時不觸發重建)
export UVM_B="$B" UVM_N="$N" UVM_NS="$NS" UVM_NC="$NC" \
  UVM_SRC="$RTL dv/npu/npu_mma_sva.sv dv/npu/npu_gemm_cu_sva.sv $B/fsm_npu_mma.sv $B/fsm_npu_gemm_cu.sv dv/uvm/gemm_cu/gemm_cu_top.vlt dv/uvm/gemm_cu/gemm_cu_top.sv"
fail=0
PYTHONPATH=$PWD/dv/uvm/gemm_cu${PYTHONPATH:+:$PYTHONPATH} python3 - <<'PYEOF' || fail=1
import glob, os, re, sys
from cocotb_tools.runner import Verilator


class V(Verilator):
    # runner 預設 --public-flat-rw 讓全設計 public: npu_mma 列級 ICG 的衍生時脈會與 clk 上的正反器競爭
    # (SVA a_fl_diag 失敗)。改由 gemm_cu_top.vlt 只公開頂層。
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
b, n, ns, nc = e['UVM_B'], int(e['UVM_N']), int(e['UVM_NS']), int(e['UVM_NC'])
r = V()
r.build(sources=e['UVM_SRC'].split(), hdl_toplevel='gemm_cu_top', includes=['rtl/common', 'dv/npu'],
        parameters={'N': n}, build_dir=b + '/sim', waves=False, always=False,
        build_args=['--assert', '--coverage', '--coverage-max-width', '32768', '-Wno-fatal', '-Wno-lint', '-Wno-style',
                    '-j', e.get('JOBS', '4'), '--timing', '-CFLAGS', '-O1'])
runs = [('s%d' % s, s, nc, []) for s in range(1, ns + 1)] + [('rand1', 51, nc // 2, ['+verilator+rand+reset+2', '+verilator+seed+1'])]
bad = 0
for name, seed, cmds, pa in runs:
    log = '%s/%s.log' % (b, name)
    try:
        r.test(test_module='test_gemm_cu', hdl_toplevel='gemm_cu_top', build_dir=b + '/sim', test_dir=b + '/sim',
               plusargs=pa + ['+verilator+coverage+file+%s/cov_%s.dat' % (b, name)], results_xml='%s/%s.xml' % (b, name),
               extra_env={'SEED': str(seed), 'CMDS': str(cmds), 'N': str(n)},
               log_file=log)
    except SystemExit:
        pass
    except Exception as x:
        print('runner exception', x)
    t = open(log, errors='replace').read() if os.path.exists(log) else ''
    ok = 'TB PASS' in t and 'Assertion failed' not in t and os.path.exists('%s/cov_%s.dat' % (b, name))
    m = re.search(r'UVMGEMM:.*', t)
    print(('PASS ' if ok else 'FAIL ') + name + '  ' + (m.group(0) if m else ''))
    if not ok:
        bad = 1
        print('\n'.join([l for l in t.splitlines() if re.search('MISMATCH|Assertion|ERROR|Error|Traceback', l)][:8]) or t[-1500:])
sys.exit(bad)
PYEOF
# cocotb 以絕對路徑編譯: coverage 檔內的路徑改成相對於 repo (與 SV 測試平台的報告、waiver 一致)
for f in "$B"/cov_*.dat; do sed -i "s#$PWD/##g" "$f"; done
W=$B/waivers.txt; cat dv/npu/waivers.txt dv/npu/waivers_$CFG.txt > "$W" 2>/dev/null || true
echo "=== RTL structural coverage (line / branch / expr / toggle / fsm)"
python3 dv/scripts/cov_report.py "$B"/cov_*.dat --by-module --rtl "^(rtl/npu/npu_gemm_cu\.sv|${B#$PWD/}/fsm_npu_gemm_cu)" --expect rtl/npu/npu_gemm_cu.sv \
  --waivers "$W" --require 100 --list "${LIST:-40}" || fail=1
echo "=== functional coverage (covergroup) + SVA cover"
python3 dv/scripts/cov_report.py "$B"/cov_*.dat --by-module --rtl '^dv/npu/npu_gemm_cu_sva' --types covergroup,user \
  --waivers "$W" --require 100 --list "${LIST:-40}" || fail=1
[ "$fail" -eq 0 ] && echo "##### uvm gemm_cu $CFG PASS" || { echo "##### uvm gemm_cu $CFG FAIL"; exit 1; }
