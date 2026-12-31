#!/bin/bash
# npu_gemm_cu 的 pyuvm (UVM) 回歸 + coverage: cocotb 2.1 + pyuvm 5.0 + Verilator 5.052 (dv/uvm/gemm_cu/test_gemm_cu.py)。
#   SVA / 功能 coverage: dv/npu/npu_gemm_cu_sva.sv (bind, 與 SV 測試平台共用); FSM: dv/scripts/gen_fsm_cov.py (pyslang) 產生的 cover。
#   報告: line / branch / expr / toggle / fsm_state / fsm_arc + covergroup + SVA cover, 套用 dv/npu/waivers.txt + waivers_<cfg>.txt。
# 需求: pip install cocotb==2.1.* pyuvm==5.0.* pyslang==12.1.0
# 用法: dv/scripts/run_uvm_gemm_cu.sh <npu0|npu1|npu4|...> [seeds=4] [cmds=120]   (RESUME=1: 建置清單與執行檔 sha256 都沒變才沿用執行檔; REPORT_ONLY 不支援, 在動任何檔案之前直接拒絕)
set -euo pipefail
cd "$(dirname "$0")/../.."
. dv/scripts/npu_cfg.sh
CFG=${1:-npu1}; NS=${2:-4}; NC=${3:-120}
npu_cfg "$CFG"
# 這個 runner 沒有唯讀報告模式: REPORT_ONLY 一律拒絕, 而且在任何 rm / mkdir / 建置之前 (既有結果不動)
if [ -n "${REPORT_ONLY:-}" ] && [ "${REPORT_ONLY}" != 0 ]; then echo "##### uvm gemm_cu $CFG: REPORT_ONLY is not supported by this runner (nothing was run or changed)"; exit 1; fi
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
        exe = Path(self.build_dir) / self.hdl_toplevel
        man = Path(self.build_dir) / 'build.manifest'
        cur = manifest(self)
        # RESUME: 只有建置清單 (所有原始碼 / include 目錄內容的 sha256、Verilator 版本、建置參數) 完全相同才沿用執行檔
        # 清單最後一行記錄建置完成時執行檔的 sha256: 執行檔被換掉 / 改過也會重建
        if os.environ.get('RESUME') == '1' and exe.exists() and man.exists() and man.read_text() == cur + 'exe ' + fsha(exe) + '\n':
            print('RESUME: build manifest and executable digest unchanged, reusing', exe)
            return []
        if man.exists():
            man.unlink()
        cmds = super()._build_command()
        cmds[0] = [a for a in cmds[0] if a != '--public-flat-rw']
        self._man = (man, cur, exe)
        return cmds


def fsha(f):
    import hashlib
    h = hashlib.sha256()
    with open(f, 'rb') as fp:
        for blk in iter(lambda: fp.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def manifest(r):
    import hashlib, subprocess
    files = [str(getattr(s, 'value', s)) for s in r._sources + r._verilog_sources]
    for d in r.includes:
        files += sorted(glob.glob(str(d) + '/*.sv*'))
    h = ['verilator ' + subprocess.run(['verilator', '--version'], capture_output=True, text=True).stdout.strip(),
         'args ' + ' '.join(str(getattr(a, 'value', a)) for a in r._build_args), 'params ' + repr(sorted(r.parameters.items()))]
    for f in sorted(set(files)):
        h.append(hashlib.sha256(open(f, 'rb').read()).hexdigest() + '  ' + os.path.relpath(f))
    return '\n'.join(h) + '\n'


e = os.environ
b, n, ns, nc = e['UVM_B'], int(e['UVM_N']), int(e['UVM_NS']), int(e['UVM_NC'])
r = V()
r.build(sources=e['UVM_SRC'].split(), hdl_toplevel='gemm_cu_top', includes=['rtl/common', 'dv/npu'],
        parameters={'N': n}, build_dir=b + '/sim', waves=False, always=False,
        build_args=['--assert', '--coverage', '--coverage-max-width', '32768', '-Wno-fatal', '-Wno-lint', '-Wno-style',
                    '-j', e.get('JOBS', '4'), '--timing', '-CFLAGS', '-O1'])
if getattr(r, '_man', None):
    r._man[0].write_text(r._man[1] + 'exe ' + fsha(r._man[2]) + '\n')   # 建置成功後才寫清單 (含執行檔 sha256)
runs = [('s%d' % s, s, nc, []) for s in range(1, ns + 1)] + [('rand1', 51, nc // 2, ['+verilator+rand+reset+2', '+verilator+seed+1'])]
bad = npass = 0
import time, xml.etree.ElementTree as ET
for name, seed, cmds, pa in runs:
    log, xmlf, cov = '%s/%s.log' % (b, name), '%s/%s.xml' % (b, name), '%s/cov_%s.dat' % (b, name)
    for f in (log, xmlf, cov):                         # 不接受上一次留下的 log / XML / coverage
        if os.path.exists(f):
            os.remove(f)
    t0 = time.time()
    exc = ''
    try:
        r.test(test_module='test_gemm_cu', hdl_toplevel='gemm_cu_top', build_dir=b + '/sim', test_dir=b + '/sim',
               plusargs=pa + ['+verilator+coverage+file+' + cov], results_xml=xmlf,
               extra_env={'SEED': str(seed), 'CMDS': str(cmds), 'N': str(n)},
               log_file=log)
    except SystemExit as x:
        exc = 'SystemExit %s' % x.code if x.code not in (None, 0) else ''
    except Exception as x:
        exc = 'runner exception %r' % x
    why = [exc] if exc else []
    # 判定: 本次產生的 results XML 必須剛好 1 個 test (GemmTest), failures / errors / skipped 都是 0
    try:
        ts = ET.parse(xmlf).getroot().findall('.//testsuite')
        tc = [c for t in ts for c in t.findall('testcase')]
        cnt = {k: sum(int(t.get(k, 0)) for t in ts) for k in ('tests', 'failures', 'errors', 'skipped')}
        if os.path.getmtime(xmlf) < t0:
            why.append('stale XML')
        if cnt['tests'] != 1 or [c.get('name') for c in tc] != ['GemmTest']:
            why.append('expected 1 test GemmTest, got %d %s' % (cnt['tests'], [c.get('name') for c in tc]))
        if cnt['failures'] or cnt['errors'] or cnt['skipped'] or any(c.find(k) is not None for c in tc for k in ('failure', 'error', 'skipped')):
            why.append('XML failures %d errors %d skipped %d' % (cnt['failures'], cnt['errors'], cnt['skipped']))
    except Exception as x:
        why.append('no results XML (%s)' % x.__class__.__name__)
    t = open(log, errors='replace').read() if os.path.exists(log) else ''
    m = re.search(r'UVMGEMM: N=(\d+) seed=(\d+) .*errors=(\d+)', t)
    if not m or (int(m.group(1)), int(m.group(2)), int(m.group(3))) != (n, seed, 0):
        why.append('missing/incorrect UVMGEMM summary (N=%d seed=%d errors=0 expected)' % (n, seed))
    if 'TB PASS' not in t or 'Assertion failed' in t:
        why.append('no TB PASS or assertion failed')
    if not os.path.exists(cov) or os.path.getmtime(cov) < t0:
        why.append('no coverage file from this run')
    ok = not why
    npass += ok
    print(('PASS ' if ok else 'FAIL ') + name + '  ' + (m.group(0) if m else '') + ('' if ok else '  [' + '; '.join(why) + ']'))
    if not ok:
        bad = 1
        print('\n'.join([l for l in t.splitlines() if re.search('MISMATCH|Assertion|ERROR|Error|Traceback', l)][:8]) or t[-1500:])
print('UVM runs: %d expected, %d PASS' % (len(runs), npass))
if npass != len(runs):
    bad = 1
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
