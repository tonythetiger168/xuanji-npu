#!/bin/bash
# npu_vec / npu_vec_eng 的 pyuvm (UVM) 回歸 + coverage: cocotb 2.1 + pyuvm 5.0 + Verilator 5.052 (dv/uvm/vec/test_vec.py)。
#   預測器: dv/vec/vec_ref.py; 刺激: dv/vec/gen_vec_vectors.make / vec_kernels / gen_eng_vectors.make (與 SV 測試平台共用)。
#   SVA / 功能 coverage: dv/vec/npu_vec_sva.sv、npu_vec_eng_sva.sv (bind); FSM: gen_fsm_cov.py (pyslang)。
#   報告: line / branch / expr / toggle / fsm + covergroup + SVA cover, 套用 dv/vec/waivers.txt, 要求 100%。
# 需求: pip install cocotb==2.1.* pyuvm==5.0.* pyslang==12.1.0 numpy
# 用法: dv/scripts/run_uvm_vec.sh [seeds=4] [n_ins=6000] [eng_cmds=60]
#   RESUME=1: 建置清單 (所有原始碼 / include 目錄檔案的 sha256、Verilator 版本、建置參數) 相同時沿用執行檔
#   ONLY=<regex>: 只跑名稱相符的執行 → 結果標成 PARTIAL (不是 PASS); 沒有相符的執行 → FAIL
#   REPORT_ONLY=1: 完全唯讀 (不論 RESUME): 不 mkdir / rm / 產生 FSM / 建置 / 模擬, 不改任何既有檔;
#     只讀執行結束時寫下的 report.manifest (逐項 log / XML / coverage、建置清單 / 執行檔、waiver、報告程式的 sha256), 驗證後複製到暫存目錄出報告
#     → 分類 complete / reanalysis / partial / failed / unavailable (見下方 REPORT_ONLY 區塊); 不會建立新的執行
#   UVM_VEC_DIR=<dir>: 建置 / 結果目錄 (預設 build/uvm_vec)
set -euo pipefail
cd "$(dirname "$0")/../.."
NS=${1:-4}; NI=${2:-6000}; NC=${3:-60}
B=${UVM_VEC_DIR:-$PWD/build/uvm_vec}
COV_REPORT=${COV_REPORT:-dv/scripts/cov_report.py}   # 報告程式 (測試可換成假的)
WAIVERS=dv/vec/waivers.txt
cov_reports() {   # $1 = coverage 檔所在目錄
  local fail=0
  echo "=== RTL structural coverage (line / branch / expr / toggle / fsm)"
  python3 "$COV_REPORT" "$1"/cov_*.dat --by-module --rtl "^(rtl/(npu/npu_vec(_eng)?|fp/(fp_max|fp_small_dec|fp_mx_scale|fp_from_int|fp_fma|fp_small_enc))\.sv|${B#$PWD/}/fsm_)" \
    --expect rtl/npu/npu_vec.sv --expect rtl/npu/npu_vec_eng.sv --expect rtl/fp/fp_max.sv --expect rtl/fp/fp_small_dec.sv --expect rtl/fp/fp_mx_scale.sv \
    --expect rtl/fp/fp_from_int.sv --expect rtl/fp/fp_fma.sv --expect rtl/fp/fp_small_enc.sv \
    --waivers "$WAIVERS" --require 100 --list "${LIST:-40}" || fail=1
  echo "=== functional coverage (covergroup) + SVA cover (user)"
  python3 "$COV_REPORT" "$1"/cov_*.dat --by-module --rtl '^dv/vec/npu_vec(_eng)?_sva' --types covergroup,user \
    --expect dv/vec/npu_vec_sva.sv --expect dv/vec/npu_vec_eng_sva.sv --waivers "$WAIVERS" --require 100 --list "${LIST:-40}" || fail=1
  return $fail
}

if [ "${REPORT_ONLY:-0}" = 1 ]; then
  # 唯讀分流: 在任何 mkdir / rm / FSM / 建置之前; B 裡的檔案一律不寫。結果第一行之後印 REPORT_ONLY_STATUS=<分類> (機器可讀):
  #   complete (exit 0): 紀錄是完整執行、Npass = Nrun = Nall、逐項 hash 相符、waiver / 報告程式未變, 且 coverage 重算仍 100%
  #   reanalysis (exit 2): 同上但 waiver 或報告程式已變 → 只是用新 waiver 重新分析舊資料, 不是當時的 gate PASS
  #   partial (exit 4) / failed (exit 5): 紀錄本身不是完整通過的執行 (coverage 夠也不算)
  #   unavailable (exit 1): 沒有紀錄、缺檔、hash 不符或紀錄不一致; 不會建立新的執行
  if [ ! -f "$B/report.manifest" ]; then echo "REPORT_ONLY_STATUS=unavailable"; echo "##### uvm vec REPORT-ONLY NOT AVAILABLE (no report.manifest in $B; nothing was run or changed)"; exit 1; fi
  S=$(mktemp -d "${TMPDIR:-/tmp}/uvm_vec_report.XXXXXX"); trap 'rm -rf "$S"' EXIT
  rc=0; python3 dv/scripts/report_manifest.py check "$B" "$S" "$WAIVERS" "$COV_REPORT" || rc=$?
  case $rc in 0) ST=complete;; 2) ST=reanalysis;; 4) ST=partial;; 5) ST=failed;; *) ST=unavailable;; esac
  echo "REPORT_ONLY_STATUS=$ST"
  [ "$ST" = unavailable ] && { echo "##### uvm vec REPORT-ONLY NOT AVAILABLE (record check failed; nothing was run or changed)"; exit 1; }
  cv=0; cov_reports "$S" || cv=1
  case $ST in
    complete)   [ $cv -eq 0 ] && { echo "##### uvm vec REPORT-ONLY: recorded complete generation verified, coverage re-checked 100% (no runs in this invocation)"; exit 0; } ;;
    reanalysis) echo "##### uvm vec REPORT-ONLY REANALYSIS (waivers or report parser changed since the recorded run; not the recorded gate)"; exit 2 ;;
    partial)    echo "##### uvm vec REPORT-ONLY: recorded generation was PARTIAL (not an acceptance)"; exit 4 ;;
    failed)     echo "##### uvm vec REPORT-ONLY: recorded generation FAILED (not an acceptance)"; exit 5 ;;
  esac
  echo "##### uvm vec REPORT-ONLY: coverage below requirement"; exit 1
fi

[ "${RESUME:-0}" = 1 ] || rm -rf "$B"; mkdir -p "$B"; rm -f "$B"/cov_*.dat "$B/runs.txt" "$B/runs.json" "$B/report.manifest"
PKG="rtl/common/npu_pkg.sv rtl/common/npu_vec_pkg.sv rtl/common/clock_gate.sv"
FP="rtl/fp/fp_add.sv rtl/fp/fp_mul.sv rtl/fp/fp_narrow.sv rtl/fp/fp_widen.sv rtl/fp/sfu.sv rtl/fp/fp_max.sv rtl/fp/fp_small_dec.sv rtl/fp/fp_mx_scale.sv rtl/fp/fp_from_int.sv rtl/fp/fp_fma.sv rtl/fp/fp_small_enc.sv"
python3 dv/scripts/gen_fsm_cov.py -I rtl/common $PKG rtl/npu/npu_vec.sv rtl/npu/npu_vec_eng.sv --top npu_vec_eng --split -o "$B/fsm_new" --json "$B/fsm.json" > "$B/fsm.txt"
for f in "$B"/fsm_new/fsm_*.sv; do [ -e "$f" ] || continue; cmp -s "$f" "$B/${f##*/}" || cp "$f" "$B/"; done   # 內容沒變不覆寫 (RESUME 時不觸發重建)
FSMV=$(ls "$B"/fsm_npu_vec.sv 2>/dev/null || true); FSME="$FSMV $(ls "$B"/fsm_npu_vec_eng.sv 2>/dev/null || true)"
echo "FSM: $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(len(d), 'state machine(s)', ' '.join(d))" "$B/fsm.json")"
export UVM_B="$B" UVM_NS="$NS" UVM_NI="$NI" UVM_NC="$NC" \
  UVM_SRC_V="$PKG $FP rtl/npu/npu_vec.sv dv/vec/npu_vec_sva.sv $FSMV dv/uvm/vec/vec_top.vlt dv/uvm/vec/vec_top.sv" \
  UVM_SRC_E="$PKG $FP rtl/npu/npu_vec.sv dv/vec/npu_vec_sva.sv rtl/npu/npu_vec_eng.sv dv/vec/npu_vec_eng_sva.sv $FSME dv/uvm/vec/vec_eng_top.vlt dv/uvm/vec/vec_eng_top.sv"
fail=0; pyfail=0

PYTHONPATH=$PWD/dv/uvm/vec${PYTHONPATH:+:$PYTHONPATH} python3 - <<'PYEOF' || pyfail=1
import os, re, sys
from cocotb_tools.runner import Verilator


class V(Verilator):
    # runner 預設 --public-flat-rw 讓全設計 public: ICG 衍生時脈會與 clk 上的正反器競爭; 改由 *.vlt 只公開頂層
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
    import glob, hashlib, subprocess
    files = [str(getattr(s, 'value', s)) for s in r._sources + r._verilog_sources]
    for d in r.includes:
        files += sorted(glob.glob(str(d) + '/*.sv*'))
    h = ['verilator ' + subprocess.run(['verilator', '--version'], capture_output=True, text=True).stdout.strip(),
         'args ' + ' '.join(str(getattr(a, 'value', a)) for a in r._build_args)]
    for f in sorted(set(files)):
        h.append(hashlib.sha256(open(f, 'rb').read()).hexdigest() + '  ' + os.path.relpath(f))
    return '\n'.join(h) + '\n'


e = os.environ
b, ns, ni, nc = e['UVM_B'], int(e['UVM_NS']), int(e['UVM_NI']), int(e['UVM_NC'])
args = ['--assert', '--coverage', '-Wno-fatal', '-Wno-lint', '-Wno-style', '-j', e.get('JOBS', '4'), '--timing', '-CFLAGS', '-O1']
rv, re_ = V(), V()
rv.build(sources=e['UVM_SRC_V'].split(), hdl_toplevel='vec_top', includes=['rtl/common', 'rtl/fp'], build_dir=b + '/sim_v',
         waves=False, always=False, build_args=args)
re_.build(sources=e['UVM_SRC_E'].split(), hdl_toplevel='vec_eng_top', includes=['rtl/common', 'rtl/fp'], build_dir=b + '/sim_e',
          waves=False, always=False, build_args=args)
for r_ in (rv, re_):
    if getattr(r_, '_man', None):
        r_._man[0].write_text(r_._man[1] + 'exe ' + fsha(r_._man[2]) + '\n')   # 建置成功後才寫清單 (含執行檔 sha256)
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
import time, xml.etree.ElementTree as ET
bad = npass = nrun = 0
rec = []                                               # 每個排程項目: 給 report.manifest 的機器可讀紀錄
for r, top, tc, name, env, pa in runs:
    sched = {'name': name, 'top': top, 'test': tc, 'env': env, 'plusargs': pa,
             'build': 'sim_v' if top == 'vec_top' else 'sim_e', 'log': name + '.log', 'xml': name + '.xml', 'cov': 'cov_%s.dat' % name}
    if only and not re.fullmatch(only, name):
        rec.append(dict(sched, selected=False))
        continue
    nrun += 1
    log, xmlf, cov = '%s/%s.log' % (b, name), '%s/%s.xml' % (b, name), '%s/cov_%s.dat' % (b, name)
    for f in (log, xmlf, cov):                         # 不接受上一次留下的 log / XML / coverage
        if os.path.exists(f):
            os.remove(f)
    sd = b + ('/sim_v' if top == 'vec_top' else '/sim_e')
    t0 = time.time()
    why = []
    try:
        r.test(test_module='test_vec', testcase=tc, hdl_toplevel=top, build_dir=sd, test_dir=sd,
               plusargs=pa + ['+verilator+coverage+file+' + cov], results_xml=xmlf,
               extra_env={k: str(v) for k, v in env.items()}, log_file=log)
    except SystemExit as x:
        if x.code not in (None, 0):
            why.append('SystemExit %s' % x.code)
    except BaseException as x:
        why.append('runner exception %r' % x)
    # 判定: 本次產生的 results XML 剛好 1 個 test (tc), failures / errors / skipped 都是 0
    try:
        ts = ET.parse(xmlf).getroot().findall('.//testsuite')
        tcs = [c for t_ in ts for c in t_.findall('testcase')]
        cnt = {k: sum(int(t_.get(k, 0)) for t_ in ts) for k in ('tests', 'failures', 'errors', 'skipped')}
        if os.path.getmtime(xmlf) < t0:
            why.append('stale XML')
        if cnt['tests'] != 1 or [c.get('name') for c in tcs] != [tc]:
            why.append('expected 1 test %s, got %d %s' % (tc, cnt['tests'], [c.get('name') for c in tcs]))
        if cnt['failures'] or cnt['errors'] or cnt['skipped'] or any(c.find(k) is not None for c in tcs for k in ('failure', 'error', 'skipped')):
            why.append('XML failures %d errors %d skipped %d' % (cnt['failures'], cnt['errors'], cnt['skipped']))
    except Exception as x:
        why.append('no results XML (%s)' % x.__class__.__name__)
    t = open(log, errors='replace').read() if os.path.exists(log) else ''
    m = re.search(r'UVMVEC(ENG)?: seed=(\d+) .*errors=(\d+)', t)
    if not m or int(m.group(2)) != int(env['SEED']) or int(m.group(3)) != 0 or bool(m.group(1)) != (top == 'vec_eng_top'):
        why.append('missing/incorrect summary (seed=%d errors=0 expected)' % env['SEED'])
    if 'TB PASS' not in t or 'Assertion failed' in t:
        why.append('no TB PASS, or assertion failed')
    if not os.path.exists(cov) or os.path.getmtime(cov) < t0:
        why.append('no coverage file from this run')
    ok = not why
    npass += ok
    rec.append(dict(sched, selected=True, ok=ok, why=why))
    print(('PASS ' if ok else 'FAIL ') + name + '  ' + (m.group(0) if m else '') + ('' if ok else '  [' + '; '.join(why) + ']'), flush=True)
    if not ok:
        bad = 1
        print('\n'.join([l for l in t.splitlines() if re.search('MISMATCH|Assertion|ERROR|Error|Traceback', l)][:8]) or t[-1500:])
print('UVM runs: %d selected of %d, %d PASS' % (nrun, len(runs), npass))
if nrun == 0:
    print('ONLY matched no run')
    bad = 1
open(b + '/runs.txt', 'w').write('%d %d %d\n' % (nrun, len(runs), npass))
import json
json.dump({'args': {'seeds': ns, 'n_ins': ni, 'eng_cmds': nc, 'only': only}, 'runs': rec}, open(b + '/runs.json', 'w'), indent=1)
sys.exit(bad)
PYEOF
# cocotb 以絕對路徑編譯: coverage 檔內的路徑改成相對於 repo (與 SV 測試平台的報告、waiver 一致)
for f in "$B"/cov_*.dat; do [ -e "$f" ] || continue; sed -i "s#$PWD/##g" "$f"; done
cov_reports "$B" || fail=1
[ -f "$B/runs.txt" ] || { echo "##### uvm vec FAIL (no run record)"; exit 1; }
read -r NRUN NALL NPASS < "$B/runs.txt"
# 世代紀錄 (給之後的 REPORT_ONLY 唯讀驗證): complete / partial / failed + 逐項 log / XML / coverage、建置、waiver、報告程式的 sha256
#   partial: 選了部分執行且全部通過 (coverage 不要求 100%); failed: 有執行失敗, 或完整執行但 coverage 不到 100%
ST=complete; if [ "$pyfail" -ne 0 ] || [ "$NPASS" -ne "$NRUN" ]; then ST=failed; elif [ "$NRUN" -ne "$NALL" ]; then ST=partial; elif [ "$fail" -ne 0 ]; then ST=failed; fi
python3 dv/scripts/report_manifest.py write "$B" "$ST" "${WAIVERS}" "${COV_REPORT}"
[ "$ST" = failed ] && { echo "##### uvm vec FAIL"; exit 1; }
[ "$ST" = partial ] && { echo "##### uvm vec PARTIAL ($NRUN of $NALL runs, all PASS; coverage not required; not a full acceptance)"; exit 0; }
echo "##### uvm vec PASS"
