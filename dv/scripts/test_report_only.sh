#!/bin/bash
# run_uvm_vec.sh REPORT_ONLY 唯讀 / 分類測試 (不碰 build/ 下的真實結果): 在拋棄式目錄建 sentinel 世代 (log / XML / coverage /
#   建置清單 / 執行檔 / runs.json + report.manifest) 與假的 verilator / cocotb runner / make / 報告程式,
#   對 REPORT_ONLY=1 (RESUME 未設 / RESUME=1) 的各種情況要求: 0 個檔案變更 (路徑、bytes、mtime)、0 次建置 / 模擬、
#   正確的 REPORT_ONLY_STATUS 與 exit code (只有 complete 回 0)。
# 用法: dv/scripts/test_report_only.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
R=dv/scripts/run_uvm_vec.sh
T=$(mktemp -d "${TMPDIR:-/tmp}/report_only_test.XXXXXX"); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/bin" "$T/py/cocotb_tools"
for t in verilator make; do printf '#!/bin/sh\necho %s >> "%s/count"\nexit 1\n' "$t" "$T" > "$T/bin/$t"; chmod +x "$T/bin/$t"; done
cat > "$T/py/cocotb_tools/runner.py" <<PY
def _c(w):
    open('$T/count', 'a').write(w + '\n')
class Verilator:
    def __init__(self, *a, **k): _c('runner')
    def build(self, *a, **k): _c('build')
    def test(self, *a, **k): _c('sim')
    def _build_command(self): _c('build'); return []
PY
touch "$T/py/cocotb_tools/__init__.py"
printf 'import sys\nprint("fake coverage report", sys.argv[1:3])\n' > "$T/fake_cov.py"     # coverage 一律「夠」: 只看分類本身
echo "other waiver" > "$T/other_waivers.txt"
fixture() {   # $1 = 目錄, $2 = 紀錄分類 complete / partial / failed, $3 = 紀錄時的 waiver 檔
  python3 - "$1" "$2" <<'PY'
import json, os, sys
d, st = sys.argv[1], sys.argv[2]
runs = []
for i, (n, top, tc, b) in enumerate([('s1', 'vec_top', 'VecTest', 'sim_v'), ('s2', 'vec_top', 'VecTest', 'sim_v'), ('eng_s1', 'vec_eng_top', 'VecEngTest', 'sim_e')]):
    os.makedirs(os.path.join(d, b), exist_ok=True)
    open(os.path.join(d, b, top), 'w').write('sentinel exe %s\n' % top)
    open(os.path.join(d, b, 'build.manifest'), 'w').write('sentinel manifest\nexe x\n')
    sel = not (st == 'partial' and n == 's2'); ok = sel and not (st == 'failed' and n == 's2')
    r = {'name': n, 'top': top, 'test': tc, 'env': {'SEED': i + 1}, 'plusargs': [], 'build': b,
         'log': n + '.log', 'xml': n + '.xml', 'cov': 'cov_%s.dat' % n, 'selected': sel}
    if sel:
        r.update(ok=ok, why=[] if ok else ['sentinel failure'])
        open(os.path.join(d, n + '.log'), 'w').write('sentinel log %s TB PASS\n' % n)
        open(os.path.join(d, n + '.xml'), 'w').write('<testsuites><testsuite tests="1"><testcase name="%s"/></testsuite></testsuites>\n' % tc)
        open(os.path.join(d, 'cov_%s.dat' % n), 'w').write('# SystemC::Coverage-3\n')
    runs.append(r)
json.dump({'args': {'seeds': 1, 'n_ins': 1, 'eng_cmds': 1, 'only': None}, 'runs': runs}, open(os.path.join(d, 'runs.json'), 'w'))
sel = [r for r in runs if r['selected']]
open(os.path.join(d, 'runs.txt'), 'w').write('%d %d %d\n' % (len(sel), len(runs), sum(r['ok'] for r in sel)))
for f in ('fsm.json', 'fsm.txt', 'fsm_npu_vec.sv'):
    open(os.path.join(d, f), 'w').write('sentinel\n')
PY
  python3 dv/scripts/report_manifest.py write "$1" "$2" "$3" "$T/fake_cov.py" > /dev/null
  find "$1" -exec touch -h -d '2026-01-02 03:04:05' {} +
}
snap() { [ -e "$1" ] || { echo ABSENT; return; }; find "$1" -printf '%P %y %s %T@\n' | sort; find "$1" -type f -exec sha256sum {} + | sed "s#$1/##" | sort; }
nfail=0
check() {   # $1 = 名稱, $2 = 預期 exit code, $3 = 預期 REPORT_ONLY_STATUS, $4 = 輸出必須包含的字串, 其後 = 環境設定
  local name=$1 want=$2 wst=$3 pat=$4; shift 4
  local before after rc out why=""
  before=$(snap "$T/b"); : > "$T/count"
  out=$(env PATH="$T/bin:$PATH" PYTHONPATH="$T/py" UVM_VEC_DIR="$T/b" COV_REPORT="$T/fake_cov.py" REPORT_ONLY=1 "$@" bash "$R" 2>&1); rc=$?
  after=$(snap "$T/b")
  [ "$before" = "$after" ] || why="$why files changed: $(diff <(echo "$before") <(echo "$after") | head -4 | tr '\n' ' ');"
  [ -s "$T/count" ] && why="$why build/sim invoked: $(sort "$T/count" | uniq -c | tr '\n' ' ');"
  [ $rc -eq "$want" ] || why="$why exit $rc (expected $want);"
  grep -qx "REPORT_ONLY_STATUS=$wst" <<< "$out" || why="$why status is not $wst;"
  grep -q -- "$pat" <<< "$out" || why="$why output lacks '$pat';"
  grep -qE '^##### [a-z_ ]+ (PASS|PARTIAL)' <<< "$out" && why="$why claims a run PASS / PARTIAL;"
  if [ -z "$why" ]; then echo "ok   $name (exit $rc, $wst, 0 changes, 0 build/sim)"; else echo "FAIL $name:$why"; echo "$out" | tail -6; nfail=$((nfail + 1)); fi
}
W=dv/vec/waivers.txt
for res in unset 1; do
  E=(); [ $res = 1 ] && E=(RESUME=1)
  P="RESUME=$res:"
  rm -rf "$T/b"; fixture "$T/b" complete $W;          check "$P complete generation"           0 complete    "recorded complete generation verified" "${E[@]}"
  rm -rf "$T/b"; fixture "$T/b" partial $W;           check "$P partial generation"            4 partial     "was PARTIAL" "${E[@]}"
  rm -rf "$T/b"; fixture "$T/b" failed $W;            check "$P failed generation"             5 failed      "FAILED" "${E[@]}"
  rm -rf "$T/b"; fixture "$T/b" complete "$T/other_waivers.txt"
                                                      check "$P waivers changed -> reanalysis"  2 reanalysis  "REANALYSIS" "${E[@]}"
  for f in report.manifest cov_s2.dat s1.log eng_s1.xml sim_v/vec_top sim_e/build.manifest; do
    rm -rf "$T/b"; fixture "$T/b" complete $W; rm "$T/b/$f"; touch -d '2026-01-02 03:04:05' "$T/b" "$(dirname "$T/b/$f")"
    check "$P $f missing" 1 unavailable "NOT AVAILABLE" "${E[@]}"
  done
  for f in cov_s1.dat s2.log s1.xml sim_e/vec_eng_top; do
    rm -rf "$T/b"; fixture "$T/b" complete $W; echo x >> "$T/b/$f"; touch -d '2026-01-02 03:04:05' "$T/b/$f"
    check "$P $f changed" 1 unavailable "changed since the recorded run" "${E[@]}"
  done
  rm -rf "$T/b"; fixture "$T/b" complete $W
  python3 -c "import json,sys; f=sys.argv[1]; m=json.load(open(f)); m['npass']=2; json.dump(m,open(f,'w'))" "$T/b/report.manifest"; touch -d '2026-01-02 03:04:05' "$T/b/report.manifest"
  check "$P counts inconsistent with records" 1 unavailable "run counts do not match" "${E[@]}"
  rm -rf "$T/b";                                      check "$P no result directory"           1 unavailable "NOT AVAILABLE" "${E[@]}"
done
[ $nfail -eq 0 ] && echo "##### report-only read-only test PASS" || { echo "##### report-only read-only test FAIL ($nfail case(s))"; exit 1; }
