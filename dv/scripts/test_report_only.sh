#!/bin/bash
# REPORT_ONLY 唯讀測試 (不碰 build/ 下的真實結果): 在拋棄式目錄建 sentinel 結果 + 假的 verilator / cocotb runner / make,
#   對 REPORT_ONLY=1 (RESUME 未設 / RESUME=1) 及各種缺檔情況執行 runner, 要求: 0 個檔案變更 (路徑、bytes、mtime)、0 次建置 / 模擬,
#   缺檔 / 竄改 → 明確 non-pass。
# 用法: dv/scripts/test_report_only.sh <runner.sh> <結果目錄環境變數名>   例: dv/scripts/test_report_only.sh dv/scripts/run_uvm_vec.sh UVM_VEC_DIR
set -uo pipefail
cd "$(dirname "$0")/../.."
R=$1; DV=$2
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
def get_runner(*a, **k): return Verilator()
PY
touch "$T/py/cocotb_tools/__init__.py"
fixture() {   # $1 = 目錄: sentinel 結果 (建置目錄、FSM、coverage、執行紀錄、manifest)
  mkdir -p "$1/sim_v" "$1/sim_e" "$1/sim"
  for f in sim_v/Vtop sim_e/Vtop sim/Vtop fsm_x.sv fsm.json fsm.txt s1.log s1.xml; do echo "sentinel $f $RANDOM" > "$1/$f"; done
  for n in s1 s2 eng_s1; do printf '# SystemC::Coverage-3\nC '"'"'\x01f\x02rtl/x.sv\x01l\x0210\x01t\x02line\x01h\x02top\x01'"'"' 1\n' > "$1/cov_$n.dat"; done
  echo "3 3 3" > "$1/runs.txt"
  python3 dv/scripts/report_manifest.py write "$1"
  touch -d '2026-01-02 03:04:05' "$1" "$1"/* "$1"/*/*
}
snap() { [ -e "$1" ] || { echo ABSENT; return; }; find "$1" -printf '%P %y %s %T@\n' | sort; find "$1" -type f -exec sha256sum {} + | sed "s#$1/##" | sort; }
nfail=0
check() {   # $1 = 名稱, $2 = 預期 exit (0 / nz), $3 = 輸出必須包含的字串, 其後 = 環境設定
  local name=$1 want=$2 pat=$3; shift 3
  local before after rc out
  before=$(snap "$T/b"); : > "$T/count"
  out=$(env PATH="$T/bin:$PATH" PYTHONPATH="$T/py" "$DV=$T/b" REPORT_ONLY=1 "$@" bash "$R" 2>&1); rc=$?
  after=$(snap "$T/b")
  local why=""
  [ "$before" = "$after" ] || why="$why files changed: $(diff <(echo "$before") <(echo "$after") | head -4 | tr '\n' ' ');"
  [ -s "$T/count" ] && why="$why build/sim invoked: $(sort "$T/count" | uniq -c | tr '\n' ' ');"
  if [ "$want" = 0 ]; then [ $rc -eq 0 ] || why="$why exit $rc (expected 0);"; else [ $rc -ne 0 ] || why="$why exit 0 (expected non-pass);"; fi
  grep -q -- "$pat" <<< "$out" || why="$why output lacks '$pat';"
  grep -qE '^##### [a-z_ ]+ (PASS|PARTIAL)' <<< "$out" && why="$why claims PASS/PARTIAL;"
  if [ -z "$why" ]; then echo "ok   $name (exit $rc, 0 changes, 0 build/sim)"; else echo "FAIL $name:$why"; echo "$out" | tail -5; nfail=$((nfail + 1)); fi
}
for res in unset 1; do
  E=(); [ $res = 1 ] && E=(RESUME=1)
  rm -rf "$T/b"; fixture "$T/b"
  check "RESUME=$res: recorded generation" nz "REPORT-ONLY generation: runs 3 of 3" "${E[@]}"        # 假 coverage 不到 100% → non-pass, 但只讀
  rm -f "$T/b/report.manifest"; touch -d '2026-01-02 03:04:05' "$T/b"
  check "RESUME=$res: no manifest" nz "REPORT-ONLY NOT AVAILABLE" "${E[@]}"
  rm -rf "$T/b"; fixture "$T/b"; rm -f "$T/b/cov_s2.dat"; touch -d '2026-01-02 03:04:05' "$T/b"
  check "RESUME=$res: listed coverage file missing" nz "missing cov_s2.dat" "${E[@]}"
  rm -rf "$T/b"; fixture "$T/b"; echo x >> "$T/b/cov_s1.dat"; touch -d '2026-01-02 03:04:05' "$T/b" "$T/b/cov_s1.dat"
  check "RESUME=$res: coverage file changed after the run" nz "sha256 mismatch cov_s1.dat" "${E[@]}"
  rm -rf "$T/b"
  check "RESUME=$res: no result directory" nz "REPORT-ONLY NOT AVAILABLE" "${E[@]}"
done
[ $nfail -eq 0 ] && echo "##### report-only read-only test PASS ($R)" || { echo "##### report-only read-only test FAIL ($nfail case(s), $R)"; exit 1; }
