"""Classify one completed subsystem simulator attempt, not its build."""
import re
import sys
from pathlib import Path

SEGMENT = r"[A-Za-z_][\w$]*(?:\[\d+\])*"
PATH = rf"(?:TOP\.)?npu_ss_tb(?:\.{SEGMENT})*"
# Source filename and bound monitor instance both match this bench's source list.
# Verilator 5.052 may omit TOP and put a generated array segment after the bind.
SVA = re.compile(
    rf"^(?:\[[^\]\r\n]+\]\s+)?%Error:\s+(?:[^\n:]+/)?[A-Za-z_]\w*_sva\.sv:\d+:\s+"
    rf"Assertion failed in ({PATH}\.(?:u_(?:sva|dma_sva|mc_sva|e2e))"
    rf"(?:\.{SEGMENT})*\.[A-Za-z_]\w*)\s*:"
)
CHECK = re.compile(
    r"^(?:MISMATCH (?:L2 line |ext line )\S+|ERROR: (?:"
    r"completion for unknown / duplicate / unissued id \d+|irq != cpl_valid|"
    r"busy after all completions|wt command #\d+ .* completed before earlier command #\d+|"
    r"vec_err pulses \S+ != expected \S+|perf_steps (?:\(fill_all\) )?\S+ != \S+|"
    r"fill_all prime \d+ not in output register|fill_all did not reach oc = \S+|"
    r"llm_pairs \d+: (?:X not in output register|src_v \S+ != \S+)|"
    r"DMA channel state not cleared by reset))"
)

def classify(rc, log):
    lines = log.splitlines()
    passed = lines.count("TB PASS")
    failed = lines.count("TB FAIL")
    asserted = any("Assertion failed" in line for line in lines)
    if rc not in (0, 1, 134):
        return "infrastructure", f"rc={rc}"
    if any(line.startswith("ERROR: watchdog - no progress") for line in lines):
        return "watchdog", "bench watchdog fired; not counted as a verified kill"
    if passed == 1 and not failed and not asserted and rc == 0 and not any(
        line.startswith(("%Error:", "MISMATCH ", "ERROR:")) for line in lines
    ):
        return "pass", "TB PASS"
    if not passed and rc in (1, 134):
        for line in lines:
            match = SVA.match(line)
            if match:
                return "kill", match[1]
    if not passed and failed == 1 and rc == 0 and not asserted:
        for line in lines:
            if CHECK.match(line):
                return "kill", line
    return "unclassified", f"rc={rc}: no unambiguous recognized verdict"

if __name__ == "__main__":
    rc, path = sys.argv[1:]
    result, reason = classify(int(rc), Path(path).read_text(encoding="utf-8", errors="replace"))
    print(result + "\t" + reason)
