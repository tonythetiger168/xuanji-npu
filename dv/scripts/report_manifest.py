#!/usr/bin/env python3
"""pyuvm runner 的 coverage 世代紀錄 (run_uvm_vec.sh)。

  write <dir> <complete|partial|failed> <waivers> <report_parser>
      執行結束、最終判定之後: 寫 <dir>/report.manifest (JSON): 分類、Nrun / Nall / Npass、排程 (每項 test / seed / env /
      plusargs) 與其 digest、逐項 log / XML / coverage 的 sha256、建置清單 (原始碼 / include sha256、Verilator 版本、參數)
      與執行檔的 sha256、waiver 與報告程式的 sha256。
  check <dir> <scratch> <waivers> <report_parser>
      REPORT_ONLY: 唯讀驗證 (<dir> 內不建立、不修改、不刪除任何檔案), 通過 hash 檢查的 coverage 檔複製到 scratch。
      exit 0 complete / 2 reanalysis (waiver 或報告程式已變) / 4 partial / 5 failed / 1 unavailable (缺檔、hash 不符、紀錄不一致)
"""
import hashlib, json, os, shutil, sys, time
import xml.etree.ElementTree as ET

NAME = 'report.manifest'
EXIT = {'complete': 0, 'reanalysis': 2, 'partial': 4, 'failed': 5}


def sha(f):
    h = hashlib.sha256()
    with open(f, 'rb') as fp:
        for blk in iter(lambda: fp.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def osha(f):
    return sha(f) if os.path.isfile(f) else None


def sched_digest(rj):
    keep = [{k: r[k] for k in ('name', 'top', 'test', 'env', 'plusargs', 'build')} for r in rj['runs']]
    return hashlib.sha256(json.dumps({'args': {k: v for k, v in rj['args'].items() if k != 'only'}, 'runs': keep},
                                     sort_keys=True).encode()).hexdigest()


def write(d, status, waivers, parser):
    rj = json.load(open(os.path.join(d, 'runs.json')))
    nrun, nall, npass = (int(x) for x in open(os.path.join(d, 'runs.txt')).read().split())
    builds = {}
    for r in rj['runs']:
        bd = os.path.join(d, r['build'])
        if r['build'] not in builds:
            mf = os.path.join(bd, 'build.manifest')
            builds[r['build']] = {'manifest_sha256': osha(mf), 'exe': r['top'], 'exe_sha256': osha(os.path.join(bd, r['top']))}
    runs = []
    for r in rj['runs']:
        e = dict(r)
        if r['selected']:
            for k in ('log', 'xml', 'cov'):
                e[k + '_sha256'] = osha(os.path.join(d, r[k]))
        runs.append(e)
    m = {'format': 1, 'status': status, 'written': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
         'nrun': nrun, 'nall': nall, 'npass': npass, 'args': rj['args'], 'schedule_sha256': sched_digest(rj),
         'builds': builds, 'waivers_sha256': sha(waivers), 'report_parser_sha256': sha(parser), 'runs': runs}
    tmp = os.path.join(d, NAME + '.tmp')
    with open(tmp, 'w') as fp:
        json.dump(m, fp, indent=1, sort_keys=True)
    os.replace(tmp, os.path.join(d, NAME))
    print('report.manifest: %s (%d of %d runs, %d PASS)' % (status, nrun, nall, npass))


def check(d, scratch, waivers, parser):
    bad, note = [], []
    try:
        m = json.load(open(os.path.join(d, NAME)))
        runs, st = m['runs'], m['status']
        sel = [r for r in runs if r['selected']]
        if st not in ('complete', 'partial', 'failed'):
            bad.append('unknown status %r' % st)
        if (len(sel), len(runs), sum(1 for r in sel if r['ok'])) != (m['nrun'], m['nall'], m['npass']):
            bad.append('run counts do not match the per-run records')
        if sched_digest({'args': m['args'], 'runs': runs}) != m['schedule_sha256']:
            bad.append('schedule digest mismatch')
        if st == 'complete' and not (m['npass'] == m['nrun'] == m['nall'] and all(r['ok'] for r in runs)):
            bad.append('status complete but Npass = Nrun = Nall does not hold')
        for b, v in m['builds'].items():
            for k, f in (('manifest_sha256', os.path.join(d, b, 'build.manifest')), ('exe_sha256', os.path.join(d, b, v['exe']))):
                if v[k] is None:
                    bad.append('no %s recorded for %s' % (k, b))
                elif osha(f) != v[k]:
                    bad.append('%s: %s %s since the recorded run' % (b, os.path.basename(f), 'missing' if not os.path.exists(f) else 'changed'))
        for r in sel:
            for k in ('log', 'xml', 'cov'):
                f = os.path.join(d, r[k])
                if r[k + '_sha256'] is None:
                    (bad if r['ok'] else note).append('%s: no %s recorded' % (r['name'], k))
                elif osha(f) != r[k + '_sha256']:
                    bad.append('%s: %s %s since the recorded run' % (r['name'], r[k], 'missing' if not os.path.exists(f) else 'changed'))
            if r['ok'] and not bad:
                ts = ET.parse(os.path.join(d, r['xml'])).getroot().findall('.//testsuite')
                tcs = [c for t in ts for c in t.findall('testcase')]
                if [c.get('name') for c in tcs] != [r['test']] or any(c.find(k) is not None for c in tcs for k in ('failure', 'error', 'skipped')):
                    bad.append('%s: XML does not show exactly one passing %s' % (r['name'], r['test']))
    except (OSError, ValueError, KeyError, TypeError, ET.ParseError) as x:
        bad.append('unreadable record (%s: %s)' % (x.__class__.__name__, x))
    if bad:
        print('\n'.join('REPORT-ONLY: ' + b for b in bad), file=sys.stderr)
        sys.exit(1)
    for r in sel:
        if r['cov_sha256']:
            shutil.copyfile(os.path.join(d, r['cov']), os.path.join(scratch, r['cov']))
            if sha(os.path.join(scratch, r['cov'])) != r['cov_sha256']:
                print('REPORT-ONLY: %s changed while reading' % r['cov'], file=sys.stderr)
                sys.exit(1)
    cls = st
    if st == 'complete' and (sha(waivers) != m['waivers_sha256'] or sha(parser) != m['report_parser_sha256']):
        cls = 'reanalysis'
        note.append('waivers %s, report parser %s since the recorded run' % (
            'changed' if sha(waivers) != m['waivers_sha256'] else 'unchanged', 'changed' if sha(parser) != m['report_parser_sha256'] else 'unchanged'))
    print('REPORT-ONLY generation: %s, %d of %d runs, %d PASS, written %s%s' % (
        st, m['nrun'], m['nall'], m['npass'], m['written'], ''.join('; ' + n for n in note)))
    sys.exit(EXIT[cls])


if __name__ == '__main__':
    if len(sys.argv) == 6 and sys.argv[1] == 'write':
        write(*sys.argv[2:])
    elif len(sys.argv) == 6 and sys.argv[1] == 'check':
        check(*sys.argv[2:])
    else:
        sys.exit(__doc__)
