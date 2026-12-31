#!/usr/bin/env python3
"""pyuvm runner 的 coverage 世代清單 (run_uvm_vec.sh / run_uvm_gemm_cu.sh 共用)。

  write <dir>          完成的執行結束時: 寫 <dir>/report.manifest = 執行紀錄 (runs.txt) + 每個 cov_*.dat 的 sha256
  check <dir> <scratch> REPORT_ONLY: 唯讀驗證 manifest (缺檔 / sha256 不符 → exit 1), 把列出的 coverage 檔複製到 scratch,
                        stdout 印出世代摘要; <dir> 內不建立、不修改、不刪除任何檔案
"""
import glob, hashlib, os, shutil, sys, time

NAME = 'report.manifest'


def sha(f):
    h = hashlib.sha256()
    with open(f, 'rb') as fp:
        for blk in iter(lambda: fp.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def write(d):
    runs = open(os.path.join(d, 'runs.txt')).read().split()
    covs = sorted(glob.glob(os.path.join(d, 'cov_*.dat')))
    lines = ['runs %s' % ' '.join(runs), 'written %s' % time.strftime('%Y-%m-%dT%H:%M:%S%z')]
    lines += ['%s  %s' % (sha(f), os.path.basename(f)) for f in covs]
    tmp = os.path.join(d, NAME + '.tmp')
    with open(tmp, 'w') as fp:
        fp.write('\n'.join(lines) + '\n')
    os.replace(tmp, os.path.join(d, NAME))


def check(d, scratch):
    lines = open(os.path.join(d, NAME)).read().splitlines()
    hdr = {l.split(' ', 1)[0]: l.split(' ', 1)[1] for l in lines if l and not l[0] in '0123456789abcdef'}
    ent = [l.split('  ', 1) for l in lines if l and l[0] in '0123456789abcdef']
    bad = []
    if 'runs' not in hdr or len(hdr['runs'].split()) != 3:
        bad.append('no run record in manifest')
    if not ent:
        bad.append('manifest lists no coverage file')
    for h, n in ent:
        f = os.path.join(d, n)
        if os.path.basename(n) != n or not n.startswith('cov_'):
            bad.append('bad entry %r' % n)
        elif not os.path.isfile(f):
            bad.append('missing %s' % n)
        elif sha(f) != h:
            bad.append('sha256 mismatch %s (changed after the recorded run)' % n)
    if bad:
        print('\n'.join('REPORT-ONLY: ' + b for b in bad), file=sys.stderr)
        sys.exit(1)
    for h, n in ent:
        shutil.copyfile(os.path.join(d, n), os.path.join(scratch, n))
        if sha(os.path.join(scratch, n)) != h:
            print('REPORT-ONLY: copy of %s changed while reading' % n, file=sys.stderr)
            sys.exit(1)
    extra = sorted(set(os.path.basename(f) for f in glob.glob(os.path.join(d, 'cov_*.dat'))) - set(n for _, n in ent))
    nrun, nall, npass = hdr['runs'].split()
    print('runs %s of %s selected, %s PASS; %d coverage file(s); written %s%s' % (
        nrun, nall, npass, len(ent), hdr.get('written', '?'), ('; ignored unlisted ' + ' '.join(extra)) if extra else ''))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'write':
        write(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == 'check':
        check(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
