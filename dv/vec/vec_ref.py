#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# NPU 向量核 (rtl/npu/npu_vec.sv) 的位元精確參考模型: 指令編碼、格式轉換 (BF16 / FP16 / INT32 / MXFP8 / MXFP4)、
# 逐 lane FP32 運算 (rtl/fp 的 fp_add / fp_mul / sfu) 與固定順序的樹狀歸約。語意見 docs/npu_vec.md。
import os, sys
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'fp'))
import fp_ref                                    # noqa: E402
import sfu_ref                                   # noqa: E402

VL = 16                                          # lane 數 (一個 L2 line = 16 × FP32)
NV = 8                                           # 向量暫存器數
QNAN = 0x7FC00000

# 指令 (npu_vec_ins_t, 77 bit): {op[3:0], fn[2:0], vd[2:0], va[2:0], vb[2:0], part[2:0], imm[31:0], line[25:0]}
OPS = dict(NOP=0, LD=1, ST=2, ADD=3, SUB=4, MUL=5, MAX=6, SFU=7, SPLAT=8, RSUM=9, RMAX=10, TOPK=11, FMA=12, CMP=13, RNG=14)
OPN = {v: k for k, v in OPS.items()}
LD_FMT = dict(FP32=0, BF16=1, FP16=2, INT32=3, E4M3=4, E5M2=5, E2M1=6)    # LD 的 fn
ST_FMT = dict(FP32=0, BF16=1, BF16P=2, E4M3=3, E5M2=4, B8=5)              # ST 的 fn (2..5: v6.3.19 訓練)
CMP_FN = dict(LT=0, LE=1, EQ=2, SEL=3, ABS=4, MIN=5, MXSC=6)             # CMP 的 fn
RNG_FN = dict(RAND=0, SEED=1, SRBF=2)                                    # RNG 的 fn
SFU_FN = dict(RECIP=0, RSQRT=1, EXP2=2, EXP=3, SINPI=4, COSPI=5)          # SFU 的 fn
INS_W = 77


def enc(op, fn=0, vd=0, va=0, vb=0, part=0, imm=0, line=0):
    op = OPS[op] if isinstance(op, str) else op
    v = op
    for w, x in ((3, fn), (3, vd), (3, va), (3, vb), (3, part), (32, imm), (26, line)):
        assert 0 <= x < (1 << w)
        v = (v << w) | x
    return v


def dec(v):
    f = {}
    for name, w in (('line', 26), ('imm', 32), ('part', 3), ('vb', 3), ('va', 3), ('vd', 3), ('fn', 3), ('op', 4)):
        f[name] = v & ((1 << w) - 1)
        v >>= w
    return f


def legal(f):
    op, fn = f['op'], f['fn']
    if op > 14:
        return False
    if op == 12:
        return fn <= 3
    if op == 13:
        return fn <= 6
    if op == 14:
        return fn <= 2
    if op == 11:
        return fn <= 1
    if op == 1:
        return fn <= 6
    if op == 2:
        return fn <= 5
    if op == 7:
        return fn <= 5
    return True


# ---------------- 格式轉換 ----------------
# 小格式 (OCP MX v1.0 / IEEE FP16): (E, M, bias, 特殊值)
#   'ieee': 指數全 1 = inf / NaN; 'e4m3': 只有 S.1111.111 = NaN (無 inf); 'none': 無 inf / NaN (E2M1)
SMALL = {'FP16': (5, 10, 15, 'ieee'), 'E4M3': (4, 3, 7, 'e4m3'), 'E5M2': (5, 2, 15, 'ieee'), 'E2M1': (2, 1, 1, 'none')}
ELEM_W = {'FP32': 32, 'INT32': 32, 'BF16': 16, 'FP16': 16, 'E4M3': 8, 'E5M2': 8, 'E2M1': 4}


def dec_small(x, fmt, scale):
    """小格式元素 × 2^(scale-127) → FP32 (次正規元素精確解碼; 結果 FTZ / 溢位成 inf)。scale = 0xFF → NaN。"""
    e, m, bias, sp = SMALL[fmt]
    s = (x >> (e + m)) & 1
    ex = (x >> m) & ((1 << e) - 1)
    fr = x & ((1 << m) - 1)
    if scale == 0xFF:
        return QNAN
    if sp == 'ieee' and ex == (1 << e) - 1:
        return QNAN if fr else ((s << 31) | 0x7F800000)
    if sp == 'e4m3' and ex == (1 << e) - 1 and fr == (1 << m) - 1:
        return QNAN
    if ex == 0:
        v = Fraction(fr, 1 << m) * Fraction(2) ** (1 - bias)
    else:
        v = Fraction((1 << m) | fr, 1 << m) * Fraction(2) ** (ex - bias)
    v *= Fraction(2) ** (scale - 127)
    return fp_ref.round_to(-v if s else v, s, fp_ref.FP32)


def dec_elem(x, fmt, scale):
    if fmt == 'FP32':
        return x
    if fmt == 'BF16':
        return fp_ref.cvt(x, fp_ref.BF16, fp_ref.FP32)
    if fmt == 'INT32':
        v = x - (1 << 32) if x >> 31 else x
        return fp_ref.round_to(Fraction(v), 0, fp_ref.FP32)
    if fmt == 'FP16':
        return dec_small(x, fmt, 127)
    return dec_small(x, fmt, scale)


def ld_lanes(line_val, fmt, part, scale):
    w = ELEM_W[fmt]
    per = 512 // w
    base = 0 if w == 32 else (part % (per // VL)) * VL
    return [dec_elem((line_val >> (w * (base + i))) & ((1 << w) - 1), fmt, scale) for i in range(VL)]


def st_line(va, vb, fmt, imm=0):
    if fmt == 'FP32':
        return sum(va[i] << (32 * i) for i in range(VL))
    el = [fp_ref.cvt(x, fp_ref.FP32, fp_ref.BF16) for x in va + vb]
    if fmt == 'BF16P':                           # GEMM byte-planar: 每組 G 個元素先放低位元組、再放高位元組
        g = 4 << (imm & 3)
        by = [0] * 64
        for e, x in enumerate(el):
            o = 2 * g * (e // g) + e % g
            by[o], by[o + g] = x & 0xFF, x >> 8
        return sum(by[i] << (8 * i) for i in range(64))
    return sum(el[i] << (16 * i) for i in range(2 * VL))


# FP8 編碼 (MX 量化): (E, M, bias, 最大有限值的碼, NaN 碼)
ENC8 = {'E4M3': (4, 3, 7, 0x7E, 0x7F), 'E5M2': (5, 2, 15, 0x7B, 0x7E)}


def enc8(x, scale, fmt):
    """FP32 x ÷ 2^(scale-127) → FP8 碼: RNE (含次正規數), 超過最大值 (含 inf) 飽和, NaN / scale 0xFF → NaN 碼, 輸入 DAZ。"""
    e, m, bias, maxc, nanc = ENC8[fmt]
    c, s, v = fp_ref.classify(x, fp_ref.FP32)
    if scale == 0xFF or c == 'nan':
        return nanc
    if c == 'inf':
        return (s << 7) | maxc
    if c == 'zero':
        return s << 7
    a = abs(v) * Fraction(2) ** (127 - scale)
    k = a.numerator.bit_length() - a.denominator.bit_length()
    while Fraction(2) ** k > a:
        k -= 1
    while Fraction(2) ** (k + 1) <= a:
        k += 1
    sub = k < 1 - bias
    quantum = Fraction(2) ** ((1 - bias if sub else k) - m)
    t = a / quantum
    n, r = divmod(t.numerator, t.denominator)
    rem = Fraction(r, t.denominator)
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and n & 1):
        n += 1
    code = n if sub else ((k + bias - 1) << m) + n
    return (s << 7) | min(code, maxc)


def st_half(va, vb, vd, fmt, imm, part):
    """ST fn 3..5 的半個 line (32 byte)。FP8 比例 = vd 的位元組 (imm[2] = 0: 第 e % G 個; 1: 第 0 個)。"""
    el = va + vb
    if fmt == 'B8':
        by = [x & 0xFF for x in el]
    else:
        cb = [(vd[i // 4] >> (8 * (i % 4))) & 0xFF for i in range(64)]
        g = 4 << (imm & 3)
        by = [enc8(x, cb[0] if imm & 4 else cb[e % g], fmt) for e, x in enumerate(el)]
    return sum(by[i] << (8 * i) for i in range(32))


# ---------------- 訓練運算 (v6.3.19) ----------------
def fp_fma(a, b, c, neg_p=0, neg_c=0):
    """(±a × b) ± c, 一次 RNE 捨入; DAZ / FTZ; NaN、inf × 0、inf − inf → qNaN; 精確 0: 兩項都是 0 且同為負 → −0, 否則 +0。"""
    ca, sa, va = fp_ref.classify(a, fp_ref.FP32)
    cb, sb, vb = fp_ref.classify(b, fp_ref.FP32)
    cc, sc, vc = fp_ref.classify(c, fp_ref.FP32)
    sp, sc = sa ^ sb ^ neg_p, sc ^ neg_c
    if 'nan' in (ca, cb, cc) or (ca == 'inf' and cb == 'zero') or (cb == 'inf' and ca == 'zero'):
        return QNAN
    pinf = ca == 'inf' or cb == 'inf'
    if pinf and cc == 'inf':
        return ((sp << 31) | 0x7F800000) if sp == sc else QNAN
    if pinf:
        return (sp << 31) | 0x7F800000
    if cc == 'inf':
        return (sc << 31) | 0x7F800000
    pv = abs(va * vb) * (-1 if sp else 1)
    cv = abs(vc) * (-1 if sc else 1)
    v = pv + cv
    pz, cz = ca == 'zero' or cb == 'zero', cc == 'zero'
    return fp_ref.round_to(v, 1 if (pz and cz and sp and sc) else 0, fp_ref.FP32)


def daz_val(x):
    c, s, v = fp_ref.classify(x, fp_ref.FP32)
    if c == 'nan':
        return None
    if c == 'inf':
        return float('-inf') if s else float('inf')
    return v


def cmp_op(fn, a, b, c, imm):
    if fn <= 2:
        x, y = daz_val(a), daz_val(b)
        if x is None or y is None:
            t = False
        else:
            t = [x < y, x <= y, x == y][fn]
        return 0x3F800000 if t else 0
    if fn == 3:
        return a if c & 0x7FFFFFFF else b
    if fn == 4:
        return a & 0x7FFFFFFF
    if fn == 5:
        return fp_min(a, b)
    e = (a >> 23) & 0xFF
    return 0xFF if e == 0xFF else max(e - (imm & 0xFF), 0)


def fp_min(a, b):
    """min: 任一 NaN → qNaN; DAZ (結果以 ±0 表示); min(+0, −0) = −0。"""
    ca, sa, va = fp_ref.classify(a, fp_ref.FP32)
    cb, sb, vb = fp_ref.classify(b, fp_ref.FP32)
    if ca == 'nan' or cb == 'nan':
        return QNAN
    x, y = daz_val(a), daz_val(b)
    if ca == 'zero' and cb == 'zero':
        return (sa | sb) << 31
    if x < y or (x == y and False):
        return (sa << 31) if ca == 'zero' else a
    if y < x:
        return (sb << 31) if cb == 'zero' else b
    return (sa << 31) if ca == 'zero' else a      # 相等 (非 0): 位元相同


def xs32(x):
    x ^= (x << 13) & 0xFFFFFFFF
    x ^= x >> 17
    x ^= (x << 5) & 0xFFFFFFFF
    return x


RNG_K = [(0x9E3779B9 * (i + 1)) & 0xFFFFFFFF for i in range(VL)]


def srbf(a, r):
    """隨機捨入到 BF16 精度 (結果仍為 FP32, 低 16 bit 為 0): 低 16 bit 加亂數 r 後截斷。"""
    e = (a >> 23) & 0xFF
    if e == 0xFF:
        return QNAN if a & 0x7FFFFF else a
    if e == 0:
        return a & 0x80000000
    t = (a & 0x7FFFFFFF) + (r & 0xFFFF)
    return (a & 0x80000000) | (t & 0x7FFF0000)


# ---------------- 運算 ----------------
def fp_max(a, b):
    """max: 任一 NaN → qNaN; DAZ (次正規 = 同號的 0); +0 > -0; 結果為較大者 (0 以 ±0 表示)。"""
    ca, sa, va = fp_ref.classify(a, fp_ref.FP32)
    cb, sb, vb = fp_ref.classify(b, fp_ref.FP32)
    if ca == 'nan' or cb == 'nan':
        return QNAN
    def key(c, s, v):
        if c == 'inf':
            return (-1 if s else 1, 0)
        return (0, v)
    def bits(x, c, s):
        return (s << 31) if c == 'zero' else x
    ka, kb = key(ca, sa, va), key(cb, sb, vb)
    if ka > kb:
        return bits(a, ca, sa)
    if kb > ka:
        return bits(b, cb, sb)
    if ca == 'zero':
        return (sa & sb) << 31                   # max(+0, -0) = +0
    return a


def tk_key(v, idx):
    """TOPK 的排序鍵 (大者在前): {FP32 位元的 totalOrder 鍵, ~索引} (同值時索引小者在前)。"""
    t = (~v & 0xFFFFFFFF) if v >> 31 else (v | 0x80000000)
    return (t << 32) | (~idx & 0xFFFFFFFF)


def topk(a, base, b, bi):
    """候選 a (索引 base + lane) 與目前的 (b, bi) 共 32 個取前 16, 降序 → (值, 索引)。"""
    ks = sorted([tk_key(a[i], (base + i) & 0xFFFFFFFF) for i in range(VL)] + [tk_key(b[i], bi[i]) for i in range(VL)],
                reverse=True)[:VL]
    vals = [((t >> 32) & 0x7FFFFFFF) if t >> 63 else (~(t >> 32) & 0xFFFFFFFF) for t in ks]
    return vals, [~t & 0xFFFFFFFF for t in ks]


SFU_F = [sfu_ref.sfu_recip, sfu_ref.sfu_rsqrt, sfu_ref.sfu_exp2, sfu_ref.sfu_exp, sfu_ref.sfu_sinpi, sfu_ref.sfu_cospi]


def tree(v, f):
    """固定順序的樹狀歸約: 每層 x[i] = f(x[2i], x[2i+1])。"""
    while len(v) > 1:
        v = [f(v[2 * i], v[2 * i + 1]) for i in range(len(v) // 2)]
    return v[0]


class Vec:
    def __init__(self):
        self.r = [[0] * VL for _ in range(NV)]
        self.err = 0
        self.rs = list(RNG_K)                    # RNG 狀態 (reset 值)
        self.stg = None                          # 半個 line 的暫存 (資料無 reset)
        self.stg_tag = None                      # 暫存有效時 = (line, fn); reset 及後半用過後 = None

    def reset(self):
        self.err = 0
        self.rs = list(RNG_K)
        self.stg_tag = None

    def step(self, ins, mem):
        """執行一個指令; mem: dict line → 512 bit 整數 (未寫過的 line 為 0)。"""
        f = dec(ins)
        if not legal(f):
            self.err = 1
            return
        op, fn = OPN[f['op']], f['fn']
        a, b = self.r[f['va']], self.r[f['vb']]
        res = None
        if op == 'LD':
            fmt = [k for k, v in LD_FMT.items() if v == fn][0]
            res = ld_lanes(mem.get(f['line'], 0), fmt, f['part'], f['imm'] & 0xFF)
        elif op == 'ST':
            fmt = [k for k, v in ST_FMT.items() if v == fn][0]
            if fn >= 3:
                h = st_half(a, b, self.r[f['vd']], fmt, f['imm'], f['part'])
                if f['part'] & 1:                # 後半: 只在暫存有效且同 line / fn 時寫入, 否則 err; 用過即失效
                    ok = self.stg_tag == (f['line'], fn)
                    self.stg_tag = None
                    if not ok:
                        self.err = 1
                        return
                    mem[f['line']] = (h << 256) | self.stg
                else:
                    self.stg = h
                    self.stg_tag = (f['line'], fn)
            else:
                mem[f['line']] = st_line(a, b, fmt, f['imm'])
        elif op == 'ADD':
            res = [fp_ref.fp_add(a[i], b[i]) for i in range(VL)]
        elif op == 'SUB':
            res = [fp_ref.fp_add(a[i], b[i] ^ 0x80000000) for i in range(VL)]
        elif op == 'MUL':
            res = [fp_ref.fp_mul(a[i], b[i]) for i in range(VL)]
        elif op == 'MAX':
            res = [fp_max(a[i], b[i]) for i in range(VL)]
        elif op == 'SFU':
            res = [SFU_F[fn](a[i]) for i in range(VL)]
        elif op == 'SPLAT':
            res = [f['imm']] * VL
        elif op == 'RSUM':
            res = [tree(list(a), fp_ref.fp_add)] * VL
        elif op == 'RMAX':
            res = [tree(list(a), fp_max)] * VL
        elif op == 'TOPK':
            vals, idx = topk(a, f['imm'], b, self.r[f['vd']])
            res = idx if fn & 1 else vals
        elif op == 'FMA':
            c = self.r[f['vd']]
            res = [fp_fma(a[i], b[i], c[i], fn >> 1, fn & 1) for i in range(VL)]
        elif op == 'CMP':
            c = self.r[f['vd']]
            res = [cmp_op(fn, a[i], b[i], c[i], f['imm']) for i in range(VL)]
        elif op == 'RNG':
            if fn == 0:
                res = list(self.rs)
                self.rs = [xs32(x) for x in self.rs]
            elif fn == 1:
                self.rs = [(a[i] ^ RNG_K[i]) or RNG_K[i] for i in range(VL)]
            else:
                res = [srbf(a[i], b[i]) for i in range(VL)]
        if res is not None:
            self.r[f['vd']] = res


# ---------------- 執行與 TB 向量檔 ----------------
RESET = 'RESET'                                  # 程式中的 reset 記錄 (err 清除; 暫存器檔無 reset, 保持)
ERRCLR = 'ERRCLR'                                # err_clr 脈衝 (沒有指令的一拍)


def run(prog, mem):
    """執行程式 (指令整數或 RESET); 回傳 TB 記錄 [(ins, kind, err, exp)]:
    kind 0 = 不寫入 (NOP), 1 = 寫暫存器 (exp = 寫入值 512 bit), 2 = 寫 L2 (exp = wr_data), 3 = 非法, 4 = reset,
    5 = err_clr。"""
    v, recs = Vec(), []
    for ins in prog:
        if ins in (RESET, ERRCLR):
            if ins == RESET:
                v.reset()
            v.err = 0
            v.stg_tag = None                     # err_clr (= 引擎的新命令) 也讓暫存失效
            recs.append((0, 4 if ins == RESET else 5, 0, 0))
            continue
        f = dec(ins)
        st = {}
        if legal(f) and OPN[f['op']] == 'ST':
            v.step(ins, st)
            if f['line'] in st:
                mem[f['line']] = st[f['line']]
                recs.append((ins, 2, v.err, st[f['line']]))
            else:                                # 半個 line 存入暫存: 不寫 L2、不寫暫存器
                recs.append((ins, 0, v.err, 0))
            continue
        if legal(f) and OPN[f['op']] == 'RNG' and f['fn'] == 1:
            v.step(ins, mem)
            recs.append((ins, 0, v.err, 0))      # SEED: 不寫暫存器
            continue
        v.step(ins, mem)
        if not legal(f):
            recs.append((ins, 3, v.err, 0))
        elif OPN[f['op']] == 'NOP':
            recs.append((ins, 0, v.err, 0))
        else:
            recs.append((ins, 1, v.err, sum(x << (32 * i) for i, x in enumerate(v.r[f['vd']]))))
    return recs, v


def write_tb(base, mem0, recs):
    with open(base + '.mem', 'w') as fm:
        for ln, d in sorted(mem0.items()):
            fm.write('%07x %0128x\n' % (ln, d))
    with open(base + '.ins', 'w') as fi:
        for ins, k, e, x in recs:
            fi.write('%020x %d %d %0128x\n' % (ins, k, e, x))
