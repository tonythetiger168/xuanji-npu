# SPDX-License-Identifier: Apache-2.0
"""npu_gemm_cu 的 Python 參考模型 (pyuvm 環境的 scoreboard 用)。

與 RTL 及 SV 參考 (dv/npu/npu_fp_ref.svh / npu_mx_ref.svh / npu_of_ref.svh) 分開撰寫, 全部以整數 / 有理數精確運算:
  - INT8 GEMM: Σ a·b (有號 / 無號), 模 2^32。
  - FP8 (E4M3 / E5M2, 含次正規) / BF16 (DAZ): 乘積精確 → FP32 (FTZ / 溢位 inf), 依 k 順序以 FP32 加法 (dv/fp/fp_ref.fp_add) 累加。
  - MX: x × 2^(ea + eb − 254) (指數相加, 溢位 inf / 下溢 0, 0xFF → qNaN); 整數先 INT32 → FP32 (RNE)。
  - 累加: INT32 模 2^32 或 FP32 加法。
  - v6.3.19 輸出格式: BF16 = FP32 → BF16 RNE (DAZ, NaN → 0x7FC0); FP8 = x ÷ 2^(s − 127) RNE 到 E4M3 / E5M2, 飽和, NaN 碼。
"""
import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'fp'))
import fp_ref  # noqa: E402

QNAN = 0x7FC00000
F32 = fp_ref.FP32


def s8(x):
    return x - 256 if x & 0x80 else x


def s32(x):
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x & 0x80000000 else x


# ---------------- 運算元解碼: (kind, sign, Fraction) kind = 'num' / 'inf' / 'nan' ----------------
def dec_fp8(v, e5):
    s = v >> 7
    if e5:
        e, m = (v >> 2) & 31, v & 3
        if e == 31:
            return ('nan' if m else 'inf'), s, None
        val = Fraction(m, 4) * Fraction(2) ** -14 if e == 0 else (1 + Fraction(m, 4)) * Fraction(2) ** (e - 15)
    else:
        e, m = (v >> 3) & 15, v & 7
        if e == 15 and m == 7:
            return 'nan', s, None
        val = Fraction(m, 8) * Fraction(2) ** -6 if e == 0 else (1 + Fraction(m, 8)) * Fraction(2) ** (e - 7)
    return 'num', s, val


def dec_bf16(v):
    s, e, m = v >> 15, (v >> 7) & 255, v & 127
    if e == 255:
        return ('nan' if m else 'inf'), s, None
    if e == 0:
        return 'num', s, Fraction(0)                       # DAZ
    return 'num', s, (1 + Fraction(m, 128)) * Fraction(2) ** (e - 127)


def mul(a, b):
    """兩個解碼後運算元的精確乘積 → FP32 位元 (FTZ / 溢位 inf; NaN / inf × 0 → qNaN)。"""
    (ka, sa, va), (kb, sb, vb) = a, b
    s = sa ^ sb
    if ka == 'nan' or kb == 'nan' or (ka == 'inf' and kb == 'num' and vb == 0) or (kb == 'inf' and ka == 'num' and va == 0):
        return QNAN
    if ka == 'inf' or kb == 'inf':
        return fp_ref.inf(s, F32)
    p = va * vb
    return fp_ref.round_to(-p if s else p, s, F32)


def dot(av, bv, sa, sb, fp, bf):
    """一個 C 元素: 第 t 步的位元組 av[t] / bv[t]。回傳 INT32 (模 2^32) 或 FP32 位元。"""
    k = len(av)
    if not fp:
        acc = 0
        for x, y in zip(av, bv):
            acc += (s8(x) if sa else x) * (s8(y) if sb else y)
        return acc & 0xFFFFFFFF
    acc, t, first = 0, 0, True
    while t < k:
        if bf:
            if t + 1 < k:
                p = mul(dec_bf16(av[t + 1] << 8 | av[t]), dec_bf16(bv[t + 1] << 8 | bv[t]))
                t += 2
            else:
                p = mul(dec_bf16(av[t]), dec_bf16(bv[t]))   # 奇數步的最後一步 = {0x00, 位元組}
                t += 1
        else:
            p = mul(dec_fp8(av[t], sa), dec_fp8(bv[t], sb))
            t += 1
        acc = p if first else fp_ref.fp_add(acc, p, F32)
        first = False
    return acc


def i2f(x):
    v = s32(x)
    return 0 if v == 0 else fp_ref.round_to(Fraction(v), 1 if v < 0 else 0, F32)


def mx_scale(x, ea, eb):
    if ea == 0xFF or eb == 0xFF:
        return QNAN
    e = (x >> 23) & 255
    if e in (0, 255):
        return x
    e2 = e + ea + eb - 254
    s = x >> 31
    if e2 > 254:
        return fp_ref.inf(s, F32)
    if e2 < 1:
        return s << 31
    return (s << 31) | (e2 << 23) | (x & 0x7FFFFF)


def elem(p, fp, mx, ea, eb, acc, old):
    """寫回器: GEMM 結果 p → (MX 比例) → (累加舊值)。"""
    if not fp:
        if not mx:
            return (p + (old if acc else 0)) & 0xFFFFFFFF
        g = mx_scale(i2f(p), ea, eb)
    else:
        g = mx_scale(p, ea, eb) if mx else p
    return fp_ref.fp_add(old, g, F32) if acc else g


# ---------------- 輸出格式 (v6.3.19) ----------------
def to_bf16(x):
    e, f = (x >> 23) & 255, x & 0x7FFFFF
    if e == 255:
        return 0x7FC0 if f else (x >> 16) & 0xFF80
    if e == 0:
        return (x >> 16) & 0x8000
    return fp_ref.cvt(x, F32, fp_ref.BF16)


ENC8 = {False: (4, 3, 7, 0x7E, 0x7F), True: (5, 2, 15, 0x7B, 0x7E)}   # e5 → (E, M, bias, 最大碼, NaN 碼)


def to_fp8(x, sc, e5):
    """FP32 x ÷ 2^(sc − 127) → FP8 (RNE, 含次正規; 飽和; NaN / sc = 0xFF → NaN 碼; DAZ)。"""
    _, m, bias, maxc, nanc = ENC8[e5]
    c, s, v = fp_ref.classify(x, F32)
    if sc == 0xFF or c == 'nan':
        return nanc
    if c == 'inf':
        return s << 7 | maxc
    if c == 'zero':
        return s << 7
    a = abs(v) * Fraction(2) ** (127 - sc)
    k = a.numerator.bit_length() - a.denominator.bit_length()
    while Fraction(2) ** k > a:
        k -= 1
    while Fraction(2) ** (k + 1) <= a:
        k += 1
    sub = k < 1 - bias
    t = a / Fraction(2) ** ((1 - bias if sub else k) - m)
    n, r = divmod(t.numerator, t.denominator)
    rem = Fraction(r, t.denominator)
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and n & 1):
        n += 1
    code = n if sub else ((k + bias - 1) << m) + n
    return s << 7 | min(code, maxc)


def out_image(C, n, of, ot, so):
    """C (n×n, FP32 / INT32 位元, 已含 MX) → 輸出影像位元組 (BF16: 2n², FP8: n²)。
    C 已是 FP32 (整數非 MX 命令由呼叫者先轉)。so[x] = 版面 A 時列 x、B 時欄 x 的比例。"""
    img = bytearray(2 * n * n if of == 1 else n * n)
    for i in range(n):
        for j in range(n):
            r, c = (j, i) if ot else (i, j)
            if of == 1:
                h = to_bf16(C[i][j])
                img[r * 2 * n + c] = h & 255
                img[r * 2 * n + n + c] = h >> 8
            else:
                img[r * n + c] = to_fp8(C[i][j], so[i if ot else j], of == 3)
    return bytes(img)
