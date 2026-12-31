#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# fp_fma 與 fp_small_enc (v6.3.19 訓練指令的浮點元件) 的單元向量, 期望值來自 vec_ref.py (Fraction 精確運算)。
#   <base>.fma: "a b c np nc y"  — 大量消去、指數相距 0..300、下溢 / 溢位邊緣、特殊值、隨機位元
#   <base>.enc: "x scale e4m3 e5m2" — 每個比例 (0..255) × FP8 格點 / 中點 ± 1 ulp / 次正規區 / 飽和 / 特殊值
# 用法: gen_fma_vectors.py <base> [seed] [n_fma]
import os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vec_ref as V                               # noqa: E402
import gen_vec_vectors as G                       # noqa: E402

SP = [0, 0x80000000, 1, 0x807FFFFF, 0x00800000, 0x80800000, 0x3F800000, 0xBF800000, 0x7F7FFFFF, 0xFF7FFFFF,
      0x7F800000, 0xFF800000, 0x7FC00000, 0x7F800001, 0xFFFFFFFF, 0x00800001, 0x3F7FFFFF, 0x3F800001]


def fma_case(r):
    k = r.randint(0, 9)
    if k <= 4:
        A, B, C = G.fma_words(r)
        i = r.randrange(16)
        return A[i], B[i], C[i]
    if k == 5:
        return r.choice(SP), r.choice(SP + [G.rnd_word(r)]), r.choice(SP + [G.rnd_word(r)])
    if k == 6:                                    # 結果在 FTZ 邊界: a·b ≈ ±2^-126, c 很小或 0
        a = (r.getrandbits(1) << 31) | (r.randint(1, 126) << 23) | r.getrandbits(23)
        eb = max(1, min(254, 127 - 126 - ((a >> 23) & 0xFF) + 127 + r.randint(-1, 1)))
        b = (r.getrandbits(1) << 31) | (eb << 23) | r.getrandbits(23)
        c = r.choice([0, 0x80000000, (r.getrandbits(1) << 31) | (1 << 23) | r.getrandbits(23)])
        return a, b, c
    if k == 7:                                    # 結果在溢位邊界
        a = (r.getrandbits(1) << 31) | (r.randint(128, 254) << 23) | r.getrandbits(23)
        eb = max(1, min(254, 254 - ((a >> 23) & 0xFF) + 127 + r.randint(-1, 1)))
        b = (r.getrandbits(1) << 31) | (eb << 23) | r.getrandbits(23)
        return a, b, r.choice([0, 0x7F7FFFFF, 0xFF7FFFFF, G.rnd_word(r)])
    if k == 8:                                    # 平手捨入: 乘積的有效位數只有少數位元
        a = (r.getrandbits(1) << 31) | (r.randint(100, 150) << 23) | (r.getrandbits(4) << 19)
        b = (r.getrandbits(1) << 31) | (r.randint(100, 150) << 23) | (r.getrandbits(4) << 19)
        e = ((a >> 23) & 0xFF) + ((b >> 23) & 0xFF) - 127 + r.randint(-30, 30)
        c = (r.getrandbits(1) << 31) | (max(1, min(254, e)) << 23) | (r.getrandbits(23) & ~((1 << r.randint(0, 22)) - 1))
        return a, b, c
    if r.random() < 0.3:                          # 乘積恰為捨入的平手 (25 個有效位數, 最低位 = guard), c 很小: 方向只由 sticky 決定
        while True:
            fa_ = sum(1 << r.randrange(23) for _ in range(r.randint(1, 3)))
            fb_ = sum(1 << r.randrange(23) for _ in range(r.randint(1, 3)))
            P = ((1 << 23) | fa_) * ((1 << 23) | fb_)
            g = P.bit_length() - 25
            if (P >> g) & 1 and P & ((1 << g) - 1) == 0:
                break
        ea_, eb_ = r.randint(120, 200), r.randint(120, 200)
        a = (r.getrandbits(1) << 31) | (ea_ << 23) | fa_
        b = (r.getrandbits(1) << 31) | (eb_ << 23) | fb_
        ec = max(1, ea_ + eb_ - 127 - r.choice([r.randint(26, 60), r.randint(60, 120)]))
        return a, b, (r.getrandbits(1) << 31) | (ec << 23) | r.getrandbits(23)
    if r.random() < 0.3:                          # 乘積的有效位數很短 (低位全 0), c 整個在視窗之下: 結果只靠 sticky
        a = (r.getrandbits(1) << 31) | (r.randint(116, 254) << 23) | (r.getrandbits(r.randint(0, 6)) << 17)
        b = (r.getrandbits(1) << 31) | (r.randint(116, 254) << 23) | (r.getrandbits(r.randint(0, 6)) << 17)
        ec = ((a >> 23) & 0xFF) + ((b >> 23) & 0xFF) - 127 - r.randint(70, 110)
        if 1 <= ec <= 254:
            return a, b, (r.getrandbits(1) << 31) | (ec << 23) | r.getrandbits(23)
    if r.random() < 0.5:                          # 兩項的 MSB 對齊 (同號相加進位到視窗最高位)
        a = (r.getrandbits(1) << 31) | (r.randint(64, 190) << 23) | (0x7FFFFF - r.getrandbits(20))
        b = (a & 0x80000000) ^ (r.getrandbits(1) << 31) | (r.randint(64, 190) << 23) | (0x7FFFFF - r.getrandbits(20))
        ec = ((a >> 23) & 0xFF) + ((b >> 23) & 0xFF) - 127 + r.randint(0, 1)
        if 1 <= ec <= 254:
            return a, b, (((a ^ b) & 0x80000000) | (ec << 23) | r.getrandbits(23))
    return r.getrandbits(32), r.getrandbits(32), r.getrandbits(32)


def main():
    base = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 100000
    r = random.Random(seed)
    with open(base + '.fma', 'w') as f:
        for _ in range(n):
            a, b, c = fma_case(r)
            np_, nc = r.getrandbits(1), r.getrandbits(1)
            f.write('%08x %08x %08x %d %d %08x\n' % (a, b, c, np_, nc, V.fp_fma(a, b, c, np_, nc)))
    with open(base + '.enc', 'w') as f:
        for X in r.sample(range(256), 256):
            ws = []
            for fmt in ('E4M3', 'E5M2'):
                ws += G.q8_words(r, fmt, X if X != 255 else 127)
            ws += [r.choice(SP) for _ in range(8)] + [G.rnd_word(r) for _ in range(8)]
            if X < 255:                           # 最大值附近: 捨入後超過最大值 (由碼的比較飽和) / 平手 / 剛好不超過
                for fmt in ('E4M3', 'E5M2'):
                    mx = G.fp8_vals(fmt)[-1]
                    ws += [G.f32(mx * f * 2.0 ** (X - 127)) for f in (1.01, 1.0625, 1.07, 1.12)]
            for w in ws:
                f.write('%08x %02x %02x %02x\n' % (w, X, V.enc8(w, X, 'E4M3'), V.enc8(w, X, 'E5M2')))
    print('fma: %d' % n)


if __name__ == '__main__':
    main()
