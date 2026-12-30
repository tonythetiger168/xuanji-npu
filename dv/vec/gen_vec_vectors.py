#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# npu_vec 的受約束隨機測試: 隨機 L2 內容 (各格式的特殊值 / 邊界 / 隨機位元) + 隨機指令串 (含非法編碼與 reset),
# 期望值由 vec_ref.py 逐指令計算。輸出 <base>.mem / <base>.ins (格式見 vec_ref.write_tb)。
# 用法: gen_vec_vectors.py <base> [seed] [n_ins]
import os, random, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vec_ref as V

def f2u(f): return struct.unpack('<I', struct.pack('<f', f))[0]

FP32_SP = [0, 0x80000000, 1, 0x807FFFFF, 0x00800000, 0x80800000, 0x3F800000, 0xBF800000, 0x7F7FFFFF, 0xFF7FFFFF,
           0x7F800000, 0xFF800000, 0x7FC00000, 0x7F800001, 0xFFFFFFFF, 0x3F000000, 0x40000000, 0x4B000000,
           0x3F7FFFFF, 0x3F800001, 0x42FE0000, 0x43000000, 0xC3000000, 0x3E800000, 0x41200000]
INT32_SP = [0, 1, 0xFFFFFFFF, 0x80000000, 0x7FFFFFFF, 1 << 24, (1 << 24) + 1, (1 << 24) + 3, (1 << 25) + 2, (1 << 25) + 6,
            0xFF000001, 0x00FFFFFF, 0x01000001, 0x7FFFFFC0, 0x7FFFFF80, 0x80000001]


def rnd_word(r):
    k = r.randint(0, 4)
    if k == 0:
        return r.getrandbits(32)
    if k == 1:
        return r.choice(FP32_SP)
    if k == 2:
        return f2u(r.uniform(-8, 8)) if r.random() < 0.5 else f2u(r.gauss(0, 100))
    if k == 3:
        return (r.getrandbits(1) << 31) | (r.randint(100, 154) << 23) | r.getrandbits(23)
    x = r.random()
    if x < 0.3:
        return r.randint(-4, 4) & 0xFFFFFFFF          # 小整數 (INT32 → FP32 指數 127 附近)
    return r.choice(INT32_SP) if x < 0.6 else (r.getrandbits(1) << 31) | r.getrandbits(r.randint(1, 31))


def rnd_line(r):
    k = r.randint(0, 3)
    if k == 0:
        return r.getrandbits(512)
    if k == 1:                                       # 32 bit 元素
        return sum(rnd_word(r) << (32 * i) for i in range(16))
    if k == 2:                                       # 16 bit 元素: BF16 / FP16 的特殊值與隨機
        sp = [0, 0x8000, 0x0001, 0x03FF, 0x0400, 0x3C00, 0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0x7C01, 0x007F, 0x0080,
              0x3F80, 0x7F7F, 0x7F80, 0x7FC0, 0x8001, 0x83FF]
        return sum((r.choice(sp) if r.random() < 0.4 else r.getrandbits(16)) << (16 * i) for i in range(32))
    sp8 = [0, 0x80, 0x01, 0x07, 0x08, 0x7E, 0x7F, 0xFF, 0x7C, 0xFC, 0x7D, 0x03, 0x04, 0x38, 0x3C]
    return sum((r.choice(sp8) if r.random() < 0.4 else r.getrandbits(8)) << (8 * i) for i in range(64))


def topk_stream(r, lines):
    """初始化 (-inf, 0xFFFFFFFF) 後, 幾個 chunk: LD / SPLAT 候選 → TOPK 索引 → TOPK 值 (索引基底 = 16 × chunk)。"""
    p = [V.enc('SPLAT', vd=6, imm=0xFF800000), V.enc('SPLAT', vd=7, imm=0xFFFFFFFF)]
    base = r.choice([0, r.randint(0, 1 << 20) * 16, 0xFFFFFFE0])
    for c in range(r.randint(1, 6)):
        if r.random() < 0.2:                         # 全部同值的候選 (只靠索引決定)
            p.append(V.enc('SPLAT', vd=1, imm=r.choice([0xFF800000, 0, 0x80000000, 0x3F800000, rnd_word(r)])))
        else:
            p.append(V.enc('LD', fn=r.choice([0, 0, 1, 2, 4]), vd=1, part=r.getrandbits(3), imm=127, line=r.choice(lines)))
        imm = (base + 16 * c) & 0xFFFFFFFF
        p += [V.enc('TOPK', fn=1, vd=7, va=1, vb=6, imm=imm), V.enc('TOPK', fn=0, vd=6, va=1, vb=6, imm=imm)]
    return p


def f32(x):
    """Python float → 最接近的 FP32 位元 (溢位 → inf)。"""
    try:
        return struct.unpack('<I', struct.pack('<f', x))[0]
    except OverflowError:
        return 0xFF800000 if x < 0 else 0x7F800000


def u2f(u): return struct.unpack('<f', struct.pack('<I', u))[0]


def fp8_vals(fmt):
    """FP8 格式所有有限非負值 (依碼排序)。"""
    e, m, bias, maxc, _ = V.ENC8[fmt]
    out = []
    for c in range(maxc + 1):
        ex, fr = c >> m, c & ((1 << m) - 1)
        out.append(fr * 2.0 ** (1 - bias - m) if ex == 0 else (1 + fr / 2 ** m) * 2.0 ** (ex - bias))
    return out


def q8_words(r, fmt, X):
    """FP8 量化的邊界值 (已乘上比例 2^(X-127)): 格點、相鄰格點的中點 (平手) 及其上下一個 FP32、超過最大值、次正規區。"""
    vals = fp8_vals(fmt)
    sc = 2.0 ** (X - 127)
    out = []
    for _ in range(32):
        k = r.randint(0, len(vals) - 1)
        x = vals[k] if r.random() < 0.3 else (vals[k] + vals[k + 1]) / 2 if k + 1 < len(vals) else vals[-1] * r.choice([1.03, 1.07, 2, 1e6])
        w = f32(x * sc)
        if w not in (0x7F800000, 0xFF800000) and w & 0x7F800000:
            w += r.choice([0, 0, 0, 1, -1])                   # 中點 ± 1 ulp
        out.append(w | (r.getrandbits(1) << 31))
    return out


def fma_words(r):
    """FMA 的 (a, b, c) 三組 lane: c ≈ −a·b (大量消去)、指數相距很遠、接近下溢 / 溢位、隨機。"""
    A, B, C = [], [], []
    for _ in range(16):
        k = r.randint(0, 5)
        a = (r.getrandbits(1) << 31) | (r.randint(1, 254) << 23) | r.getrandbits(23)
        b = (r.getrandbits(1) << 31) | (r.randint(1, 254) << 23) | r.getrandbits(23)
        if k <= 1:                                            # 有效位數相近, 相加後大量消去
            a = (a & 0x807FFFFF) | (r.randint(80, 170) << 23)
            b = (b & 0x807FFFFF) | (r.randint(80, 170) << 23)
            p = u2f(a) * u2f(b)
            c = f32(-p)
            c = (c + r.randint(-3, 3)) & 0xFFFFFFFF if k == 0 else c ^ r.getrandbits(r.randint(1, 23))
        elif k == 2:                                          # 指數相距 0..80
            c = (r.getrandbits(1) << 31) | (max(1, min(254, ((a >> 23) & 0xFF) + ((b >> 23) & 0xFF) - 127
                                                           + r.randint(-80, 80))) << 23) | r.getrandbits(23)
        elif k == 3:                                          # 乘積在 FP32 正規範圍邊緣
            ea = r.randint(1, 254)
            eb = max(1, min(254, r.choice([127 + 1 - ea + 126, 254 + 127 - ea]) + r.randint(-2, 2) - 126 + 0))
            a = (a & 0x807FFFFF) | (ea << 23)
            b = (b & 0x807FFFFF) | (eb << 23)
            c = r.choice([0, 0x80000000, 0x00800000, 0x80800000, 0x7F7FFFFF, rnd_word(r)])
        elif k == 4:
            a, b, c = rnd_word(r), rnd_word(r), rnd_word(r)
        else:
            c = r.getrandbits(32)
        A.append(a); B.append(b); C.append(c)
    return A, B, C


def line_of(words):
    return sum((w & 0xFFFFFFFF) << (32 * i) for i, w in enumerate(words))


def train_seq(r, mem0, mem, nxt):
    """訓練指令的導向序列 (資料放在新的 L2 line, 先 LD 再運算): FMA 消去、FP8 量化邊界、CMP / SEL、亂數 / 隨機捨入。"""
    p = []
    def put(words):
        ln = nxt[0]; nxt[0] += 1
        mem0[ln] = mem[ln] = line_of(words)
        return ln
    k = r.randint(0, 3)
    if k == 0:
        A, B, C = fma_words(r)
        la, lb, lc = put(A), put(B), put(C)
        p += [V.enc('LD', vd=1, line=la), V.enc('LD', vd=2, line=lb), V.enc('LD', vd=3, line=lc),
              V.enc('FMA', fn=r.randint(0, 3), vd=3, va=1, vb=2)]
    elif k == 1:
        fmt = r.choice(['E4M3', 'E5M2'])
        X = r.choice([r.randint(110, 145), r.randint(110, 145), 127, 1, 254])
        sw = q8_words(r, fmt, X)
        la, lb = put(sw[:16]), put(sw[16:])
        contig = r.random() < 0.5
        if contig:                                            # 32 個元素共用 byte 0
            p.append(V.enc('SPLAT', vd=4, imm=X * 0x01010101))
            imm = 4
        else:                                                 # 每列一個比例 (只有部分 lane 用 X, 其他比例不同)
            g = r.randint(0, 3)
            bs = [X] + [max(0, min(254, X + r.randint(-3, 3))) if r.random() < 0.5 else X for _ in range(3)]
            p.append(V.enc('SPLAT', vd=4, imm=bs[0] | bs[1] << 8 | bs[2] << 16 | bs[3] << 24))
            imm = g
        part = r.getrandbits(3) & 6
        p += [V.enc('LD', vd=1, line=la), V.enc('LD', vd=2, line=lb),
              V.enc('ST', fn=V.ST_FMT[fmt], vd=4, va=1, vb=2, part=part, imm=imm, line=nxt[0]),
              V.enc('ST', fn=V.ST_FMT[fmt], vd=4, va=2, vb=1, part=part | 1, imm=imm, line=nxt[0])]
        nxt[0] += 1
    elif k == 2:
        same = r.random() < 0.3
        p += [V.enc('LD', vd=1, line=r.choice(list(mem0))), V.enc('SPLAT', vd=2, imm=rnd_word(r))]
        for fn in r.sample(range(7), 4):
            p.append(V.enc('CMP', fn=fn, vd=r.choice([3, 5]), va=1, vb=1 if same else 2, imm=r.choice([8, 15, 0, 200])))
        p.append(V.enc('CMP', fn=0, vd=5, va=2, vb=1))
        p.append(V.enc('CMP', fn=3, vd=5, va=1, vb=2))                     # SEL 用 CMP 的 mask
    else:
        if r.random() < 0.2:                                  # 種子 = K (SEED 結果為 0 → 改用 K), 部分 lane
            p += [V.enc('LD', vd=1, line=put([V.RNG_K[i] if r.random() < 0.5 else r.getrandbits(32) for i in range(16)]))]
        else:
            p += [V.enc('LD', vd=1, line=r.choice(list(mem0)))]
        if r.random() < 0.5:
            p.append(V.enc('RNG', fn=1, va=r.choice([1, 1, 0])))
        p += [V.enc('RNG', fn=0, vd=6), V.enc('RNG', fn=0, vd=6), V.enc('RNG', fn=2, vd=7, va=1, vb=6)]
    return p


def half_seq(r, lines):
    """ST 半個 line 的定向序列: 合法的兩半 (中間夾其他指令) 與不合法的後半 (必須不寫 L2、設 err、不誤用舊的前半):
    reset 後沒有前半、前半 → reset → 後半、前半 line A → 後半 line B、fn 不同、同一個前半用兩次。"""
    def st(fn, part, ln, va=1, vb=2):
        return V.enc('ST', fn=fn, vd=r.getrandbits(3), va=va, vb=vb, part=part | (r.getrandbits(2) << 1), imm=r.getrandbits(32), line=ln)
    a, b = r.sample(lines, 2)
    f, g = r.sample([3, 4, 5], 2)
    return [V.RESET, st(f, 1, a), V.ERRCLR,                                   # reset 後沒有前半
            st(f, 0, a), V.RESET, st(f, 1, a), V.ERRCLR,                      # 前半 → reset → 後半
            st(f, 0, a), st(f, 1, b), V.ERRCLR,                               # line 不同
            st(f, 0, a), st(g, 1, a), V.ERRCLR,                               # fn 不同
            st(f, 0, a), V.enc('ADD', vd=3, va=1, vb=2), st(f, 1, a, 2, 1),   # 合法 (中間夾其他指令)
            st(f, 1, a), V.ERRCLR,                                            # 同一個前半用第二次
            st(f, 0, b), st(f, 0, a), st(f, 1, b), V.ERRCLR,                  # 前半被新的前半取代: 舊的 line 不再有效
            st(f, 0, a), V.ERRCLR, st(f, 1, a), V.ERRCLR,                     # 前半 → err_clr (新命令) → 後半
            st(f, 0, a), st(f, 1, a)]                                         # 合法


def make(seed, n):
    """受約束隨機程式: 回傳 (初始 L2 內容 dict line → 512 bit, 程式 [指令 / RESET / ERRCLR])。
    (pyuvm 環境 dv/uvm/vec 也直接呼叫, 以 vec_ref.Vec 逐指令預測)"""
    r = random.Random(seed)
    lines = [r.getrandbits(26) for _ in range(12)] + [0, (1 << 26) - 1] + list(range(100, 118))
    mem0 = {ln: rnd_line(r) for ln in lines}
    mem = dict(mem0)
    scales = [0, 1, 2, 100, 120, 126, 127, 128, 133, 140, 200, 240, 250, 253, 254, 255]
    prog = [V.enc('SPLAT', vd=i, imm=rnd_word(r)) for i in range(V.NV)]
    ops = (['LD'] * 6 + ['ST'] * 4 + ['ADD', 'SUB', 'MUL'] * 2 + ['MAX', 'SFU', 'SFU', 'SPLAT', 'RSUM', 'RMAX', 'NOP']
           + ['TOPK'] * 2 + ['FMA'] * 2 + ['CMP'] * 3 + ['RNG'] * 2)
    nxt = [0x300000]
    p0 = None                                        # 最近的前半 (line, fn): 隨機的後半多半與它相同 (合法)
    # RNG: 上電 reset (rst_n 從 0 開始, 沒有下降沿: 靠 reset 期間開著的 RNG 時脈) 後第一個 RAND 必須是 K 的 xorshift;
    # 前進後再 reset 也必須回到 K
    prog += [V.enc('RNG', fn=0, vd=6), V.RESET, V.enc('RNG', fn=0, vd=6)]
    prog += half_seq(r, lines)
    for _ in range(n):
        x = r.random()
        if x < 0.004:
            prog.append(V.RESET)
            p0 = None
            continue
        if x < 0.008:
            prog.append(V.ERRCLR)
            p0 = None
            continue
        if x < 0.02:                                 # 非法編碼
            k = r.randint(0, 7)
            op, fn = [(15, r.getrandbits(3)), (1, 7), (2, r.randint(6, 7)), (7, r.randint(6, 7)),
                      (11, r.randint(2, 7)), (12, r.randint(4, 7)), (13, 7), (14, r.randint(3, 7))][k]
            prog.append(V.enc(op, fn=fn, vd=r.getrandbits(3), va=r.getrandbits(3), vb=r.getrandbits(3),
                              part=r.getrandbits(3), imm=r.getrandbits(32), line=r.choice(lines)))
            continue
        if x < 0.03:                                 # TOPK 串流 (正常用法): v6 / v7 = 目前的前 16 值 / 索引
            prog += topk_stream(r, lines)
            continue
        if x < 0.06:                                 # 訓練指令的導向序列
            sq = train_seq(r, mem0, mem, nxt)
            if any(V.dec(i)['op'] == 2 and V.dec(i)['fn'] >= 3 for i in sq):
                p0 = None                            # 序列以後半結束: 暫存已用掉
            prog += sq
            continue
        op = r.choice(ops)
        fn = {'LD': r.randint(0, 6), 'ST': r.randint(0, 5), 'SFU': r.randint(0, 5), 'TOPK': r.randint(0, 1),
              'FMA': r.randint(0, 3), 'CMP': r.randint(0, 6), 'RNG': r.randint(0, 2)}.get(op, r.getrandbits(3))
        imm = rnd_word(r) if op == 'SPLAT' else (r.choice(scales) | (r.getrandbits(24) << 8) if r.random() < 0.8
                                                 else r.getrandbits(32))
        if op == 'TOPK' and r.random() < 0.5:        # 索引基底: 小值 / 接近 2^32 (回繞) / 任意
            imm = r.choice([r.randint(0, 4096) * 16, 0xFFFFFFF0 + r.randint(0, 15), r.getrandbits(32)])
        ln = r.choice(lines) if r.random() < 0.95 else r.getrandbits(26)
        part = r.getrandbits(3)
        if op == 'ST' and fn >= 3:                   # 半個 line: 後半多半接在同 line / fn 的前半之後 (合法), 其餘不合法
            if part & 1:
                if p0 and r.random() < 0.75:
                    ln, fn = p0
                p0 = None
            else:
                p0 = (ln, fn)
        if op == 'CMP' and fn == 6 and r.random() < 0.7:
            imm = r.choice([8, 15, 0, 1, 254, 255]) | (r.getrandbits(24) << 8)
        prog.append(V.enc(op, fn=fn, vd=r.getrandbits(3), va=r.getrandbits(3), vb=r.getrandbits(3),
                          part=part, imm=imm, line=ln))
    if seed == 1:                                    # 窮舉: 所有 FP8 / FP4 碼 × 所有比例, 所有 16 bit 碼 (BF16 / FP16)
        ex = {}
        for k in range(4):                           # 4 line × 64 byte = 256 個 FP8 碼; FP4: 每 line 128 個 nibble
            ex[0x200000 + k] = sum(((64 * k + i) & 0xFF) << (8 * i) for i in range(64))
        for k in range(2048):                        # 2048 line × 32 = 65536 個 16 bit 碼
            ex[0x210000 + k] = sum((32 * k + i) << (16 * i) for i in range(32))
        mem0.update(ex)
        mem.update(ex)
        for sc in range(256):
            for k in range(4):
                for p in range(4):
                    prog.append(V.enc('LD', fn=4 + (p + sc) % 2, vd=r.getrandbits(3), part=p, imm=sc, line=0x200000 + k))
                    prog.append(V.enc('LD', fn=4 + (p + sc + 1) % 2, vd=r.getrandbits(3), part=p, imm=sc,
                                      line=0x200000 + k))
            prog.append(V.enc('LD', fn=6, vd=r.getrandbits(3), part=sc % 8, imm=sc, line=0x200000))
        for k in range(2048):
            for p in range(2):
                prog.append(V.enc('LD', fn=1 + (k + p) % 2, vd=r.getrandbits(3), part=p, line=0x210000 + k))
                prog.append(V.enc('LD', fn=1 + (k + p + 1) % 2, vd=r.getrandbits(3), part=p, line=0x210000 + k))
    return mem0, prog


def main():
    base = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
    mem0, prog = make(seed, n)
    recs, _ = V.run(prog, dict(mem0))
    V.write_tb(base, mem0, recs)
    print('vec: %d instructions, %d lines' % (len(recs), len(mem0)))


if __name__ == '__main__':
    main()
