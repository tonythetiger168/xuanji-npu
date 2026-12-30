#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# npu_vec 的 kernel 程式 (transformer 的非矩陣運算) 與驗收:
#   1. vec_ref.py 執行程式 → TB 向量檔 (RTL 必須位元一致, 由 run_vec.sh 執行)。
#   2. 參考模型的輸出與 float64 (numpy) 的數學定義比較, 誤差須在門檻內 (輸入為同一組 FP32 值)。
# kernel: softmax、LayerNorm、RMSNorm、GELU (tanh 近似)、SiLU、INT32 → FP32 反量化 + BF16 輸出、MXFP8 / MXFP4 解碼、
#   top-16 (LLM 取樣 / MoE 路由: 每 16 個 logit 一個 LD + 兩個 TOPK);
#   訓練 (v6.3.19): ReLU 反向、SGD + momentum (FMA)、BF16 隨機捨入 + GEMM byte-planar、MXFP8 量化、交叉熵梯度。
# 用法: vec_kernels.py <輸出目錄> [D=1024]
import os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vec_ref as V

VL = V.VL
X, TMP, OUT, GAM, BET = 0x1000, 0x2000, 0x3000, 0x4000, 0x5000


def f2u(f): return struct.unpack('<I', struct.pack('<f', float(f)))[0]
def u2f(u): return struct.unpack('<f', struct.pack('<I', u))[0]


def put(mem, base, vals):
    """FP32 向量 → 連續 line。"""
    for l in range(len(vals) // VL):
        mem[base + l] = sum(f2u(vals[l * VL + i]) << (32 * i) for i in range(VL))


def get(mem, base, n):
    return np.array([u2f((mem.get(base + l, 0) >> (32 * i)) & 0xFFFFFFFF) for l in range(n // VL) for i in range(VL)],
                    dtype=np.float64)


E = V.enc
def splat(r, f): return E('SPLAT', vd=r, imm=f2u(f))


def softmax(L):
    p = [E('SPLAT', vd=0, imm=0xFF800000)]                                     # -inf
    for l in range(L):
        p += [E('LD', vd=1, line=X + l), E('MAX', vd=0, va=0, vb=1)]
    p += [E('RMAX', vd=0, va=0), E('SPLAT', vd=2, imm=0)]
    for l in range(L):
        p += [E('LD', vd=1, line=X + l), E('SUB', vd=1, va=1, vb=0), E('SFU', fn=3, vd=1, va=1),
              E('ADD', vd=2, va=2, vb=1), E('ST', va=1, line=TMP + l)]
    p += [E('RSUM', vd=2, va=2), E('SFU', fn=0, vd=2, va=2)]
    for l in range(L):
        p += [E('LD', vd=1, line=TMP + l), E('MUL', vd=1, va=1, vb=2), E('ST', va=1, line=OUT + l)]
    return p


def norm(L, D, eps, rms):
    p = [E('SPLAT', vd=0, imm=0), splat(7, 1.0 / D)]
    if not rms:
        for l in range(L):
            p += [E('LD', vd=1, line=X + l), E('ADD', vd=0, va=0, vb=1)]
        p += [E('RSUM', vd=0, va=0), E('MUL', vd=0, va=0, vb=7)]               # 平均
    p += [E('SPLAT', vd=2, imm=0)]
    for l in range(L):
        p += [E('LD', vd=1, line=X + l)]
        if not rms:
            p += [E('SUB', vd=1, va=1, vb=0), E('ST', va=1, line=TMP + l)]     # 置中後存起來 (兩趟算法)
        p += [E('MUL', vd=3, va=1, vb=1), E('ADD', vd=2, va=2, vb=3)]
    p += [E('RSUM', vd=2, va=2), E('MUL', vd=2, va=2, vb=7), splat(3, eps), E('ADD', vd=2, va=2, vb=3),
          E('SFU', fn=1, vd=2, va=2)]                                           # 1 / sqrt(var + eps)
    for l in range(L):
        p += [E('LD', vd=1, line=(X if rms else TMP) + l), E('MUL', vd=1, va=1, vb=2),
              E('LD', vd=3, line=GAM + l), E('MUL', vd=1, va=1, vb=3)]
        if not rms:
            p += [E('LD', vd=3, line=BET + l), E('ADD', vd=1, va=1, vb=3)]
        p += [E('ST', va=1, line=OUT + l)]
    return p


C2 = 2.0 * np.sqrt(2.0 / np.pi)


def gelu(L):
    # GELU_tanh(x) = 0.5·x·(1 + tanh(c·(x + 0.044715·x³))) = x · sigmoid(2c·(x + 0.044715·x³)) (代數恆等)
    # -z = x·(K0 + K1·x²), sigmoid(z) = 1 / (1 + e^(-z))
    p = [splat(5, -C2), splat(6, -C2 * 0.044715), splat(7, 1.0)]
    for l in range(L):
        p += [E('LD', vd=1, line=X + l), E('MUL', vd=2, va=1, vb=1), E('MUL', vd=2, va=2, vb=6),
              E('ADD', vd=2, va=2, vb=5), E('MUL', vd=2, va=2, vb=1), E('SFU', fn=3, vd=2, va=2),
              E('ADD', vd=2, va=2, vb=7), E('SFU', fn=0, vd=2, va=2), E('MUL', vd=1, va=1, vb=2),
              E('ST', va=1, line=OUT + l)]
    return p


def silu(L):
    p = [splat(6, -1.0), splat(7, 1.0)]
    for l in range(L):
        p += [E('LD', vd=1, line=X + l), E('MUL', vd=2, va=1, vb=6), E('SFU', fn=3, vd=2, va=2),
              E('ADD', vd=2, va=2, vb=7), E('SFU', fn=0, vd=2, va=2), E('MUL', vd=1, va=1, vb=2),
              E('ST', va=1, line=OUT + l)]
    return p


def dequant(L, s):
    # GEMM 的 INT32 結果 × 比例 → BF16 (兩個 INT32 line → 一個 BF16 line)
    p = [splat(7, s)]
    for l in range(0, L, 2):
        p += [E('LD', fn=3, vd=1, line=X + l), E('MUL', vd=1, va=1, vb=7), E('LD', fn=3, vd=2, line=X + l + 1),
              E('MUL', vd=2, va=2, vb=7), E('ST', fn=1, va=1, vb=2, line=OUT + l // 2)]
    return p


def mx(L, fn, scales):
    # MX 區塊 (32 個元素共用一個 E8M0 比例) 解碼成 FP32: FP8 一個 line 64 個元素 (4 個 part), FP4 128 個 (8 個 part)
    np_ = 4 if fn != 6 else 8
    p = []
    for l in range(L):
        for q in range(np_):
            p += [E('LD', fn=fn, vd=1, part=q, imm=scales[(l * np_ + q) // 2], line=X + l),
                  E('ST', va=1, line=OUT + l * np_ + q)]
    return p


# ---------------- MX 參考 (OCP MX v1.0 的元素值表, 與 vec_ref 的位元解碼獨立) ----------------
def e2m1_val(c):
    v = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][c & 7]
    return -v if c & 8 else v


def fp8_val(c, e4m3):
    s = -1.0 if c & 0x80 else 1.0
    if e4m3:
        ex, m = (c >> 3) & 15, c & 7
        if ex == 15 and m == 7:
            return np.nan
        return s * (m / 8 * 2.0 ** -6 if ex == 0 else (1 + m / 8) * 2.0 ** (ex - 7))
    ex, m = (c >> 2) & 31, c & 3
    if ex == 31:
        return np.nan if m else s * np.inf
    return s * (m / 4 * 2.0 ** -14 if ex == 0 else (1 + m / 4) * 2.0 ** (ex - 15))


def topk(L):
    """D 個 logit 的前 16 大 (值 → OUT, 索引 → OUT + 1)。v6 / v7 = 目前的前 16 值 / 索引。"""
    p = [E('SPLAT', vd=6, imm=0xFF800000), E('SPLAT', vd=7, imm=0xFFFFFFFF)]      # (-inf, 無效索引)
    for l in range(L):
        p += [E('LD', vd=1, line=X + l), E('TOPK', fn=1, vd=7, va=1, vb=6, imm=VL * l),
              E('TOPK', fn=0, vd=6, va=1, vb=6, imm=VL * l)]
    return p + [E('ST', va=6, line=OUT), E('ST', va=7, line=OUT + 1)]


# ---------------- 訓練 (v6.3.19) ----------------
DY, VEL, W, IDX = 0x6000, 0x7000, 0x8000, 0x9000


def relu_bwd(L):
    """dX = (X > 0) ? dY : 0 — CMP LT 產生 mask, SEL 選擇 (不用乘法, dY 為 inf / NaN 時也正確)。"""
    p = [E('SPLAT', vd=0, imm=0)]
    for l in range(L):
        p += [E('LD', vd=1, line=X + l), E('LD', vd=2, line=DY + l), E('CMP', fn=0, vd=3, va=0, vb=1),
              E('CMP', fn=3, vd=3, va=2, vb=0), E('ST', va=3, line=OUT + l)]
    return p


def sgd(L, lr, mu):
    """SGD + momentum: v ← mu·v + g, w ← w − lr·v (兩個 FMA, 各一次捨入)。g 在 DY, v 在 VEL, w 在 W (原地更新)。"""
    p = [splat(6, lr), splat(7, mu)]
    for l in range(L):
        p += [E('LD', vd=3, line=DY + l), E('LD', vd=2, line=VEL + l), E('FMA', fn=0, vd=3, va=7, vb=2),
              E('ST', va=3, line=VEL + l), E('LD', vd=4, line=W + l), E('FMA', fn=2, vd=4, va=6, vb=3),
              E('ST', va=4, line=W + l)]
    return p


def sr_bf16(L):
    """FP32 主權重 → BF16 (隨機捨入): 每個 line 一個 RAND, SRBF, 再以 BF16 byte-planar (G = 8) 存成 GEMM 的版面。"""
    p = [E('SPLAT', vd=0, imm=12345), E('RNG', fn=1, va=0)]
    for l in range(0, L, 2):
        p += [E('LD', vd=1, line=W + l), E('LD', vd=2, line=W + l + 1), E('RNG', fn=0, vd=6),
              E('RNG', fn=2, vd=1, va=1, vb=6), E('RNG', fn=0, vd=6), E('RNG', fn=2, vd=2, va=2, vb=6),
              E('ST', fn=2, va=1, vb=2, imm=1, line=OUT + l // 2)]
    return p


def mxfp8_q(L, fn):
    """FP32 → MXFP8 (每 32 個元素一個 E8M0 比例, OCP: X = floor(log2(amax)) − emax): ABS、MAX、RMAX 求 amax,
    MXSC 求比例, ST FP8 (imm[2] = 1: 比例 = vd 的 byte 0) 兩半合成一個 line; 比例以 FP32 存在 TMP (每 line 兩個)。"""
    emax = 8 if fn == 3 else 15
    p = []
    for l in range(0, L, 4):                       # 4 個 FP32 line = 64 個元素 = 一個 FP8 line
        for h in range(2):
            p += [E('LD', vd=1, line=X + l + 2 * h), E('LD', vd=2, line=X + l + 2 * h + 1),
                  E('CMP', fn=4, vd=3, va=1), E('CMP', fn=4, vd=4, va=2), E('MAX', vd=3, va=3, vb=4),
                  E('RMAX', vd=3, va=3), E('CMP', fn=6, vd=5, va=3, imm=emax),
                  E('ST', fn=fn, vd=5, va=1, vb=2, part=h, imm=4, line=OUT + l // 4),
                  E('ST', va=5, line=TMP + l // 2 + h)]
    return p


def ce_grad(L, label):
    """softmax 交叉熵對 logit 的梯度: dX = softmax(X) − onehot(label); onehot = CMP EQ(索引, label) (索引表在 IDX)。"""
    p = softmax(L)
    p += [splat(5, float(label))]
    for l in range(L):
        p += [E('LD', vd=1, line=OUT + l), E('LD', vd=3, line=IDX + l), E('CMP', fn=2, vd=4, va=3, vb=5),
              E('SUB', vd=1, va=1, vb=4), E('ST', va=1, line=OUT + l)]
    return p


def main(out=None, D=None, sink=None):
    """out: 寫 TB 向量檔的目錄; sink (list): 改為收集 (名稱, 初始 L2, 程式) (pyuvm 環境用)。"""
    if out is None:
        out = sys.argv[1]
        D = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    D = D or 1024
    L = D // VL
    rng = np.random.default_rng(7)
    ok = True
    res = []

    def go(name, prog, mem0, check):
        nonlocal ok
        mem = dict(mem0)
        recs, v = V.run(prog, mem)
        assert v.err == 0
        if sink is not None:
            sink.append((name, mem0, prog))
        else:
            V.write_tb(os.path.join(out, 'k_' + name), mem0, recs)
        err, lim, what = check(mem)
        good = err <= lim
        ok &= good
        res.append(name)
        print('KERNEL %s D=%d ins=%d %s=%.3g (limit %.3g) %s' % (name, D, len(prog), what, err, lim,
                                                                   'PASS' if good else 'FAIL'))

    f32 = lambda a: a.astype(np.float32).astype(np.float64)
    # softmax: logits 量級 ±30 (含大負數 → exp 下溢成 0)
    x = f32(rng.normal(0, 8, D))
    m0 = {}; put(m0, X, x)
    def ck_sm(mem):
        y = get(mem, OUT, D)
        r = np.exp(x - x.max()); r /= r.sum()
        big = r > 1e-30
        return np.max(np.abs(y[big] - r[big]) / r[big]), 1e-5, 'max_rel_err'
    go('softmax', softmax(L), m0, ck_sm)
    # LayerNorm / RMSNorm: 非零平均 (兩趟算法避免相消), gamma / beta
    x = f32(rng.normal(5, 2, D)); g = f32(rng.normal(1, 0.1, D)); bt = f32(rng.normal(0, 0.1, D))
    m0 = {}; put(m0, X, x); put(m0, GAM, g); put(m0, BET, bt)
    eps = 1e-5
    def ck_ln(mem):
        y = get(mem, OUT, D)
        mu = x.mean(); var = ((x - mu) ** 2).mean()
        r = (x - mu) / np.sqrt(var + float(np.float32(eps))) * g + bt
        return np.max(np.abs(y - r)) / np.max(np.abs(r)), 1e-5, 'max_err/max|y|'
    go('layernorm', norm(L, D, eps, False), m0, ck_ln)
    def ck_rms(mem):
        y = get(mem, OUT, D)
        r = x / np.sqrt((x ** 2).mean() + float(np.float32(eps))) * g
        return np.max(np.abs(y - r)) / np.max(np.abs(r)), 1e-5, 'max_err/max|y|'
    go('rmsnorm', norm(L, D, eps, True), m0, ck_rms)
    # GELU / SiLU: x 在 [-12, 12] (含飽和區)
    x = f32(np.concatenate([rng.uniform(-12, 12, D // 2), rng.normal(0, 1, D // 2)]))
    m0 = {}; put(m0, X, x)
    def ck_gelu(mem):
        y = get(mem, OUT, D)
        r = 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))
        return np.max(np.abs(y - r) / np.maximum(np.abs(r), 1e-3)), 1e-5, 'max_rel_err'
    go('gelu', gelu(L), m0, ck_gelu)
    def ck_silu(mem):
        y = get(mem, OUT, D)
        r = x / (1 + np.exp(-x))
        return np.max(np.abs(y - r) / np.maximum(np.abs(r), 1e-3)), 1e-5, 'max_rel_err'
    go('silu', silu(L), m0, ck_silu)
    # INT32 → FP32 × 比例 → BF16
    xi = rng.integers(-2 ** 31, 2 ** 31, D, dtype=np.int64)
    xi[:4] = [-2 ** 31, 2 ** 31 - 1, 0, (1 << 24) + 1]
    m0 = {X + l: sum((int(xi[l * VL + i]) & 0xFFFFFFFF) << (32 * i) for i in range(VL)) for l in range(L)}
    sc = 2.0 ** -20 * 1.37
    def ck_dq(mem):
        y = np.array([V.fp_ref.classify((mem[OUT + l // 2] >> (16 * i)) & 0xFFFF, V.fp_ref.BF16)[2]
                      for l in range(0, L, 2) for i in range(2 * VL)], dtype=np.float64)
        r = xi.astype(np.float64) * float(np.float32(sc))
        return np.max(np.abs(y - r) / np.maximum(np.abs(r), 1e-30)), 2 ** -8, 'max_rel_err'   # BF16: 2^-8
    go('dequant', dequant(L, sc), m0, ck_dq)
    # MXFP8 (E4M3 / E5M2) / MXFP4 (E2M1): 對 OCP 元素值表 × 2^(X-127) 精確比對 (結果在 FP32 正規範圍內)
    for name, fn, nel in (('mx_e4m3', 4, 64), ('mx_e5m2', 5, 64), ('mx_e2m1', 6, 128)):
        LL = max(1, D // nel // 4)
        codes = rng.integers(0, 1 << (8 if nel == 64 else 4), LL * nel)
        if fn == 4:
            codes[codes == 0x7F] = 0x7E; codes[codes == 0xFF] = 0xFE         # 不放 NaN (另由隨機測試涵蓋)
        if fn == 5:
            codes[(codes & 0x7C) == 0x7C] &= 0x7B                            # 不放 inf / NaN
        w = 8 if nel == 64 else 4
        m0 = {X + l: sum(int(codes[l * nel + i]) << (w * i) for i in range(nel)) for l in range(LL)}
        scales = [int(s) for s in rng.integers(110, 145, LL * nel // 32)]
        def ck_mx(mem, codes=codes, scales=scales, fn=fn, nel=nel, LL=LL):
            y = get(mem, OUT, LL * nel)
            val = np.array([e2m1_val(c) if fn == 6 else fp8_val(c, fn == 4) for c in codes])
            r = val * np.array([2.0 ** (scales[i // 32] - 127) for i in range(LL * nel)])
            return float(np.max(np.abs(y - r))), 0.0, 'max_abs_err'
        go(name, mx(LL, fn, scales), m0, ck_mx)
    # top-16: logit 量化到 1/8 (大量同值, 由索引決定先後); 對 numpy 的穩定排序 (值降序、同值索引小者在前) 完全一致
    x = f32(np.round(rng.normal(0, 2, D) * 8) / 8) + 0.0                        # + 0.0: 沒有 -0 (numpy 視 -0 = +0)
    m0 = {}; put(m0, X, x)
    def ck_tk(mem):
        y = get(mem, OUT, VL)
        yi = np.array([(mem[OUT + 1] >> (32 * i)) & 0xFFFFFFFF for i in range(VL)])
        ri = np.argsort(-x, kind='stable')[:VL]
        return float(np.sum(yi != ri) + np.sum(y != x[ri])), 0.0, 'mismatches'
    go('topk', topk(L), m0, ck_tk)
    # ---- 訓練 (v6.3.19) ----
    # ReLU 反向: x 含 ±0 / 次正規 / 負數, dY 含 inf / NaN; 與 numpy where(x > 0, dy, 0) 位元一致
    x = f32(rng.normal(0, 1, D)); x[:6] = [0.0, -0.0, 1e-40, -1e-40, np.inf, -np.inf]
    dy = f32(rng.normal(0, 1, D)); dy[6:9] = [np.inf, -np.inf, np.nan]
    m0 = {}; put(m0, X, x); put(m0, DY, dy)
    def ck_relu(mem):
        y = get(mem, OUT, D)
        r = np.where(x > 0, dy, 0.0)
        r[(x > 0) & (x < 1.2e-38)] = 0.0          # 次正規 x 當 0 (DAZ)
        return float(np.sum(~((y == r) | (np.isnan(y) & np.isnan(r))))), 0.0, 'mismatches'
    go('relu_bwd', relu_bwd(L), m0, ck_relu)
    # SGD + momentum: 與 float64 的數學定義比較 (每步兩個 FMA, 每個一次捨入)
    g = f32(rng.normal(0, 1e-2, D)); vel = f32(rng.normal(0, 1e-2, D)); w = f32(rng.normal(0, 1, D))
    lr, mu = 0.01, 0.9
    m0 = {}; put(m0, DY, g); put(m0, VEL, vel); put(m0, W, w)
    def ck_sgd(mem):
        v1 = float(np.float32(mu)) * vel + g
        w1 = w - float(np.float32(lr)) * f32(v1)
        e1 = np.max(np.abs(get(mem, VEL, D) - v1) / np.abs(v1))
        e2 = np.max(np.abs(get(mem, W, D) - w1) / np.abs(w1))
        return max(e1, e2), 2.0 ** -23, 'max_rel_err'
    go('sgd', sgd(L, lr, mu), m0, ck_sgd)
    # 隨機捨入到 BF16: 全部 = 1 + 2^-10 (BF16 格點 1 與 1 + 2^-7 之間), 平均應接近原值 (RNE 會偏 −2^-10);
    #   版面檢查: 依 GEMM BF16 byte-planar (N = 8) 的定義 (每個 k: 8 個低位元組、8 個高位元組) 解回
    xv = 1.0 + 2.0 ** -10
    w = np.full(D, xv)
    m0 = {}; put(m0, W, w)
    def ck_sr(mem):
        by = [(mem[OUT + l] >> (8 * i)) & 0xFF for l in range(L // 2) for i in range(64)]
        y = []
        for e in range(D):
            line, j = divmod(e, 32)
            k, i = divmod(j, 8)
            lo, hi = by[64 * line + 16 * k + i], by[64 * line + 16 * k + 8 + i]
            y.append(u2f((hi << 24) | (lo << 16)))
        y = np.array(y)
        bad_grid = np.sum((y != 1.0) & (y != 1.0 + 2.0 ** -7))
        return abs(y.mean() - xv) + bad_grid, 2.0 ** -12, '|mean-x| (+grid errors)'
    go('sr_bf16', sr_bf16(L), m0, ck_sr)
    # MXFP8 量化 (E4M3 / E5M2): 每 32 個元素的比例 = floor(log2 amax) − emax; 反量化誤差 <= 半個 ulp
    #   (E4M3 正規 2^-4 相對, 次正規 / 飽和另計), 比例與 OCP 定義相同
    for name, fn, m, emax, mx_ in (('mxq_e4m3', 3, 3, 8, 448.0), ('mxq_e5m2', 4, 2, 15, 57344.0)):
        x = f32(rng.normal(0, 1, D) * np.exp(rng.normal(0, 2, D)))
        m0 = {}; put(m0, X, x)
        def ck_q(mem, x=x, fn=fn, m=m, emax=emax, mx_=mx_):
            worst = 0.0
            for b in range(D // 32):
                blk = x[32 * b: 32 * b + 32]
                Xs = (mem[TMP + b] & 0xFF)
                Xr = int(np.floor(np.log2(np.max(np.abs(blk))))) - emax + 127
                if Xs != Xr:
                    return 1e9, 0.0, 'scale mismatch'
                sc = 2.0 ** (Xs - 127)
                codes = [(mem[OUT + b // 2] >> (8 * (32 * (b % 2) + i))) & 0xFF for i in range(32)]
                deq = np.array([fp8_val(c, fn == 3) for c in codes]) * sc
                q = np.abs(blk) / sc
                ulp = 2.0 ** (np.maximum(np.floor(np.log2(np.maximum(q, 1e-300))), 1 - (7 if fn == 3 else 15)) - m) * sc
                lim = np.where(q > mx_, np.abs(blk) - mx_ * sc, ulp / 2)          # 飽和: 誤差 = 超出的部分
                worst = max(worst, float(np.max(np.abs(deq - blk) - lim)))
            return max(worst, 0.0), 0.0, 'max(err - half_ulp)'
        go(name, mxfp8_q(L, fn), m0, ck_q)
    # 交叉熵梯度: softmax(x) − onehot(label)
    x = f32(rng.normal(0, 4, D)); label = 77
    m0 = {}; put(m0, X, x); put(m0, IDX, np.arange(D, dtype=np.float64))
    def ck_ce(mem):
        y = get(mem, OUT, D)
        r = np.exp(x - x.max()); r /= r.sum(); r[label] -= 1.0
        return float(np.max(np.abs(y - r))), 1e-6, 'max_abs_err'
    go('ce_grad', ce_grad(L, label), m0, ck_ce)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
