# SPDX-License-Identifier: Apache-2.0
"""npu_gemm_cu 的 pyuvm (UVM) 驗證環境 — cocotb 2.1 + pyuvm 5.0, Verilator。

結構 (UVM):
  GemmTest ─ GemmEnv ┬ L2Agent      L2 記憶體模型 (64 B line, 組合式讀取) + 每個讀取埠 / 寫入埠的隨機 grant;
                     │              寫入監看 (只能寫在受理中命令的輸出區)
                     ├ CmdAgent     sequencer + CmdDriver (cmd_valid / cmd_ready 握手, 命令間隔隨機)
                     ├ DoneAgent    done_ready 隨機回壓 (含長時間保持 0) + DoneMonitor → analysis port
                     ├ ResetCtl     偶爾在命令執行中 reset (丟棄在途命令)
                     └ Scoreboard   (uvm_subscriber) 完成依受理順序、tag 相符、輸出區內容 = Python 參考模型
  GemmSeq: 受約束隨機命令 — INT8 (有號 / 無號) / FP8 E4M3 / E5M2 / BF16, MX 比例, 累加, 多 tile (bts = 0 / 重疊 / 分開,
           scratchpad 與容量邊界), 卷積 (隱式 im2col: Kh / Kw / S / 列距 / 通道距 / 視窗跨 line), 輸出格式 BF16 / FP8 (v6.3.19),
           長命令 (K >= 32768, 模 2^32)。參考模型: gemm_ref.py (與 RTL / SV 參考分開撰寫, 有理數精確運算)。
  功能 coverage 與 SVA: 與 SV 測試平台共用 dv/npu/npu_gemm_cu_sva.sv (bind: assert + cover + covergroup) 與 pyslang 產生的
  FSM cover; line / branch / expr / toggle 由 Verilator 量測。dv/scripts/run_uvm_gemm_cu.sh 建置、執行並出報告。
plusargs (環境變數): SEED, CMDS (預設 120)。
"""
import os
import random
import sys

import cocotb
import pyuvm
from cocotb.triggers import FallingEdge, RisingEdge, Timer
from pyuvm import (ConfigDB, uvm_analysis_port, uvm_component, uvm_driver, uvm_env, uvm_root, uvm_sequence,
                   uvm_sequence_item, uvm_sequencer, uvm_subscriber, uvm_test)

sys.path.insert(0, os.path.dirname(__file__))
import gemm_ref as R  # noqa: E402

MASK512 = (1 << 512) - 1


def u(sig):
    v = sig.value
    try:
        return int(v)
    except ValueError:                         # X / Z: 當 0 (只在 reset 前出現)
        return int(str(v).replace('x', '0').replace('X', '0').replace('z', '0').replace('Z', '0'), 2)


# ======================================================================= L2 模型
class L2:
    """L2 行為模型: 只解碼低 LW bit 的 line 位址; 未寫過的 line 讀到隨機值 (固定後不再變)。"""

    def __init__(self, lw, rng):
        self.lw, self.lines, self.rng, self.m = lw, 1 << lw, rng, {}

    def li(self, line):
        return line & (self.lines - 1)

    def rd(self, line):
        i = self.li(line)
        if i not in self.m:
            self.m[i] = self.rng.getrandbits(512)
        return self.m[i]

    def wr(self, line, v):
        self.m[self.li(line)] = v & MASK512

    def rand_line(self, line):
        self.wr(line, self.rng.getrandbits(512))

    def put8(self, line, off, v):
        ln = line + off // 64
        b = (off % 64) * 8
        self.wr(ln, (self.rd(ln) & ~(0xFF << b)) | ((v & 0xFF) << b))

    def get8(self, line, off):
        return (self.rd(line + off // 64) >> ((off % 64) * 8)) & 0xFF

    def put32(self, line, off, v):
        ln = line + off // 64
        b = (off % 64) * 8
        self.wr(ln, (self.rd(ln) & ~(0xFFFFFFFF << b)) | ((v & 0xFFFFFFFF) << b))

    def get32(self, line, off):
        return (self.rd(line + off // 64) >> ((off % 64) * 8)) & 0xFFFFFFFF

    def getb(self, addr):                      # byte 位址
        return self.get8(addr // 64, addr % 64)

    def putb(self, addr, v):
        self.put8(addr // 64, addr % 64, v)


class GemmItem(uvm_sequence_item):
    """一個 GEMM 命令 (命令欄位 + 參考結果)。"""

    def __init__(self, name='gemm_item'):
        super().__init__(name)
        self.f = {}            # 埠上的欄位 (cmd_*)
        self.exp = []          # 每個 tile: (起點 line, 預期位元組 bytes)
        self.serial = False    # 等前面的命令全部完成才送 (長命令用整個記憶體)
        self.tag = 0
        self.wl = 0            # 每個 tile 寫的 line 數
        self.info = ''


# ======================================================================= 刺激產生 (參考模型)
class Planner:
    """命令產生 + 記憶體配置 + 參考值 (移植自 dv/npu/npu_gemm_cu_tb.sv 的 make_cmd / make_conv)。"""
    NTM, KO, NSLOT = 6, 600, 8

    def __init__(self, n, l2, rng):
        self.n, self.l2, self.r = n, l2, rng
        self.spl = 64 // n
        self.cl = (4 * n * n + 63) // 64
        self.lw = l2.lw
        self.sl = 1024
        self.rs = 43600 if n == 32 else 21800
        self.spm_l = 32 * n
        self.slot = 0
        self.big = False
        self.stat = dict(cmds=0, fp=0, bf=0, mx=0, acc=0, mt=0, spm=0, cv=0, cv_s2=0, of=[0, 0, 0, 0], ot=0, long=0)

    def ur(self, lo, hi):
        return self.r.randint(lo, hi)

    def hi(self, low):                          # 高位元隨機 (模型只解碼低 LW bit)
        return (self.r.getrandbits(26 - self.lw) << self.lw) | (low & ((1 << self.lw) - 1))

    def pick(self, mode):
        r = self.r
        if mode == 1:
            return r.choice([0x00, 0x7F, 0x80, 0xFF, r.getrandbits(8)])
        if mode == 2:
            return r.getrandbits(8) if r.randint(0, 5) == 0 else 0
        if mode == 3:
            return 0 if r.randint(0, 3) else r.choice([1, 0xFF])
        if mode == 4:
            return 0xFF if r.randint(0, 7) else r.getrandbits(8)
        return r.getrandbits(8)

    def pick8(self, e5, mode):
        r = self.r
        if mode == 2:
            return r.getrandbits(8)
        if mode == 1 and r.randint(0, 3) == 0:
            s = r.getrandbits(1) << 7
            return s | r.choice([0x00, 0x7F, 0x7C if e5 else 0x7E, r.randint(1, 3 if e5 else 7), 0x7B if e5 else 0x08])
        while True:
            v = r.getrandbits(8)
            if not ((e5 and (v >> 2) & 31 == 31) or (not e5 and v & 0x7F == 0x7F)):
                break
        if mode == 0 and v & 0x40:                  # 指數偏小
            if (e5 and (v >> 2) & 15 >= 12) or (not e5 and (v >> 3) & 7 >= 6):
                v &= ~0x40
        return v

    def pick16(self, mode):
        r = self.r
        v = r.getrandbits(16)
        if mode == 2:
            return v
        s = r.getrandbits(1) << 15
        if mode == 1 and r.randint(0, 3) == 0:
            c = r.randint(0, 5)
            if c == 0:
                return s
            if c == 1:
                return s | 0xFF << 7 | r.randint(1, 127)
            if c == 2:
                return s | 0xFF << 7
            if c == 3:
                return s | r.getrandbits(7)
            if c == 4:
                return s | (r.randint(1, 3) if r.randint(0, 1) == 0 else r.randint(250, 254)) << 7 | r.getrandbits(7)
            return s | r.randint(1, 254) << 7 | r.getrandbits(7)
        return (v & 0x807F) | r.randint(107, 147) << 7

    def pick_sc(self):
        c = self.ur(0, 15)
        if c == 0:
            return self.ur(0, 30)
        if c == 1:
            return self.ur(225, 254)
        if c == 2:
            return 0xFF if self.ur(0, 3) == 0 else self.ur(0, 254)
        return self.ur(100, 154)

    def pick_old(self):
        if self.ur(0, 3) == 0:
            return self.r.getrandbits(32)
        return self.r.getrandbits(1) << 31 | self.ur(110, 175) << 23 | self.r.getrandbits(23)

    def pick_k(self, t):
        if t == 0:
            return self.ur(32768, 65535)
        if t == 1:
            return 65535
        if self.ur(0, 5) == 0:
            return 1
        if self.ur(0, 3) == 0:
            return self.ur(60, 300)
        if self.ur(0, 15) == 0:
            return self.ur(301, self.KO)
        return self.ur(1, 70)

    # ---- 一般命令 ----
    def plan(self, t):
        """先決定命令的大小 (K / 多 tile / 是否序列化): 用到整個記憶體的長命令必須等前面的命令完成才準備記憶體。"""
        k = self.pick_k(t)
        mt = t >= 2 and self.ur(0, 2) == 0
        if mt and self.ur(0, 2) == 0:
            c = self.ur(0, 3)
            k = self.spm_l * self.spl if c == 0 else self.spm_l * self.spl + 1 if c == 1 else self.ur(self.spm_l * self.spl - 64, 3000)
        if mt and k > 3000:
            mt = False
        whole = k > self.KO
        serial = whole or self.ur(0, 9) == 0
        if t == 2 and self.big:                        # 很多 tile 的卷積 (t_left / tx 的高位元; 只在 seed 1, 約 55 萬拍)
            return dict(t=t, k=1, mt=False, whole=True, serial=True, big=True)
        return dict(t=t, k=k, mt=mt, whole=whole, serial=serial)

    def make(self, p):
        """依 plan() 的結果配置記憶體、產生運算元與參考值, 回傳 GemmItem。"""
        t, k, mt, whole = p['t'], p['k'], p['mt'], p['whole']
        if p.get('big'):
            it = self.make_bigconv()
        elif t >= 2 and not whole and self.ur(0, 3) == 0:
            it = self.make_conv()
        else:
            it = self.make_gemm(k, whole, mt)
        it.serial = p['serial']
        it.tag = self.r.getrandbits(8)                 # 依受理順序比對, tag 不必唯一 (8 bit 全部翻轉)
        it.f['cmd_tag'] = it.tag
        return it

    def common(self):
        """格式 / 輸出格式欄位。"""
        r = self.r
        d = dict(sa=r.getrandbits(1), sb=r.getrandbits(1), acc=int(self.ur(0, 2) == 0), mx=int(self.ur(0, 2) == 0),
                 fp=int(self.ur(0, 2) == 0), bf=r.getrandbits(1))
        d['of_drv'] = self.ur(1, 3) if self.ur(0, 2) == 0 else 0
        d['of'] = d['of_drv'] if self.n >= 8 else 0
        d['ot'] = r.getrandbits(1)
        d['acc_drv'] = d['acc']
        if d['of']:
            d['acc'] = 0                           # 輸出格式 ≠ 0: CU 忽略累加
        return d

    def fill_ops(self, d, k, a, bl, mode, fmode, b_only=False):
        """寫入 A (a) / B (bl) 的 k 步運算元。"""
        n, l2 = self.n, self.l2
        for kk in range(k):
            for i in range(n):
                if not d['fp']:
                    va, vb = self.pick(mode), self.pick(mode)
                elif not d['bf']:
                    va, vb = self.pick8(d['sa'], fmode), self.pick8(d['sb'], fmode)
                else:
                    if kk % 2:
                        continue
                    ha, hb = self.pick16(fmode), self.pick16(fmode)
                    if not b_only:
                        l2.put8(a, kk * n + i, ha & 255)
                        if kk + 1 < k:
                            l2.put8(a, (kk + 1) * n + i, ha >> 8)
                    l2.put8(bl, kk * n + i, hb & 255)
                    if kk + 1 < k:
                        l2.put8(bl, (kk + 1) * n + i, hb >> 8)
                    continue
                if not b_only:
                    l2.put8(a, kk * n + i, va)
                l2.put8(bl, kk * n + i, vb)

    def make_gemm(self, k, whole, mt):
        n, l2, r = self.n, self.l2, self.r
        it = GemmItem()
        d = self.common()
        mode, fmode = self.ur(0, 4), self.ur(0, 2)
        if d['fp'] and k > self.KO:
            d['fp'] = 0                            # 長命令只用整數 (Python 參考的速度)
        nt, bts, cts, spm = 1, r.getrandbits(26), r.getrandbits(26), r.getrandbits(1)
        if mt:
            nt = self.ur(2, self.NTM)
            while True:
                al = (k * n + 63) // 64
                if whole or al + nt * (al + 3) + nt * (self.cl + 2) <= self.sl - 3:   # 長命令用整個記憶體 (不受 slot 大小限制)
                    break
                if nt > 2:
                    nt -= 1
                else:
                    k = max(1, k // 2)
            al = (k * n + 63) // 64
            c = self.ur(0, 7)
            bts = 0 if c == 0 else (self.ur(1, al - 1) if al > 1 else al) if c == 1 else al + self.ur(0, 3)
            cts = self.cl + self.ur(0, 2)
            spm = int(self.ur(0, 3) != 0) if k >= self.spm_l * self.spl - 64 else int(self.ur(0, 1) == 0)
        if mt and n >= 8 and self.ur(0, 3) == 0:      # 多 tile 的 BF16 輸出 (非 MX): 寫回器 W_OB 之後直接接下一個 tile (W_OUT)
            d.update(of=1, of_drv=1, mx=0, acc=0)
        al = (k * n + 63) // 64
        base = self.slot * self.sl
        self.slot = (self.slot + 1) % self.NSLOT
        if whole:
            perm = [0, 1, 2]
            r.shuffle(perm)
            ra, rb, rc = (p * self.rs for p in perm)
            a = ra + self.ur(0, self.rs - 2 - al)
            b = rb + self.ur(0, self.rs - 2 - al - (nt - 1) * bts)   # 多 tile: 所有 B tile 都在 B 區內
            c = rc + self.ur(0, self.rs - 3 - self.cl - (nt - 1) * cts)
            s, os_ = rc + self.rs - 1, rc + self.rs - 2
            self.stat['long'] += 1
        elif mt:
            a, b = base, base + al + 1
            c = base + al + 1 + nt * (al + 3)
            s, os_ = base + self.sl - 1, base + self.sl - 2
        else:
            sw = r.getrandbits(1)
            h = (self.sl - self.cl) // 2
            a, b = base + (h if sw else 0), base + (0 if sw else h)
            c = base + self.sl - self.cl
            s, os_ = base + self.sl - self.cl - 1, base + self.sl - self.cl - 2
        for ln in range(al + 1):
            l2.rand_line(a + ln)
            l2.rand_line(b + ln)
        for tt in range(nt):
            for ln in range(self.cl):
                l2.rand_line(c + tt * cts + ln)
        l2.rand_line(s)
        if d['mx']:
            for i in range(n):
                l2.put8(s, i, self.pick_sc())
                l2.put8(s, 32 + i, self.pick_sc())
        if (d['mx'] or d['fp']) and d['acc']:
            for tt in range(nt):
                for e in range(n * n):
                    l2.put32(c + tt * cts, 4 * e, self.pick_old())
        self.fill_ops(d, k, a, b, mode, fmode)
        if bts:
            for tt in range(1, nt):
                bl = b + tt * bts
                for ln in range(al + 1):
                    if bts >= al or ln >= al:
                        l2.rand_line(bl + ln)
                self.fill_ops(d, k, a, bl, mode, fmode, b_only=True)
        if mt:
            self.stat['mt'] += 1
            self.stat['spm'] += spm
        f = dict(cmd_a_line=self.hi(a), cmd_b_line=self.hi(b), cmd_c_line=self.hi(c), cmd_k=k, cmd_s_line=self.hi(s),
                 cmd_nt=(r.getrandbits(1) if nt == 1 else nt), cmd_b_ts=bts, cmd_c_ts=cts, cmd_spm=spm,
                 cmd_cv=0, cmd_s2=r.getrandbits(1), cmd_xb=r.getrandbits(32), cmd_rp=r.getrandbits(20), cmd_cp=r.getrandbits(24),
                 cmd_kh=self.ur(1, 7), cmd_kw=self.ur(1, 7), cmd_ntx=r.getrandbits(16))
        def src(tt, i, j):
            bl = b + tt * bts
            return ([l2.get8(a, kk * n + i) for kk in range(k)], [l2.get8(bl, kk * n + j) for kk in range(k)])
        return self.finish(it, d, f, nt, c, cts, s, os_, src, k, info='gemm')

    # ---- 卷積 ----
    def make_conv(self):
        n, l2, r = self.n, self.l2, self.r
        it = GemmItem()
        d = self.common()
        mode, fmode = self.ur(0, 4), self.ur(0, 2)
        s2 = r.getrandbits(1)
        S = 2 if s2 else 1
        kh, kw = self.ur(1, 7), self.ur(1, 7)
        if self.ur(0, 3) == 0:
            kh = kw = 7
        if self.ur(0, 3) == 0:
            kw = 1
        nt, ntx = self.ur(1, self.NTM), self.ur(1, 3)
        cin = self.ur(1, 600 // (kh * kw) + 1)
        while True:
            oym = (nt - 1) // ntx
            wx = (ntx * n - 1) * S + kw
            rp = wx if self.ur(0, 2) == 0 else wx + self.ur(1, 80)
            cp = (oym * S + kh) * rp + (0 if self.ur(0, 1) == 0 else self.ur(1, 200))
            k = min(cin * kh * kw, 600)
            al = (k * n + 63) // 64
            xl = (64 + cin * cp + 63) // 64 + 1
            if xl <= self.sl - 3 - (al + 1) - nt * (self.cl + 2):
                break
            if cin > 1:
                cin //= 2
            elif nt > 1:
                nt -= 1
            elif ntx > 1:
                ntx -= 1
            else:
                break
        k = cin * kh * kw
        if self.ur(0, 7) == 0 and kh * kw > 1:
            k -= self.ur(1, kh * kw - 1)
        k = max(k, 1)
        if d['fp'] and d['bf'] and k % 2 == 1 and k > 1:
            k -= 1
        al = (k * n + 63) // 64
        base = self.slot * self.sl
        self.slot = (self.slot + 1) % self.NSLOT
        xoff = self.ur(0, 63)
        a = base
        xb0 = (base + al + 1) * 64 + xoff
        c = base + al + 1 + xl
        cts = self.cl + self.ur(0, 2)
        s, os_ = base + self.sl - 2, base + self.sl - 1
        for ln in range(al + 1):
            l2.rand_line(a + ln)
        for kk in range(k):
            for i in range(n):
                l2.put8(a, kk * n + i, self.pick(mode) if not d['fp'] else self.pick8(d['sa'], fmode) if not d['bf'] else r.getrandbits(8))
        for ln in range(xl):
            l2.rand_line(base + al + 1 + ln)
        if not d['fp']:
            for x in range(xb0, xb0 + cin * cp):
                l2.putb(x, self.pick(mode))
        elif not d['bf']:
            for x in range(xb0, xb0 + cin * cp):
                l2.putb(x, self.pick8(d['sb'], fmode))
        for tt in range(nt):
            for ln in range(self.cl):
                l2.rand_line(c + tt * cts + ln)
        l2.rand_line(s)
        if d['mx']:
            for i in range(n):
                l2.put8(s, i, self.pick_sc())
                l2.put8(s, 32 + i, self.pick_sc())
        if (d['mx'] or d['fp']) and d['acc']:
            for tt in range(nt):
                for e in range(n * n):
                    l2.put32(c + tt * cts, 4 * e, self.pick_old())
        self.stat['cv'] += 1
        self.stat['cv_s2'] += s2
        xbh = (r.getrandbits(32 - self.lw - 6) << (self.lw + 6)) | (xb0 & ((1 << (self.lw + 6)) - 1))
        f = dict(cmd_a_line=self.hi(a), cmd_b_line=r.getrandbits(26), cmd_c_line=self.hi(c), cmd_k=k, cmd_s_line=self.hi(s),
                 cmd_nt=(r.getrandbits(1) if nt == 1 else nt), cmd_b_ts=r.getrandbits(26), cmd_c_ts=cts, cmd_spm=r.getrandbits(1),
                 cmd_cv=1, cmd_s2=s2, cmd_xb=xbh, cmd_rp=rp, cmd_cp=cp, cmd_kh=kh, cmd_kw=kw, cmd_ntx=ntx)
        def src(tt, i, j):
            av, bv = [], []
            for kk in range(k):
                kw_, kh_, c_ = kk % kw, (kk // kw) % kh, kk // (kw * kh)
                av.append(l2.get8(a, kk * n + i))
                bv.append(l2.getb(xb0 + c_ * cp + ((tt // ntx) * S + kh_) * rp + ((tt % ntx) * n + j) * S + kw_))
            return av, bv
        return self.finish(it, d, f, nt, c, cts, s, os_, src, k, info='conv')

    # ---- 很多 tile 的卷積: ntx > 2^14 (每列 tile 數), 兩列輸出; 所有 tile 寫同一個 C (c_ts = 0) ----
    def make_bigconv(self):
        n, l2, r = self.n, self.l2, self.r
        it = GemmItem()
        d = self.common()
        d.update(fp=0, mx=0, acc=0, acc_drv=0, of=0, of_drv=0)
        ntx = self.ur(16385, 17000)
        nt = ntx + self.ur(1, 3)
        rp = ntx * n + self.ur(0, 40)
        cp = 2 * rp
        xb0 = 64 * 4096 + self.ur(0, 63)
        for ln in range(4096, 4096 + (xb0 % 64 + cp + 63) // 64 + 1):
            l2.rand_line(ln)
        a, c, s, os_ = 0, 2, 1, 1
        l2.rand_line(a)
        l2.put8(a, 0, self.pick(0))
        for ln in range(self.cl):
            l2.rand_line(c + ln)
        xbh = (r.getrandbits(32 - self.lw - 6) << (self.lw + 6)) | xb0
        f = dict(cmd_a_line=self.hi(a), cmd_b_line=r.getrandbits(26), cmd_c_line=self.hi(c), cmd_k=1, cmd_s_line=self.hi(s),
                 cmd_nt=nt, cmd_b_ts=r.getrandbits(26), cmd_c_ts=0, cmd_spm=r.getrandbits(1),
                 cmd_cv=1, cmd_s2=0, cmd_xb=xbh, cmd_rp=rp, cmd_cp=cp, cmd_kh=1, cmd_kw=1, cmd_ntx=ntx)
        last = nt - 1
        def src(tt, i, j):
            return [l2.get8(a, i)], [l2.getb(xb0 + (last // ntx) * rp + (last % ntx) * n + j)]
        self.stat['big'] = nt
        return self.finish(it, d, f, 1, c, 0, s, os_, src, 1, info='bigconv ntx=%d' % ntx)

    # ---- 參考值 ----
    def finish(self, it, d, f, nt, c, cts, s, os_, src, k, info):
        n, l2 = self.n, self.l2
        f.update(cmd_a_signed=d['sa'], cmd_b_signed=d['sb'], cmd_acc=d['acc_drv'], cmd_mx=d['mx'], cmd_fp=d['fp'],
                 cmd_bf=d['bf'], cmd_of=d['of_drv'], cmd_ot=d['ot'], cmd_os_line=self.hi(os_))
        ea = [l2.get8(s, i) for i in range(n)]
        eb = [l2.get8(s, 32 + j) for j in range(n)]
        C = []
        for tt in range(nt):
            ct = c + tt * cts
            m = [[0] * n for _ in range(n)]
            for i in range(n):
                for j in range(n):
                    av, bv = src(tt, i, j)
                    p = R.dot(av, bv, d['sa'], d['sb'], d['fp'], d['bf'])
                    m[i][j] = R.elem(p, d['fp'], d['mx'], ea[i], eb[j], d['acc'], l2.get32(ct, 4 * (i * n + j)))
            C.append(m)
        if d['of']:
            emax = 15 if d['of'] == 3 else 8
            v0 = [[(R.i2f(x) if not d['fp'] and not d['mx'] else x) for x in row] for row in C[0]]
            l2.rand_line(os_)
            so = []
            for x in range(n):
                col = [v0[x][y] if d['ot'] else v0[y][x] for y in range(n)]
                amx = max([(w >> 23) & 255 for w in col if (w >> 23) & 255 != 255] + [0])
                if self.ur(0, 7) == 0 or amx == 0:
                    sc = self.pick_sc()
                else:
                    sc = min(254, max(0, amx - emax + self.ur(-3, 3)))
                so.append(sc)
                l2.put8(os_, x if d['ot'] else 32 + x, sc)
            for tt in range(nt):
                v = [[(R.i2f(x) if not d['fp'] and not d['mx'] else x) for x in row] for row in C[tt]]
                it.exp.append((c + tt * cts, R.out_image(v, n, d['of'], d['ot'], so)))
            it.wl = n * n // 32 if d['of'] == 1 else n * n // 64
            self.stat['of'][d['of']] += 1
            self.stat['ot'] += d['ot']
        else:
            for tt in range(nt):
                img = bytearray()
                for i in range(n):
                    for j in range(n):
                        img += C[tt][i][j].to_bytes(4, 'little')
                it.exp.append((c + tt * cts, bytes(img)))
            it.wl = self.cl
        for key in ('fp', 'mx', 'acc'):
            self.stat[key] += d[key]
        self.stat['bf'] += d['fp'] and d['bf']
        self.stat['cmds'] += 1
        it.f = f
        it.info = '%s k=%d nt=%d fp=%d bf=%d mx=%d acc=%d of=%d ot=%d' % (info, k, nt, d['fp'], d['bf'], d['mx'], d['acc'], d['of'], d['ot'])
        return it


# ======================================================================= UVM 元件
class L2Agent(uvm_component):
    """L2 回應端: 每個 negedge 後 1 ns 取樣請求, 決定 grant 與讀取資料 (資料在 grant 那拍有效), 寫入在 grant 拍生效。"""

    def build_phase(self):
        self.dut = ConfigDB().get(self, '', 'DUT')
        self.l2 = ConfigDB().get(self, '', 'L2')
        self.rng = ConfigDB().get(self, '', 'RNG')
        self.rp = ConfigDB().get(self, '', 'RP')
        self.gnt_pct = 100
        self.wr_ap = uvm_analysis_port('wr_ap', self)

    async def run_phase(self):
        d, l2, rng = self.dut, self.l2, self.rng
        cyc = 0
        while True:
            await FallingEdge(d.clk)
            await Timer(1, 'ns')                     # 其他元件在 negedge 寫入的輸入已生效 (請求可能與命令輸入有組合關係)
            cyc += 1
            if cyc % 512 == 0:                       # 回壓階段: grant 機率輪替 (含 L2 很忙的階段)
                self.gnt_pct = rng.choice([100, 100, 80, 50, 25, 10])
            if not u(d.rst_n):
                d.rd_gnt.value = 0
                d.wr_gnt.value = 0
                continue
            rq, rl = u(d.rd_req), u(d.rd_line)
            g, data = 0, 0
            for p in range(self.rp):
                if rq >> p & 1 and rng.randint(0, 99) < self.gnt_pct:
                    g |= 1 << p
                ln = (rl >> (26 * p)) & ((1 << 26) - 1)
                data |= l2.rd(ln) << (512 * p)
            d.rd_gnt.value = g
            d.rd_data.value = data
            wg = int(u(d.wr_req) == 1 and rng.randint(0, 99) < self.gnt_pct)
            d.wr_gnt.value = wg
            if wg:
                ln = u(d.wr_line)
                l2.wr(ln, u(d.wr_data))
                self.wr_ap.write(ln)


class CmdDriver(uvm_driver):
    def build_phase(self):
        self.dut = ConfigDB().get(self, '', 'DUT')
        self.rng = ConfigDB().get(self, '', 'RNG')
        self.sb = ConfigDB().get(self, '', 'SB')
        self.ap = uvm_analysis_port('ap', self)

    def idle_fields(self):
        d, r = self.dut, self.rng
        d.cmd_valid.value = 0
        for nm, w in (('cmd_a_line', 26), ('cmd_b_line', 26), ('cmd_c_line', 26), ('cmd_k', 16), ('cmd_tag', 8),
                      ('cmd_a_signed', 1), ('cmd_b_signed', 1), ('cmd_acc', 1), ('cmd_mx', 1), ('cmd_fp', 1), ('cmd_bf', 1),
                      ('cmd_s_line', 26), ('cmd_nt', 16), ('cmd_spm', 1), ('cmd_cv', 1), ('cmd_ntx', 16), ('cmd_of', 2),
                      ('cmd_ot', 1), ('cmd_os_line', 26)):
            getattr(d, nm).value = r.getrandbits(w)

    async def run_phase(self):
        d, r = self.dut, self.rng
        self.idle_fields()
        while True:
            it = await self.seq_item_port.get_next_item()
            while True:
                await FallingEdge(d.clk)
                if it.serial and self.sb.outstanding():
                    self.idle_fields()
                    continue
                if not u(d.rst_n):
                    self.idle_fields()
                    continue
                for k, v in it.f.items():
                    getattr(d, k).value = v
                d.cmd_valid.value = 1
                d.test_en.value = int(r.randint(0, 3) == 0)
                await Timer(2, 'ns')
                if u(d.cmd_ready):
                    self.ap.write(it)           # 本拍的 posedge 受理
                    await RisingEdge(d.clk)
                    break
            await FallingEdge(d.clk)
            self.idle_fields()
            for _ in range(r.randint(1, 4) if r.randint(0, 3) == 0 else 0):
                await FallingEdge(d.clk)
            self.seq_item_port.item_done()


class DoneAgent(uvm_component):
    """done_ready 回壓 + 完成監看。"""

    def build_phase(self):
        self.dut = ConfigDB().get(self, '', 'DUT')
        self.rng = ConfigDB().get(self, '', 'RNG')
        self.ap = uvm_analysis_port('ap', self)
        self.n_wait = 0

    async def run_phase(self):
        d, r = self.dut, self.rng
        hold = 0
        while True:
            await FallingEdge(d.clk)
            if hold:
                dr = 0
                hold -= 1
            else:
                dr = int(r.randint(0, 9) != 0)
                if r.randint(0, 49) == 0:
                    hold = r.randint(1, 40)
            d.done_ready.value = dr
            if u(d.rst_n) and u(d.done):
                if dr:
                    self.ap.write(u(d.done_tag))
                else:
                    self.n_wait += 1


class Scoreboard(uvm_component):
    """依受理順序比對完成: tag、各 tile 的輸出區內容; 寫入位址須落在受理中最舊命令的輸出區。"""

    def build_phase(self):
        self.l2 = ConfigDB().get(self, '', 'L2')
        self.q = []
        self.n_ok = self.n_err = self.n_ovl = self.n_three = 0
        self.cmd_imp = _Imp(self, self.on_cmd)
        self.done_imp = _Imp(self, self.on_done)
        self.wr_imp = _Imp(self, self.on_wr)

    def outstanding(self):
        return len(self.q)

    def flush(self):
        self.n_drop = len(self.q)
        self.q.clear()

    def on_cmd(self, it):
        if os.environ.get('VERB'):
            self.logger.info('accept tag=%02x %s q=%d' % (it.tag, it.info, len(self.q)))
        if self.q:
            self.n_ovl += 1
        self.q.append(it)
        if len(self.q) == 3:
            self.n_three += 1

    def err(self, msg):
        self.n_err += 1
        if self.n_err <= 20:
            self.logger.error(msg)

    def on_wr(self, line):
        lw = self.l2.lines - 1
        if not self.q:
            self.err('write with no outstanding command line=%x' % line)
            return
        it = self.q[0]
        ok = any((line - st) & lw < it.wl for st, _ in it.exp)
        if not ok:
            self.err('write outside output region line=%x (%s)' % (line, it.info))

    def on_done(self, tag):
        if not self.q:
            self.err('done without outstanding command')
            return
        it = self.q.pop(0)
        if os.environ.get('VERB'):
            self.logger.info('done tag=%02x' % tag)
        if tag != it.tag:
            self.err('done_tag %x expected %x' % (tag, it.tag))
        for tt, (st, img) in enumerate(it.exp):
            for b, ev in enumerate(img):
                gv = self.l2.get8(st, b)
                if gv != ev:
                    self.err('MISMATCH %s t=%d byte %d dut=%02x ref=%02x' % (it.info, tt, b, gv, ev))
                    if os.environ.get('VERB'):
                        dut = bytes(self.l2.get8(st, x) for x in range(len(img)))
                        nb = sum(1 for x in range(len(img)) if dut[x] != img[x])
                        self.logger.info('  %d / %d bytes differ; dut %s\n  exp %s' % (nb, len(img), dut[:64].hex(), img[:64].hex()))
                        if getattr(it, 'dbg', None):
                            self.logger.info('  dbg: %s' % it.dbg)
                    break
        self.n_ok += 1


class _Imp(uvm_subscriber):
    """analysis imp: 把 write() 轉給 scoreboard 的處理函式。"""

    def __init__(self, parent, fn):
        super().__init__('imp_%s' % fn.__name__, parent)
        self.fn = fn

    def write(self, t):
        self.fn(t)


class GemmSeq(uvm_sequence):
    async def body(self):
        pl = ConfigDB().get(None, '', 'PLANNER')
        sb = ConfigDB().get(None, '', 'SB')
        n = ConfigDB().get(None, '', 'NCMDS')
        dut = ConfigDB().get(None, '', 'DUT')
        for t in range(n + 2):
            p = pl.plan(t)
            # 序列化 / 長命令 (用整個記憶體): 前面的命令全部完成後才準備記憶體; 上一個是序列化命令時也等它完成
            while sb.outstanding() and (p['serial'] or (sb.q and sb.q[-1].serial)):
                await FallingEdge(dut.clk)
            it = pl.make(p)
            await self.start_item(it)
            await self.finish_item(it)


class ResetCtl(uvm_component):
    def build_phase(self):
        self.dut = ConfigDB().get(self, '', 'DUT')
        self.rng = ConfigDB().get(self, '', 'RNG')
        self.sb = ConfigDB().get(self, '', 'SB')
        self.n_rst = 0

    async def run_phase(self):
        d, r = self.dut, self.rng
        while True:
            await FallingEdge(d.clk)
            if self.sb.outstanding() and not self.sb.q[0].serial and r.randint(0, 1999) == 0:
                d.rst_n.value = 0
                for _ in range(r.randint(1, 3)):
                    await FallingEdge(d.clk)
                d.rst_n.value = 1
                await Timer(1, 'ns')
                self.sb.flush()
                self.n_rst += 1
                if os.environ.get('VERB'):
                    self.logger.info('reset (%d commands dropped)' % self.sb.n_drop)
                if not u(d.cmd_ready) or u(d.busy) or u(d.done):
                    self.sb.err('not idle after reset')


class GemmEnv(uvm_env):
    def build_phase(self):
        self.sb = Scoreboard('sb', self)
        ConfigDB().set(None, '*', 'SB', self.sb)
        self.l2a = L2Agent('l2', self)
        self.seqr = uvm_sequencer('seqr', self)
        self.drv = CmdDriver('drv', self)
        self.done = DoneAgent('done', self)
        self.rst = ResetCtl('rst', self)

    def connect_phase(self):
        self.drv.seq_item_port.connect(self.seqr.seq_item_export)
        self.drv.ap.connect(self.sb.cmd_imp.analysis_export)
        self.done.ap.connect(self.sb.done_imp.analysis_export)
        self.l2a.wr_ap.connect(self.sb.wr_imp.analysis_export)


@pyuvm.test(skip=bool(os.environ.get("NO_UVM_AUTO")))
class GemmTest(uvm_test):
    def build_phase(self):
        dut = cocotb.top
        n = int(dut.N.value) if hasattr(dut, 'N') else int(os.environ.get('N', '8'))
        seed = int(os.environ.get('SEED', '1'))
        rng = random.Random(seed)
        lw = 17 if n == 32 else 16
        l2 = L2(lw, rng)
        ConfigDB().set(None, '*', 'DUT', dut)
        ConfigDB().set(None, '*', 'RNG', rng)
        ConfigDB().set(None, '*', 'L2', l2)
        ConfigDB().set(None, '*', 'RP', 2 if n == 32 else 1)
        ConfigDB().set(None, '*', 'NCMDS', int(os.environ.get('CMDS', '120')))
        pl = Planner(n, l2, rng)
        pl.big = seed == 1
        ConfigDB().set(None, '*', 'PLANNER', pl)
        self.n, self.seed = n, seed
        self.env = GemmEnv('env', self)

    async def run_phase(self):
        self.raise_objection()
        dut = cocotb.top
        dut.rst_n.value = 0
        dut.test_en.value = 0
        dut.done_ready.value = 1
        dut.rd_gnt.value = 0
        dut.wr_gnt.value = 0
        for _ in range(3):
            await RisingEdge(dut.clk)
        await Timer(1, 'ns')
        dut.rst_n.value = 1
        seq = GemmSeq('seq')
        await seq.start(self.env.seqr)
        sb = self.env.sb
        cyc = 0
        while sb.outstanding() and cyc < 3_000_000:
            await FallingEdge(dut.clk)
            cyc += 1
        for _ in range(3):
            await FallingEdge(dut.clk)
        if sb.outstanding():
            sb.err('timeout: %d commands outstanding' % sb.outstanding())
        if u(dut.busy):
            sb.err('busy at end')
        st = ConfigDB().get(None, '', 'PLANNER').stat
        self.logger.info('UVMGEMM: N=%d seed=%d cmds_ok=%d resets=%d overlapped=%d three=%d done_wait=%d stats=%s errors=%d',
                         self.n, self.seed, sb.n_ok, self.env.rst.n_rst, sb.n_ovl, sb.n_three, self.env.done.n_wait, st, sb.n_err)
        if sb.n_err:
            self.logger.error('TB FAIL')
            assert False, 'scoreboard errors: %d' % sb.n_err
        self.logger.info('TB PASS')
        self.drop_objection()

