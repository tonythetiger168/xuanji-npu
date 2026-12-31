# SPDX-License-Identifier: Apache-2.0
"""npu_vec / npu_vec_eng 的 pyuvm (UVM) 驗證環境 — cocotb 2.1 + pyuvm 5.0, Verilator。

VecTest (頂層 vec_top, npu_vec):
  VecEnv ┬ L2Agent    L2 記憶體 + 每拍隨機讀 / 寫 grant (沒有 grant 時讀資料為垃圾); 寫入在 grant 拍生效
         ├ InsAgent   sequencer + InsDriver (指令 valid / ready 握手, 隨機空拍, test_en 隨機; RESET / ERRCLR 項目)
         ├ InsMonitor 在 fire 拍取樣暫存器寫入 (we / wd)、L2 讀寫請求、下一拍的 err → analysis port
         └ Scoreboard (預測器 = dv/vec/vec_ref.py 的 Vec, 自己的記憶體副本) 逐指令比對
  VecSeq: 受約束隨機程式 (dv/vec/gen_vec_vectors.make: 全部指令 / 格式 / 特殊值 / 非法編碼 / reset / err_clr / TOPK 串流 /
          訓練指令序列; seed 1 另含 FP8 / FP4 碼 × 全部比例與 16 bit 碼窮舉) + kernel 程式 (dv/vec/vec_kernels:
          softmax / norm / GELU / SiLU / MX / TOPK / ReLU 反向 / SGD / SR / MXFP8 量化 / 交叉熵梯度)。每個程式開始時換掉
          L2 內容 (DUT 與預測器), 暫存器檔與 RNG 狀態跨程式保持 (兩邊一致)。一個 perf 程式: grant 全給、無空拍。
VecEngTest (頂層 vec_eng_top, npu_vec_eng):
  命令 driver (30% 在上一個命令的 done 拍就提出, 命令間偶爾 reset)、done / derr 監看 (done 只在命令執行中、每命令一次),
  最後比對資料區 (程式與預期來自 dv/vec/gen_eng_vectors.make + vec_ref)。
SVA / 功能 coverage: dv/vec/npu_vec_sva.sv、npu_vec_eng_sva.sv (bind, 與 SV 測試平台共用); FSM: gen_fsm_cov.py。
環境變數: SEED, NINS (指令數), KERNELS (1 = 加跑 kernel 程式), NCMD (引擎命令數), GNT_P。
"""
import os
import random
import sys

import cocotb
import pyuvm
from cocotb.triggers import FallingEdge, RisingEdge, Timer
from pyuvm import (ConfigDB, uvm_analysis_port, uvm_component, uvm_driver, uvm_env, uvm_sequence, uvm_sequence_item,
                   uvm_sequencer, uvm_subscriber, uvm_test)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'dv', 'vec'))
import vec_ref as V  # noqa: E402
import gen_vec_vectors as G  # noqa: E402
import gen_eng_vectors as GE  # noqa: E402

GARBAGE = int('DEADBEEF' * 16, 16)
M26 = (1 << 26) - 1


def u(sig):
    v = sig.value
    try:
        return int(v)
    except ValueError:
        return int(str(v).replace('x', '0').replace('X', '0').replace('z', '0').replace('Z', '0'), 2)


class _Imp(uvm_subscriber):
    def __init__(self, name, parent, fn):
        super().__init__(name, parent)
        self.fn = fn

    def write(self, t):
        self.fn(t)


class Knobs:
    """執行中可調整的刺激參數 (perf 程式改成 grant 全給、無空拍)。"""

    def __init__(self, gnt_p):
        self.gnt_p, self.idle_p, self.ten = gnt_p, 10, True


class L2Agent(uvm_component):
    """negedge 後 1 ns (輸入已穩定): 決定讀 / 寫 grant, 讀資料 = grant ? mem[line] : 垃圾; 寫入於該拍 posedge 生效。"""

    def build_phase(self):
        self.dut = ConfigDB().get(self, '', 'DUT')
        self.rng = ConfigDB().get(self, '', 'RNG')
        self.kn = ConfigDB().get(self, '', 'KNOBS')
        self.mem = {}
        self.wr_ap = uvm_analysis_port('wr_ap', self)

    async def run_phase(self):
        d, r = self.dut, self.rng
        while True:
            await FallingEdge(d.clk)
            await Timer(1, 'ns')
            p = self.kn.gnt_p
            g_rd = int(u(d.rd_req) == 1 and r.randint(0, 99) < p)
            g_wr = int(u(d.wr_req) == 1 and r.randint(0, 99) < p)
            d.rd_gnt.value = g_rd
            d.rd_data.value = self.mem.get(u(d.rd_line), 0) if g_rd else GARBAGE
            d.wr_gnt.value = g_wr
            if g_wr:
                ln, v = u(d.wr_line), u(d.wr_data)
                await RisingEdge(d.clk)
                self.mem[ln] = v
                self.wr_ap.write((ln, v))


# ======================================================================= npu_vec
class InsItem(uvm_sequence_item):
    def __init__(self, ins, name='ins'):
        super().__init__(name)
        self.ins = ins            # 指令整數, 或 V.RESET / V.ERRCLR / ('LOAD', mem0) / ('PERF', on)


class InsDriver(uvm_driver):
    def build_phase(self):
        self.dut = ConfigDB().get(self, '', 'DUT')
        self.rng = ConfigDB().get(self, '', 'RNG')
        self.kn = ConfigDB().get(self, '', 'KNOBS')
        self.l2 = ConfigDB().get(self, '', 'L2A')
        self.sb = ConfigDB().get(self, '', 'SB')
        self.ap = uvm_analysis_port('ap', self)     # 控制項目 (reset / err_clr / 換程式) 給 scoreboard

    async def run_phase(self):
        d, r = self.dut, self.rng
        d.ins_valid.value = 0
        d.err_clr.value = 0
        at_ne = False
        while True:
            it = await self.seq_item_port.get_next_item()
            x = it.ins
            if isinstance(x, tuple):                 # 換程式 / perf 開關 (在指令之間, DUT 閒置)
                if x[0] == 'LOAD':
                    self.l2.mem = dict(x[1])
                else:
                    self.kn.gnt_p, self.kn.idle_p, self.kn.ten = (100, 0, False) if x[1] else (self.kn.base, 10, True)
                    if x[1]:
                        d.test_en.value = 0
                self.ap.write(x)
            elif x == V.RESET:
                d.ins_valid.value = 0
                await FallingEdge(d.clk)
                d.rst_n.value = 0
                await FallingEdge(d.clk)
                d.rst_n.value = 1
                self.ap.write(x)
                await FallingEdge(d.clk)
            elif x == V.ERRCLR:
                d.ins_valid.value = 0
                await FallingEdge(d.clk)
                d.err_clr.value = 1
                self.ap.write(x)
                await FallingEdge(d.clk)
                d.err_clr.value = 0
                if u(d.err) != 0:
                    self.sb.err('MISMATCH err after err_clr')
            else:
                if not at_ne:                        # 剛發射完的下一拍已在 negedge: 可連續發射 (無空拍)
                    await FallingEdge(d.clk)
                while r.randint(0, 99) < self.kn.idle_p:
                    d.ins_valid.value = 0
                    await FallingEdge(d.clk)
                d.ins_valid.value = 1
                d.ins.value = x
                if self.kn.ten:
                    d.test_en.value = int(r.randint(0, 99) < 10)
                while True:
                    await Timer(2, 'ns')             # grant 已在 +1 ns 給出 (ins_ready 與 grant 有組合關係)
                    if u(d.ins_ready):
                        self.sb.fire(x)              # 本拍 posedge 執行: 取樣組合式輸出
                        break
                    await FallingEdge(d.clk)
                await FallingEdge(d.clk)
                self.sb.check_err(x)                 # err 是暫存器輸出: negedge 時即為發射後的值
                d.ins_valid.value = 0
                at_ne = True
                self.seq_item_port.item_done()
                continue
            at_ne = False
            self.seq_item_port.item_done()


class VecScoreboard(uvm_component):
    """預測器: vec_ref.Vec (記憶體副本只由預測的 ST 更新); 比對 fire 拍的暫存器寫入 / L2 寫入資料 / 不存取、下一拍的 err。"""

    def build_phase(self):
        self.dut = ConfigDB().get(self, '', 'DUT')
        self.v = V.Vec()
        self.mem = {}
        self.n_ins = self.n_err = 0
        self.n_kind = [0] * 6
        self.ctl_imp = _Imp('ctl_imp', self, self.on_ctl)

    def err(self, msg):
        self.n_err += 1
        if self.n_err <= 12:
            self.logger.error(msg)

    def on_ctl(self, x):
        if isinstance(x, tuple):
            if x[0] == 'LOAD':
                self.mem = dict(x[1])
            return
        if x == V.RESET:
            self.v.reset()
            self.n_kind[4] += 1
        else:
            self.n_kind[5] += 1
        self.v.err = 0
        self.v.stg_tag = None                        # err_clr 也讓 ST 半個 line 的暫存失效

    def fire(self, ins):
        d, v = self.dut, self.v
        f = V.dec(ins)
        we, wd, rq, wq, wdat = u(d.mon_we), u(d.mon_wd), u(d.rd_req), u(d.wr_req), u(d.wr_data)
        legal = V.legal(f)
        op = V.OPN.get(f['op']) if legal else None
        if legal and op == 'ST':
            st = {}
            v.step(ins, st)
            if f['line'] in st:                      # 寫 L2
                kind, exp = 2, st[f['line']]
                self.mem.update(st)
            else:
                kind, exp = 0, 0
        elif legal and op == 'RNG' and f['fn'] == 1:
            v.step(ins, self.mem)
            kind, exp = 0, 0
        else:
            v.step(ins, self.mem)
            if not legal:
                kind, exp = 3, 0
            elif op == 'NOP':
                kind, exp = 0, 0
            else:
                kind, exp = 1, sum(x << (32 * i) for i, x in enumerate(v.r[f['vd']]))
        self.n_kind[kind] += 1
        self.n_ins += 1
        if kind == 1 and not (we and wd == exp):
            self.err('MISMATCH reg ins=%x op=%s fn=%d\n  got %0128x (we=%d)\n  exp %0128x' % (ins, op, f['fn'], wd, we, exp))
        if kind == 2 and (not wq or wdat != exp):
            self.err('MISMATCH st ins=%x\n  got %0128x\n  exp %0128x' % (ins, wdat, exp))
        if kind in (0, 3) and (we or rq or wq):
            self.err('MISMATCH unexpected access ins=%x we=%d rd=%d wr=%d' % (ins, we, rq, wq))

    def check_err(self, ins):
        if u(self.dut.err) != self.v.err:
            self.err('MISMATCH err ins=%x got %d exp %d' % (ins, u(self.dut.err), self.v.err))


class VecSeq(uvm_sequence):
    async def body(self):
        progs = ConfigDB().get(None, '', 'PROGS')
        for kind, mem0, prog in progs:
            for x in [('LOAD', mem0), ('PERF', kind == 'perf')] + prog:
                it = InsItem(x)
                await self.start_item(it)
                await self.finish_item(it)


class VecEnv(uvm_env):
    def build_phase(self):
        self.sb = VecScoreboard('sb', self)
        ConfigDB().set(None, '*', 'SB', self.sb)
        self.l2 = L2Agent('l2', self)
        ConfigDB().set(None, '*', 'L2A', self.l2)
        self.seqr = uvm_sequencer('seqr', self)
        self.drv = InsDriver('drv', self)

    def connect_phase(self):
        self.drv.seq_item_port.connect(self.seqr.seq_item_export)
        self.drv.ap.connect(self.sb.ctl_imp.analysis_export)


async def _reset(dut, names):
    dut.rst_n.value = 0
    dut.test_en.value = 0
    for nm in names:
        getattr(dut, nm).value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    await Timer(1, 'ns')
    dut.rst_n.value = 1


def _env_setup(test):
    dut = cocotb.top
    seed = int(os.environ.get('SEED', '1'))
    rng = random.Random(seed + 1000)
    kn = Knobs(int(os.environ.get('GNT_P', '70')))
    kn.base = kn.gnt_p
    ConfigDB().set(None, '*', 'DUT', dut)
    ConfigDB().set(None, '*', 'RNG', rng)
    ConfigDB().set(None, '*', 'KNOBS', kn)
    test.seed = seed
    return dut, seed


@pyuvm.test()
class VecTest(uvm_test):
    def build_phase(self):
        dut, seed = _env_setup(self)
        if not hasattr(dut, 'ins'):
            return
        mem0, prog = G.make(seed, int(os.environ.get('NINS', '6000')))
        progs = [('rand', mem0, prog)]
        if os.environ.get('KERNELS', '0') == '1':
            import vec_kernels as K
            sink = []
            K.main('/tmp', None, sink)
            for name, m0, p in sink:
                progs.append(('k_' + name, m0, p))
            for name, m0, p in sink:                 # 同樣的 kernel 以 perf 模式再跑 (grant 全給、無空拍: 連續發射)
                progs.append(('perf', m0, p))
        ConfigDB().set(None, '*', 'PROGS', progs)
        self.env = VecEnv('env', self)

    async def run_phase(self):
        self.raise_objection()
        dut = cocotb.top
        if not hasattr(dut, 'ins'):
            self.drop_objection()
            return
        await _reset(dut, ['ins_valid', 'err_clr', 'rd_gnt', 'wr_gnt'])
        await VecSeq('seq').start(self.env.seqr)
        sb = self.env.sb
        self.logger.info('UVMVEC: seed=%d ins=%d kinds(nop/reg/st/illegal/reset/errclr)=%s errors=%d',
                         self.seed, sb.n_ins, sb.n_kind, sb.n_err)
        assert sb.n_err == 0, 'scoreboard errors: %d' % sb.n_err
        self.logger.info('TB PASS')
        self.drop_objection()


# ======================================================================= npu_vec_eng
class CmdItem(uvm_sequence_item):
    def __init__(self, line, n, name='cmd'):
        super().__init__(name)
        self.line, self.n = line, n


class EngDriver(uvm_driver):
    """命令: 多半等 1..3 拍再提出; 30% 在上一個命令的 done 拍就提出 (該拍不可接受); 5% 在命令之間 reset。"""

    def build_phase(self):
        self.dut = ConfigDB().get(self, '', 'DUT')
        self.rng = ConfigDB().get(self, '', 'RNG')
        self.sb = ConfigDB().get(self, '', 'SB')
        self.perf = False

    async def run_phase(self):
        d, r = self.dut, self.rng
        early = False
        d.cmd_valid.value = 0
        while True:
            it = await self.seq_item_port.get_next_item()
            if not early:
                for _ in range(0 if self.perf else r.randint(0, 3)):
                    await FallingEdge(d.clk)
                if not self.perf and r.randint(0, 99) < 5:
                    await FallingEdge(d.clk)
                    d.rst_n.value = 0
                    await FallingEdge(d.clk)
                    d.rst_n.value = 1
                    self.sb.n_rst += 1
                await FallingEdge(d.clk)
            d.cmd_valid.value = 1
            d.cmd_line.value = it.line
            d.cmd_n.value = it.n
            while True:                              # 已接受: 下一個 negedge 看到 busy 且 cmd_ready = 0
                await FallingEdge(d.clk)
                if u(d.cmd_ready) == 0 and u(d.busy):
                    break
            d.cmd_valid.value = 0
            d.cmd_line.value = r.getrandbits(26)
            d.cmd_n.value = r.getrandbits(16)
            t = 0
            while not u(d.done) and t < 400000:
                await FallingEdge(d.clk)
                t += 1
            if not u(d.done):
                self.sb.err('command timeout')
            else:
                self.sb.on_done(it, u(d.derr))
            early = not self.perf and r.randint(0, 99) < 30
            self.seq_item_port.item_done()


class EngScoreboard(uvm_component):
    def build_phase(self):
        self.dut = ConfigDB().get(self, '', 'DUT')
        self.exp = ConfigDB().get(self, '', 'EXP')        # 每個命令預期的 derr
        self.n_cmd = self.n_err = self.n_rst = self.pend = 0

    def err(self, msg):
        self.n_err += 1
        if self.n_err <= 12:
            self.logger.error(msg)

    def on_done(self, it, derr):
        e = self.exp[self.n_cmd]
        if derr != e:
            self.err('MISMATCH derr cmd %d got %d exp %d' % (self.n_cmd, derr, e))
        self.n_cmd += 1

    async def run_phase(self):                   # done 只在命令執行中出現, 每個命令一次 (取樣於 posedge 前的穩定值)
        d = self.dut
        while True:
            await FallingEdge(d.clk)
            await Timer(3, 'ns')
            if not u(d.rst_n):
                continue
            if u(d.cmd_valid) and u(d.cmd_ready):
                self.pend += 1
            if u(d.done):
                if self.pend != 1:
                    self.err('done without command (pending %d)' % self.pend)
                self.pend -= 1


class EngSeq(uvm_sequence):
    async def body(self):
        for ln, n in ConfigDB().get(None, '', 'CMDS'):
            it = CmdItem(ln, n)
            await self.start_item(it)
            await self.finish_item(it)


class EngEnv(uvm_env):
    def build_phase(self):
        self.sb = EngScoreboard('sb', self)
        ConfigDB().set(None, '*', 'SB', self.sb)
        self.l2 = L2Agent('l2', self)
        self.seqr = uvm_sequencer('seqr', self)
        self.drv = EngDriver('drv', self)

    def connect_phase(self):
        self.drv.seq_item_port.connect(self.seqr.seq_item_export)


@pyuvm.test()
class VecEngTest(uvm_test):
    def build_phase(self):
        dut, seed = _env_setup(self)
        if not hasattr(dut, 'cmd_n'):
            return
        mem0, cmds, progs, lines = GE.make(seed, int(os.environ.get('NCMD', '60')))
        mem = dict(mem0)
        v = V.Vec()
        exp = []
        for prog in progs:
            v.err = 0
            v.stg_tag = None                         # 新命令: err_clr 讓 ST 半個 line 的暫存失效
            for ins in prog:
                f = V.dec(ins)
                if V.legal(f) and V.OPN[f['op']] == 'ST':
                    st = {}
                    v.step(ins, st)
                    mem.update(st)
                else:
                    v.step(ins, mem)
            exp.append(v.err)
        self.mem0, self.mem, self.lines = mem0, mem, lines
        ConfigDB().set(None, '*', 'EXP', exp)
        ConfigDB().set(None, '*', 'CMDS', cmds)
        self.env = EngEnv('env', self)

    async def run_phase(self):
        self.raise_objection()
        dut = cocotb.top
        if not hasattr(dut, 'cmd_n'):
            self.drop_objection()
            return
        self.env.l2.mem = dict(self.mem0)
        self.env.drv.perf = os.environ.get('PERF', '0') == '1'
        if self.env.drv.perf:
            ConfigDB().get(None, '', 'KNOBS').gnt_p = 100
        cocotb.start_soon(_ten(dut, ConfigDB().get(None, '', 'RNG'), self.env.drv.perf))
        await _reset(dut, ['cmd_valid', 'rd_gnt', 'wr_gnt'])
        await EngSeq('seq').start(self.env.seqr)
        for _ in range(2):
            await FallingEdge(dut.clk)
        sb = self.env.sb
        for ln in sorted(set(self.lines)):
            g, e = self.env.l2.mem.get(ln, 0), self.mem.get(ln, 0)
            if g != e:
                sb.err('MISMATCH mem %07x\n  got %0128x\n  exp %0128x' % (ln, g, e))
        self.logger.info('UVMVECENG: seed=%d commands=%d resets=%d errors=%d', self.seed, sb.n_cmd, sb.n_rst, sb.n_err)
        assert sb.n_err == 0, 'scoreboard errors: %d' % sb.n_err
        self.logger.info('TB PASS')
        self.drop_objection()


async def _ten(dut, r, perf):
    while not perf:
        await RisingEdge(dut.clk)
        if r.randint(0, 99) < 5:
            dut.test_en.value = 1 - u(dut.test_en)
