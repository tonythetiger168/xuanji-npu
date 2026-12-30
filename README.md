# xuanji-npu

Xuanji NPU subsystem, split out of [xuanji-core](https://github.com/tonythetiger168/xuanji-core) with its history.

| Path | Contents |
|---|---|
| `rtl/npu/` | NPU core, subsystem (`orca_npu_ss`, APB wrapper), DMA, L2, vector / LLM / MoE engines |
| `rtl/fp/` | Shared floating-point library (also used by xuanji-core's SIS) |
| `rtl/common/` | `npu_pkg`, `npu_vec_pkg`, `clock_gate`, `ret_shadow` |
| `rtl/npu.f` | RTL file list |
| `dv/`, `formal/` | Testbenches, coverage, mutation and formal proofs |
| `accelerators/` | Archived v5 / v6 accelerator generations (Apache-2.0, see `accelerators/PROVENANCE.md`) |

xuanji-core includes this repository as a git submodule at `ip/xuanji-npu`.

Run a flow from the repository root, for example `bash dv/scripts/run_npu_cov.sh npu0` (configs: `npu0`, `npu1`, `npu4`, … see `dv/scripts/npu_cfg.sh`) (Verilator 5.052).

## 訓練支援 (規劃中, 2026-12-30)

NPU 目前以推論為主: 已有 BF16 / FP8 乘法 + FP32 累加 (GEMM ext[28] / ext[29])、GEMM 累加 C += A×B (ext[0])、
FP32 向量核 (rsqrt / recip / exp)。訓練還缺下列 RTL block, 都在本 repo; 多 die / 多卡的部分 (HBM、跨 die SYNC、
all-reduce、die 間與卡間互連) 在 [xuanji-core README](https://github.com/tonythetiger168/xuanji-core#訓練支援-規劃中-2026-12-30)。

| # | Block | 位置 | 內容 | 訓練為何需要 | 階段 |
|---|---|---|---|---|---|
| N1 | 轉置 / 重排 DMA 格式 | `npu_dma.sv` 新 fmt (含 L2→L2) | 以 N×N tile 轉置, 把列優先資料轉成 GEMM 的 A / B 版面 | 反向 dX = dY·Wᵀ、dW = Xᵀ·dY 需要每個張量兩種版面; A 只能 k 為主序、B 只能列優先。同時解決 MoE expert GEMM 的轉置懸案 | T1 |
| N2 | GEMM 輸出格式轉換 | `npu_gemm_cu.sv` 寫回器 + `fp_narrow` | C 直接寫成 BF16 / FP8, 並排成下一個 GEMM 的 A 或 B 版面, 可選 per-tensor 比例 | C 目前只能寫 FP32 / INT32 列優先 tile, 每層都要經向量核來回 | T1 |
| N3 | 向量核訓練指令 | `npu_vec.sv`、`npu_vec_pkg.sv` | FMA、比較 / 選擇、ABS、FP8 E4M3 / E5M2 儲存、隨機捨入、LFSR 亂數 | 啟動函數反向、ReLU / dropout mask、FP8 amax 與量化、BF16 權重更新精度; ST 目前只有 FP32 / BF16 | T1 |
| N4 | 溢位旗標 | `npu_gemm_cu.sv`、`npu_vec.sv`、`npu_ss_regs.sv` | 黏著的 inf / NaN 旗標, CPU 可讀可清 | 混合精度 loss scaling (溢位時丟掉該步) | T1 |
| N5 | Optimizer 引擎 | 新檔 `npu_opt_eng.sv`、新命令 op | 串流 AdamW / SGD-momentum: 讀 p / g / m / v, FP32 更新, 同時輸出 BF16 權重副本 | 用向量核約 20 指令 / 16 元素 (1B 參數約 1.25 s / 步 @ 假設 1 GHz); 專用引擎可降到頻寬上限 (約 28 B / 參數) | T2 |
| N6 | 48 bit 外部位址 | `orca_npu_ss.sv`、`npu_dma*.sv`、命令格式 | 外部位址 32 → 48 bit | 混合精度 Adam 約 16 B / 參數, 4 GiB 只放得下約 2.5 億參數; 多 die 全域位址也需要 | T2 |
| N7 | L2 ECC | `npu_l2_xbar.sv` | 每 bank SECDED, 單位元更正、雙位元中斷 | 訓練連跑數天, SRAM 軟錯誤會悄悄污染權重; 目前 RTL 無 ECC / parity | T2 |

階段: **T1** 單 die BF16 微調 (只動本 repo) → **T2** 大模型單卡 (加 xuanji-core 的 HBM、SYNC) →
**T3** 單卡多 die 資料平行 → **T4** 多卡。以上尚未實作, 數字為估算 (尚未合成)。

**驗證要求 (Tony, 2026-12-30)**: 每個新 block 設計完都走 UVM (pyuvm) 受約束隨機驗證, 五項 coverage 全部 100%:
line / branch / expression / toggle / functional (covergroup + SVA cover)。洞以測試補上, 或寫明理由豁免;
另照慣例加 mutation (每個 mutant 都要被抓到)。
