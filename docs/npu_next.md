# NPU v6.3.18: scratchpad、卷積、3D / 轉置 DMA 規格與驗證計畫

狀態: 規格 + RTL 進行中 (2026-12-30)。做在現有的 v6.3 世代 (產品組態 NPU-0 … NPU-2000, `dv/scripts/npu_cfg.sh`), 不另開新世代。來源: minisim 專案對照 Arm Ethos-U85、Gemmini、Hailo 的需求清單第 1–3 項。
本版只做三項; 2:4 稀疏、權重 / 特徵圖壓縮、INT16 啟動值、argmax / resize / gather 擴充、訓練 (N1–N7) 與編譯器另案。

三項共用同一組介面, 先定介面再定各項:

| 介面 | 決定 |
|---|---|
| 命令 | `npu_tile_cmd_t` 凍結 (既有決定)。新功能一律經 **op 7 = XCMD 描述子命令**: 命令的 `a` = 描述子所在的 L2 line, 描述子 64 B (一個 line) |
| L2 埠 | 不變: 64 B line、請求保持到 grant、讀取組合式。新功能不增加 xbar 主端; CU 的 scratchpad 是 CU 私有, 不經 xbar |
| DMA | 2D (cols + 列距) 推廣成 3D, 外部端與 L2 端各自有列距 / 面距; 轉置是 DMA 的一種 L2 端資料排列 |
| GEMM | 多 tile 命令 (XGEMM): 一個命令算 `nt` 個輸出 tile, A 留在 CU scratchpad 重用; 卷積是 XGEMM 的 B 來源模式 |

## 1. XCMD 描述子 (op 7)

命令欄位: `op = 7`, `wt`、`id` 照舊, `a` = 描述子 line。其他欄位忽略。

**相容 (版本把關)**: v6.3.17 以前 op 7 是保留命令 (當 NOP), 舊軟體可能拿它當 fence。所以:

- APB 暫存器 `XCMD_CTL` (位元組位址 0x044, RW, 重置 0): bit 0 `EN`。`EN = 0` 時 op 7 照舊只回報完成, 不讀描述子;
  `EN = 1` 時 op 7 才是 XCMD。每個 op 7 在佇列頭、前端閒置 (X_IDLE) 的那一拍依當時的 `EN` 決定是 XCMD 還是 NOP,
  決定後到出隊都不變 (讀描述子中途改不影響該命令)。前一個 XCMD 執行中改 `EN`, 已排隊的下一個 op 7 依新值決定,
  不會先送出描述子讀取再變 NOP。驅動程式仍建議在 NPU 閒置時設定; 忙碌中切換只影響「哪些 op 7 是 XCMD」, 每個命令仍恰好完成一次。
- 描述子 w0[7:4] = 版本, 本版須為 1 (`NPU_XD_VER`); 版本不符 → 當 NOP 完成。保留位元 (含 w12–w15) 在版本 1 須為 0,
  之後的新欄位以新的版本號啟用, 舊描述子不會被解讀成新格式。**版本 2** (`NPU_XD_VER2`, v6.3.19) = 版本 1 + XGEMM 的
  輸出格式 (w12[2:0] / w13); 版本 1 的 w12 / w13 是保留位元, 硬體不解讀 (照舊寫 INT32 / FP32)。XDMA 兩個版本相同。
- 編譯器 / 驅動程式: 用 XCMD 的程式要先寫 `XCMD_CTL.EN = 1`, 描述子 w0 寫 `{版本 1, xop}` (XGEMM = 0x10, XDMA = 0x11)。
  只用舊命令 (op 0–6) 的程式不受影響。

前端 (`orca_npu_ss`) 分派 XCMD 時經 host L2 埠 (與 VEC / DMA / LLM 引擎同一個仲裁) 讀一個 line, 依 `xop` 轉成內部命令送到
npu_core (XGEMM) 或 DMA (XDMA)。完成照舊回報命令的 `id`。描述子讀取約 1 次 L2 讀取延遲; 長命令 (多 tile、3D) 可攤平。
`wt` 規則不變: 描述子本身與命令的 A / B / C / DMA 區域同樣要與在途命令不重疊。

描述子以 32 bit word w0..w15 表示 (小端, w0 = byte 0..3)。未列出的位元與 word 須為 0 (保留)。未知 `xop` 或版本不符 → 當 NOP 完成。

### 1.1 XGEMM (`xop = 0`)

| word | 位元 | 欄位 |
|---|---|---|
| w0 | [3:0] / [7:4] | xop = 0 / 版本 = 1 (w0[7:0] = 0x10) 或 2 (0x20, 用 w12 / w13 的輸出格式) |
| | [8] / [9] | sa / sb (同 GEMM; 浮點時選 E5M2) |
| | [10] | acc: C += A × B |
| | [11] | mx: MX 區塊比例 (比例 line = w4) |
| | [12] / [13] | fp / bf (FP8 / BF16) |
| | [14] | spm: A 放進 CU scratchpad, 第 2 個 tile 起不再從 L2 讀 A |
| | [15] | cv: B 來源 = 卷積視窗 (見 §3); 0 = 一般 B line |
| | [31:16] | K (1..65535; 0 → 只回報完成) |
| w1 / w2 / w3 / w4 | [25:0] | A / B / C / 比例 line |
| w5 | [15:0] | nt: tile 數 (0 視為 1) |
| w6 | [25:0] | bts: 第 t 個 tile 的 B = w2 + t × bts (cv = 0 時) |
| w7 | [25:0] | cts: 第 t 個 tile 的 C = w3 + t × cts |
| w8..w11 | | 卷積參數 (§3), cv = 0 時忽略 |
| w12 | [1:0] | of: 輸出格式 (v6.3.19, 訓練 N2, 只在版本 2): 0 = 照舊 (INT32 / FP32); 1 = BF16 byte-planar; 2 = FP8 E4M3; 3 = FP8 E5M2 |
| | [2] | ot: 輸出版面 (of ≠ 0 時): 0 = GEMM 的 B 版面 (列優先), 1 = A 版面 (轉置) |
| | [31:3] | 保留 |
| w13 | [25:0] | os: FP8 輸出的 E8M0 比例 line (of = 2 / 3 時) |

語意: 對 t = 0..nt−1, C_t (op)= A × B_t。A 對所有 tile 相同。MX 比例 line 對所有 tile 相同 (sb 因 tile 而異的情況須拆命令)。
完成在最後一個 tile 的 C 全部寫回後回報一次。

**輸出格式 (w12 / w13, v6.3.19, 訓練 N2, 描述子版本 2)**: of ≠ 0 時 CU 寫回前把每個元素轉成窄格式, 讓 GEMM 的結果直接當下一個 GEMM 的輸入
(訓練的前向 / 反向傳遞不必經向量引擎轉換)。

- 轉換前的值 = of = 0 時本來要寫回的 FP32 (整數命令先 INT32 → FP32 (RNE), MX 時已乘上比例)。
- BF16: RNE, 輸入 DAZ, NaN → 0x7FC0, 溢位 → ±inf (同 `fp_narrow`)。
- FP8: q = 值 ÷ 2^(s − 127) 以 RNE 捨入到 E4M3 / E5M2 (含次正規數); 超過最大有限值 (含 ±inf) 飽和到 ±最大值
  (E4M3 448、E5M2 57344, 同 PTX `cvt.satfinite`); NaN 或 s = 0xFF → NaN 碼 (E4M3 0x7F、E5M2 0x7E); 輸入 DAZ。
  與向量引擎 ST fn3 / fn4 (`fp_small_enc`) 完全相同。比例 s 取自 os line (與 MX 比例 line 同格式): B 版面每欄 j 用 byte 32 + j,
  A 版面每列 i 用 byte i。
- 版面: B 版面 = C[i][j] 當下一個 GEMM 的 B[k = i][j]; A 版面 = C[i][j] 當 A[i][k = j] (即寫出 Cᵀ 的 GEMM 版面, 反向傳遞
  的 dW = Xᵀ·dY / dX = dY·Wᵀ 不必另外轉置)。FP8 的元素 (k, x) 在 byte k·N + x; BF16 的元素 k 佔第 2k / 2k+1 步
  (低 / 高位元組, 與 GEMM 的 bf = 1 輸入相同): 低位元組在 2k·N + x, 高位元組在 (2k+1)·N + x。
- 輸出佔 2N² / N² byte (BF16 / FP8) = N²/32 / N²/64 個 line, 從 C_t 的起點連續; C 區其餘的 line 不寫。
- of ≠ 0 時 acc 必須為 0 (累加到窄格式沒有意義), N 必須 >= 8 (Nano 的一個 tile 不到一個 line); 不合法 → 當 NOP 完成。
- RTL: 寫回器 FP8 時先讀 os line (`W_SO`, 同 MX 比例 line 的讀取方式), 每個 C line 在 `W_WR` 轉換後存進 CU 內的輸出緩衝
  (2N² byte, 依版面排列; 不寫 L2), tile 的最後一個 line 之後 `W_OB` 依序寫出。

### 1.2 XDMA (`xop = 1`)

| word | 位元 | 欄位 |
|---|---|---|
| w0 | [3:0] / [7:4] | xop = 1 / 版本 = 1 (w0[7:0] = 0x11) |
| | [8] | st: 0 = LD (外部 → L2), 1 = ST (L2 → 外部) |
| | [10:9] | fmt: 載入時解碼 (同 DMA_LD b[17:16]; ST 忽略) |
| | [11] | tr: 轉置 (§4) |
| w1 | [25:0] | L2 起點 line |
| w2 | [31:0] | 外部起點 line |
| w3 | [15:0] / [31:16] | n0: 每列 line 數 (0 → 1) / n1: 列數 (0 → 1) |
| w4 | [31:0] | es1: 外部列距 (line) |
| w5 | [15:0] | n2: 面數 (0 → 1) |
| w6 | [31:0] | es2: 外部面距 (line) |
| w7 | [25:0] | ls1: L2 列距 (line; 0 → n0, 即連續) |
| w8 | [25:0] | ls2: L2 面距 (line; 0 → n1 × ls1) |

第 (i2, i1, i0) 個 line: 外部 = ext + i2·es2 + i1·es1 + i0, L2 = l2 + i2·ls2 + i1·ls1 + i0 (解碼時 L2 端每個外部 line 佔 2 個 line,
L2 的 i0 項 × 2)。總 line 數 n0·n1·n2 ≤ 65535 (超過時整個命令當 NOP, 只回報完成)。
L2 端有列距是為了**卷積的補零**: 把特徵圖載入已清零的較大緩衝區內部 (邊框 = padding), 不必在外部記憶體先補零。

既有的 DMA_LD / DMA_ST (op 1 / 2, 含 2D、間接) 行為不變。

## 2. CU scratchpad 與多 tile GEMM

**問題**: 一個 M × K × Nc 的矩陣乘法切成 N × N 輸出 tile, 每個 GEMM 命令都重讀 A (N × K) 與 B (K × N)。同一列 tile 的 A 被讀
Nc / N 次。L2 讀取頻寬是 N = 32 組態 (NPU-16 以上, 32 bank) 的瓶頸, 也是 L2 功耗大宗。

**設計**: 每個 CU 一塊私有 scratchpad (SPM), `SPM_L` 個 64 B line, 單埠 (每拍一讀或一寫)。XGEMM 設 spm = 1 時:

- tile 0: A 照常從 L2 讀, 每個 A line 同時寫進 SPM 的第 l 個位置 (l = line 在 A 內的序號)。
- tile 1..nt−1: A 改從 SPM 讀 (不需 grant, 每拍一個 line), L2 只讀 B。
- A 佔 al = ceil(K / SPL) 個 line; al > SPM_L 時自動退回每個 tile 都從 L2 讀 A (結果相同, 只是沒有省頻寬)。
- SPM 內容只在一個命令內有效 (不跨命令), 所以沒有一致性問題: 軟體改寫 L2 的 A 之後下一個命令自然重讀。

多 tile 在 CU 內是連續的 tile 管線: 輸入端在 tile 的最後一個 k 步餵入後立刻開始下一個 tile (同 v6.3.12 的命令重疊),
寫回器依序寫各 tile 的 C, 只有最後一個 tile 寫完才 `done`。CU 仍最多持有 3 個「tile」 (輸入 / 等待輸出 / 寫回)。

| 組態 | SPL | SPM_L (預設) | SPM 容量 / CU | SPM 可放的 K 上限 |
|---|---|---|---|---|
| NPU-0 (N=4) | 16 | 128 | 8 KiB | 2048 |
| NPU-1 (N=8) | 8 | 256 | 16 KiB | 2048 |
| NPU-4 / 8 / 12 (N=16) | 4 | 512 | 32 KiB | 2048 |
| NPU-16 以上 (N=32) | 2 | 1024 | 64 KiB | 2048 |

K 上限取 2048: transformer 的 hidden size (0.5B–3B 模型 896–2048) 與 CNN 的 Cin·Kh·Kw (3×3×256 = 2304 接近) 多數一次放得下;
更長的 K 由軟體以 acc 切塊。

**效益** (預估, RTL 量測待補): spm 時每個 tile 的 L2 讀取從 2·al 降為 al (+ C 讀取, 若 acc / mx), 省約一半。
N ≤ 16 (單一讀取埠, A / B 輪流) 時一般命令每 SPL 步需 2 次 grant, 用 SPM 後 1 次; N = 32 的 A 埠在 tile 1 起閒置,
讓給寫回器的累加讀取。另外一個命令算 nt 個 tile, 命令 / 完成的數量降為 1 / nt。

**為什麼重用 A 而不是 B**: A 是 N 列 × K (權重 / 卷積核或 token), 沿輸出的欄方向走 tile 時 A 固定; 卷積 (§3) 的權重正好是 A。
B 重用 (A 沿列方向走) 保留 w0 位元以後擴充, 本版不做。

**驗證**: npu_gemm_cu_tb 隨機 nt (1..6) / bts / cts / spm (含 al > SPM_L 的退回); 參考模型逐 tile 計算; SVA: spm tile 1 起
CU 讀取埠不出現 A line 位址、SPM 寫入只在 tile 0 的 A grant 拍、done 每個命令恰一次; mutation: SPM 位址差一、tile 0 不寫
SPM、tile 1 起仍讀 L2 (效能 mutant, 以 SVA 抓)、bts / cts 不累加、最後 tile 前就 done。

## 3. 卷積 (隱式 im2col, XGEMM cv = 1)

**問題**: 目前卷積要在外部展開成 im2col (資料量 × Kh·Kw), 或由軟體逐列拆成多個 GEMM。

**資料對應**: 輸出 tile = N 個輸出通道 (列 i) × N 個同一列上連續的輸出像素 (欄 j)。

- A = 權重 [Cout][Cin·Kh·Kw], 一般 A 版面, k = (c·Kh + kh)·Kw + kw。搭配 spm = 1, 權重在一層的所有像素 tile 間重用。
- B 不從 L2 讀 B line, 而由 CU 從輸入特徵圖的**列視窗**產生: B[k][j] = X[c][oy·S + kh][(ox0 + j)·S + kw]。
- 輸入特徵圖在 L2 以 CHW 存放 (列內連續), 已補零 (以 XDMA 的 L2 列距載入清零緩衝區內部)。byte 位址
  X[c][y][x] = xb + c·cp + y·rp + x。

| word | 欄位 |
|---|---|
| w8 | xb: 特徵圖起點的 L2 byte 位址 (32 bit = line × 64 + byte) |
| w9 | [19:0] rp: 列距 (byte); [31:20] 保留 |
| w10 | [23:0] cp: 通道距 (byte) |
| w11 | [3:0] Kh、[7:4] Kw (1..7)、[9:8] S (1 或 2)、[25:10] ntx: 每列輸出的 tile 數、[31:26] 保留 |

第 t 個 tile: oy = t / ntx, ox0 = (t % ntx) · N; C_t = w3 + t · cts。K 須等於 Cin·Kh·Kw (Cin = K / (Kh·Kw))。

**CU 內的實作**: 每個 (c, kh) 取一次視窗: 從 byte 位址 xb + c·cp + (oy·S + kh)·rp + ox0·S 起 W = (N − 1)·S + Kw byte,
最多跨 3 個 line (先讀進 3 line 的視窗暫存器); 之後 Kw 個 k 步的 B 向量都由視窗以位移產生 (byte j = 視窗[kw + j·S])。
位移器: N 個輸出 byte 各從視窗的 ≤ 2N + 6 個位置選一。

**L2 頻寬**: 每 Kw 步讀 1–3 個 line。例 N = 8、S = 1、Kw = 3: W = 10 byte, 約 86% 的視窗只跨 1 個 line, 平均約 0.38 line / 步;
一般 B (im2col 已展開) 是 1 / SPL = 0.125 line / 步。隱式 im2col 用較多 L2 讀取換掉 Kh·Kw 倍的 L2 容量與展開的搬移;
A 來自 SPM, 所以單一讀取埠的總量仍 < 1 line / 拍。

**限制 (v1)**: S ∈ {1, 2}; Kh、Kw ≤ 7; 補零由軟體 (XDMA L2 列距 + 清零); depthwise 卷積不在此路徑 (每通道只有 1 個輸入通道,
陣列利用率 1 / N; 交給向量核或日後的專用引擎); 輸出寬度不是 N 的倍數時最後一個 tile 多算的欄寫進 C 但軟體忽略。

**驗證**: 參考模型為直接卷積 (numpy 式迴圈); 隨機 Cin、Kh、Kw、S、位址對齊 (視窗跨 1 / 2 / 3 個 line 的情況都要涵蓋)、
與 spm / acc / fp 並用; covergroup: 視窗跨 line 數 × S × Kw。

## 4. 轉置 DMA (XDMA tr = 1)

**用途**: (1) MoE gather 的結果與一般 token 都是列優先 (每個 token 的 K 個元素連續), GEMM 的 A / B 版面是 k 優先
(每個 k 的 N 個元素連續), 目前要在 numpy 端轉; (2) 訓練 (N1) 的反向傳播要 W^T、X^T: dX = dY · W^T、dW = X^T · dY。
所以轉置做在 DMA 搬移路徑上, 與訓練的 N1 共用同一個機制。

**定義** (元素 1 byte: INT8 / FP8): 來源是 N 列、每列 n0 個 line 的列優先區塊 (列 r 的第 c 個元素 = 外部 line
ext + r·es1 + c / 64 的第 c % 64 byte)。LD 轉置後寫成 GEMM 的 k 優先版面: 元素 (r, c) → L2 byte (c·N + r), 即一個 K = 64·n0 的
A (或 B) 運算元。實作上以 N × 64 B 的區塊為單位: 讀列 0..N−1 的第 j 個 line → 轉置 → 寫 L2 line l2 + j·N .. l2 + j·N + N − 1。
n1 須為 N 的倍數, 每 N 列一組, 組 g 的 L2 起點 = l2 + g·ls2' (ls2' = n0·N, 或以 ls1 指定)。
ST 轉置是反方向 (k 優先的 L2 → 列優先的外部)。

- 緩衝 (v1): 一個 N × 64 B 區塊, 收齊 N 個 line 後轉置送出, 送完才收下一組, 約每 2 拍 1 line。N = 8 每通道 512 B,
  N = 32 每通道 2 KiB。乒乓 (每拍 1 line) 留到量測顯示轉置是瓶頸再做。
- 限制: tr = 1 時 n2 須為 1、n1 須為 N 的倍數, 否則命令當 NOP。
- 元素大小 (N1 擴充): tr = 1 時 w0[10:9] (fmt) 改作元素大小 log2(byte): 0 = 1 B (INT8 / FP8)、1 = 2 B (BF16 / FP16)、
  2 = 4 B (FP32 / INT32), 3 不合法 (NOP)。一個 line 有 M = 64 / E 個元素; 區塊仍是 N 列 × 64 B, 寫出 N 個 line,
  LD 的第 l 個 L2 line 的第 b 個元素 = 外部列 (e % N) 的第 (e / N) 個元素 (e = l·M + b), ST 反向。
- 讀取順序: 一組內 j 在外、列 r 在內 (外部位址 ext + r·es1 + j), 外部讀回應依序, 所以不需要重排緩衝。
- 解碼 (fmt) 與轉置不同時使用 (v1); 間接 (gather) 與轉置不同時使用: gather 先到 L2, 再用 L2 → 外部 → L2 的轉置, 或日後加
  L2 → L2 轉置。
- 2 byte 轉置得到的是交錯的 16 bit 元素; GEMM 的 BF16 是 byte-planar 版面, 兩者的轉換屬於 N2 / N3 (GEMM 輸出格式、VEC 存回)。

**驗證**: 形式: 任選一個 (組, j, r, byte) 追蹤其從外部讀回到 L2 寫入的位置與值 (同既有 DMA 的 anyconst 資料完整性);
subsystem CRV: 隨機 N 的倍數列數、n0、es1、LD 後以一般 GEMM 驗證運算結果 (轉置後的 A × B 與 numpy 一致)。

## 5. RTL 順序

| 步驟 | 內容 | 模組 |
|---|---|---|
| 1 | CU 多 tile + SPM (A 重用) | `npu_gemm_cu` (+ TB / SVA / mutation) |
| 2 | npu_core 命令擴充 (nt / bts / cts / spm) | `npu_core` (+ formal 替身契約) |
| 3 | XCMD 描述子前端 + XGEMM | `orca_npu_ss` |
| 4 | 3D DMA (外部 / L2 列距、面距) | `npu_dma`, XDMA |
| 5 | 轉置 DMA | `npu_dma` |
| 6 | 卷積視窗 B 來源 | `npu_gemm_cu` |
| 7 | 效能量測: spm 前後 L2 讀取次數、N = 32 小 K 利用率; 卷積 3×3 的利用率 | TB +perf |

每一步走既有的驗證標準 (參考模型 + CRV + SVA + coverage 100% + mutation 全殺 + 形式), 各自一個 PR。

## 6. 驗證計畫

工具只用開源: Verilator 5.052 (模擬 + coverage)、SVA (bind 檔)、Yosys / SymbiYosys (形式)、YoWASP Yosys (coverage 豁免的不可達證明)。
完成標準與既有 NPU 相同, 每項都要達到:

- **coverage 100%**: line / branch / expression / toggle / FSM / SVA cover / covergroup, 在 NPU-0 / NPU-1 / NPU-4 三個組態各自收斂
  (`dv/scripts/run_npu_cov.sh`、`run_npu_ss_cov.sh`); N = 32 的大組態只跑 smoke (記憶體不夠跑 coverage, 既有決定)。豁免要寫理由, 能證就附
  `dv/formal_cov/*.prove`。
- **mutation 全殺**: 每個新行為至少一個 mutant (`run_npu_mutation.sh`、`run_npu_ss_mutation.sh`)。
- **形式**: 既有的 `formal/` 證明繼續通過; 替身 (stub) 的契約跟著新埠更新。
- **bug 有重現**: 開發中抓到的 bug 都留一個能重現的 seed 或定向測試。

### 6.1 scratchpad + 多 tile GEMM

| 項目 | 內容 |
|---|---|
| 刺激 | `npu_gemm_cu_tb`: 約 1/3 命令 nt = 2..6; bts = 0 / B tile 互相重疊 / 分開; cts 隨機; spm 隨機, K 偏向 SPM 容量邊界 (2048、2049、> 2048 退回 L2); 與 acc / mx / fp / bf 並用; 隨機 grant、中途 reset。`npu_core_tb`: 多 tile 命令分到各 CU |
| 參考 | 逐 tile 從記憶體讀 A / B 算 C (整數 / MX / FP8 / BF16 參考函式); 寫回位址必須落在某個 tile 的 C 區 |
| SVA | F_NXT 恰一拍且只在非最後 tile 之後; 只有最後 tile 回報 done; spm tile 不讀 L2 的 A; SPM 只在 tile 0 的 A grant 拍寫; 每個命令的第一個 tile 從 L2 讀; 緩衝帳 (A 含在途的 SPM 讀取) |
| cover / covergroup | 換 tile、spm 換 tile、容量退回、SPM 連續讀、SPM 滿、寫回器同拍接下一個 tile / 先閒置、多 tile 時新命令進來 |
| mutant | SPM 位址差一、tile 0 不寫 SPM、tile 1 起仍讀 L2、bts / cts 不累加、最後 tile 前就 done、F_NXT 不重載 A 指標 |

### 6.1b GEMM 輸出格式 (w12 / w13, v6.3.19)

| 項目 | 內容 |
|---|---|
| 刺激 | `npu_gemm_cu_tb` (N = 8 / 16 / 32): 約 1/3 命令 of = 1..3、版面隨機, 與整數 / MX / FP8 / BF16 / 多 tile / spm / 卷積並用; cmd_acc 隨機 (應被忽略); FP8 比例多依每列 / 每欄最大值選 (落在可表示範圍), 偶爾隨機 / 0xFF; N = 4 時 cmd_of 隨機 (應被忽略)。`npu_core_tb`: 約 1/4 命令。`npu_ss_tb`: 描述子 w12 / w13 隨機 (含 acc = 1 / N = 4 → NOP), 輸出比例 line 有時與 MX 比例 line 相同; of ≠ 0 的描述子約 80% 用版本 2, 其餘版本 1 (w12 / w13 非 0 必須被忽略, 照 INT32 / FP32 寫回); N ≥ 8 時兩種都必須出現 (n_xof / n_xv1r), mutant x_v1_of / x_ver2_no |
| 參考 | `dv/npu/npu_of_ref.svh`: BF16 依定義, FP8 以實數 (double) 找最近的碼 (平手取偶數碼) 再飽和 — 與 RTL 的位元運算獨立; 寫回只能落在輸出佔的 line |
| SVA | W_SO 只在 FP8、W_OB 只在 of ≠ 0; of ≠ 0 時 W_WR 不發 L2 寫入、不累加; 輸出比例在第一個 npu_mma 輸出前讀到且只讀一次; t_end / done 在 W_OB 的最後一個 line 之後 |
| cover / covergroup | MX 比例後接輸出比例、W_SO 等 grant / 與取線重疊、W_OB 等 grant / 同拍接下一個 tile / 與餵入重疊; of × 版面、of × 來源 (INT32 / FP / MX / MXFP) |
| mutant | 版面不轉置、BF16 高 / 低位元組對調、FP8 比例用錯 (列 / 欄)、E4M3 / E5M2 選錯、W_OB line 數差一、FP8 不讀比例、of ≠ 0 仍累加、W_WR 仍寫 L2 |

### 6.1c pyuvm (UVM) 環境: GEMM CU

除了 SV 測試平台, `npu_gemm_cu` 另有一套 pyuvm 環境 (cocotb 2.1 + pyuvm 5.0 + Verilator, `dv/uvm/gemm_cu/`), 以獨立撰寫的 Python 參考模型 (`gemm_ref.py`, 有理數精確運算) 比對; 結構 / SVA / 功能 coverage 只靠這套環境就要求 100% (`dv/scripts/run_uvm_gemm_cu.sh <npu0|npu1|npu4|...>`)。

| 項目 | 內容 |
|---|---|
| 元件 | L2Agent (隨機 grant, 回壓階段輪替 100 / 80 / 50 / 25 / 10%)、CmdDriver + sequencer、DoneAgent (done_ready 回壓)、ResetCtl (執行中 reset)、Scoreboard (依受理順序: tag、各 tile 輸出區內容、寫入只能落在最舊命令的輸出區) |
| 刺激 | 與 SV 測試平台同類: INT8 / FP8 / BF16 / MX / 累加 / 多 tile (bts 0 / 重疊 / 分開, spm) / 卷積 / 輸出格式 / 長命令 (K >= 32768); seed 1 另有 ntx > 2^14 的卷積 (約 1.6 萬個 tile, t_left / tx 高位元) |
| 共用 | SVA / covergroup: `dv/npu/npu_gemm_cu_sva.sv` (bind); FSM cover: `gen_fsm_cov.py`; waiver: `dv/npu/waivers*.txt` |
| 注意 | 頂層 `gemm_cu_top.sv` 在 SV 內產生時脈, 並以 `.vlt` 只公開頂層 (cocotb 預設的 `--public-flat-rw` 會讓 npu_mma 列級 ICG 的衍生時脈與 clk 上的正反器競爭) |

### 6.2 卷積 (隱式 im2col)

| 項目 | 內容 |
|---|---|
| 刺激 | `npu_gemm_cu_tb`: 約 1/5 命令 cv = 1; Kh / Kw 1..7 (偏向 7×7 與 Kw = 1)、S = 1 / 2、Cin 隨機、nt 1..6、ntx 1..3 (含換輸出列); 列距 = 視窗寬或更大 (含非 64 的倍數)、通道距隨機; 特徵圖起點的 byte 位移 0..63, 讓視窗跨 1 / 2 / 3 個 line (3 個只有 N = 32); 約 1/8 的 K 不是 Kh·Kw 的倍數; 與 spm / acc / mx / fp 並用 |
| 參考 | 直接卷積: 每個 k 拆成 (c, kh, kw), 從記憶體的特徵圖取 B[k][j], 再用與 GEMM 相同的參考函式 |
| SVA | k 步帳 (緩衝項 + 未產生的項 = 剩餘要餵的項; 未產生 = 未讀視窗涵蓋 + 位移器內); 非卷積命令時視窗邏輯不動作; 產生不超過緩衝; 視窗 line 讀取次數 = 跨 line 數; tile 最後一步時視窗全部用完; 讀取位址 = 視窗 line |
| cover / covergroup | 視窗跨 1 / 2 / 3 line、視窗之間無空拍、緩衝滿時視窗等待、K 截斷、換輸出列 / 不換、與 spm 並用、共用埠上 A 與視窗搶讀、tile 最後一項不滿; covergroup: 跨 line 數、S × Kw |
| mutant | 步距 2 取錯 byte、kh 換列不加列距、換通道不加通道距、換輸出列不加 S·列距、跨 line 數少算、位移器不右移、K 截斷不處理 |
| subsystem | `npu_ss_tb` 的 XCMD 產生器: 一般卷積 (Kh / Kw 1..7、偏向 3×3 與 7×7、S = 1 / 2、多通道、ntx 1..nt 含換輸出列、起始 byte 偶爾 56..63、約 1/8 的 K 不是 Kh·Kw 的倍數) 經描述子 → npu_core → CU → 多 tile 寫回, 參考模型以純量 CHW 公式 (`cv_b`) 逐元素取 B, 與 CU TB 的參考分開寫; 每次 run 至少要有一個 (定向批次保證); 另有 GEMM 等價的 1×1 卷積與不合法參數 (→ NOP); 子系統 mutant: 步距 2 取錯 byte、kh 換列不加列距、換輸出列不加 S·列距、同列下一個 tile 起點不乘 S |
| 相容 | `XCMD_CTL.EN = 0` 的批次 (約 1/10): op 7 照舊當 NOP, 不讀描述子; 讀描述子中途把 EN 拉低一拍不影響該命令; EN 每拍隨機切換的批次 (描述子都版本不符, 兩種模式都沒有資料效果; 前一個 XCMD 執行中關 EN、下一個 op 7 已排隊, 每次執行要求命中 > 0); 描述子版本不符 → NOP; SVA a_x_rd / a_x_off / a_x_en_hold, formal 斷言 (前端離開 X_IDLE 期間佇列頭一直是啟用中的 XCMD), cover c_x_legacy; mutant x_en_off / x_en_nop / x_en_samp / x_en_idle / x_ver_chk 與 APB 暫存器的 xen_* |

### 6.3 3D DMA 與轉置 DMA (XDMA)

| 項目 | 內容 |
|---|---|
| 刺激 | `npu_ss_tb`: 隨機 XCMD (約 1/12 批次), 其中約 40% 為 XDMA: LD / ST、n0 / n1 / n2、外部與 L2 的列距 / 面距 (含 0 與重疊)、fmt 解碼; tr = 1 時 n1 為 N 的倍數、n0 隨機、元素 1 / 2 / 4 byte; 也送不合法的描述子 (總 line 數 > 65535、tr 配元素大小 3 / n2 > 1 / n1 不是 N 的倍數), 必須當 NOP |
| 參考 | 子系統參考模型照描述子逐 line 搬移 (3D 位址公式), 轉置照「元素 (r, c) → L2 的第 c·N + r 個元素」(元素 1 / 2 / 4 byte); 批次結束比對整個 L2 與外部記憶體 |
| SVA | 描述子只為隊首的 XCMD 讀、請求保持到 grant、描述子到齊才分派; XGEMM 只進 npu_core、XDMA 只進 DMA、其餘 NOP; XCMD 不卡住分派 |
| 形式 | 既有 DMA 的資料完整性證明加上轉置: anyconst 選一個 (組, j, r, byte), 追蹤它從外部讀回到 L2 寫入的位置與值 |
| cover | XGEMM / XDMA / 不合法 → NOP、描述子讀取等 host 埠、描述子到了但目的佇列滿、轉置 LD / ST × 元素 1 / 2 / 4 byte |
| mutant | 3D 換面不加面距、L2 列距用成外部列距、轉置的列 / 欄對調、轉置寫回 line 差一、不合法描述子仍執行 |

### 6.4 效能量測

`npu_core_tb +perf`: spm 前後每個 tile 的 L2 讀取次數 (預期約減半)、N = 32 小 K 的陣列利用率; 卷積 3×3 / 7×7、S = 1 / 2 的利用率
(視窗讀取 vs 一般 B)。結果寫進 `docs/npu.md` 的效能表。

### 6.5 編譯器輸出 testbench (RTL 測過之後)

目標: 用編譯器 (`編譯器 repo`) 的真實輸出驗證 v6.3 世代。

- TB 把編譯器產生的 NPU 命令流與量化權重 / 輸入載入記憶體模型, 由 host (APB) 啟動 NPU 子系統, 跑完整個模型或一層。
- 編譯器的功能模型產生逐筆的期望值 (每個命令完成時的輸出區), TB 在每個命令完成時比對 RTL 的記憶體內容, 全部一致才 PASS;
  不一致時印出第一個不符的命令與位置。
- 先做 CNN 一層 (卷積 + 多 tile + spm) 與 MLP / attention 一層 (GEMM + DMA + VEC), 再做整個小模型。
- 介面 (命令流與記憶體映像的檔案格式) 以編譯器的輸出為準; 這部分等編譯器 PR 的格式定下後再寫。

測試程式 (Tony 2026-12-30 同意, 依序): (1) 小 INT8 全連接層 (只用既有命令); (2) 小 CNN (卷積 + spm); (3) 小 transformer block,
INT4 權重 (轉置 / 3D DMA、多 tile); (4) 一個完整的小模型端到端推理; (5) 一個小的訓練步 (前向、反向、權重更新)。
編譯器提供: 140-bit 命令流 (`npu_tile_cmd_t`, `$bits` = 140; cmds.hex 每行 35 個十六進位數字)、op 7 描述子、外部記憶體初始映像、每個命令 id 的期望輸出 (位址 + bytes)。

**訓練步在 v6.3 的現況** (2026-12-30 對照 RTL):

| 步驟 | NPU 上可做? | 說明 |
|---|---|---|
| 前向 GEMM | 可 | INT8 / FP8 / BF16 → FP32 C |
| softmax + 交叉熵的梯度 | 可 | VEC: exp、recip、RSUM、SUB |
| dX = dY·Wᵀ、dW = Xᵀ·dY | 部分 | 轉置 DMA 支援 1 / 2 / 4 byte 元素 (N1 擴充); dY 是 FP32, VEC 不能存成 FP8 (ST 只有 FP32 / BF16), 而 BF16 的 GEMM 是 byte-planar 版面, VEC 存的是交錯的 16 bit, 2 byte 轉置得到的也是交錯版面 |
| 啟動函數的反向 (ReLU / GELU) | 部分 | GELU 的導數可用 VEC 的 exp / MUL 算; ReLU 的遮罩需要比較 / 選擇, VEC 沒有這個指令 |
| SGD 權重更新 (FP32 主權重) | 可 | VEC: LD、MUL、SUB、ST |
| 更新後的權重轉回 GEMM 格式 | 缺 | 同上: 缺 FP8 量化存回、BF16 byte-planar 版面 |

所以 (5) 目前要由 host 做格式 / 版面轉換才跑得完; 純 NPU 的訓練步要補: VEC 存 FP8 (含比例)、BF16 byte-planar 存回或 2 byte 轉置、
比較 / 選擇指令。這些屬於訓練項目 (N1–N7), 另案處理。

