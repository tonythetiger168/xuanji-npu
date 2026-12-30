# Xuanji NPU 向量核 (`rtl/npu/npu_vec.sv`)

與矩陣核 (npu_core 的 GEMM CU) 分開的 FP32 SIMD 單元, 做 transformer 中矩陣乘以外的運算: softmax、LayerNorm / RMSNorm、
GELU / SiLU、INT32 GEMM 結果的反量化, 以及 BF16 / FP16 / MXFP8 / MXFP4 的載入轉換。
v6.3.19 加上**訓練指令** (README 訓練支援的 N3): FMA、比較 / 選擇 / ABS / MIN / MX 比例、亂數與 BF16 隨機捨入,
以及給下一個 GEMM 用的 BF16 byte-planar、MXFP8 (E4M3 / E5M2 + E8M0 比例) 儲存 — 見下「訓練指令」。
計劃見 `docs/npu_plan.md` 階段 1 (#19); 浮點元件來自共用函式庫 `rtl/fp` (`docs/fp.md`)。

**狀態**: 單元已驗證 (位元一致、coverage、mutation、形式證明、kernel 精度與拍數, 見下); 已經由向量引擎 `npu_vec_eng`
接進 NPU Subsystem (`VEC` 命令, 與 DMA 共用 host L2 埠; 見「向量引擎與 NPU Subsystem 整合」)。
**尚未**: 矩陣核輸出直送向量核 (目前經 L2)、FP4 編碼 (FP32 → MXFP4)、FP8 隨機捨入、管線化 / 雙發射。
尚未合成, 不宣稱頻率 / 面積 / 功耗; 目前每個指令是單拍組合式運算 (含 16 個 SFU 與 15 + 15 個歸約節點)。

## 架構

```
指令 (valid / ready, 77 bit) ──► 解碼 ──┬─ LD: L2 讀 (等 grant) ─► 格式轉換 ×16 ─┐
                                       ├─ ADD / SUB / MUL / MAX / SFU ×16 lane ──┼─► 寫回 vd (8 個向量暫存器, 每個 ICG)
                                       ├─ RSUM / RMAX: 固定順序歸約樹 ─► 廣播 ──┤
                                       ├─ SPLAT imm ─────────────────────────────┘
                                       ├─ FMA / CMP / RNG (v6.3.19) ─────────────────┘   (RNG 狀態 16 × 32 bit)
                                       └─ ST: FP32 / BF16 / BF16 planar (兩個暫存器 → 一個 line);
                                              FP8 / 位元組 (兩個暫存器 → 半個 line, 前半先存入暫存) ─► L2 寫 (等 grant)
```

- 16 lane × FP32 = 一個 64 B L2 line; 8 個向量暫存器 (參數 NV)。單發射、依序, 每拍一個指令; LD / ST 等到 L2 grant。
- L2 介面與 `npu_gemm_cu` 相同 (讀為組合式, rd_data 與 rd_gnt 同拍; 寫在 wr_gnt 拍完成; 等待時請求保持),
  之後可直接成為 `npu_l2_xbar` 的一個主端。
- 非法編碼 (op 15、LD fn 7、ST fn > 5、SFU fn > 5、TOPK fn > 1、FMA fn > 3、CMP fn > 6、RNG fn > 2) 當成 NOP 接受,
  設定黏著的 `err` (reset 或 err_clr 清除)。暫存器檔沒有 reset (資料暫存器), 跨 reset 保持。
- **低功耗**: 每個向量暫存器一個 `clock_gate`, 只在寫入該暫存器的拍開啟; `test_en` 強制開啟時功能相同
  (TB 隨機切換 test_en 驗證)。

## 指令 (`npu_vec_pkg::npu_vec_ins_t`)

`{op[3:0], fn[2:0], vd[2:0], va[2:0], vb[2:0], part[2:0], imm[31:0], line[25:0]}`

| op | 指令 | 動作 |
|---|---|---|
| 0 | NOP | — |
| 1 | LD vd, line | 依 fn 的格式取 line 中第 part 組 16 個元素 → FP32 |
| 2 | ST va (, vb), line | fn 0: va 的 16 個 FP32; fn 1: BF16 (va → 元素 0..15, vb → 16..31, RNE); fn 2..5 (v6.3.19) 見「訓練指令」 |
| 3 / 4 / 5 | ADD / SUB / MUL | 逐 lane, `fp_add` / `fp_mul` (SUB = a + (−b)) |
| 6 | MAX | 逐 lane, `fp_max` |
| 7 | SFU vd, va | fn 0 recip、1 rsqrt、2 exp2、3 exp、4 sinπ、5 cosπ (`sfu`) |
| 8 | SPLAT vd, imm | 每個 lane = imm (原始位元) |
| 9 / 10 | RSUM / RMAX vd, va | va 的 16 個 lane 歸約 (樹: 每層 x[i] = f(x[2i], x[2i+1])), 結果廣播到 vd 每個 lane |
| 11 | TOPK vd, va, vb, imm | fn 0: vd ← 前 16 大的**值**; fn 1: vd ← 前 16 大的**索引** (見下「TOPK」) |
| 12 | FMA vd, va, vb | vd ← (±va × vb) ± vd, 一次捨入 (v6.3.19) |
| 13 | CMP vd, va, vb | 比較 / 選擇 / ABS / MIN / MX 比例 (v6.3.19) |
| 14 | RNG vd, va, vb | 亂數 / 種子 / BF16 隨機捨入 (v6.3.19) |
| 15 | — | 保留 (非法) |

LD 格式 (fn): 0 FP32、1 BF16、2 FP16、3 INT32、4 MXFP8 E4M3、5 MXFP8 E5M2、6 MXFP4 E2M1。
16 / 8 / 4 bit 格式一個 line 有 32 / 64 / 128 個元素, part 選第幾組 16 個。MX 格式的共用比例 (E8M0) 在 imm[7:0]:
OCP MX 一個區塊 32 個元素, 一個 FP8 line 是兩個區塊, 軟體以 part 0–1 / 2–3 分別給比例 (FP4 一個 line 四個區塊)。

## TOPK (v6.3.14: LLM 取樣的 top-k、MoE 路由的 top-k 專家)

一個 TOPK 從 32 個 (值, 索引) 取前 16 個, 降序寫入 vd:
- 候選 = va 的 16 個 lane, 索引 = imm + lane (32 bit 回繞);
- 目前的前 16 = vb (值) 與 vd 原內容 (索引表; 只有 fn 1 用到, fn 0 的結果與索引無關)。
- 順序: FP32 位元的 IEEE totalOrder 降序 (+NaN > +inf > … > +0 > −0 > … > −inf > −NaN; 不做 DAZ), **同值時索引小者在前**
  (與 `torch.topk` / 穩定排序一致)。輸入不需要已排序 (32 個全部排序後取前 16), 所以結果只由 32 個 (值, 索引) 決定。
- 硬體: `npu_topk` (同檔), 64 bit 鍵 {totalOrder 鍵, ~索引} 的無號比較; a、b 各自 bitonic 排序, c[i] = max(a[i], b[15−i])
  (含前 16 的 bitonic 序列), 再 bitonic 合併 — 208 個比較交換, 深度 15, 與其他指令同為單拍組合式 (合成後若時序不足,
  可改兩拍; 尚未合成)。

串流用法 (每 16 個元素 3 個指令 = 3 拍; D = 1024 的 logit 取前 16 為 196 拍, 見 kernel `topk`):

```
SPLAT v6, 0xFF800000          ; 目前的值 = -inf
SPLAT v7, 0xFFFFFFFF          ; 目前的索引 = 無效 (同為 -inf 時排在真正的 -inf 之後)
for l in 0 .. D/16-1:
  LD   v1, X + l
  TOPK.I v7, v1, v6, imm=16l  ; 先算索引 (需要舊的 v6)
  TOPK.V v6, v1, v6, imm=16l
ST v6 → 值, ST v7 → 索引
```

k < 16 時取前 k 個 lane 即可 (結果已降序)。

## 訓練指令 (v6.3.19)

目標: 一個訓練步 (forward、backward、權重更新) 在 NPU 上完成, 不需要 RISC-V 核做格式轉換 (README 訓練支援 N3;
N2「GEMM 直接寫 BF16 / FP8」之前, 也由這裡的 ST 擔任: C (FP32) → LD → ST BF16 planar / FP8)。

| 指令 | fn | 動作 | 訓練中的用途 |
|---|---|---|---|
| FMA | 0 / 1 / 2 / 3 | vd ← va·vb + vd / va·vb − vd / −va·vb + vd / −va·vb − vd (`fp_fma`, 一次 RNE) | SGD / momentum / Adam 更新、反向的鏈式乘加 |
| CMP | 0 LT、1 LE、2 EQ | vd ← (va op vb) ? 1.0 : +0 | ReLU mask、one-hot (交叉熵梯度)、dropout mask |
| CMP | 3 SEL | vd ← (vd 原值 ≠ ±0) ? va : vb (看 bit 30..0) | ReLU 反向 dX = mask ? dY : 0 (dY 為 inf / NaN 也正確) |
| CMP | 4 ABS | vd ← va 清除符號位元 (位元運算, NaN 照搬) | amax、梯度裁剪 |
| CMP | 5 MIN | vd ← min(va, vb) (語意對應 MAX: NaN → qNaN, min(+0, −0) = −0) | 裁剪 (clamp) |
| CMP | 6 MXSC | vd ← max(va 的指數欄 − imm[7:0], 0), 指數欄 0xFF → 0xFF (整數放在 lane 的低 8 bit) | MX 比例: amax → E8M0 (imm = emax: E4M3 8 / E5M2 15) |
| RNG | 0 RAND | vd ← 每個 lane 的 xorshift32 狀態, 狀態前進一步 | 隨機捨入的亂數、dropout |
| RNG | 1 SEED | 狀態[i] ← va[i] ^ K[i] (結果 0 時改用 K[i]); **不寫 vd** | 可重現的亂數 |
| RNG | 2 SRBF | vd ← va 隨機捨入到 BF16 精度 (低 16 bit 加上 vb[i][15:0] 後截斷; 結果仍是 FP32, 低 16 bit 為 0) | FP32 主權重 → BF16 副本 (無偏) |
| ST | 2 | BF16 byte-planar: 32 個元素 (va → 0..15, vb → 16..31) 依 GEMM 的 BF16 版面 | 下一個 GEMM 的 A / B |
| ST | 3 / 4 | FP8 E4M3 / E5M2: 32 個元素 ÷ 2^(比例 − 127), RNE, 飽和 (半個 line) | MXFP8 啟動值 / 梯度 |
| ST | 5 | 位元組打包: 每個 lane 的 bit 7..0 (半個 line) | GEMM 的 MX 比例 line |

- **K[i] = 0x9E3779B9 × (i + 1)** (mod 2^32) 是 lane i 的 reset 值; SEED 混入 K, 所以 SPLAT 出來的同一個種子在各 lane
  也得到不同的序列。xorshift32 (13 / 17 / 5) 週期 2^32 − 1, 狀態不會是 0。reset 會把狀態設回 K (確定性)。
- **BF16 byte-planar** (`imm[1:0]` = 組大小 G = 4 << imm[1:0] = GEMM 的 N: 4 / 8 / 16 / 32): 元素 e 在第 g = e / G 組的第
  j = e % G 個, 低位元組在 byte 2gG + j、高位元組在 2gG + G + j — 即 `docs/npu.md`「GEMM 浮點格式」的「每個 k 先放 N 個
  低位元組、再放 N 個高位元組」, 元素順序 e = k·N + i 與 INT8 的 A / B 版面相同。RNE 同 ST fn 1; 要隨機捨入時先做 SRBF
  (之後的 RNE 不再改變值)。
- **FP8 儲存** (fn 3 / 4) 與位元組打包 (fn 5) 一個指令產生半個 line (32 byte): `part[0] = 0` 把這 32 byte 存入暫存
  (不寫 L2, 一拍完成), `part[0] = 1` 寫入 {本次 → byte 32..63, 暫存 → byte 0..31}。
  硬體檢查兩半成對: 暫存帶有效位元 (有 reset) 與存入時的 line / fn。`part[0] = 1` 只在暫存有效且 line、fn 都與前半相同時
  寫入 L2; 否則不寫 L2、設 `err` (同非法指令), 一拍完成。不論寫不寫, `part[0] = 1` 都把暫存標成已用 (一個前半只用一次);
  reset 與 `err_clr` (向量引擎的新命令開始) 也清除有效位元, 所以前半只對同一個 VEC 命令有效。兩半的 vd / imm (比例與版面)
  可以不同。資料本身是資料暫存器 (無 reset), 不合法的序列不會寫出上一次殘留的半個 line。
- **FP8 比例**: 元素 e 的比例 = vd (視為 64 byte, lane l 的 byte k 是第 4l + k 個) 的第 s 個位元組:
  `imm[2] = 0` 時 s = e % G (每列 / 每行一個比例, 與 GEMM MX 比例 line 的 byte i 相同, A[N][K] 的元素 e = k·N + i 屬於列 i);
  `imm[2] = 1` 時 s = 0 (32 個元素共用一個, 例如 MXSC 的廣播結果)。比例 0xFF → 元素為 NaN 碼。
- **FP8 編碼** (`fp_small_enc`): x ÷ 2^(比例 − 127) 以 RNE 捨入 (含 FP8 次正規數); 超過最大有限值與 ±inf → ±最大值
  (E4M3 448 = 0x7E、E5M2 57344 = 0x7B, 同 PTX `cvt.satfinite`); NaN → E4M3 0x7F / E5M2 0x7E; 輸入 DAZ。
  OCP 的比例選法 X = floor(log2(amax)) − emax 會讓少數元素超過最大值而飽和 (OCP MX v1.0 的定義)。
- **FMA** (`fp_fma`): 48 bit 精確乘積與 c 在 80 bit 視窗中相加, 只捨入一次; DAZ / FTZ / RNE 同 `fp_add`;
  NaN、inf × 0、inf − inf → qNaN; 精確 0: 乘積與 c 都是 0 且都為負 → −0, 其他 → +0。
- **比較**: DAZ (次正規 = 0, +0 = −0); 任一 NaN → 假 (IEEE)。

訓練範例 (`vec_kernels.py`, 每 16 個元素):

```
ReLU 反向:   LD x; LD dY; CMP.LT m, zero, x; CMP.SEL m, dY, zero; ST m                       (5 指令)
SGD+動量:    LD g; LD v; FMA v' = mu·v + g; ST v'; LD w; FMA.2 w' = −lr·v' + w; ST w'        (7 指令)
MXFP8 量化:  (每 32 個) LD; LD; ABS; ABS; MAX; RMAX; MXSC; ST.E4M3 (半個 line)                 (8 指令 / 32 個)
BF16 隨機捨入 → GEMM 版面: (每 32 個) LD; LD; RAND; SRBF; RAND; SRBF; ST.BF16P               (7 指令 / 32 個)
交叉熵梯度:  softmax 之後: LD p; LD 索引; CMP.EQ onehot, 索引, label; SUB; ST                    (5 指令)
```

不在本版: 損失值本身 (−log p) 需要 log, 目前 SFU 沒有 (訓練步只需要梯度; 監看用的 loss 可由 CPU 計算);
FP8 隨機捨入、FP32 → MXFP4 編碼; 溢位旗標 (README N4) 另做。

## 數值語意

函式庫一致的 FTZ / DAZ (`docs/fp.md`), 加上:
- **MX / FP16 解碼精確** (`fp_small_dec`): 元素的次正規數照規格解碼 (E2M1 的 0.5、FP16 的 2^-24 等), 正規化後
  成為 FP32 正規數; E4M3 只有 S.1111.111 是 NaN (最大值 448), E5M2 / FP16 為 IEEE 式 (inf / NaN), E2M1 無特殊值。
  乘上比例 2^(X−127) (`fp_mx_scale`) 是精確的, 只判斷範圍: 超過 FP32 → ±inf, 小於最小正規數 → ±0 (保留符號);
  X = 0xFF → NaN。
- **INT32 → FP32** (`fp_from_int`): RNE, 0 → +0。
- **BF16 載入** 同 `fp_widen` (DAZ); **BF16 儲存** 同 `fp_narrow` (RNE)。
- **MAX**: 任一 NaN → 標準 qNaN; 次正規數當 ±0; max(+0, −0) = +0。
- **歸約順序固定** (樹), 所以結果與參考模型位元一致, 也與執行時序無關。

## 驗證 (`dv/scripts/run_vec.sh`, `run_vec_mutation.sh`, `run_formal.sh npu_vec`)

- **參考模型** `dv/vec/vec_ref.py`: 指令編碼、格式轉換、逐 lane 運算 (沿用 `dv/fp/fp_ref.py` / `sfu_ref.py`) 與歸約;
  TB 逐指令比對寫入暫存器的值、寫入 L2 的資料與 err。
- **受約束隨機** `dv/vec/gen_vec_vectors.py`: 各格式的特殊值 / 邊界 / 隨機位元的 L2 內容, 隨機指令 (含 2% 非法編碼、
  中途 reset), L2 grant 隨機 (70%)、指令間隨機空拍、test_en 隨機切換; 沒有 grant 時 L2 讀資料為垃圾。
  seed 1 另含**窮舉**: 256 個 FP8 碼 × 256 個比例 (E4M3 / E5M2)、FP4 碼 × 256 個比例、全部 65536 個 16 bit 碼 (BF16 / FP16)。
- **SVA** `dv/vec/npu_vec_sva.sv`: L2 交握、ready、err、每個暫存器只在被寫入的拍改變 (clock gating 安全); covergroup:
  每個 op / LD 格式 / ST 格式 / SFU 函式 / 每種寬度的每個 part / MX 比例類別 / 每個目的暫存器 / 每類非法編碼;
  TOPK: 結果降序 (assert)、fn、結果中來自候選的個數 (0 / 部分 / 16)、候選與目前的值相同 / 候選彼此同值 (cover)。
  TB 另檢查 NOP 與非法指令不發出 L2 請求。
- **TOPK 形式證明** (`formal/npu_topk`, N = 16): 0-1 原理 — 比較交換網路對所有 0/1 輸入正確即對任意寬度的鍵正確,
  所以 W = 1 窮舉 2^32 個輸入: 輸出降序, 且 y[r] 恰為 32 個輸入中排第 r 者 (嚴格大於的 <= r 個、大於或等於的 >= r + 1 個)。
  形式 mutation 4 / 4 (每段都降序、合併前沒反轉、少一層合併、少一層排序; 整個方向顛倒是等價 mutant)。
- **形式證明** (`formal/npu_vec`, k-induction, 浮點元件換成任意值替身, NV = 2): 檢查器自己從指令埠解碼 —
  L2 請求只來自合法 LD / ST 且位址正確、ready 跟隨 grant、err 的下一拍值、暫存器只在接受了寫入它的指令後改變。
  形式 mutation 8 / 8 (不等 grant、ST 寫暫存器、err 不黏著、非法 ST 當合法、位址錯、寫入所有暫存器、非法 ST 發出寫入、
  非法 TOPK 當合法)。排序網路在這個證明中以任意值替身 (網路本身由 `formal/npu_topk` 證明)。

### 結果

| 項目 | 結果 |
|---|---|
| 位元一致 | 4 seed (約 23,000 + 3 × 約 7,400 個指令, 含 TOPK 串流與訓練指令的導向序列) + 18 個 kernel, 0 錯誤 |
| 訓練浮點元件 (v6.3.19) | `fp_fma` 4 × 10 萬筆 (大量消去、指數相距 0..300、平手乘積 + 遠小的 c、FTZ / 溢位邊緣、特殊值) + `fp_small_enc` 4 × 256 個比例 × 88 個值 (格點、中點 ± 1 ulp、次正規、飽和), 對 Fraction 精確參考 0 錯誤; 另與 Python `math.fma` 交叉比對 2 萬筆一致 |
| coverage | line / branch / expr / toggle 100% (唯一豁免: BF16 擴展補上的 16 個低位恆為 0 [C]); covergroup 152 / 152、SVA cover 17 / 17 |
| mutation (v6.3.19) | 117 / 117: 訓練指令 37 (非法 fn ×3、暫存前 / 後半、半 line 判斷、SEED 寫 vd / 不設狀態、FMA 取負 / 加數來源、比較方向 ×2 / DAZ / NaN、LE、SEL、ABS、MIN 的 NaN、MXSC 下限 / NaN、隨機捨入進位 / DAZ / 亂數位元、xorshift、種子混入 K / 0、RNG reset 值 / 時脈、planar 高位元組 / 組距 / 組大小、FP8 比例索引 / 共用比例 / 格式、位元組打包、兩半順序、暫存時脈) + `fp_fma` 12 + `fp_small_enc` 8 (另 4 個等價 mutant 已由簡化 RTL 消除, 理由見腳本) + 以下 61 個 |
| mutation (v6.3.14) | 61 / 61: TOPK 12 (非法編碼 ×2、fn 選擇、索引基底、同值順序、索引表來源 ×2、負數鍵、鍵還原、排序方向、合併) + 單元 39 (解碼 / 非法編碼、ready、ST 寫回、err、part 選擇、SUB、格式選擇、歸約節點、clock gate、BF16 儲存、MX / FP16 解碼、比例、INT32 捨入、max) + 向量引擎 `npu_vec_eng` 10 (命令保持、slot、取指、PC、韌體寫入、完成、err 清除、ready、clock gate、L2 grant) |
| 形式證明 | npu_vec prove / cover PASS (v6.3.19: 檢查器加上訓練指令的解碼、半個 line 的 ST 不寫 L2、SEED 不寫 vd)、npu_vec_eng PASS、npu_topk PASS (v6.3.14; v6.3.19 沒改這個模組); 形式 mutation 13 / 13 (v6.3.19 加 5 個) + 4 / 4 |
| kernel (訓練, v6.3.19) | 見下表的最後 6 列 |

### Kernel (`dv/vec/vec_kernels.py`, D = 1024 個 FP32, 參考: float64 numpy 的數學定義, 輸入為同一組 FP32 值)

RTL 與參考模型位元一致; 拍數為 `+perf` (grant 全給、無空拍) 的實測。PyTorch 不在環境中, 以 numpy float64 作數學參考。

| kernel | 程式 | 誤差 (門檻) | 指令 = 拍數 | 元素 / 拍 |
|---|---|---|---|---|
| softmax (logits σ = 8) | 3 趟: max → exp 與總和 → × 1/總和 | 最大相對誤差 2.0e-6 (1e-5) | 645 | 1.59 |
| LayerNorm (μ = 5, σ = 2) | 2 趟平均 / 置中變異數, rsqrt | 最大誤差 / max\|y\| 1.3e-7 (1e-5) | 906 | 1.13 |
| RMSNorm | 平方和, rsqrt | 1.1e-7 (1e-5) | 520 | 1.97 |
| GELU (tanh 近似) | x · sigmoid(2c(x + 0.044715x³)) (代數恆等) | 最大相對誤差 6.6e-7 (1e-5) | 643 | 1.59 |
| SiLU | x · 1/(1 + e^-x) | 1.4e-7 (1e-5) | 450 | 2.28 |
| INT32 × 比例 → BF16 | 反量化 GEMM 輸出 | 3.8e-3 (BF16 半 ulp 2^-8) | 161 | 6.4 |
| MXFP8 E4M3 / E5M2、MXFP4 E2M1 解碼 | 對 OCP 元素值表 × 2^(X−127) | 0 (精確) | 32 | 8 / 8 / 16 |
| top-16 (logit 量化到 1/8, 大量同值) | 每 16 個: LD + TOPK.I + TOPK.V | 對 numpy 穩定排序 (值降序、同值索引小者在前) 不符 0 個 | 196 | 5.2 |
| ReLU 反向 (x 含 ±0 / 次正規 / ±inf, dY 含 inf / NaN) | CMP.LT + CMP.SEL | 對 numpy `where(x > 0, dy, 0)` 不符 0 個 | 321 | 3.2 |
| SGD + momentum (lr 0.01, μ 0.9) | 兩個 FMA | 最大相對誤差 5.8e-8 (2^-23) | 450 | 2.3 |
| BF16 隨機捨入 → GEMM byte-planar (N = 8) | RAND + SRBF + ST.BF16P | 全部 = 1 + 2^-10: 平均誤差 5.3e-5 (2^-12; RNE 會偏 9.8e-4), 依 GEMM 版面定義解回 0 個格點錯誤 | 226 | 4.5 |
| MXFP8 量化 E4M3 / E5M2 (每 32 個一個比例) | ABS / MAX / RMAX / MXSC / ST.FP8 | 比例 = OCP floor(log2 amax) − emax 全部一致; 反量化誤差 <= 半個 ulp (飽和時 = 超出量) | 288 | 3.6 |
| 交叉熵梯度 (label 77) | softmax + CMP.EQ + SUB | 最大絕對誤差 5.4e-8 (1e-6) | 966 | 1.06 |

softmax 的誤差主要來自 x − max 的 FP32 捨入 (|x − max| 達 60 時 ulp ≈ 4e-6, 經 exp 放大為相對誤差), 是 FP32 本身的限制。

吞吐量受單發射限制 (每拍一個指令, LD / ALU / ST 輪流): 雙發射 (LD / ST 與運算並行) 或把常見組合 (x − m 後 exp、
乘加) 合併成一個指令, 是提升元素 / 拍的方向 (尚未實作)。

### 驗證中的發現

- 第一版解碼器把 MX 比例乘在每個格式的解碼器內: FP16 (比例固定 1) 的比例輸入是常數、各格式的 SP 參數產生恆為真 / 假的
  運算式, coverage 出現大量結構性缺口 → 改為「精確元素解碼 (窄輸出, 不輸出恆為 0 的低位) + 共用的 MX 比例級」,
  各格式的特殊值規則以 generate 分支實作, 結構性豁免從數百項降到 1 項。
- INT32 → FP32 正規化後的最低位恆為 0 (只有 −2^31 會不移位, 其最低位為 0) → 從資料路徑移除。

## 向量引擎與 NPU Subsystem 整合 (`rtl/npu/npu_vec_eng.sv`, `rtl/npu/npu_l2_arb2.sv`)

- **VEC 命令** (`npu_tile_cmd_t.op = 4`, 命令的 opcode 擴為 3 bit): 執行 L2 line `a` 起的 `k` 個指令。程式版面: 一個 64 B line
  放 4 個指令, 第 j 個在 bit [128j +: 77]。k = 0 當 NOP; 保留的 op 5–7 也當 NOP。軟體通常先以 `DMA_LD` 把程式從外部記憶體
  載入 L2, 再下 `VEC` (wt = 1 或範圍不重疊)。程式不可被自己的 ST 改寫 (預取可能已讀走舊內容)。
- **取指**: 兩個 line 的緩衝, 執行一個 line 時預取下一個; 與 npu_vec 共用一個 L2 讀取埠 — 取指只在 npu_vec 沒有讀取請求時
  開始, 一旦發出就保持到 grant (L2 介面規則: 請求與位址保持)。
- **錯誤**: 命令開始時清除 npu_vec 的 err (`err_clr`); 命令完成時若遇過非法指令, `orca_npu_ss.vec_err` 一拍 →
  APB `IRQ_STATUS.VEC_ERR` (黏著, W1C)。
- **共用 host 埠** (`npu_l2_arb2`): DMA 與向量引擎輪流 (兩者都請求時 round-robin; 選中者等待 grant 期間鎖定, 下游的請求 /
  位址 / 資料保持)。
- **低功耗**: 引擎閒置時停止取指 / 控制的時脈; npu_vec 用未閘控的時脈 (只有 err 一個未閘控的 flop, 向量暫存器各有 ICG),
  也讓 npu_vec 的 SVA 以未閘控時脈取樣。

### 整合的驗證

| 項目 | 內容 / 結果 |
|---|---|
| 引擎 (`dv/vec/npu_vec_eng_tb.sv`, `run_vec.sh`) | 4 seed × 60 個命令 (程式長度 1–200, 每個 seed 一個 65,280–65,535 個指令的長命令; 程式位置任意 26 bit, 含跨越 0x3FFFFFF 回繞; 3% 非法指令), 隨機 grant (50–100%), 命令之間偶爾 reset; 結果 (每個命令的 derr、最後的 L2 資料區) 與 `vec_ref.py` 位元一致 |
| 引擎 SVA (`dv/vec/npu_vec_eng_sva.sv`) | 只在閒置時接受命令、done 一次、L2 讀 / 寫請求保持到 grant、時脈關閉時沒有活動; cover: 取指與 LD 競爭、預取、取指等待中 LD 也要讀、指令用完等取指 |
| 引擎形式證明 (`formal/npu_vec_eng`, npu_vec 為契約替身) | 任選序號 i: 第 i 個交給 npu_vec 的指令 = 程式第 i 個字 (從埠記錄取指 grant 的資料); 恰好 n 個後 done; 讀取請求保持 |
| 仲裁器形式證明 (`formal/npu_l2_arb2`) | grant 互斥且只給請求者、下游位址 / 資料屬於拿到 grant 者、下游請求保持、被插隊一次的主端下一次必得 grant |
| NPU Subsystem (`npu_ss_tb`) | 隨機程式中 12% 為「DMA_LD 程式 + VEC」(程式: line 複製 / 填值 / 偶爾非法指令; 參考模型依序執行並計算預期的 vec_err 次數); 導向測試: 兩個 VEC 背靠背 (第二個等引擎忙碌、再等 VEC 完成槽), 4 個完成來源同時待回報 |
| APB 整合 (`orca_npu_ss_apb_tb`) | 只經 APB: DMA_LD 程式 → VEC (LD / 非法 / ST) → DMA_ST 存回, 比對資料與 IRQ_STATUS.VEC_ERR 的設定 / W1C 清除 |

### pyuvm (UVM) 環境 (`dv/uvm/vec/`, `dv/scripts/run_uvm_vec.sh`, v6.3.19)

SV 測試平台之外, npu_vec / npu_vec_eng 另有 pyuvm 環境 (cocotb 2.1 + pyuvm 5.0 + Verilator)。刺激直接呼叫與 SV 測試平台共用的產生器
(`gen_vec_vectors.make`、`vec_kernels.main(sink=...)`、`gen_eng_vectors.make`), 預測器是 `vec_ref.Vec` (逐指令即時預測, 有自己的記憶體副本);
結構 / FSM / covergroup / SVA cover 只靠這套環境就要求 100%。

| 元件 | 內容 |
|---|---|
| VecTest (頂層 `vec_top.sv`) | InsDriver (隨機空拍 / test_en; 剛發射完可連續發射; RESET / ERRCLR 項目)、L2Agent (每拍隨機 grant, 沒有 grant 時讀資料為垃圾)、VecScoreboard (fire 拍比對暫存器寫入 / L2 寫入 / 不存取, 下一拍比對 err)。程式: 4 個隨機 seed (seed 1 含 FP8 / FP4 / 16 bit 碼窮舉) + 16 個 kernel, kernel 再以 perf 模式 (grant 全給、無空拍) 跑一次; 換程式時 L2 內容兩邊一起換, 暫存器檔與 RNG 狀態跨程式保持 |
| VecEngTest (頂層 `vec_eng_top.sv`) | 命令 driver (30% 在上一個命令的 done 拍就提出、命令間偶爾 reset)、done 監看 (只在命令執行中、每命令一次)、derr 與最後資料區比對; grant 機率 50 / 70 / 90 / 100% 與 perf |
| 隨機上電 | 兩個頂層各 2 次 `+verilator+rand+reset+2` |
| 注意 | 時脈在 SV 頂層產生, `.vlt` 只公開頂層 (cocotb 預設的 `--public-flat-rw` 會讓 ICG 衍生時脈與 clk 上的正反器競爭) |

驗證整合時發現: (1) 預取請求在沒拿到 grant 時, 若下一拍 npu_vec 也要讀, 原本會撤回請求 (違反 L2 介面的保持規則) →
加上 f_pend 鎖定; (2) npu_vec 的 SVA 以引擎的閘控時脈取樣時, 時脈關閉期間的 reset 造成 `a_err_stk` 誤報 → npu_vec 改用
未閘控時脈; (3) 引擎 SVA 原本假設命令保持到接受, 但 orca_npu_ss 在 VEC 完成槽被佔用時會撤回 `g_vec` (合法) → 移除該假設;
(4) 仲裁器的形式檢查與環境假設在 orca_npu_ss 的證明中也被編入 (子模組的假設約束了上層) → 改以 `FORMAL_TOP_<block>`
只在自己是證明頂層時編入。
