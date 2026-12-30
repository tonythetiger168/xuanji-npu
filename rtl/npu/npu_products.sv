// SPDX-License-Identifier: Apache-2.0
// Xuanji NPU 產品組態: NPU-<T數> (峰值 INT8 TOPS, 時脈統一假設 1 GHz, 尚未合成 / 時序收斂)
`include "npu_pkg.sv"
// 全部產品 = 同一份 npu_core RTL 的不同參數 (見 docs/npu.md)。
//   每顆 die 峰值 INT8 = N² × NCU MAC/拍 × 2 op × 1 GHz; 產品峰值 = 每 die × dies。
//   dies > 1 的產品需要 SoC 端的多 die 分派 (xuanji-core rtl/soc), 本 repo 只描述每顆 die 的 NPU。
//   NCU 上限 61: orca_npu_ss 的命令 ID 為 8 bit, 在途上限 OC_MAX = 4·NCU + NDC + 8 須 <= 255 (NDC = 2 時)。
//
//   名稱       取代 (舊 ORCA 代號)            N   NCU  NB  dies  每 die TOPS  產品 TOPS
//   NPU-0      (X1-Nano, CI 小組態)           4    1    2    1      0.03        0.03
//   NPU-1      Kestrel v5.0 (取代 X1)         8    8    8    1      1.0         1.0
//   NPU-4      Falcon v5.1  (= 舊 X1-Pro)    16    8   16    1      4.1         4.1
//   NPU-8      Hawk v5.2                     16   16   16    1      8.2         8.2
//   NPU-12     Phoenix-E v6.1                16   24   16    1     12.3        12.3
//   NPU-16     Phoenix v6.0                  32    8   32    1     16.4        16.4
//   NPU-32     Phoenix+ v6.2 (單 die)         32   16   32    1     32.8        32.8
//   NPU-200    Roc-E v7.1                    32   48   32    2     98.3       196.6
//   NPU-256    Roc-C v7.0c                   32   61   32    2    124.9       249.8
//   NPU-512    Roc-D v7.0d                   32   61   32    4    124.9       499.7
//   NPU-825    Roc v7.0                      32   51   32    8    104.4       835.6
//   NPU-2000   Garuda v7.2                   32   61   32   16    124.9      1998.8
//
//   多 die 產品 (NPU-200 起) 共用同一顆運算 die: N=32、實體 61 個 CU (DIE_NCU), 依啟用的 CU 數分級
//   (上表 NCU = 每顆 die 啟用的 CU 數)。NPU-256 / NPU-512 在 1 GHz 下略低於名稱 (249.8 / 499.7 TOPS), 是否提高時脈或改名待定。
package npu_products_pkg;
  localparam int unsigned DIE_NCU = 61;   // 多 die 產品共用運算 die 的實體 CU 數
  typedef struct packed { int unsigned n, ncu, nb, depth, dies, tile_out; } npu_cfg_t;
  localparam npu_cfg_t NPU_0    = '{n: 4,  ncu: 1,  nb: 2,  depth: 512,  dies: 1,  tile_out: 32};   // L2 64 KiB
  localparam npu_cfg_t NPU_1    = '{n: 8,  ncu: 8,  nb: 8,  depth: 1024, dies: 1,  tile_out: 64};   // L2 512 KiB
  localparam npu_cfg_t NPU_4    = '{n: 16, ncu: 8,  nb: 16, depth: 1024, dies: 1,  tile_out: 128};  // L2 1 MiB
  localparam npu_cfg_t NPU_8    = '{n: 16, ncu: 16, nb: 16, depth: 1024, dies: 1,  tile_out: 128};
  localparam npu_cfg_t NPU_12   = '{n: 16, ncu: 24, nb: 16, depth: 1024, dies: 1,  tile_out: 128};
  localparam npu_cfg_t NPU_16   = '{n: 32, ncu: 8,  nb: 32, depth: 1024, dies: 1,  tile_out: 128};  // L2 2 MiB
  localparam npu_cfg_t NPU_32   = '{n: 32, ncu: 16, nb: 32, depth: 1024, dies: 1,  tile_out: 128};
  localparam npu_cfg_t NPU_200  = '{n: 32, ncu: 48, nb: 32, depth: 1024, dies: 2,  tile_out: 128};
  localparam npu_cfg_t NPU_256  = '{n: 32, ncu: 61, nb: 32, depth: 1024, dies: 2,  tile_out: 128};
  localparam npu_cfg_t NPU_512  = '{n: 32, ncu: 61, nb: 32, depth: 1024, dies: 4,  tile_out: 128};
  localparam npu_cfg_t NPU_825  = '{n: 32, ncu: 51, nb: 32, depth: 1024, dies: 8,  tile_out: 128};
  localparam npu_cfg_t NPU_2000 = '{n: 32, ncu: 61, nb: 32, depth: 1024, dies: 16, tile_out: 128};
  // NPU Subsystem DMA 在途上限 tile_out (orca_npu_ss 的 OUT): 外部讀取延遲 L 拍時 DMA 吞吐量 = min(1, OUT / (L + 3)) line/拍。
  // FIFO = OUT × 64 B, 合成時應對應到 SRAM。
endpackage
