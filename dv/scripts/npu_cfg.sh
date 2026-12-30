# 建置一律 --output-groups 64: Verilator 預設把產生的 C++ 併成「建置 job 數」個編譯單元, Max (538 MB C++) 時每個單元
# 數十 GB 記憶體 (本機 15 GB 與 CI runner 都被 OOM 終止); 64 組時 -j 4 峰值約 9.4 GB
# NPU 產品組態 (與 rtl/npu/npu_products.sv 一致): source 後呼叫 npu_cfg <name> 設定 N NCU NB DEPTH MIN_UTIL
# TILE_OUT: NPU Subsystem DMA 在途上限 (外部讀取延遲 L 時吞吐量 = min(1, TILE_OUT / (L + 3)) line/拍)
# MIN_UTIL: 效能回歸門檻 (大 K 的 MAC 利用率 %, 低於即失敗); 量測值見 docs/npu.md
# NDC / NXP: NPU Subsystem 的 DMA 通道數 / 外部記憶體埠數 (v6.3.17; 預設 2 / 1 = 共用外部埠)
npu_cfg() {
  # 名稱 = NPU-<T數> (1 GHz 峰值 INT8); 參數是每顆 die 的 NPU, DIES 只供 SoC 端參考 (見 rtl/npu/npu_products.sv)
  DIES=1; NDC=2; NXP=1
  case "$1" in
    npu0)    N=4;  NCU=1;  NB=2;  DEPTH=512;  MIN_UTIL=95; TILE_OUT=32 ;;              # CI 小組態 (原 X1-Nano)
    npu1)    N=8;  NCU=8;  NB=8;  DEPTH=1024; MIN_UTIL=95; TILE_OUT=64 ;;              # Kestrel
    npu4)    N=16; NCU=8;  NB=16; DEPTH=1024; MIN_UTIL=95; TILE_OUT=128 ;;             # Falcon (原 X1-Pro)
    npu8)    N=16; NCU=16; NB=16; DEPTH=1024; MIN_UTIL=90; TILE_OUT=128 ;;             # Hawk
    npu12)   N=16; NCU=24; NB=16; DEPTH=1024; MIN_UTIL=85; TILE_OUT=128 ;;             # Phoenix-E
    npu16)   N=32; NCU=8;  NB=32; DEPTH=1024; MIN_UTIL=78; TILE_OUT=128 ;;             # Phoenix
    npu32)   N=32; NCU=16; NB=32; DEPTH=1024; MIN_UTIL=78; TILE_OUT=128 ;;             # Phoenix+ (單 die)
    npu200)  N=32; NCU=48; NB=32; DEPTH=1024; MIN_UTIL=70; TILE_OUT=128; DIES=2 ;;     # Roc-E (共用運算 die, 啟用 48 CU)
    npu256)  N=32; NCU=61; NB=32; DEPTH=1024; MIN_UTIL=70; TILE_OUT=128; DIES=2 ;;     # Roc-C
    npu512)  N=32; NCU=61; NB=32; DEPTH=1024; MIN_UTIL=70; TILE_OUT=128; DIES=4 ;;     # Roc-D
    npu825)  N=32; NCU=51; NB=32; DEPTH=1024; MIN_UTIL=70; TILE_OUT=128; DIES=8 ;;     # Roc
    npu2000) N=32; NCU=61; NB=32; DEPTH=1024; MIN_UTIL=70; TILE_OUT=128; DIES=16 ;;    # Garuda
    npu1mp)  N=8;  NCU=8;  NB=8;  DEPTH=1024; MIN_UTIL=95; TILE_OUT=64; NDC=4; NXP=4 ;; # NPU-1 + 外部埠加寬 (每個 DMA 通道一組埠; 只用於 NPU Subsystem 回歸)
    *) echo "unknown NPU config '$1' (npu0 npu1 npu4 npu8 npu12 npu16 npu32 npu200 npu256 npu512 npu825 npu2000 npu1mp)" >&2; return 1 ;;
  esac
}
