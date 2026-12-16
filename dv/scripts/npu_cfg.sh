# 建置一律 --output-groups 64: Verilator 預設把產生的 C++ 併成「建置 job 數」個編譯單元, Max (538 MB C++) 時每個單元
# 數十 GB 記憶體 (本機 15 GB 與 CI runner 都被 OOM 終止); 64 組時 -j 4 峰值約 9.4 GB
# NPU 產品組態 (與 rtl/npu/npu_products.sv 一致): source 後呼叫 npu_cfg <name> 設定 N NCU NB DEPTH MIN_UTIL
# TILE_OUT: NPU Subsystem DMA 在途上限 (外部讀取延遲 L 時吞吐量 = min(1, TILE_OUT / (L + 3)) line/拍)
# MIN_UTIL: 效能回歸門檻 (大 K 的 MAC 利用率 %, 低於即失敗); 量測值見 docs/npu.md
# NDC / NXP: NPU Subsystem 的 DMA 通道數 / 外部記憶體埠數 (v6.3.17; 預設 2 / 1 = 共用外部埠)
npu_cfg() {
  NDC=2; NXP=1
  case "$1" in
    nano) N=4;  NCU=1; NB=2;  DEPTH=512;  MIN_UTIL=95; TILE_OUT=32 ;;
    x1)   N=8;  NCU=4; NB=4;  DEPTH=1024; MIN_UTIL=95; TILE_OUT=64 ;;
    pro)  N=16; NCU=8; NB=16; DEPTH=1024; MIN_UTIL=95; TILE_OUT=128 ;;
    max)  N=32; NCU=24; NB=32; DEPTH=1024; MIN_UTIL=78; TILE_OUT=128 ;;   # K 上限 958 (24 個命令同時放進 2 MiB L2)
    x1mp) N=8;  NCU=4; NB=4;  DEPTH=1024; MIN_UTIL=95; TILE_OUT=64; NDC=4; NXP=4 ;;   # X1 + 外部埠加寬 (每個 DMA 通道一組埠; 只用於 NPU Subsystem 回歸)
    *) echo "unknown NPU config '$1' (nano / x1 / pro / max / x1mp)" >&2; return 1 ;;
  esac
}
