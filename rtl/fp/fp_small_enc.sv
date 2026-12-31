// SPDX-License-Identifier: Apache-2.0
// Xuanji 共用浮點函式庫 - FP32 → 8 bit 小格式編碼 (組合式, v6.3.19): y = 編碼(x × 2^(127 − scale)), MX 量化用。
//   scale = E8M0 共用比例 (值 2^(scale − 127)); 元素 = x 除以比例後以 RNE 捨入到 E / M 格式 (含次正規數)。
//   飽和 (同 PTX cvt.satfinite): 超過最大有限值 (含 ±inf) → ±最大值; NaN 或 scale = 0xFF → NANC; 輸入 DAZ (→ ±0)。
//   E4M3: E = 4, M = 3, BIAS = 7, KMAX = 8 (最大 448 = S.1111.110), NANC = 0x7F
//   E5M2: E = 5, M = 2, BIAS = 15, KMAX = 15 (最大 57344 = S.11110.11), NANC = 0x7E
module fp_small_enc #(
  parameter int E = 4,
  parameter int M = 3,
  parameter int BIAS = 7,
  parameter int KMAX = 8,                    // 最大有限值的無偏指數
  parameter logic [6:0] MAXC = 7'h7E,        // 最大有限值的碼 (不含符號)
  parameter logic [7:0] NANC = 8'h7F
)(
  input  logic [31:0] x,
  input  logic [7:0]  scale,
  output logic [7:0]  y
);
  logic        s;
  logic [7:0]  e;
  logic [22:0] f;
  assign {s, e, f} = x;
  // k + 512 = 除以比例後的無偏指數 (+512 避免有號運算)
  wire [9:0] kk = 10'(e) + 10'd512 - 10'(scale);
  localparam logic [9:0] KMIN = 10'(512 + 1 - BIAS);           // 最小正規數的指數 + 512
  wire       sat  = kk > 10'(512 + KMAX);
  wire       nrm  = kk >= KMIN;
  wire [9:0] dsh  = KMIN - kk;                                  // 次正規: 多右移的位數
  wire [5:0] sh   = nrm ? 6'd0 : (dsh > 10'd40) ? 6'd40 : 6'(dsh); // 移 40 位時尾數全部在 guard 之下 (結果 0)
  // {1, f} 的高 M + 1 位是正規時的尾數 (含隱藏的 1), 其餘 23 − M 位與補上的 32 個 0 用來算 guard / sticky
  wire [55:0] t   = {1'b1, f, 32'd0} >> sh;
  wire [M:0]  q   = t[55 -: M + 1];
  wire        g   = t[55 - M - 1];
  wire        st  = t[55 - M - 2:0] != '0;
  wire [M+1:0] rq = (M+2)'(q) + (M+2)'(g && (st || q[0]));      // 次正規時 <= 2^M; 正規時含隱藏的 1 (<= 2^(M+1))
  // 碼 = (指數欄 − 1) << M + 含隱藏 1 的尾數 (次正規: 0 + 尾數; 捨入進位自然進到指數欄)。
  //   未飽和時指數欄 − 1 <= KMAX + BIAS − 1, 碼 <= ((KMAX + BIAS − 1) << M) + 2^(M+1) (E4M3 128 / E5M2 124)
  localparam int BW = $clog2(KMAX + BIAS);
  localparam int CW = $clog2(((KMAX + BIAS - 1) << M) + (2 << M) + 1);
  wire [BW-1:0] base = nrm ? BW'(kk - KMIN) : '0;
  wire [CW-1:0] code = (CW'(base) << M) + CW'(rq);

  always_comb begin
    if (scale == 8'hFF || (e == 8'hFF && f != '0)) y = NANC;
    else if (e == 8'hFF || (e != '0 && sat))       y = {s, MAXC};
    else if (e == '0)                              y = {s, 7'd0};
    else if (code > CW'(MAXC))                     y = {s, MAXC};
    else                                           y = {s, code[6:0]};
  end
endmodule : fp_small_enc
