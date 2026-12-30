// SPDX-License-Identifier: Apache-2.0
// Xuanji 共用浮點函式庫 - FP32 融合乘加 (組合式, v6.3.19): y = (±a × b) ± c, 只捨入一次 (RNE)。
//   語意與 fp_add / fp_mul 相同 (docs/npu_vec.md「FMA」): DAZ (指數 0 的輸入當 ±0)、結果 FTZ (捨入後指數 < 1 → ±0, 保留符號)、
//   溢位 → ±inf; 任一 NaN、inf × 0、inf − inf → 標準 qNaN 0x7FC00000。
//   精確結果為 0 時: 乘積與 c 都是 0 且同為負 → −0, 其他 → +0 (RNE 的 x + (−x) = +0)。
//   np = 1: 乘積取負; nc = 1: c 取負。
// 做法: 48 bit 精確乘積與 24 bit 的 c 對齊到 80 bit 的視窗 (視窗最高位 = 兩者較高的 MSB + 1), 掉出視窗的位元
//   併成 sticky 放在視窗最低位 (只在兩者相距 > 32 bit 時發生, 此時相減最多消去 1 bit, 捨入位置遠高於視窗最低位)。
//   兩項的 MSB 最高在位元 W − 2, 相加的進位在 W − 1, 所以 W bit 不會溢位。
module fp_fma (
  input  logic [31:0] a, b, c,
  input  logic        np, nc,
  output logic [31:0] y
);
  localparam int W = 80;
  logic        sa, sb, sc0;
  logic [7:0]  ea, eb, ec;
  logic [22:0] fa, fb, fc;
  assign {sa, ea, fa} = a;
  assign {sb, eb, fb} = b;
  assign {sc0, ec, fc} = c;
  wire sp = sa ^ sb ^ np;
  wire sc = sc0 ^ nc;
  wire za = ea == '0, zb = eb == '0, zc = ec == '0;                 // DAZ
  wire ia = ea == 8'hFF, ib = eb == 8'hFF, ic = ec == 8'hFF;
  wire nan_in = (ia && fa != '0) || (ib && fb != '0) || (ic && fc != '0);
  wire inf_p  = (ia || ib) && !(za || zb);                         // 乘積為 inf (NaN 另判)
  wire nan_p  = (ia && zb) || (ib && za);                          // inf × 0
  wire zp = za || zb;                                              // 乘積為 0 (有限)

  wire [47:0] P  = {1'b1, fa} * {1'b1, fb};                          // 乘積有效位數 (值 = P × 2^(ea + eb − 300))
  // 指數以 2^-329 為單位 (偏移 329 讓所有量為非負且 L 的最小值 = 0): 乘積的 LSB = ea + eb + 29 (31..537),
  //   MSB 位置 + 1 = lp + 48; c (有效位數 {1, fc}, 值 × 2^(ec − 150)) 的 LSB = ec + 179 (180..433), MSB 位置 + 1 = lc + 24
  wire [9:0]  lp = 10'(ea) + 10'(eb) + 10'd29;
  wire [8:0]  lc = 9'(ec) + 9'd179;
  wire [9:0]  tp = lp + 10'd48;
  wire [8:0]  tc = lc + 9'd24;
  // 視窗: 位元 W − 1 的權重 = T = 兩項中較高的 MSB 位置 + 1 (只看非 0 的項), 最低位 L = T − (W − 1) (0..506)
  wire [9:0]  T = (zp || (!zc && 10'(tc) > tp)) ? 10'(tc) : tp;
  wire [8:0]  L = 9'(T - 10'(W - 1));

  // 對齊: e − L (<= W − 1 − 寬度); e < L 時右移, 掉出的位元併成 sticky
  function automatic logic [W-1:0] align(input logic [47:0] x, input logic [9:0] e, input logic [8:0] l);
    logic [W+47:0] t;
    logic [9:0]    r;
    if (e >= 10'(l)) begin
      align = W'(x) << (e - 10'(l));
    end else begin
      r = 10'(l) - e;
      if (r > 10'd48) begin
        align = {{(W-1){1'b0}}, x != '0};
      end else begin
        t = {W'(x), 48'd0} >> r;                                      // 視窗 = t[W+47:48] = x >> r, 掉出的在 t[47:0]
        align = t[W+47:48] | W'(t[47:0] != '0);
      end
    end
  endfunction
  wire [W-1:0] pw = zp ? '0 : align(P, lp, L);
  wire [W-1:0] cw = zc ? '0 : align({24'd0, 1'b1, fc}, 10'(lc), L);

  // 相加 (大小 + 符號)
  wire          sub = sp != sc;
  wire          p_ge = pw >= cw;
  wire [W-1:0]  mag = !sub ? pw + cw : p_ge ? pw - cw : cw - pw;
  wire          rs  = !sub ? sp : p_ge ? sp : sc;

  // 正規化: MSB 位置 m (mag 的位元 m 為 1), 值 = mag × 2^(L − 329)
  logic [6:0] m;
  always_comb begin
    m = '0;
    for (int i = 0; i < W; i++) if (mag[i]) m = 7'(i);
  end
  // MSB 移到位元 W − 1; 移出後的位元 0 只在 m = W − 1 (相加進位到最高位) 且 mag[0] = 1 時為 1, 但進位只發生在兩項的 MSB
  //   都在 W − 2 附近時, 那時兩項都不會延伸到視窗最低位 (乘積 48 bit、c 24 bit) → 位元 0 恆為 0, 不保留
  function automatic logic [W-1:1] norm(input logic [W-1:0] x, input logic [6:0] mm);
    logic [W-1:0] t;
    t = x << (7'(W - 1) - mm);
    return t[W-1:1];
  endfunction
  wire [W-1:1] nm  = norm(mag, m);
  wire [23:0]  m24 = nm[W-1 -: 24];
  wire         g   = nm[W-25];
  wire         st  = nm[W-26:1] != '0;
  wire [24:0]  mr  = {1'b0, m24} + 25'(g && (st || m24[0]));
  // 偏移指數 = (L − 329 + m) + 127 + 進位 = L + m − 202 + 進位 (L + m <= 585)
  wire [9:0]   be  = 10'(L) + 10'(m) + 10'(mr[24]) - 10'd202;          // 只在 !lo 時有意義
  wire         lo  = (10'(L) + 10'(m) + 10'(mr[24])) < 10'd203;         // 偏移指數 < 1 → FTZ
  wire [22:0]  fr  = mr[22:0];                                         // 進位時 mr = 2^24, 尾數 0

  always_comb begin
    if (nan_in || nan_p || (inf_p && ic && sp != sc)) y = 32'h7FC0_0000;
    else if (inf_p)                                 y = {sp, 8'hFF, 23'd0};
    else if (ic)                                    y = {sc, 8'hFF, 23'd0};
    else if (mag == '0)                             y = {sp && sc, 31'd0};      // 同號的非 0 項不會消去成 0
    else if (lo)                                    y = {rs, 31'd0};
    else if (be >= 10'd255)                         y = {rs, 8'hFF, 23'd0};
    else                                            y = {rs, be[7:0], fr};
  end
endmodule : fp_fma
