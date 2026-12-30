// SPDX-License-Identifier: Apache-2.0
// v6.3.19 GEMM 輸出格式 (BF16 / FP8) 的參考函式 (npu_gemm_cu_tb / npu_core_tb / npu_ss_tb 共用)。
//   BF16: RNE, DAZ, NaN → 0x7FC0 (與 fp_narrow 同語意, 依定義直接寫)。
//   FP8: q = x ÷ 2^(sc − 127) 以實數 (double) 與每個碼的值比較找最近的碼 (平手取偶數碼), q >= 最大值 → 最大值 (含 inf);
//        NaN 或 sc = 0xFF → NaN 碼; 輸入 DAZ。q 的尾數 24 bit、指數 −277..231, 碼的值與中點都在 double 內精確。
`ifndef NPU_OF_REF_SVH
`define NPU_OF_REF_SVH
function automatic logic [15:0] ofr_bf16(logic [31:0] x);
  if (x[30:23] == 8'hFF && x[22:0] != '0) return 16'h7FC0;
  if (x[30:23] == 8'hFF) return {x[31], 8'hFF, 7'd0};
  if (x[30:23] == 8'h00) return {x[31], 15'd0};
  return {x[31], x[30:16] + 15'(x[15] && (x[14:0] != '0 || x[16]))};
endfunction
function automatic real ofr_pow2(int n);                                   // 2^n (精確)
  real r = 1.0;
  for (int i = 0; i < n; i++) r = r * 2.0;
  for (int i = 0; i > n; i--) r = r / 2.0;
  return r;
endfunction
function automatic real ofr_f8val(int c, bit e5);                          // 非負碼的值
  int m = e5 ? 2 : 3, bias = e5 ? 15 : 7;
  int ef = c >> m, mf = c & ((1 << m) - 1);
  if (ef == 0) return mf * ofr_pow2(1 - bias - m);
  return ((1 << m) + mf) * ofr_pow2(ef - bias - m);
endfunction
// cls: 0 = 一般 (含 0), 1 = 飽和, 2 = NaN, 3 = 次正規 (非 0)
function automatic logic [7:0] ofr_f8(logic [31:0] x, logic [7:0] sc, bit e5, output int cls);
  int maxc = e5 ? 8'h7B : 8'h7E;
  real q, lo, hi;
  int c, mant;
  cls = 0;
  if (sc == 8'hFF || (x[30:23] == 8'hFF && x[22:0] != '0)) begin cls = 2; return e5 ? 8'h7E : 8'h7F; end
  if (x[30:23] == 8'hFF) begin cls = 1; return {x[31], 7'(maxc)}; end
  if (x[30:23] == 8'h00) return {x[31], 7'd0};
  mant = int'({1'b1, x[22:0]});
  q = mant * ofr_pow2(int'(x[30:23]) - int'(sc) - 23);
  if (q >= ofr_f8val(maxc, e5)) begin cls = 1; return {x[31], 7'(maxc)}; end
  c = 0;
  while (c < maxc && ofr_f8val(c + 1, e5) <= q) c++;
  lo = q - ofr_f8val(c, e5); hi = ofr_f8val(c + 1, e5) - q;
  if (hi < lo || (hi == lo && c % 2 == 1)) c++;
  if (c != 0 && c < (e5 ? 4 : 8)) cls = 3;
  return {x[31], 7'(c)};
endfunction
// 輸出影像中元素 (i, j) 的位元組位置: ot = 1 (A 版面) 時 (r, c) = (j, i), 否則 (i, j);
//   BF16: 低 2rN + c、高 2rN + N + c; FP8: rN + c
function automatic int ofr_pos(int n, int i, int j, bit ot, bit hi, bit bf);
  int r = ot ? j : i, c = ot ? i : j;
  return bf ? r * 2 * n + (hi ? n : 0) + c : r * n + c;
endfunction
`endif
