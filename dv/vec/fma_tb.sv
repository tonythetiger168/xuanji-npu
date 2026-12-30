// SPDX-License-Identifier: Apache-2.0
//=============================================================================
// fp_fma / fp_small_enc 單元 TB: 讀入 gen_fma_vectors.py 的向量 (期望值來自 vec_ref.py) 並逐筆比對。
// plusargs: +vec=<base> (讀 <base>.fma / <base>.enc)
//=============================================================================
module fma_tb;
  logic [31:0] a, b, c, y, x;
  logic        np, nc;
  logic [7:0]  sc, y4, y5;
  fp_fma u_fma (.a(a), .b(b), .c(c), .np(np), .nc(nc), .y(y));
  fp_small_enc #(.E(4), .M(3), .BIAS(7),  .KMAX(8),  .MAXC(7'h7E), .NANC(8'h7F)) u_e4 (.x(x), .scale(sc), .y(y4));
  fp_small_enc #(.E(5), .M(2), .BIAS(15), .KMAX(15), .MAXC(7'h7B), .NANC(8'h7E)) u_e5 (.x(x), .scale(sc), .y(y5));
  // ---- 功能 coverage (每筆向量後 sample) ----
  // fp_fma 結果類別: NaN (輸入 / inf×0 / inf−inf)、inf (來源)、精確 0、FTZ、溢位、正規; 正規時: 加 / 減、大量消去 (MSB 降 >= 24 位)、
  //   捨入進位、平手 (g 且無 sticky)、有一項掉出視窗 (sticky 併入)
  wire f_nan  = u_fma.nan_in || u_fma.nan_p || (u_fma.inf_p && u_fma.ic && u_fma.sp != u_fma.sc);
  wire f_inf  = !f_nan && (u_fma.inf_p || u_fma.ic);
  wire f_fin  = !f_nan && !f_inf;
  wire f_zero = f_fin && u_fma.mag == '0;
  wire f_ftz  = f_fin && !f_zero && u_fma.lo;
  wire f_ovf  = f_fin && !f_zero && !u_fma.lo && u_fma.be >= 10'd255;
  wire f_norm = f_fin && !f_zero && !f_ftz && !f_ovf;
  covergroup cg_fma;
    cp_cls: coverpoint {f_nan, f_inf, f_zero, f_ftz, f_ovf, f_norm} {
      bins nan = {6'b100000}; bins inf = {6'b010000}; bins zero = {6'b001000}; bins ftz = {6'b000100}; bins ovf = {6'b000010};
      bins norm = {6'b000001};
    }
    cp_norm: coverpoint {u_fma.sub, u_fma.m < 7'd54, u_fma.mr[24], u_fma.g && !u_fma.st} iff (f_norm) {
      wildcard bins add = {4'b0???}; wildcard bins sub = {4'b1???}; wildcard bins cancel = {4'b11??};
      wildcard bins carry = {4'b??1?}; wildcard bins tie = {4'b???1};
    }
    cp_zero: coverpoint {u_fma.zp, u_fma.zc} iff (f_zero) { bins both = {2'b11}; bins cancel = {2'b00}; }
    cp_neg:  coverpoint {np, nc} { bins n[] = {[0:3]}; }
  endgroup
  // fp_small_enc (兩種格式): NaN、inf → 飽和、0 (DAZ)、直接飽和 (指數過大); 有限時: 正規 / 次正規 / 下溢成 0、捨入進位到下一個指數
  //   (含次正規 → 最小正規)、捨入後超過最大值、平手
  covergroup cg_enc with function sample(int fmt, logic [7:0] scale, logic [31:0] xx, logic sat, logic nrm,
                                         logic [4:0] rq, logic [7:0] code, logic gg, logic stt, int mm, int maxc);
    cp_fmt: coverpoint fmt { bins f[] = {0, 1}; }
    cp_cls: coverpoint {scale == 8'hFF || (xx[30:23] == 8'hFF && xx[22:0] != '0), xx[30:23] == 8'hFF, xx[30:23] == '0, sat} {
      wildcard bins nan = {4'b1???}; wildcard bins inf = {4'b01??}; wildcard bins zero = {4'b001?}; bins ovf = {4'b0001};
      bins fin = {4'b0000};
    }
    cp_fin: coverpoint {nrm, rq == '0, (nrm && rq == 5'(2 << mm)) || (!nrm && rq == 5'(1 << mm)), code > 8'(maxc), gg && !stt}
              iff (scale != 8'hFF && xx[30:23] != 8'hFF && xx[30:23] != '0 && !sat) {
      wildcard bins norm = {5'b1????}; wildcard bins subn = {5'b00???}; wildcard bins under = {5'b01???};
      wildcard bins carry = {5'b??1??}; wildcard bins satr = {5'b???1?}; wildcard bins tie = {5'b????1};
    }
    x_fc: cross cp_fmt, cp_cls;
    x_ff: cross cp_fmt, cp_fin;
  endgroup
  cg_fma u_cgf = new;
  cg_enc u_cge = new;
  string base;
  int n_err = 0, n_fma = 0, n_enc = 0;
  initial begin
    int fd, inp, inc;
    logic [31:0] e;
    logic [7:0] e4, e5;
    if (!$value$plusargs("vec=%s", base)) $fatal(1, "need +vec=");
    fd = $fopen({base, ".fma"}, "r");
    while ($fscanf(fd, "%h %h %h %d %d %h\n", a, b, c, inp, inc, e) == 6) begin
      np = inp[0]; nc = inc[0];
      #1;
      n_fma++;
      u_cgf.sample();
      if (y !== e) begin
        n_err++; if (n_err < 20) $display("MISMATCH fma a=%h b=%h c=%h np=%0d nc=%0d got %h exp %h", a, b, c, np, nc, y, e);
      end
    end
    $fclose(fd);
    fd = $fopen({base, ".enc"}, "r");
    while ($fscanf(fd, "%h %h %h %h\n", x, sc, e4, e5) == 4) begin
      #1;
      n_enc++;
      u_cge.sample(0, sc, x, u_e4.sat, u_e4.nrm, u_e4.rq, u_e4.code, u_e4.g, u_e4.st, 3, 'h7E);
      u_cge.sample(1, sc, x, u_e5.sat, u_e5.nrm, u_e5.rq, u_e5.code, u_e5.g, u_e5.st, 2, 'h7B);
      if (y4 !== e4 || y5 !== e5) begin
        n_err++; if (n_err < 20) $display("MISMATCH enc x=%h scale=%h got %h/%h exp %h/%h", x, sc, y4, y5, e4, e5);
      end
    end
    $fclose(fd);
    $display("FMA: fma=%0d enc=%0d errors=%0d", n_fma, n_enc, n_err);
    if (n_err == 0 && n_fma > 0 && n_enc > 0) $display("TB PASS"); else $display("TB FAIL");
    $finish;
  end
endmodule
