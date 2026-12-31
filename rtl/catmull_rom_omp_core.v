// Synthesizable Verilog-2001 RTL Core for `ephys-ops` Stage 2 Zero-LUT ASIC Mode
// (`asic_on_the_fly`: 4-tap Q1.14 Catmull-Rom Cubic Spline + int16xint16->int40 OMP MAC)
//
// Arithmetic contract (matches `scripts/verify_asic_rtl.py` bit-for-bit):
//   - Template taps p0..p3: signed int16 (1 LSB = configurable scale, e.g. 0.0625 uV/LSB)
//   - Fractional drift u in [0, 1): unsigned Q0.14 (`u_q14` in 0..16383)
//   - Catmull-Rom basis weights c0..c3: signed Q2.14 (sum(c_k) == 16384 = 1.0):
//       c0 = (-u + 2u^2 - u^3) / 2
//       c1 = ( 2 - 5u^2 + 3u^3) / 2
//       c2 = ( u + 4u^2 - 3u^3) / 2
//       c3 = (-u^2 + u^3) / 2
//   - Interpolated template sample `w_interp`: signed int16 = round_shift_right(sum(c_k * p_k), 14)
//   - OMP dot-product accumulator: signed int40 += resid_i16 * w_interp_i16
//   - Template energy accumulator: signed int40 += w_interp_i16 * w_interp_i16
//
// Zero dynamic memory, zero LUT for shifted templates (only 4-tap coefficient gen + sparse int16 SRAM).
`timescale 1ns/1ps

module catmull_rom_omp_core (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        valid_in,
    input  wire        acc_clear,
    input  wire [13:0] u_q14,      // fractional channel offset u in [0, 1) scaled by 2^14
    input  wire signed [15:0] p0,  // sparse int16 template taps at ch-1, ch, ch+1, ch+2
    input  wire signed [15:0] p1,
    input  wire signed [15:0] p2,
    input  wire signed [15:0] p3,
    input  wire signed [15:0] resid_s, // residual voltage sample (int16)
    output reg         valid_out,
    output reg  signed [15:0] w_interp,
    output reg  signed [39:0] dot_acc,
    output reg  signed [39:0] en_acc
);
    // Stage 1: Compute u^2 and u^3 in Q0.14 (exact fixed-point rounding)
    wire [27:0] u2_full = u_q14 * u_q14;                      // Q0.28
    wire [14:0] u2_q14  = (u2_full + 28'd8192) >> 14;         // Q0.14 (max 16384)
    wire [28:0] u3_full = u2_q14 * u_q14;                     // Q0.28
    wire [14:0] u3_q14  = (u3_full + 28'd8192) >> 14;         // Q0.14 (max 16384)

    // Pipeline Stage 1 registers
    reg               s1_valid, s1_clear;
    reg  signed [15:0] s1_p0, s1_p1, s1_p2, s1_p3, s1_resid;
    reg  signed [16:0] s1_c0, s1_c1, s1_c2, s1_c3;

    // Exact signed Q2.14 Catmull-Rom basis weights
    wire signed [17:0] u_s  = {4'b0, u_q14};
    wire signed [17:0] u2_s = {3'b0, u2_q14};
    wire signed [17:0] u3_s = {3'b0, u3_q14};

    wire signed [19:0] c0_x2 = -u_s + (u2_s <<< 1) - u3_s;
    wire signed [19:0] c1_x2 = 20'sd32768 - (u2_s * 20'sd5) + (u3_s * 20'sd3);
    wire signed [19:0] c2_x2 = u_s + (u2_s <<< 2) - (u3_s * 20'sd3);
    wire signed [19:0] c3_x2 = -u2_s + u3_s;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid <= 1'b0;
            s1_clear <= 1'b0;
            s1_p0 <= 16'sd0; s1_p1 <= 16'sd0; s1_p2 <= 16'sd0; s1_p3 <= 16'sd0;
            s1_resid <= 16'sd0;
            s1_c0 <= 17'sd0; s1_c1 <= 17'sd0; s1_c2 <= 17'sd0; s1_c3 <= 17'sd0;
        end else begin
            s1_valid <= valid_in;
            s1_clear <= acc_clear;
            s1_p0 <= p0; s1_p1 <= p1; s1_p2 <= p2; s1_p3 <= p3;
            s1_resid <= resid_s;
            s1_c0 <= c0_x2 >>> 1;
            s1_c1 <= c1_x2 >>> 1;
            s1_c2 <= c2_x2 >>> 1;
            s1_c3 <= c3_x2 >>> 1;
        end
    end

    // Stage 2: 4-tap dot product -> rounded/saturated int16 interpolated sample
    wire signed [32:0] prod0 = s1_c0 * s1_p0;
    wire signed [32:0] prod1 = s1_c1 * s1_p1;
    wire signed [32:0] prod2 = s1_c2 * s1_p2;
    wire signed [32:0] prod3 = s1_c3 * s1_p3;
    wire signed [34:0] sum_q14 = prod0 + prod1 + prod2 + prod3 + 35'sd8192;
    wire signed [20:0] interp_raw = sum_q14 >>> 14;
    wire signed [15:0] interp_sat =
        (interp_raw >  21'sd32767) ?  16'sd32767 :
        (interp_raw < -21'sd32768) ? -16'sd32768 :
        interp_raw[15:0];

    reg               s2_valid, s2_clear;
    reg  signed [15:0] s2_resid;
    reg  signed [15:0] s2_w;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_valid <= 1'b0;
            s2_clear <= 1'b0;
            s2_resid <= 16'sd0;
            s2_w     <= 16'sd0;
        end else begin
            s2_valid <= s1_valid;
            s2_clear <= s1_clear;
            s2_resid <= s1_resid;
            s2_w     <= interp_sat;
        end
    end

    // Stage 3: OMP Correlation (resid * w) and Energy (w * w) accumulation in int40
    wire signed [31:0] dot_prod = s2_resid * s2_w;
    wire signed [31:0] en_prod  = s2_w * s2_w;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_out <= 1'b0;
            w_interp  <= 16'sd0;
            dot_acc   <= 40'sd0;
            en_acc    <= 40'sd0;
        end else begin
            valid_out <= s2_valid;
            w_interp  <= s2_w;
            if (s2_valid) begin
                if (s2_clear) begin
                    dot_acc <= {{8{dot_prod[31]}}, dot_prod};
                    en_acc  <= {{8{en_prod[31]}},  en_prod};
                end else begin
                    dot_acc <= dot_acc + {{8{dot_prod[31]}}, dot_prod};
                    en_acc  <= en_acc  + {{8{en_prod[31]}},  en_prod};
                end
            end
        end
    end
endmodule
