; Ultra-fast 2-bit Lloyd-Max {-3, -1, +1, +3} matvec kernels in Cursor RAM (0xE30800).
;
; Split-int16 LUT layout (256-byte aligned, no 64 KiB bank crossing):
;   For each group g in 0..n_groups-1 (4 weights per byte):
;     lut + g*512 + 0..255   = low  byte of v(c) = L[c0]*x0 + L[c1]*x1 + L[c2]*x2 + L[c3]*x3
;     lut + g*512 + 256..511 = high byte of v(c)
;   Max magnitude over 20 groups: 20 * 4 * 3 * 127 = 30,480 < 32,768 (zero int16 overflow!).

	.assume adl=1

	.section .text,"ax",@progbits
	.global _q2_load_cursor_ram
	.extern _hot_q2_load_start
	.extern _hot_q2_run_start
	.extern _hot_q2_len

; void q2_load_cursor_ram(void)
_q2_load_cursor_ram:
	ld hl, _hot_q2_load_start
	ld de, _hot_q2_run_start
	ld bc, _hot_q2_len
	ld a, b
	or a, c
	ret z
	ldir
	ret

; ---------------------------------------------------------------------------
; Fast hardware-MLT helpers in Flash .text (100% bit-exact with Python IntXFormer8)
; ---------------------------------------------------------------------------
	.global _q2_dot32_i8
	.global _q2_axpy32_u8_i8
	.global _q2_rescale_arr
	.global _q2_rescale_logits

; int24_t q2_dot32_i8(const int8_t *a, const int8_t *b)
; Exact sum_{i=0..31} (int24_t)a[i] * (int24_t)b[i] using 6-cycle eZ80 MLT.
_q2_dot32_i8:
	push ix
	push iy
	ld iy, 0
	add iy, sp
	ld ix, (iy + 9)		; IX = a
	ld iy, (iy + 12)	; IY = b
	ld hl, 0		; HL = 24-bit signed sum
	ld e, 32
.d32_loop:
	ld a, (ix + 0)
	or a, a
	jr z, .d32_next
	ld b, a
	ld a, (iy + 0)
	or a, a
	jr z, .d32_next
	ld c, a
	xor a, b
	jp m, .d32_neg
	bit 7, b
	jr z, .d32_pos_mul
	xor a, a
	sub a, b
	ld b, a
	xor a, a
	sub a, c
	ld c, a
.d32_pos_mul:
	mlt bc			; BC = |a|*|b|, BCU = 0
	add hl, bc
	jr .d32_next
.d32_neg:
	bit 7, b
	jr z, .d32_neg_c
	xor a, a
	sub a, b
	ld b, a
	jr .d32_sub_mul
.d32_neg_c:
	xor a, a
	sub a, c
	ld c, a
.d32_sub_mul:
	mlt bc			; BC = |a|*|b|, BCU = 0
	or a, a
	sbc hl, bc
.d32_next:
	inc ix
	inc iy
	dec e
	jr nz, .d32_loop
	pop iy
	pop ix
	ret

; void q2_axpy32_u8_i8(int24_t *acc, uint8_t w, const int8_t *v)
; Exact acc[i] += (int24_t)w * (int24_t)v[i] for i=0..31 (caller skips w==0).
_q2_axpy32_u8_i8:
	push ix
	push iy
	ld iy, 0
	add iy, sp
	ld ix, (iy + 9)		; IX = acc (int24_t[32])
	ld d, (iy + 12)		; D = w (uint8_t)
	ld iy, (iy + 15)	; IY = v (const int8_t[32])
	ld e, 32
.ax_loop:
	ld a, (iy + 0)
	or a, a
	jr z, .ax_next
	ld b, d
	jp m, .ax_neg
	ld c, a
	mlt bc			; BC = w * v, BCU = 0
	ld hl, (ix + 0)
	add hl, bc
	ld (ix + 0), hl
	jr .ax_next
.ax_neg:
	neg
	ld c, a
	mlt bc			; BC = w * |v|, BCU = 0
	ld hl, (ix + 0)
	or a, a
	sbc hl, bc
	ld (ix + 0), hl
.ax_next:
	lea ix, ix + 3
	inc iy
	dec e
	jr nz, .ax_loop
	pop iy
	pop ix
	ret

; Internal helper: exact round_ties_away_zero(HL * D / 2^E) -> HL (int24_t).
; Uses 5 scratch bytes at (iy+0..4): P0, P1, P2, P3, sign.
; Preserves IX, IY. Clobbers AF, BC, DE, HL.
.rs_one:
	ld a, d
	or a, a
	jr nz, .rs_m_ok
	ld hl, 0
	ret
.rs_m_ok:
	ld bc, 0
	or a, a
	sbc hl, bc
	ret z
	ld a, 0
	jp p, .rs_pos
	push de
	ex de, hl
	ld hl, 0
	or a, a
	sbc hl, de
	pop de
	ld a, 1
.rs_pos:
	ld (iy + 4), a
	; Extract U = bits 16..23 of |S| cleanly via (iy+0..2)
	ld (iy + 0), hl
	ld a, (iy + 2)		; A = U
	ld b, a
	ld c, d
	mlt bc			; BC = U * M
	ld (iy + 2), c
	ld (iy + 3), b
	ld b, l
	ld c, d
	mlt bc			; C = P0, B = carry into P1
	ld (iy + 0), c
	ld l, h
	ld h, d
	mlt hl			; HL = H * M (HLU=0)
	ld c, b
	ld b, 0
	add hl, bc		; HL = H*M + (L*M >> 8) (<= 65280)
	ld (iy + 1), l
	ld a, (iy + 2)
	add a, h
	ld (iy + 2), a
	jr nc, .rs_no_c3
	inc (iy + 3)
.rs_no_c3:
	ld a, e
	or a, a
	jp z, .rs_load0
	dec a			; A = k - 1 (0..22)
	ld b, a
	and a, 7
	ld c, 1
	jr z, .rs_bit_ok
.rs_bit_lp:
	sla c
	dec a
	jr nz, .rs_bit_lp
.rs_bit_ok:
	ld a, b
	cp a, 8
	jr c, .rs_add0
	cp a, 16
	jr c, .rs_add1
	ld a, (iy + 2)
	add a, c
	ld (iy + 2), a
	jr nc, .rs_shift
	inc (iy + 3)
	jr .rs_shift
.rs_add0:
	ld a, (iy + 0)
	add a, c
	ld (iy + 0), a
	jr nc, .rs_shift
	inc (iy + 1)
	jr nz, .rs_shift
	inc (iy + 2)
	jr nz, .rs_shift
	inc (iy + 3)
	jr .rs_shift
.rs_add1:
	ld a, (iy + 1)
	add a, c
	ld (iy + 1), a
	jr nc, .rs_shift
	inc (iy + 2)
	jr nz, .rs_shift
	inc (iy + 3)
.rs_shift:
	ld a, e
	cp a, 8
	jr c, .rs_sh_low
	cp a, 16
	jr c, .rs_sh_mid
	sub a, 16
	jr z, .rs_sh_hi_done
	ld b, a
.rs_sh_hi_lp:
	srl (iy + 3)
	rr (iy + 2)
	djnz .rs_sh_hi_lp
.rs_sh_hi_done:
	ld hl, 0
	ld l, (iy + 2)
	ld h, (iy + 3)
	jr .rs_apply_sign
.rs_sh_mid:
	sub a, 8
	jr z, .rs_sh_mid_done
	ld b, a
.rs_sh_mid_lp:
	srl (iy + 3)
	rr (iy + 2)
	rr (iy + 1)
	djnz .rs_sh_mid_lp
.rs_sh_mid_done:
	ld hl, (iy + 1)
	jr .rs_apply_sign
.rs_sh_low:
	ld b, a
.rs_sh_low_lp:
	srl (iy + 3)
	rr (iy + 2)
	rr (iy + 1)
	rr (iy + 0)
	djnz .rs_sh_low_lp
.rs_load0:
	ld hl, (iy + 0)
.rs_apply_sign:
	ld a, (iy + 4)
	or a, a
	ret z
	ex de, hl
	ld hl, 0
	or a, a
	sbc hl, de
	ret

; void q2_rescale_arr(const int24_t *acc, const uint8_t *params,
;                     uint24_t n, int8_t *out, uint8_t add_mode)
_q2_rescale_arr:
	push ix
	push iy
	ld iy, 0
	add iy, sp
	; Args: +9 acc, +12 params, +15 n, +18 out, +21 add_mode
	ld hl, (iy + 15)
	ld a, h
	or a, l
	jp z, .ra_done
	; Local frame (18 bytes):
	;   (iy+0..4)  scratch for .rs_one
	;   (iy+5)     add_mode
	;   (iy+6..8)  params ptr
	;   (iy+9..11) out ptr
	;   (iy+12..14) n counter
	ld ix, (iy + 9)		; IX = acc ptr
	ld hl, (iy + 15)
	push hl			; (iy+12) n
	ld hl, (iy + 18)
	push hl			; (iy+9) out
	ld hl, (iy + 12)
	push hl			; (iy+6) params
	ld hl, (iy + 21)
	push hl			; (iy+3..5) -> wait, place add_mode at (iy+5)
	push hl			; (iy+0..2)
	ld a, l
	ld iy, 0
	add iy, sp
	ld (iy + 5), a
.ra_loop:
	ld hl, (iy + 6)		; params ptr
	ld d, (hl)		; M
	inc hl
	ld e, (hl)		; k
	inc hl
	ld (iy + 6), hl
	ld hl, (ix + 0)		; S
	lea ix, ix + 3
	call .rs_one		; HL = scaled value
	ld a, (iy + 5)
	or a, a
	jr z, .ra_sat
	; add_mode != 0: HL += (int8_t)*out
	push hl
	ld hl, (iy + 9)
	ld a, (hl)
	ld e, a
	add a, a
	sbc hl, hl
	ld l, e
	pop de
	add hl, de
.ra_sat:
	; Clamp signed 24-bit HL to [-127, +127]
	ld de, 127
	or a, a
	sbc hl, de
	jp m, .ra_chk_lo
	ld a, 127
	jr .ra_store
.ra_chk_lo:
	add hl, de
	ld de, 0xFFFF81		; -127 in 24-bit two's complement
	or a, a
	sbc hl, de
	jp p, .ra_in_rng
	ld a, -127
	jr .ra_store
.ra_in_rng:
	add hl, de
	ld a, l
.ra_store:
	ld hl, (iy + 9)
	ld (hl), a
	inc hl
	ld (iy + 9), hl
	ld hl, (iy + 12)
	dec hl
	ld (iy + 12), hl
	ld a, h
	or a, l
	jr nz, .ra_loop
	ld hl, 15
	add hl, sp
	ld sp, hl
.ra_done:
	pop iy
	pop ix
	ret

; void q2_rescale_logits(int24_t *logits, const uint8_t *ep_out,
;                        const uint8_t *lbias, uint24_t n)
_q2_rescale_logits:
	push ix
	push iy
	ld iy, 0
	add iy, sp
	; Args: +9 logits, +12 ep_out, +15 lbias, +18 n
	ld hl, (iy + 18)
	ld a, h
	or a, l
	jp z, .rl_done
	ld ix, (iy + 9)		; IX = logits ptr
	ld hl, (iy + 18)
	push hl			; (iy+12) n
	ld hl, (iy + 15)
	push hl			; (iy+9) lbias
	ld hl, (iy + 12)
	push hl			; (iy+6) ep_out
	push hl			; (iy+3) scratch
	push hl			; (iy+0) scratch
	ld iy, 0
	add iy, sp
.rl_loop:
	ld hl, (iy + 6)
	ld d, (hl)		; M
	inc hl
	ld e, (hl)		; k
	inc hl
	ld (iy + 6), hl
	ld hl, (ix + 0)		; S
	call .rs_one		; HL = scaled logit
	ex de, hl		; DE = scaled logit
	ld hl, (iy + 9)		; lbias ptr
	ld c, (hl)
	inc hl
	ld b, (hl)
	inc hl
	ld (iy + 9), hl
	; Sign-extend 16-bit BC -> 24-bit HL
	ld a, b
	add a, a
	sbc hl, hl
	ld h, b
	ld l, c
	add hl, de
	ld (ix + 0), hl
	lea ix, ix + 3
	ld hl, (iy + 12)
	dec hl
	ld (iy + 12), hl
	ld a, h
	or a, l
	jr nz, .rl_loop
	ld hl, 15
	add hl, sp
	ld sp, hl
.rl_done:
	pop iy
	pop ix
	ret

; ---------------------------------------------------------------------------
; Hot Cursor-RAM section (linked at VMA 0xE30800, <= 1020 bytes)
; ---------------------------------------------------------------------------
	.section .hot_q2.reloc,"ax",@progbits
	.global _q2_build_lut
	.global _q2_matvec_rows20
	.global _q2_matvec_rows8

; void q2_build_lut(uint8_t *lut, const int8_t *x, uint8_t n_groups)
; Builds n_groups x 512 B split-int16 Lloyd-Max {-3,-1,+1,+3} LUTs in VRAM
; using pure telescoping additions (10 cycles/entry in zero-wait-state Cursor RAM!).
_q2_build_lut:
	push ix
	push iy
	ld iy, 0
	add iy, sp
	; Args: (iy+9)=lut, (iy+12)=x, (iy+15)=n_groups
	ld a, (iy + 15)
	or a, a
	jp z, .bl_done

	ld bc, (iy + 9)		; BC = lut (256-byte aligned, C=0, no 64K crossing)
	ld ix, (iy + 12)	; IX = x pointer
	; Stack frame (15 bytes):
	;   (iy+0)  = d1 (2*x1 - 6*x0)
	;   (iy+3)  = d2 (2*x2 - 6*x1 - 6*x0)
	;   (iy+6)  = d3 (2*x3 - 6*x2 - 6*x1 - 6*x0)
	;   (iy+9)  = c3/c2/c1 counters + n_groups
	push hl			; reserve 15 bytes
	push hl
	push hl
	push hl
	push hl
	ld iy, 0
	add iy, sp
	ld (iy + 9), a		; n_groups

.bl_group:
	; Sign-extend x0..x3 and compute:
	;   base = -3*(x0+x1+x2+x3)
	;   d0   = 2*x0 (kept in DE!)
	;   d1   = 2*x1 - 6*x0
	;   d2   = 2*x2 - 6*x1 - 6*x0
	;   d3   = 2*x3 - 6*x2 - 6*x1 - 6*x0
	push bc			; save lut ptr during setup

	; Helper: sign-extend int8 in A -> HL = 2*A, and compute 6*A
	; x0:
	ld a, (ix + 0)
	call .bl_sext2		; HL = 2*x0, DE = 6*x0
	push hl			; save d0 = 2*x0 on stack
	push de			; save 6*x0
	; x1:
	ld a, (ix + 1)
	call .bl_sext2		; HL = 2*x1, DE = 6*x1
	pop bc			; BC = 6*x0
	push hl			; save 2*x1
	or a, a
	sbc hl, bc		; HL = 2*x1 - 6*x0 = d1
	ld (iy + 0), hl
	pop hl			; discard 2*x1
	; BC = 6*x0, DE = 6*x1 -> HL = 6*x0 + 6*x1
	ex de, hl
	add hl, bc
	push hl			; save s01 = 6*(x0+x1)
	; x2:
	ld a, (ix + 2)
	call .bl_sext2		; HL = 2*x2, DE = 6*x2
	pop bc			; BC = 6*(x0+x1)
	push bc
	or a, a
	sbc hl, bc		; HL = 2*x2 - 6*(x0+x1) = d2
	ld (iy + 3), hl
	pop bc
	ex de, hl
	add hl, bc		; HL = 6*(x0+x1+x2)
	push hl			; save s012
	; x3:
	ld a, (ix + 3)
	call .bl_sext2		; HL = 2*x3, DE = 6*x3
	pop bc			; BC = 6*(x0+x1+x2)
	push bc
	or a, a
	sbc hl, bc		; HL = 2*x3 - 6*(x0+x1+x2) = d3
	ld (iy + 6), hl
	pop bc
	ex de, hl
	add hl, bc		; HL = 6*(x0+x1+x2+x3)
	; base = -HL / 2 = -3*(x0+x1+x2+x3)
	sra h
	rr l			; HL (low 16) = 3*(x0+x1+x2+x3) (signed, range [-1524, 1524])
	ex de, hl
	ld hl, 0
	or a, a
	sbc hl, de		; HL = base = -3*(x0+x1+x2+x3)

	pop de			; DE = d0 = 2*x0
	pop bc			; BC = lut ptr (C = 0)
	lea ix, ix + 4		; advance x += 4

	ld a, 4
	ld (iy + 10), a		; c3 = 4
.bl_c3:
	ld a, 4
	ld (iy + 11), a		; c2 = 4
.bl_c2:
	ld a, 4
.bl_c1:
	; 4 unrolled c0 entries (10 cycles each!)
	ld (iy + 12), a		; save c1 counter
	ld a, l
	ld (bc), a
	inc b
	ld a, h
	ld (bc), a
	dec b
	inc c
	add hl, de

	ld a, l
	ld (bc), a
	inc b
	ld a, h
	ld (bc), a
	dec b
	inc c
	add hl, de

	ld a, l
	ld (bc), a
	inc b
	ld a, h
	ld (bc), a
	dec b
	inc c
	add hl, de

	ld a, l
	ld (bc), a
	inc b
	ld a, h
	ld (bc), a
	dec b
	inc c

	ld a, (iy + 12)
	dec a
	jr z, .bl_c1_done
	push de
	ld de, (iy + 0)		; d1
	add hl, de
	pop de
	jr .bl_c1
.bl_c1_done:
	ld a, (iy + 11)
	dec a
	ld (iy + 11), a
	jr z, .bl_c2_done
	push de
	ld de, (iy + 3)		; d2
	add hl, de
	pop de
	jr .bl_c2
.bl_c2_done:
	ld a, (iy + 10)
	dec a
	ld (iy + 10), a
	jr z, .bl_c3_done
	push de
	ld de, (iy + 6)		; d3
	add hl, de
	pop de
	jr .bl_c3
.bl_c3_done:
	; C wrapped 255 -> 0! Advance B by +2 (+512 bytes) to next group!
	inc b
	inc b
	dec (iy + 9)
	jp nz, .bl_group

	ld hl, 15
	add hl, sp
	ld sp, hl
.bl_done:
	pop iy
	pop ix
	ret

; Input: A = int8. Output: HL = 2*A (signed 24-bit), DE = 6*A (signed 24-bit).
.bl_sext2:
	ld e, a
	add a, a
	sbc hl, hl
	ld l, e
	add hl, hl		; HL = 2*A
	push hl
	pop de
	add hl, hl		; HL = 4*A
	add hl, de		; HL = 6*A
	ex de, hl		; DE = 6*A, HL = 2*A
	ret

; void q2_matvec_rows20(const uint8_t *codes, uint24_t row_stride,
;                       uint24_t n_rows, const uint8_t *lut,
;                       int24_t *acc, uint8_t add_mode)
_q2_matvec_rows20:
	push ix
	push iy
	ld iy, 0
	add iy, sp
	; Incoming args at IY:
	;   +9  codes
	;   +12 row_stride
	;   +15 n_rows
	;   +18 lut
	;   +21 acc
	;   +24 add_mode
	ld hl, (iy + 15)	; n_rows
	ld a, h
	or a, l
	jp z, .done20

	; Allocate 15 bytes of local frame on stack:
	;   (iy+0)  = stride_rem (row_stride - 20)
	;   (iy+3)  = n_rows
	;   (iy+6)  = acc
	;   (iy+9)  = lut
	;   (iy+12) = add_mode
	ld bc, (iy + 9)		; BC = codes
	ld hl, (iy + 24)
	push hl			; (iy+12) add_mode
	ld hl, (iy + 18)
	push hl			; (iy+9) lut
	ld hl, (iy + 21)
	push hl			; (iy+6) acc
	ld hl, (iy + 15)
	push hl			; (iy+3) n_rows
	ld hl, (iy + 12)
	ld de, 20
	or a, a
	sbc hl, de
	push hl			; (iy+0) stride_rem
	ld iy, 0
	add iy, sp

.row20:
	ld hl, (iy + 9)		; HL = lut (256-byte aligned, stays within one 64K bank)
	ld de, 0		; DEU = 0 for entire dot product
	ld ix, 0		; IX = 16-bit two's-complement sum

	.rept 20
	ld a, (bc)
	inc bc
	ld l, a
	ld e, (hl)
	inc h
	ld d, (hl)
	inc h
	add ix, de
	.endr

	; Sign-extend 16-bit IX -> 24-bit HL
	push ix
	pop de
	ld a, d
	add a, a
	sbc hl, hl
	ld h, d
	ld l, e

	; Store or add to *acc, then acc += 3
	ld de, (iy + 6)
	ld a, (iy + 12)
	or a, a
	jr z, .store20
	ex de, hl		; HL = acc, DE = dot20
	push hl
	ld hl, (hl)		; HL = *acc
	add hl, de		; HL = *acc + dot20
	pop de			; DE = acc
.store20:
	ex de, hl		; HL = acc, DE = value
	ld (hl), de
	inc hl
	inc hl
	inc hl
	ld (iy + 6), hl

	; Advance BC by stride_rem
	ld hl, (iy + 0)
	add hl, bc
	push hl
	pop bc

	; Decrement n_rows
	ld hl, (iy + 3)
	dec hl
	ld (iy + 3), hl
	ld a, h
	or a, l
	jp nz, .row20

	ld hl, 15
	add hl, sp
	ld sp, hl
.done20:
	pop iy
	pop ix
	ret

; void q2_matvec_rows8(const uint8_t *codes, uint24_t row_stride,
;                      uint24_t n_rows, const uint8_t *lut,
;                      int24_t *acc)
; Always accumulates into acc[r] += dot8.
_q2_matvec_rows8:
	push ix
	push iy
	ld iy, 0
	add iy, sp
	ld hl, (iy + 15)	; n_rows
	ld a, h
	or a, l
	jp z, .done8

	ld bc, (iy + 9)		; BC = codes
	ld hl, (iy + 18)
	push hl			; (iy+9) lut
	ld hl, (iy + 21)
	push hl			; (iy+6) acc
	ld hl, (iy + 15)
	push hl			; (iy+3) n_rows
	ld hl, (iy + 12)
	ld de, 8
	or a, a
	sbc hl, de
	push hl			; (iy+0) stride_rem
	ld iy, 0
	add iy, sp

.row8:
	ld hl, (iy + 9)
	ld de, 0
	ld ix, 0

	.rept 8
	ld a, (bc)
	inc bc
	ld l, a
	ld e, (hl)
	inc h
	ld d, (hl)
	inc h
	add ix, de
	.endr

	push ix
	pop de
	ld a, d
	add a, a
	sbc hl, hl
	ld h, d
	ld l, e

	ld de, (iy + 6)
	ex de, hl
	push hl
	ld hl, (hl)
	add hl, de
	pop de
	ex de, hl
	ld (hl), de
	inc hl
	inc hl
	inc hl
	ld (iy + 6), hl

	ld hl, (iy + 0)
	add hl, bc
	push hl
	pop bc

	ld hl, (iy + 3)
	dec hl
	ld (iy + 3), hl
	ld a, h
	or a, l
	jp nz, .row8

	ld hl, 12
	add hl, sp
	ld sp, hl
.done8:
	pop iy
	pop ix
	ret
