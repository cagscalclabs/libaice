; Deterministic symbolic math & expression router for libaice (eZ80 ADL).
; Matches host/lm/math_tool.py byte-for-byte using exact signed 24-bit arithmetic.
; Uses dead scratch RAM inside (gen_base) + T_GI (1,320 bytes available before gen_step).

MT_EXPR := T_GI + 0             ; 64 B: extracted expression + NUL
MT_OUT  := T_GI + 64            ; 256 B: formatted answer + NUL
MT_LHS  := T_GI + 320           ; 64 B: LHS before '=' + NUL
MT_TOKS := T_GI + 384           ; 64 * 5 = 320 B: [ptr:3, len:1, kind:1]
MT_VARS := T_GI + 704           ; 28 B: distinct variable chars + NUL
MT_LCOE := T_GI + 736           ; 15 B: 5 x 24-bit signed coeffs L[0..4]
MT_RCOE := T_GI + 752           ; 15 B: 5 x 24-bit signed coeffs R[0..4]
MT_DCOE := T_GI + 768           ; 15 B: 5 x 24-bit signed coeffs D[0..4]
MT_LVAR := T_GI + 784           ; 28 B: L distinct vars
MT_RVAR := T_GI + 812           ; 28 B: R distinct vars
MT_TERM := T_GI + 840           ; 45 B: up to 5 x (num:3, den:3, deg:1) = 35 B

MF_VARS   := 1
MF_DERIV  := 2
MF_INTEG  := 4
MF_DEG    := 8
MF_FACTOR := 16
MF_SOLVE  := 32
MF_EVAL   := 64

; Entry: normalized lowercase prompt in (gen_base) + T_TXT.
; Exit: Z if matched (MT_OUT holds answer, HL = length > 0), NZ if not matched.
gen_math_solve:
    push ix
    push iy
    ld hl,(gen_base)
    ld de,T_TXT
    add hl,de
    ld (mt_txt),hl
    ld a,(hl)
    or a,a
    jp z,.fail

    ; Intent flags.
    xor a,a
    ld (mt_flags),a

    ld hl,mt_s_var
    call mt_has
    jr z,.set_vars
    ld hl,mt_s_unk
    call mt_has
    jr nz,.chk_deriv
.set_vars:
    ld a,(mt_flags)
    or a,MF_VARS
    ld (mt_flags),a

.chk_deriv:
    ld hl,mt_s_deriv
    call mt_has
    jr z,.set_deriv
    ld hl,mt_s_diff
    call mt_has
    jr z,.set_deriv
    ld hl,mt_s_ddx
    call mt_has
    jr nz,.chk_integ
.set_deriv:
    ld a,(mt_flags)
    or a,MF_DERIV
    ld (mt_flags),a

.chk_integ:
    ld hl,mt_s_integ
    call mt_has
    jr z,.set_integ
    ld hl,mt_s_intg2
    call mt_has
    jr z,.set_integ
    ld hl,mt_s_anti
    call mt_has
    jr nz,.chk_deg
.set_integ:
    ld a,(mt_flags)
    or a,MF_INTEG
    ld (mt_flags),a

.chk_deg:
    ld hl,mt_s_deg
    call mt_has
    jr z,.set_deg
    ld hl,mt_s_terms
    call mt_has
    jr z,.set_deg
    ld hl,mt_s_mono
    call mt_has
    jr z,.set_deg
    ld hl,mt_s_bino
    call mt_has
    jr z,.set_deg
    ld hl,mt_s_trino
    call mt_has
    jr z,.set_deg
    ld hl,mt_s_coeff
    call mt_has
    jr nz,.chk_factor
.set_deg:
    ld a,(mt_flags)
    or a,MF_DEG
    ld (mt_flags),a

.chk_factor:
    ld hl,mt_s_fact
    call mt_has
    jr nz,.chk_solve
    ld a,(mt_flags)
    or a,MF_FACTOR
    ld (mt_flags),a

.chk_solve:
    ld hl,mt_s_solve
    call mt_has
    jr z,.set_solve
    ld hl,mt_s_roots
    call mt_has
    jr z,.set_solve
    ld hl,mt_s_zeros
    call mt_has
    jr z,.set_solve
    ld hl,mt_s_find
    call mt_has
    jr nz,.chk_eval
.set_solve:
    ld a,(mt_flags)
    or a,MF_SOLVE
    ld (mt_flags),a

.chk_eval:
    ld hl,mt_s_whatis
    call mt_has
    jr z,.set_eval
    ld hl,mt_s_calc
    call mt_has
    jr z,.set_eval
    ld hl,mt_s_comp
    call mt_has
    jr z,.set_eval
    ld hl,mt_s_eval
    call mt_has
    jr z,.set_eval
    ld hl,mt_s_simp
    call mt_has
    jr z,.set_eval
    ld hl,mt_s_eqs
    call mt_has
    jr nz,.chk_start
.set_eval:
    ld a,(mt_flags)
    or a,MF_EVAL
    ld (mt_flags),a

.chk_start:
    xor a,a
    ld (mt_smath),a
    ld hl,(mt_txt)
    ld a,(hl)
    call mt_isdigit
    jr c,.is_sm
    cp a,'('
    jr z,.is_sm
    cp a,'-'
    jr nz,.chk_any
    inc hl
    ld a,(hl)
    call mt_isdigit
    jr nc,.chk_any
.is_sm:
    ld a,1
    ld (mt_smath),a
.chk_any:
    ld a,(mt_flags)
    or a,a
    jr nz,.extract
    ld a,(mt_smath)
    or a,a
    jr nz,.extract
    ld hl,mt_s_eqch
    call mt_has
    jp nz,.fail

.extract:
    call mt_extract_expr
    jp nz,.fail

    ; Initialize MT_OUT writer.
    call mt_out_init

    ; Dispatch in exact priority order.
    ld a,(mt_flags)
    bit 0,a                     ; MF_VARS
    jr z,.d1
    call mt_do_vars
    jr .check_ok
.d1:
    bit 1,a                     ; MF_DERIV
    jr z,.d2
    call mt_do_deriv
    jr .check_ok
.d2:
    bit 2,a                     ; MF_INTEG
    jr z,.d3
    call mt_do_integ
    jr .check_ok
.d3:
    bit 3,a                     ; MF_DEG
    jr z,.d4
    call mt_do_degree
    jr .check_ok
.d4:
    and a,MF_SOLVE or MF_FACTOR
    jr nz,.go_solve
    call mt_expr_has_eq
    jr nz,.d5
.go_solve:
    call mt_do_solve
    jr .check_ok
.d5:
    ld a,(mt_flags)
    bit 6,a                     ; MF_EVAL
    jr nz,.go_eval
    ld a,(mt_smath)
    or a,a
    jp z,.fail
.go_eval:
    call mt_do_eval
.check_ok:
    jp nz,.fail
    ; Null-terminate MT_OUT and return length in HL with Z.
    ld hl,(mt_outp)
    ld (hl),0
    ld de,(mt_out0)
    or a,a
    sbc hl,de
    ld a,h
    or a,l
    jp z,.fail
    pop iy
    pop ix
    xor a,a
    ret
.fail:
    pop iy
    pop ix
    or a,1
    ret

; ------------------------------------------------------------ substring & char helpers

; Check if NUL-terminated needle in HL occurs inside (mt_txt). Z if found.
mt_has:
    ld (mt_ndl),hl
    ld hl,(mt_txt)
.outer:
    ld a,(hl)
    or a,a
    jr z,.no
    push hl
    ld de,(mt_ndl)
.inner:
    ld a,(de)
    or a,a
    jr z,.yes
    cp a,(hl)
    jr nz,.next
    inc hl
    inc de
    jr .inner
.yes:
    pop hl
    xor a,a
    ret
.next:
    pop hl
    inc hl
    jr .outer
.no:
    or a,1
    ret

; Carry set if A is '0'..'9'.
mt_isdigit:
    cp a,'0'
    jr c,.no
    cp a,'9'+1
    ret c
.no:
    or a,a
    ret

; Carry set if A is 'a'..'z'.
mt_isalpha:
    cp a,'a'
    jr c,.no
    cp a,'z'+1
    ret c
.no:
    or a,a
    ret

; Carry set if A is in "+-*/^=()".
mt_ismath_op:
    cp a,'+'
    jr z,.yes
    cp a,'-'
    jr z,.yes
    cp a,'*'
    jr z,.yes
    cp a,'/'
    jr z,.yes
    cp a,'^'
    jr z,.yes
    cp a,'='
    jr z,.yes
    cp a,'('
    jr z,.yes
    cp a,')'
    jr z,.yes
    or a,a
    ret
.yes:
    scf
    ret

; Carry set if A is in "+-*/^=".
mt_isbin_op:
    cp a,'+'
    jr z,.yes
    cp a,'-'
    jr z,.yes
    cp a,'*'
    jr z,.yes
    cp a,'/'
    jr z,.yes
    cp a,'^'
    jr z,.yes
    cp a,'='
    jr z,.yes
    or a,a
    ret
.yes:
    scf
    ret

; Z if '=' is in MT_EXPR.
mt_expr_has_eq:
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
.lp:
    ld a,(hl)
    or a,a
    jr z,.no
    cp a,'='
    ret z
    inc hl
    jr .lp
.no:
    or a,1
    ret

; ------------------------------------------------------------ expression extractor

; Splits (mt_txt) by spaces into MT_TOKS (max 64), classifies 0/1/2,
; picks last contiguous run containing kind==2, trims standalone a/i, writes MT_EXPR.
; Exit: Z if found (1..63 bytes), NZ if none.
mt_extract_expr:
    ld hl,(gen_base)
    ld de,MT_TOKS
    add hl,de
    ld (mt_tokp),hl
    xor a,a
    ld (mt_ntok),a
    ld hl,(mt_txt)
.wloop:
    ld a,(hl)
    or a,a
    jp z,.runs
    ld a,(mt_ntok)
    cp a,64
    jp nc,.runs
    ; Find word end (space or NUL).
    ld (mt_wp),hl
    ld b,0
.wend:
    ld a,(hl)
    or a,a
    jr z,.wgot
    cp a,' '
    jr z,.wgot
    inc hl
    inc b
    jr .wend
.wgot:
    ld (mt_wnxt),hl
    ; Strip trailing '.', '?', '!', ','.
.strip:
    ld a,b
    or a,a
    jr z,.wclass
    dec hl
    ld a,(hl)
    cp a,'.'
    jr z,.do_st
    cp a,'?'
    jr z,.do_st
    cp a,'!'
    jr z,.do_st
    cp a,','
    jr nz,.wclass
.do_st:
    dec b
    jr .strip
.wclass:
    ; Classify word at (mt_wp), length B -> kind C (0=none, 1=single alpha, 2=strong).
    ld c,0
    ld a,b
    or a,a
    jr z,.store
    ld hl,(mt_wp)
    push bc                     ; save B=len
    ld d,0                      ; D = prev_alpha
    ld e,0                      ; E = has_strong
.cloop:
    ld a,(hl)
    inc hl
    call mt_isalpha
    jr c,.ca
    ld d,0
    call mt_isdigit
    jr c,.cs
    call mt_ismath_op
    jr c,.cs
    ; Invalid char -> kind 0
    pop bc
    ld c,0
    jr .store
.ca:
    ld a,d
    or a,a
    jr z,.ca_ok
    ; Two consecutive letters -> English word -> kind 0
    pop bc
    ld c,0
    jr .store
.ca_ok:
    ld d,1
    jr .cnext
.cs:
    ld e,1
.cnext:
    djnz .cloop
    pop bc
    ld a,e
    or a,a
    jr nz,.k2
    ld c,1
    jr .store
.k2:
    ld c,2
.store:
    ; Write [ptr:3, len:1, kind:1] to (mt_tokp).
    ld hl,(mt_tokp)
    ld de,(mt_wp)
    ld (hl),de
    inc hl
    inc hl
    inc hl
    ld (hl),b
    inc hl
    ld (hl),c
    inc hl
    ld (mt_tokp),hl
    ld a,(mt_ntok)
    inc a
    ld (mt_ntok),a
    ld hl,(mt_wnxt)
    ld a,(hl)
    cp a,' '
    jr nz,.runs
    inc hl
    jp .wloop

.runs:
    ; Find last maximal contiguous run [L..R) of kind!=0 containing kind==2.
    ld a,$FF
    ld (mt_bl),a
    ld a,0
    ld (mt_ri),a
.rloop:
    ld a,(mt_ri)
    ld hl,mt_ntok
    cp a,(hl)
    jr nc,.got_best
    call mt_tok_at              ; IX -> token entry
    ld a,(ix+4)
    or a,a
    jr nz,.rstart
    ld a,(mt_ri)
    inc a
    ld (mt_ri),a
    jr .rloop
.rstart:
    ld a,(mt_ri)
    ld (mt_rl),a
    ld b,0                      ; B = has_strong
.rscan:
    ld a,(mt_ri)
    ld hl,mt_ntok
    cp a,(hl)
    jr nc,.rend
    call mt_tok_at
    ld a,(ix+4)
    or a,a
    jr z,.rend
    cp a,2
    jr nz,.rnx
    ld b,1
.rnx:
    ld a,(mt_ri)
    inc a
    ld (mt_ri),a
    jr .rscan
.rend:
    ld a,b
    or a,a
    jr z,.rloop
    ld a,(mt_rl)
    ld (mt_bl),a
    ld a,(mt_ri)
    ld (mt_br),a
    jr .rloop

.got_best:
    ld a,(mt_bl)
    cp a,$FF
    jp z,.efail

    ; Trim leading standalone 'a'/'i' unless next token starts with binary op.
.trim_l:
    ld a,(mt_bl)
    inc a
    ld hl,mt_br
    cp a,(hl)
    jr nc,.trim_r
    ld a,(mt_bl)
    call mt_tok_at
    ld a,(ix+4)
    cp a,1
    jr nz,.trim_r
    ld hl,(ix+0)
    ld a,(hl)
    cp a,'a'
    jr z,.tl_chk
    cp a,'i'
    jr nz,.trim_r
.tl_chk:
    ld a,(mt_bl)
    inc a
    call mt_tok_at
    ld hl,(ix+0)
    ld a,(hl)
    call mt_isbin_op
    jr c,.trim_r
    ld a,(mt_bl)
    inc a
    ld (mt_bl),a
    jr .trim_l

    ; Trim trailing standalone 'a'/'i' unless prev token ends with binary op.
.trim_r:
    ld a,(mt_bl)
    inc a
    ld hl,mt_br
    cp a,(hl)
    jr nc,.concat
    ld a,(mt_br)
    dec a
    call mt_tok_at
    ld a,(ix+4)
    cp a,1
    jr nz,.concat
    ld hl,(ix+0)
    ld a,(hl)
    cp a,'a'
    jr z,.tr_chk
    cp a,'i'
    jr nz,.concat
.tr_chk:
    ld a,(mt_br)
    sub a,2
    call mt_tok_at
    ld hl,(ix+0)
    ld de,0
    ld e,(ix+3)
    add hl,de
    dec hl
    ld a,(hl)
    call mt_isbin_op
    jr c,.concat
    ld a,(mt_br)
    dec a
    ld (mt_br),a
    jr .trim_r

.concat:
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    ex de,hl                    ; DE = dst
    ld c,0                      ; C = total len
    ld a,(mt_bl)
    ld (mt_ri),a
.clp:
    ld a,(mt_ri)
    ld hl,mt_br
    cp a,(hl)
    jr nc,.cdone
    call mt_tok_at
    ld a,(ix+3)
    or a,a
    jr z,.cnx
    ld b,a
    add a,c
    cp a,64
    jr nc,.efail
    ld c,a
    ld hl,(ix+0)
.ccpy:
    ld a,(hl)
    ld (de),a
    inc hl
    inc de
    djnz .ccpy
.cnx:
    ld a,(mt_ri)
    inc a
    ld (mt_ri),a
    jr .clp
.cdone:
    xor a,a
    ld (de),a
    ld a,c
    or a,a
    jr z,.efail
    xor a,a
    ret
.efail:
    or a,1
    ret

; IX = pointer to MT_TOKS[A] (each 5 bytes). Preserves B.
mt_tok_at:
    push hl
    push de
    push bc
    ld de,0
    ld e,a
    ld d,5
    mlt de
    ld hl,(gen_base)
    add hl,de
    ld de,MT_TOKS
    add hl,de
    push hl
    pop ix
    pop bc
    pop de
    pop hl
    ret

; ------------------------------------------------------------ 24-bit integer arithmetic

; HL = -HL (signed 24-bit).
mt_neg24:
    push de
    ex de,hl
    ld hl,0
    or a,a
    sbc hl,de
    pop de
    ret

; Bit 23 test: CF=1 if HL < 0 (signed 24-bit).
mt_isneg24:
    ld (mt_tmp3),hl
    ld a,(mt_tmp3+2)
    add a,a                     ; bit 7 -> CF
    ret

; HL = |HL|, CF=1 if original HL was negative.
mt_abs24:
    call mt_isneg24
    ret nc
    call mt_neg24
    scf
    ret

; Signed compare HL vs DE (24-bit). Returns CF=1 if HL < DE, Z=1 if HL == DE.
mt_scmp24:
    push hl
    or a,a
    sbc hl,de
    jr z,.eq
    jp pe,.ovf
    ; No overflow: negative iff bit 23 set
    call mt_isneg24
    pop hl
    ret
.ovf:
    call mt_isneg24
    ccf
    pop hl
    ret
.eq:
    pop hl
    xor a,a                     ; Z=1, CF=0
    ret

; Unsigned 24-bit compare HL vs DE: CF=1 if HL < DE, Z=1 if HL == DE.
mt_ucmp24:
    push hl
    or a,a
    sbc hl,de
    pop hl
    ret

; Check |HL| <= DE (unsigned limit in DE). CF=1 if |HL| > DE (overflow).
; Preserves HL and DE.
mt_chk_abs:
    push hl
    push de
    call mt_abs24
    ; Want CF=1 iff DE < HL
    ex de,hl
    or a,a
    sbc hl,de
    pop de
    pop hl
    ret

; Unsigned 24-bit multiply: HL = HL * DE. CF=1 if overflow (> 2,000,000 or >= 2^23).
mt_u24_mul:
    push bc
    ld (mt_mul_a),hl
    ld (mt_mul_b),de
    ld hl,0                     ; accumulator
    ld b,24
.lp:
    ; Shift multiplier right: bit 0 -> CF
    push hl
    ld hl,mt_mul_b+2
    srl (hl)
    dec hl
    rr (hl)
    dec hl
    rr (hl)
    pop hl
    jr nc,.noadd
    ld de,(mt_mul_a)
    add hl,de
    jr c,.ovf
    ; Keep < 2^23
    push hl
    call mt_isneg24
    pop hl
    jr c,.ovf
.noadd:
    ; Check if remaining multiplier is 0 (early exit avoids false shift overflow!).
    ld a,(mt_mul_b)
    ld c,a
    ld a,(mt_mul_b+1)
    or a,c
    ld c,a
    ld a,(mt_mul_b+2)
    or a,c
    jr z,.done
    ; Double multiplicand
    push hl
    ld hl,(mt_mul_a)
    add hl,hl
    jr c,.ovf_p
    call mt_isneg24
    jr c,.ovf_p
    ld (mt_mul_a),hl
    pop hl
    djnz .lp
.done:
    ; Also verify <= 4,000,000 (safe for 2000*2000 cross-products inside signed 24-bit)
    ld de,4000001
    call mt_ucmp24
    jr nc,.ovf
    pop bc
    or a,a
    ret
.ovf_p:
    pop hl
.ovf:
    pop bc
    scf
    ret

; Signed 24-bit multiply: HL = HL * DE. CF=1 if |res| > 2,000,000.
mt_s24_mul:
    push bc
    ld c,0
    call mt_abs24
    jr nc,.p1
    inc c
.p1:
    ex de,hl
    call mt_abs24
    jr nc,.p2
    inc c
.p2:
    call mt_u24_mul
    jr c,.ovf
    bit 0,c
    jr z,.ok
    call mt_neg24
.ok:
    pop bc
    or a,a
    ret
.ovf:
    pop bc
    scf
    ret

; Unsigned 24-bit divmod: HL / DE -> HL = quotient, DE = remainder.
; Caller ensures DE > 0.
mt_u24_divmod:
    push bc
    ld (mt_div_n),hl
    ld (mt_div_d),de
    ld hl,0                     ; remainder
    ld b,24
.lp:
    ; Shift dividend left (MSB -> CF)
    push hl
    ld hl,mt_div_n
    sla (hl)
    inc hl
    rl (hl)
    inc hl
    rl (hl)
    pop hl
    ; Shift CF into remainder
    adc hl,hl
    ; Compare remainder >= divisor
    ld de,(mt_div_d)
    or a,a
    sbc hl,de
    jr c,.restore
    ; Set bit 0 of quotient (stored in mt_div_n)
    ld a,(mt_div_n)
    or a,1
    ld (mt_div_n),a
    jr .next
.restore:
    add hl,de
.next:
    djnz .lp
    ex de,hl                    ; DE = remainder
    ld hl,(mt_div_n)            ; HL = quotient
    pop bc
    ret

; Unsigned 24-bit GCD: HL = gcd(|HL|, |DE|). Never returns 0 (returns 1 if both 0).
mt_u24_gcd:
    call mt_abs24
    ex de,hl
    call mt_abs24
    ex de,hl
.lp:
    ld a,d
    or a,e
    jr nz,.step
    ld (mt_tmp3),de
    ld a,(mt_tmp3+2)
    or a,a
    jr z,.done
.step:
    push de
    call mt_u24_divmod          ; DE = HL % DE
    pop hl                      ; HL = old DE
    jr .lp
.done:
    ld a,h
    or a,l
    ret nz
    ld (mt_tmp3),hl
    ld a,(mt_tmp3+2)
    or a,a
    ret nz
    ld hl,1
    ret

; Unsigned 24-bit integer square root: HL = isqrt(HL).
mt_u24_isqrt:
    ld (mt_sq_n),hl
    ld hl,0
    ld (mt_sq_r),hl
    ld hl,$400000               ; bit = 1 << 22
    ld (mt_sq_b),hl
.bshift:
    ld de,(mt_sq_n)
    ld hl,(mt_sq_b)
    ; while bit > n: bit >>= 2
    ex de,hl
    or a,a
    sbc hl,de                   ; n - bit; CF=1 iff bit > n
    jr nc,.loop
    call .shr2_b
    jr .bshift
.loop:
    ld hl,(mt_sq_b)
    ld a,h
    or a,l
    jr nz,.body
    ld a,(mt_sq_b+2)
    or a,a
    jr z,.done
.body:
    ld hl,(mt_sq_r)
    ld de,(mt_sq_b)
    add hl,de                   ; HL = r + bit
    ex de,hl                    ; DE = r + bit
    ld hl,(mt_sq_n)
    or a,a
    sbc hl,de                   ; n - (r + bit)
    jr c,.else
    ld (mt_sq_n),hl
    call .shr1_r
    ld hl,(mt_sq_r)
    ld de,(mt_sq_b)
    add hl,de
    ld (mt_sq_r),hl
    jr .nx
.else:
    call .shr1_r
.nx:
    call .shr2_b
    jr .loop
.done:
    ld hl,(mt_sq_r)
    ret
.shr1_r:
    ld hl,mt_sq_r+2
    srl (hl)
    dec hl
    rr (hl)
    dec hl
    rr (hl)
    ret
.shr2_b:
    ld b,2
.sb:
    ld hl,mt_sq_b+2
    srl (hl)
    dec hl
    rr (hl)
    dec hl
    rr (hl)
    djnz .sb
    ret

; ------------------------------------------------------------ MT_OUT writer

mt_out_init:
    ld hl,(gen_base)
    ld de,MT_OUT
    add hl,de
    ld (mt_out0),hl
    ld (mt_outp),hl
    ld de,254
    add hl,de
    ld (mt_oute),hl
    ret

; Append char A to MT_OUT (clamped at 254 bytes). Preserves HL, DE, BC.
mt_put_ch:
    push hl
    push de
    ld hl,(mt_outp)
    ld de,(mt_oute)
    or a,a
    sbc hl,de
    jr nc,.full
    add hl,de
    ld (hl),a
    inc hl
    ld (mt_outp),hl
.full:
    pop de
    pop hl
    ret

; Append NUL-terminated string at HL to MT_OUT.
mt_put_str:
    ld a,(hl)
    or a,a
    ret z
    call mt_put_ch
    inc hl
    jr mt_put_str

; Append signed 24-bit integer HL in decimal to MT_OUT.
mt_put_s24:
    push hl
    push de
    push bc
    call mt_abs24
    jr nc,.pos
    ld a,'-'
    call mt_put_ch
.pos:
    ; Push decimal digits onto stack (at most 7 digits).
    ld b,0
.dlp:
    ld de,10
    call mt_u24_divmod          ; HL = q, DE = rem
    ld a,e
    add a,'0'
    push af
    inc b
    ld a,h
    or a,l
    jr nz,.dlp
    ld (mt_tmp3),hl
    ld a,(mt_tmp3+2)
    or a,a
    jr nz,.dlp
.plp:
    pop af
    call mt_put_ch
    djnz .plp
    pop bc
    pop de
    pop hl
    ret

; Append reduced fraction HL / DE (signed 24-bit) to MT_OUT.
mt_put_frac:
    push hl
    push de
    ex de,hl
    call mt_isneg24
    ex de,hl
    jr nc,.den_pos
    call mt_neg24
    ex de,hl
    call mt_neg24
    ex de,hl
.den_pos:
    ld (mt_fn),hl
    ld (mt_fd),de
    call mt_u24_gcd
    ld (mt_fg),hl
    ; Divide num by gcd (preserving sign)
    ld hl,(mt_fn)
    call mt_abs24
    push af
    ld de,(mt_fg)
    call mt_u24_divmod
    pop af
    jr nc,.np
    call mt_neg24
.np:
    ld (mt_fn),hl
    ld hl,(mt_fd)
    ld de,(mt_fg)
    call mt_u24_divmod
    ld (mt_fd),hl
    ; Print num
    ld hl,(mt_fn)
    call mt_put_s24
    ; If den != 1, print '/' + den
    ld hl,(mt_fd)
    ld de,1
    or a,a
    sbc hl,de
    jr z,.done
    ld a,'/'
    call mt_put_ch
    ld hl,(mt_fd)
    call mt_put_s24
.done:
    pop de
    pop hl
    ret

; ------------------------------------------------------------ polynomial parser

; Parse NUL-terminated polynomial at HL into:
;   IX = vars buffer (28 B, cleared and filled)
;   IY = coeff buffer (15 B = 5 x 24-bit signed, cleared and filled)
; Sets mt_nterms, mt_maxdeg, mt_nvars.
; Exit: Z if valid, NZ if invalid / overflow.
mt_parse_poly:
    ld (mt_pp),hl
    ld (mt_pvbuf),ix
    ld (mt_pcbuf),iy
    ; Clear vars buffer (first byte 0) and coeff buffer (15 bytes 0).
    ld (ix+0),0
    push iy
    pop hl
    ld b,15
.zlp:
    ld (hl),0
    inc hl
    djnz .zlp
    xor a,a
    ld (mt_nterms),a
    ld (mt_maxdeg),a
    ld (mt_nvars),a

    ld hl,(mt_pp)
    ld a,(hl)
    or a,a
    jp z,.pfail
    ; Reject parens, '/', '='
.chk_bad:
    ld a,(hl)
    or a,a
    jr z,.tloop_init
    cp a,'('
    jp z,.pfail
    cp a,')'
    jp z,.pfail
    cp a,'/'
    jp z,.pfail
    cp a,'='
    jp z,.pfail
    inc hl
    jr .chk_bad

.tloop_init:
    ld hl,(mt_pp)
.tloop:
    ld a,(hl)
    or a,a
    jp z,.pdone
    ; Term sign
    ld a,1
    ld (mt_tsign),a
    ld a,(hl)
    cp a,'+'
    jr z,.tplus
    cp a,'-'
    jr z,.tminus
    ld a,(mt_nterms)
    or a,a
    jp nz,.pfail
    jr .tdigits
.tplus:
    inc hl
    jr .tdigits
.tminus:
    ld a,$FF
    ld (mt_tsign),a
    inc hl
.tdigits:
    ld a,(hl)
    or a,a
    jp z,.pfail
    xor a,a
    ld (mt_hdig),a
    ld de,0                     ; DE = coeff
.dloop:
    ld a,(hl)
    call mt_isdigit
    jr nc,.ddone
    ld a,1
    ld (mt_hdig),a
    ; DE = DE * 10 + digit
    push hl
    ld hl,0
    add hl,de
    add hl,hl                   ; 2x
    add hl,hl                   ; 4x
    add hl,de                   ; 5x
    add hl,hl                   ; 10x
    ex de,hl
    pop hl
    ld a,(hl)
    sub a,'0'
    push hl
    ld hl,0
    ld l,a
    add hl,de
    ex de,hl
    ld hl,32768
    or a,a
    sbc hl,de                   ; CF=1 if DE >= 32768
    pop hl
    jp c,.pfail
    inc hl
    jr .dloop
.ddone:
    ld a,(mt_hdig)
    or a,a
    jr nz,.got_c
    ld de,1
.got_c:
    ld (mt_tcoeff),de
    ; Optional '*'
    ld a,(hl)
    cp a,'*'
    jr nz,.tvars
    inc hl
    ld a,(hl)
    or a,a
    jp z,.pfail
.tvars:
    xor a,a
    ld (mt_tdeg),a
    ld (mt_hvar),a
.vloop:
    ld a,(hl)
    call mt_isalpha
    jr nc,.vdone
    ld (mt_vch),a
    ld a,1
    ld (mt_hvar),a
    ; Add variable to (mt_pvbuf) if not present
    push hl
    ld a,(mt_vch)
    call mt_add_var
    pop hl
    inc hl
    ld b,1                      ; exp = 1
    ld a,(hl)
    cp a,'^'
    jr nz,.add_exp
    inc hl
    ld a,(hl)
    call mt_isdigit
    jp nc,.pfail
    sub a,'0'
    ld b,a
    inc hl
    ; Reject multi-digit exponent
    ld a,(hl)
    call mt_isdigit
    jp c,.pfail
.add_exp:
    ld a,(mt_tdeg)
    add a,b
    ld (mt_tdeg),a
    ld a,(hl)
    cp a,'*'
    jr nz,.vloop
    inc hl
    ld a,(hl)
    call mt_isalpha
    jp nc,.pfail
    jr .vloop
.vdone:
    ld a,(mt_hdig)
    ld b,a
    ld a,(mt_hvar)
    or a,b
    jp z,.pfail
    ld a,(hl)
    or a,a
    jr z,.tok_end
    cp a,'+'
    jr z,.tok_end
    cp a,'-'
    jp nz,.pfail
.tok_end:
    ; Update nterms, maxdeg
    ld a,(mt_nterms)
    inc a
    ld (mt_nterms),a
    ld a,(mt_tdeg)
    ld b,a
    ld a,(mt_maxdeg)
    cp a,b
    jr nc,.no_md
    ld a,b
    ld (mt_maxdeg),a
.no_md:
    ; If nvars <= 1 and term_deg <= 4, accumulate into coeff[term_deg].
    ld a,(mt_nvars)
    cp a,2
    jr nc,.tnext
    ld a,(mt_tdeg)
    cp a,5
    jr nc,.tnext
    push hl
    ld e,a
    add a,a
    add a,e
    ld de,0
    ld e,a
    ld hl,(mt_pcbuf)
    add hl,de
    ld (mt_dp),hl
    ld hl,(hl)                  ; current coeff
    ld de,(mt_tcoeff)
    ld a,(mt_tsign)
    cp a,1
    jr z,.cadd
    or a,a
    sbc hl,de
    jr .cchk
.cadd:
    add hl,de
.cchk:
    ld de,32767
    call mt_chk_abs
    jr c,.cpfail
    ex de,hl
    ld hl,(mt_dp)
    ld (hl),de
    pop hl
.tnext:
    jp .tloop
.cpfail:
    pop hl
    jp .pfail

.pdone:
    ld a,(mt_nterms)
    or a,a
    jr z,.pfail
    xor a,a
    ret
.pfail:
    or a,1
    ret

; Add char A to NUL-terminated unique list at (mt_pvbuf), incrementing mt_nvars.
mt_add_var:
    ld c,a
    ld hl,(mt_pvbuf)
.lp:
    ld a,(hl)
    or a,a
    jr z,.ins
    cp a,c
    ret z
    inc hl
    jr .lp
.ins:
    ld (hl),c
    inc hl
    ld (hl),0
    ld a,(mt_nvars)
    inc a
    ld (mt_nvars),a
    ret

; ------------------------------------------------------------ Handler 1: variables

mt_do_vars:
    ; Scan MT_EXPR for distinct a..z -> MT_VARS.
    ld hl,(gen_base)
    ld de,MT_VARS
    add hl,de
    ld (mt_pvbuf),hl
    ld (hl),0
    xor a,a
    ld (mt_nvars),a
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
.vlp:
    ld a,(hl)
    or a,a
    jr z,.vfmt
    call mt_isalpha
    jr nc,.vnx
    push hl
    call mt_add_var
    pop hl
.vnx:
    inc hl
    jr .vlp
.vfmt:
    ld a,(mt_nvars)
    or a,a
    jr nz,.v1
    ld hl,mt_s_0vars
    call mt_put_str
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    call mt_put_str
    ld hl,mt_s_const
    call mt_put_str
    jp .vnote
.v1:
    cp a,1
    jr nz,.v2
    ld hl,mt_s_1var
    call mt_put_str
    ld hl,(mt_pvbuf)
    ld a,(hl)
    call mt_put_ch
    ld hl,mt_s_in
    call mt_put_str
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    call mt_put_str
    ld a,'.'
    call mt_put_ch
    jr .vnote
.v2:
    ld hl,0
    ld l,a
    call mt_put_s24
    ld hl,mt_s_nvars
    call mt_put_str
    ld hl,(mt_pvbuf)
    ld b,0
.vlist:
    ld a,(hl)
    or a,a
    jr z,.vlist_end
    ld c,a
    ld a,b
    or a,a
    jr z,.vfirst
    ld a,','
    call mt_put_ch
    ld a,' '
    call mt_put_ch
.vfirst:
    ld a,c
    call mt_put_ch
    ld b,1
    inc hl
    jr .vlist
.vlist_end:
    ld hl,mt_s_in
    call mt_put_str
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    call mt_put_str
    ld a,'.'
    call mt_put_ch
.vnote:
    call mt_expr_has_eq
    jr z,.vd
    ld hl,mt_s_equat
    call mt_has
    jr nz,.vd
    ld hl,mt_s_noeq
    call mt_put_str
.vd:
    xor a,a
    ret

; ------------------------------------------------------------ Handler 2: degree & terms

mt_do_degree:
    ; Copy LHS (up to '=' or NUL) into MT_LHS.
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    ld de,(gen_base)
    push hl
    ld hl,MT_LHS
    add hl,de
    ex de,hl                    ; DE = MT_LHS
    pop hl                      ; HL = MT_EXPR
.cpy:
    ld a,(hl)
    or a,a
    jr z,.cend
    cp a,'='
    jr z,.cend
    ld (de),a
    inc hl
    inc de
    jr .cpy
.cend:
    xor a,a
    ld (de),a

    ld hl,(gen_base)
    ld de,MT_LVAR
    add hl,de
    push hl
    pop ix
    ld hl,(gen_base)
    ld de,MT_LCOE
    add hl,de
    push hl
    pop iy
    ld hl,(gen_base)
    ld de,MT_LHS
    add hl,de
    call mt_parse_poly
    ret nz

    ; "<part> has degree <deg>, <nterms> term(s) (<kind>), <nv> variable(s)."
    ld hl,(gen_base)
    ld de,MT_LHS
    add hl,de
    call mt_put_str
    ld hl,mt_s_hasdeg
    call mt_put_str
    ld hl,0
    ld a,(mt_maxdeg)
    ld l,a
    call mt_put_s24
    ld a,','
    call mt_put_ch
    ld a,' '
    call mt_put_ch
    ld hl,0
    ld a,(mt_nterms)
    ld l,a
    call mt_put_s24
    ld a,(mt_nterms)
    cp a,1
    jr z,.t1
    ld hl,mt_s_terms_sp
    jr .tp
.t1:
    ld hl,mt_s_term_sp
.tp:
    call mt_put_str
    ld a,(mt_nterms)
    cp a,1
    jr z,.km
    cp a,2
    jr z,.kb
    cp a,3
    jr z,.kt
    ld hl,mt_s_poly
    jr .kp
.km:
    ld hl,mt_s_mono
    jr .kp
.kb:
    ld hl,mt_s_bino
    jr .kp
.kt:
    ld hl,mt_s_trino
.kp:
    call mt_put_str
    ld hl,mt_s_rpcm
    call mt_put_str
    ld hl,0
    ld a,(mt_nvars)
    ld l,a
    call mt_put_s24
    ld a,(mt_nvars)
    cp a,1
    jr z,.v1s
    ld hl,mt_s_vars_dot
    jr .vp
.v1s:
    ld hl,mt_s_var_dot
.vp:
    call mt_put_str
    xor a,a
    ret

; ------------------------------------------------------------ Polynomial formatter

; Format MT_TERM list (mt_tcnt entries of 7 B: [num:3, den:3, deg:1]) with var (mt_var)
; into MT_OUT. Sets mt_any = 1 if any non-zero term was emitted.
mt_fmt_poly:
    xor a,a
    ld (mt_any),a
    ld hl,(gen_base)
    ld de,MT_TERM
    add hl,de
    ld (mt_tp),hl
    ld a,(mt_tcnt)
    ld (mt_trem),a
.lp:
    ld a,(mt_trem)
    or a,a
    jp z,.done
    dec a
    ld (mt_trem),a
    ld hl,(mt_tp)
    ld de,(hl)                  ; num
    inc hl
    inc hl
    inc hl
    ld (mt_fn),de
    ld de,(hl)                  ; den
    inc hl
    inc hl
    inc hl
    ld (mt_fd),de
    ld a,(hl)                   ; deg
    ld (mt_fdeg),a
    inc hl
    ld (mt_tp),hl
    ; Skip if num == 0
    ld hl,(mt_fn)
    ld a,h
    or a,l
    jr nz,.nz
    ld a,(mt_fn+2)
    or a,a
    jr z,.lp
.nz:
    ; Reduce by gcd(|num|, den)
    ld de,(mt_fd)
    call mt_u24_gcd
    ld (mt_fg),hl
    ld hl,(mt_fn)
    call mt_abs24
    ld a,0
    jr nc,.p1
    ld a,1
.p1:
    ld (mt_fneg),a
    ld de,(mt_fg)
    call mt_u24_divmod
    ld (mt_fn),hl               ; |num| / g
    ld hl,(mt_fd)
    ld de,(mt_fg)
    call mt_u24_divmod
    ld (mt_fd),hl               ; den / g
    ; Sign
    ld a,(mt_fneg)
    or a,a
    jr nz,.emit_neg
    ld a,(mt_any)
    or a,a
    jr z,.nosign
    ld a,'+'
    call mt_put_ch
    jr .nosign
.emit_neg:
    ld a,'-'
    call mt_put_ch
.nosign:
    ld a,1
    ld (mt_any),a
    ld a,(mt_fdeg)
    or a,a
    jr nz,.has_v
    ; Constant term (deg == 0)
    ld hl,(mt_fn)
    ld de,(mt_fd)
    call mt_put_frac
    jp .lp
.has_v:
    ; Check den == 1
    ld hl,(mt_fd)
    ld de,1
    or a,a
    sbc hl,de
    jr z,.den1
    ; (num/den)v^d
    ld a,'('
    call mt_put_ch
    ld hl,(mt_fn)
    call mt_put_s24
    ld a,'/'
    call mt_put_ch
    ld hl,(mt_fd)
    call mt_put_s24
    ld a,')'
    call mt_put_ch
    jr .put_v
.den1:
    ; Omit coeff if anum == 1
    ld hl,(mt_fn)
    ld de,1
    or a,a
    sbc hl,de
    jr z,.put_v
    ld hl,(mt_fn)
    call mt_put_s24
.put_v:
    ld a,(mt_var)
    call mt_put_ch
    ld a,(mt_fdeg)
    cp a,1
    jp z,.lp
    ld a,'^'
    call mt_put_ch
    ld a,(mt_fdeg)
    add a,'0'
    call mt_put_ch
    jp .lp
.done:
    ld a,(mt_any)
    or a,a
    ret nz
    ld a,'0'
    call mt_put_ch
    ret

; ------------------------------------------------------------ Handler 3: derivative

mt_do_deriv:
    call mt_expr_has_eq
    jp z,.fail
    ld hl,(gen_base)
    ld de,MT_LVAR
    add hl,de
    push hl
    pop ix
    ld hl,(gen_base)
    ld de,MT_LCOE
    add hl,de
    push hl
    pop iy
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    call mt_parse_poly
    jp nz,.fail
    ld a,(mt_nvars)
    cp a,2
    jp nc,.fail
    ld a,(mt_maxdeg)
    cp a,5
    jp nc,.fail
    ld a,'x'
    ld (mt_var),a
    ld a,(mt_nvars)
    or a,a
    jr z,.dv
    ld hl,(gen_base)
    ld de,MT_LVAR
    add hl,de
    ld a,(hl)
    ld (mt_var),a
.dv:
    ; Fill MT_TERM for k = 4, 3, 2, 1: (c[k] * k, 1, k - 1).
    ld hl,(gen_base)
    ld de,MT_TERM
    add hl,de
    ld (mt_tp),hl
    ld a,4
    ld (mt_tcnt),a
    ld b,4
.dlp:
    push bc
    ; Read c[b] from MT_LCOE + 3*b
    ld a,b
    add a,a
    add a,b
    ld de,0
    ld e,a
    ld hl,(gen_base)
    add hl,de
    ld de,MT_LCOE
    add hl,de
    ld hl,(hl)                  ; HL = c[b]
    ld de,0
    ld e,b
    call mt_s24_mul             ; HL = c[b] * b
    pop bc
    jr c,.fail
    ex de,hl
    ld hl,(mt_tp)
    ld (hl),de
    inc hl
    inc hl
    inc hl
    ld de,1
    ld (hl),de
    inc hl
    inc hl
    inc hl
    ld a,b
    dec a
    ld (hl),a
    inc hl
    ld (mt_tp),hl
    djnz .dlp

    ; "d/d<v>(<expr>) = <poly>."
    ld hl,mt_s_dd
    call mt_put_str
    ld a,(mt_var)
    call mt_put_ch
    ld a,'('
    call mt_put_ch
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    call mt_put_str
    ld hl,mt_s_rpeq
    call mt_put_str
    call mt_fmt_poly
    ld hl,mt_s_drvq
    call mt_put_str
    xor a,a
    ret
.fail:
    or a,1
    ret

; ------------------------------------------------------------ Handler 4: integral

mt_do_integ:
    call mt_expr_has_eq
    jp z,.fail
    ld hl,(gen_base)
    ld de,MT_LVAR
    add hl,de
    push hl
    pop ix
    ld hl,(gen_base)
    ld de,MT_LCOE
    add hl,de
    push hl
    pop iy
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    call mt_parse_poly
    jp nz,.fail
    ld a,(mt_nvars)
    cp a,2
    jp nc,.fail
    ld a,(mt_maxdeg)
    cp a,5
    jp nc,.fail
    ld a,'x'
    ld (mt_var),a
    ld a,(mt_nvars)
    or a,a
    jr z,.iv
    ld hl,(gen_base)
    ld de,MT_LVAR
    add hl,de
    ld a,(hl)
    ld (mt_var),a
.iv:
    ; Fill MT_TERM for k = 4, 3, 2, 1, 0: (c[k], k + 1, k + 1).
    ld hl,(gen_base)
    ld de,MT_TERM
    add hl,de
    ld (mt_tp),hl
    ld a,5
    ld (mt_tcnt),a
    ld b,5
.ilp:
    ld a,b
    dec a                       ; k = 4..0
    ld c,a
    add a,a
    add a,c
    ld de,0
    ld e,a
    ld hl,(gen_base)
    add hl,de
    ld de,MT_LCOE
    add hl,de
    ld de,(hl)                  ; c[k]
    ld hl,(mt_tp)
    ld (hl),de
    inc hl
    inc hl
    inc hl
    ld de,0
    ld e,b                      ; k + 1
    ld (hl),de
    inc hl
    inc hl
    inc hl
    ld (hl),b                   ; deg = k + 1
    inc hl
    ld (mt_tp),hl
    djnz .ilp

    ; "Integral of <expr> d<v> = <poly>+C." (or "= C." if 0)
    ld hl,mt_s_intof
    call mt_put_str
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    call mt_put_str
    ld hl,mt_s_spd
    call mt_put_str
    ld a,(mt_var)
    call mt_put_ch
    ld hl,mt_s_eqsp
    call mt_put_str
    ; Remember outp before poly so if mt_any==0 we emit "C." instead of "0+C."
    ld hl,(mt_outp)
    ld (mt_savep),hl
    call mt_fmt_poly
    ld a,(mt_any)
    or a,a
    jr nz,.nonz
    ld hl,(mt_savep)
    ld (mt_outp),hl
    ld hl,mt_s_cdot
    call mt_put_str
    xor a,a
    ret
.nonz:
    ld hl,mt_s_plusc
    call mt_put_str
    xor a,a
    ret
.fail:
    or a,1
    ret

; ------------------------------------------------------------ Handler 5: linear & quadratic solve/factor

mt_do_solve:
    ; Count '=' and record position of first '='.
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    ld b,0
    ld de,0
.eqscan:
    ld a,(hl)
    or a,a
    jr z,.eqdone
    cp a,'='
    jr nz,.eqnx
    inc b
    ld (mt_eqp),hl
.eqnx:
    inc hl
    jr .eqscan
.eqdone:
    ld a,b
    ld (mt_eqcnt),a
    cp a,2
    jp nc,.sfail
    or a,a
    jp z,.no_eq

    ; Split MT_EXPR into MT_LHS and RHS at (mt_eqp)+1.
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    ld de,(gen_base)
    push hl
    ld hl,MT_LHS
    add hl,de
    ex de,hl
    pop hl
.lcpy:
    ld a,(hl)
    cp a,'='
    jr z,.lce
    ld (de),a
    inc hl
    inc de
    jr .lcpy
.lce:
    xor a,a
    ld (de),a
    ; Parse LHS
    ld hl,(gen_base)
    ld de,MT_LVAR
    add hl,de
    push hl
    pop ix
    ld hl,(gen_base)
    ld de,MT_LCOE
    add hl,de
    push hl
    pop iy
    ld hl,(gen_base)
    ld de,MT_LHS
    add hl,de
    call mt_parse_poly
    jp nz,.sfail
    ld a,(mt_maxdeg)
    ld (mt_ldeg),a
    ; Parse RHS
    ld hl,(gen_base)
    ld de,MT_RVAR
    add hl,de
    push hl
    pop ix
    ld hl,(gen_base)
    ld de,MT_RCOE
    add hl,de
    push hl
    pop iy
    ld hl,(mt_eqp)
    inc hl
    call mt_parse_poly
    jp nz,.sfail
    ; Merge MT_RVAR into MT_LVAR to verify exactly 1 distinct variable.
    ld hl,(gen_base)
    ld de,MT_LVAR
    add hl,de
    ld (mt_pvbuf),hl
    ; Recount mt_nvars in MT_LVAR
    xor a,a
    ld b,0
.cnt_l:
    ld a,(hl)
    or a,a
    jr z,.cnt_ld
    inc b
    inc hl
    jr .cnt_l
.cnt_ld:
    ld a,b
    ld (mt_nvars),a
    ld hl,(gen_base)
    ld de,MT_RVAR
    add hl,de
.mrg:
    ld a,(hl)
    or a,a
    jr z,.mrg_d
    push hl
    call mt_add_var
    pop hl
    inc hl
    jr .mrg
.mrg_d:
    ld a,(mt_nvars)
    cp a,1
    jp nz,.sfail
    ld a,(mt_ldeg)
    cp a,3
    jp nc,.sfail
    ld a,(mt_maxdeg)
    cp a,3
    jp nc,.sfail
    ; D[k] = L[k] - R[k] for k = 0, 1, 2
    ld b,3
    ld ix,(gen_base)
    ld de,MT_LCOE
    add ix,de
    ld iy,(gen_base)
    ld de,MT_RCOE
    add iy,de
    ld hl,(gen_base)
    ld de,MT_DCOE
    add hl,de
    ld (mt_dp),hl
.sub_lp:
    ld hl,(ix+0)
    ld de,(iy+0)
    or a,a
    sbc hl,de
    ld de,32767
    call mt_chk_abs
    jp c,.sfail
    ex de,hl
    ld hl,(mt_dp)
    ld (hl),de
    inc hl
    inc hl
    inc hl
    ld (mt_dp),hl
    lea ix,ix+3
    lea iy,iy+3
    djnz .sub_lp
    jp .got_D

.no_eq:
    ; Factoring without '=' requires MF_FACTOR and quadratic degree == 2.
    ld a,(mt_flags)
    bit 4,a
    jp z,.sfail
    ld hl,(gen_base)
    ld de,MT_LVAR
    add hl,de
    push hl
    pop ix
    ld hl,(gen_base)
    ld de,MT_LCOE
    add hl,de
    push hl
    pop iy
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    call mt_parse_poly
    jp nz,.sfail
    ld a,(mt_nvars)
    cp a,1
    jp nz,.sfail
    ld a,(mt_maxdeg)
    cp a,2
    jp nz,.sfail
    ; Copy L[0..2] -> D[0..2]
    ld hl,(gen_base)
    ld de,MT_LCOE
    add hl,de
    push hl
    ld hl,(gen_base)
    ld de,MT_DCOE
    add hl,de
    ex de,hl
    pop hl
    ld bc,9
    ldir

.got_D:
    ld hl,(gen_base)
    ld de,MT_LVAR
    add hl,de
    ld a,(hl)
    ld (mt_var),a
    ; Load a = D[2], b = D[1], c = D[0]
    ld hl,(gen_base)
    ld de,MT_DCOE
    add hl,de
    ld de,(hl)
    ld (mt_qc),de
    inc hl
    inc hl
    inc hl
    ld de,(hl)
    ld (mt_qb),de
    inc hl
    inc hl
    inc hl
    ld de,(hl)
    ld (mt_qa),de

    ; Check if linear (a == 0)
    ld hl,(mt_qa)
    ld a,h
    or a,l
    jp nz,.quadratic
    ld a,(mt_qa+2)
    or a,a
    jp nz,.quadratic

    ; Linear: A = D[1], B = -D[0]
    ld a,(mt_eqcnt)
    cp a,1
    jp nz,.sfail
    ld hl,(mt_qb)
    ld (mt_la),hl
    ld hl,(mt_qc)
    call mt_neg24
    ld (mt_lb),hl
    ; Check A == 0
    ld hl,(mt_la)
    ld a,h
    or a,l
    jr nz,.lin_nz
    ld a,(mt_la+2)
    or a,a
    jr nz,.lin_nz
    ; A == 0
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    call mt_put_str
    ld hl,(mt_lb)
    ld a,h
    or a,l
    jr nz,.lin_nosol
    ld a,(mt_lb+2)
    or a,a
    jr nz,.lin_nosol
    ld hl,mt_s_inf
    call mt_put_str
    xor a,a
    ret
.lin_nosol:
    ld hl,mt_s_nosol
    call mt_put_str
    xor a,a
    ret
.lin_nz:
    ; Normalize A > 0
    ld hl,(mt_la)
    call mt_isneg24
    jr nc,.lin_pos
    call mt_neg24
    ld (mt_la),hl
    ld hl,(mt_lb)
    call mt_neg24
    ld (mt_lb),hl
.lin_pos:
    ; "<expr> -> "
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    call mt_put_str
    ld hl,mt_s_arrow
    call mt_put_str
    ; If A != 1, emit "<A><v>=<B> -> "
    ld hl,(mt_la)
    ld de,1
    or a,a
    sbc hl,de
    jr z,.lin_ans
    ld hl,(mt_la)
    call mt_put_s24
    ld a,(mt_var)
    call mt_put_ch
    ld a,'='
    call mt_put_ch
    ld hl,(mt_lb)
    call mt_put_s24
    ld hl,mt_s_arrow
    call mt_put_str
.lin_ans:
    ld a,(mt_var)
    call mt_put_ch
    ld a,'='
    call mt_put_ch
    ld hl,(mt_lb)
    ld de,(mt_la)
    call mt_put_frac
    ld hl,mt_s_slvq
    call mt_put_str
    xor a,a
    ret

.quadratic:
    ; Normalize a > 0
    ld hl,(mt_qa)
    call mt_isneg24
    jr nc,.qa_pos
    call mt_neg24
    ld (mt_qa),hl
    ld hl,(mt_qb)
    call mt_neg24
    ld (mt_qb),hl
    ld hl,(mt_qc)
    call mt_neg24
    ld (mt_qc),hl
.qa_pos:
    ; Bound |a|, |b|, |c| <= 500
    ld de,500
    ld hl,(mt_qa)
    call mt_chk_abs
    jp c,.sfail
    ld hl,(mt_qb)
    call mt_chk_abs
    jp c,.sfail
    ld hl,(mt_qc)
    call mt_chk_abs
    jp c,.sfail
    ; disc = b*b - 4*a*c
    ld hl,(mt_qb)
    ld de,(mt_qb)
    call mt_s24_mul
    jp c,.sfail
    ld (mt_disc),hl
    ld hl,(mt_qa)
    ld de,(mt_qc)
    call mt_s24_mul
    jp c,.sfail
    ld de,4
    call mt_s24_mul
    jp c,.sfail
    ex de,hl
    ld hl,(mt_disc)
    or a,a
    sbc hl,de
    ld (mt_disc),hl

    ; If disc < 0: "<expr>: D=<disc> < 0, no real roots."
    call mt_isneg24
    jr nc,.qd_nonneg
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    call mt_put_str
    ld hl,mt_s_deq
    call mt_put_str
    ld hl,(mt_disc)
    call mt_put_s24
    ld hl,mt_s_noreal
    call mt_put_str
    xor a,a
    ret

.qd_nonneg:
    ld hl,(mt_disc)
    call mt_u24_isqrt
    ld (mt_qs),hl
    ld de,(mt_qs)
    call mt_u24_mul             ; HL = s*s
    ld de,(mt_disc)
    or a,a
    sbc hl,de
    jp nz,.q_irrat

    ; Perfect square! den = 2*a, n1 = -b + s, n2 = -b - s
    ld hl,(mt_qa)
    add hl,hl
    ld (mt_qden),hl
    ld hl,(mt_qb)
    call mt_neg24
    ld de,(mt_qs)
    push hl
    add hl,de
    ld (mt_qn1),hl
    pop hl
    or a,a
    sbc hl,de
    ld (mt_qn2),hl

    ; disc == 0 -> double root
    ld hl,(mt_disc)
    ld a,h
    or a,l
    jr nz,.q_two
    ld a,(mt_disc+2)
    or a,a
    jr nz,.q_two
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    call mt_put_str
    ld hl,mt_s_dbl
    call mt_put_str
    ld a,(mt_var)
    call mt_put_ch
    ld a,'='
    call mt_put_ch
    ld hl,(mt_qn1)
    ld de,(mt_qden)
    call mt_put_frac
    ld hl,mt_s_dblq
    call mt_put_str
    xor a,a
    ret

.q_two:
    ; Check factoring format: MF_FACTOR and a == 1 and n1%den==0 and n2%den==0
    ld a,(mt_flags)
    bit 4,a
    jp z,.q_roots
    ld hl,(mt_qa)
    ld de,1
    or a,a
    sbc hl,de
    jp nz,.q_roots
    ; Check n1 % den == 0
    ld hl,(mt_qn1)
    call mt_abs24
    push af
    ld de,(mt_qden)
    call mt_u24_divmod
    ld a,d
    or a,e
    jp nz,.q_f_pop
    pop af
    jr nc,.r1p
    call mt_neg24
.r1p:
    ld (mt_qr1),hl
    ; Check n2 % den == 0
    ld hl,(mt_qn2)
    call mt_abs24
    push af
    ld de,(mt_qden)
    call mt_u24_divmod
    ld a,d
    or a,e
    jp nz,.q_f_pop
    pop af
    jr nc,.r2p
    call mt_neg24
.r2p:
    ld (mt_qr2),hl
    ; "<expr> = <f1><f2>, roots <v>=<r1>, <r2>."
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    call mt_put_str
    ld hl,mt_s_eqsp
    call mt_put_str
    ld hl,(mt_qr1)
    call mt_put_linfac
    ld hl,(mt_qr2)
    call mt_put_linfac
    ld hl,mt_s_cmroots
    call mt_put_str
    ld a,(mt_var)
    call mt_put_ch
    ld a,'='
    call mt_put_ch
    ld hl,(mt_qr1)
    call mt_put_s24
    ld a,','
    call mt_put_ch
    ld a,' '
    call mt_put_ch
    ld hl,(mt_qr2)
    call mt_put_s24
    ld hl,mt_s_easyq
    call mt_put_str
    xor a,a
    ret
.q_f_pop:
    pop af
.q_roots:
    ; "<expr>: D=<disc>, roots <v>=<r1> and <v>=<r2>."
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    call mt_put_str
    ld hl,mt_s_deq
    call mt_put_str
    ld hl,(mt_disc)
    call mt_put_s24
    ld hl,mt_s_cmroots
    call mt_put_str
    ld a,(mt_var)
    call mt_put_ch
    ld a,'='
    call mt_put_ch
    ld hl,(mt_qn1)
    ld de,(mt_qden)
    call mt_put_frac
    ld hl,mt_s_and
    call mt_put_str
    ld a,(mt_var)
    call mt_put_ch
    ld a,'='
    call mt_put_ch
    ld hl,(mt_qn2)
    ld de,(mt_qden)
    call mt_put_frac
    ld hl,mt_s_easyq
    call mt_put_str
    xor a,a
    ret

.q_irrat:
    ; "<expr>: D=<disc>, <v>=(<-b>+/-sqrt(<disc>))/<2a>."
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    call mt_put_str
    ld hl,mt_s_deq
    call mt_put_str
    ld hl,(mt_disc)
    call mt_put_s24
    ld a,','
    call mt_put_ch
    ld a,' '
    call mt_put_ch
    ld a,(mt_var)
    call mt_put_ch
    ld a,'='
    call mt_put_ch
    ld a,'('
    call mt_put_ch
    ld hl,(mt_qb)
    call mt_neg24
    call mt_put_s24
    ld hl,mt_s_pmsq
    call mt_put_str
    ld hl,(mt_disc)
    call mt_put_s24
    ld hl,mt_s_rprpsl
    call mt_put_str
    ld hl,(mt_qa)
    add hl,hl
    call mt_put_s24
    ld hl,mt_s_irrq
    call mt_put_str
    xor a,a
    ret
.sfail:
    or a,1
    ret

; Emit linear factor for integer root HL with var (mt_var):
; 0 -> <v>, >0 -> (<v>-r), <0 -> (<v>+|r|).
mt_put_linfac:
    ld a,h
    or a,l
    jr nz,.nz
    ld (mt_tmp3),hl
    ld a,(mt_tmp3+2)
    or a,a
    jr nz,.nz
    ld a,(mt_var)
    jp mt_put_ch
.nz:
    ld a,'('
    call mt_put_ch
    ld a,(mt_var)
    call mt_put_ch
    call mt_abs24
    jr c,.neg
    ld a,'-'
    call mt_put_ch
    jr .num
.neg:
    ld a,'+'
    call mt_put_ch
.num:
    call mt_put_s24
    ld a,')'
    jp mt_put_ch

; ------------------------------------------------------------ Handler 6: exact rational eval

mt_do_eval:
    ; Verify no letters, no '=', and at least one of "+-*/^".
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    ld (mt_ep),hl
    ld b,0
.echk:
    ld a,(hl)
    or a,a
    jr z,.echk_d
    call mt_isalpha
    jp c,.efail
    cp a,'='
    jp z,.efail
    cp a,'+'
    jr z,.eop
    cp a,'-'
    jr z,.eop
    cp a,'*'
    jr z,.eop
    cp a,'/'
    jr z,.eop
    cp a,'^'
    jr nz,.enx
.eop:
    ld b,1
.enx:
    inc hl
    jr .echk
.echk_d:
    ld a,b
    or a,a
    jr z,.efail
    xor a,a
    ld (mt_edep),a
    call mt_ev_expr
    jr c,.efail
    ; Ensure entire expression was consumed
    ld iy,(mt_ep)
    ld a,(iy+0)
    or a,a
    jr nz,.efail
    ; Save result (HL=num, DE=den) and format "<expr> = <frac>."
    push hl
    push de
    ld hl,(gen_base)
    ld de,MT_EXPR
    add hl,de
    call mt_put_str
    ld hl,mt_s_eqsp
    call mt_put_str
    pop de
    pop hl
    call mt_put_frac
    ld hl,mt_s_evq
    call mt_put_str
    xor a,a
    ret
.efail:
    or a,1
    ret

; Recursive-descent rational parser: returns HL=num, DE=den, CF=1 on error.
mt_ev_expr:
    call mt_ev_term
    ret c
.lp:
    ld iy,(mt_ep)
    ld a,(iy+0)
    cp a,'+'
    jr z,.op
    cp a,'-'
    jr z,.op
    or a,a
    ret
.op:
    inc iy
    ld (mt_ep),iy
    push af                     ; save op
    push hl                     ; save n1
    push de                     ; save d1
    call mt_ev_term
    jr c,.err3
    ; HL=n2, DE=d2
    ld (mt_rn2),hl
    ld (mt_rd2),de
    pop de                      ; d1
    pop hl                      ; n1
    pop af                      ; op
    cp a,'-'
    jr nz,.add
    push hl
    ld hl,(mt_rn2)
    call mt_neg24
    ld (mt_rn2),hl
    pop hl
.add:
    call mt_rat_add
    ret c
    jr .lp
.err3:
    pop de
    pop hl
    pop af
    scf
    ret

mt_ev_term:
    call mt_ev_unary
    ret c
.lp:
    ld iy,(mt_ep)
    ld a,(iy+0)
    cp a,'*'
    jr z,.op
    cp a,'/'
    jr z,.op
    or a,a
    ret
.op:
    inc iy
    ld (mt_ep),iy
    push af
    push hl
    push de
    call mt_ev_unary
    jr c,.err3
    ld (mt_rn2),hl
    ld (mt_rd2),de
    pop de
    pop hl
    pop af
    cp a,'/'
    jr nz,.mul
    ; Invert (rn2, rd2): fail if rn2 == 0
    push hl
    push de
    ld hl,(mt_rn2)
    ld a,h
    or a,l
    jr nz,.inv_ok
    ld a,(mt_rn2+2)
    or a,a
    jr z,.err_inv
.inv_ok:
    ld de,(mt_rd2)
    call mt_isneg24
    jr nc,.inv_p
    call mt_neg24
    ex de,hl
    call mt_neg24
    ex de,hl
.inv_p:
    ld (mt_rd2),hl              ; new den = |rn2|
    ld (mt_rn2),de              ; new num = sign * rd2
    pop de
    pop hl
.mul:
    call mt_rat_mul
    ret c
    jr .lp
.err_inv:
    pop de
    pop hl
    scf
    ret
.err3:
    pop de
    pop hl
    pop af
    scf
    ret

mt_ev_unary:
    ld a,(mt_edep)
    cp a,16
    jr nc,.ufail
    inc a
    ld (mt_edep),a
    ld iy,(mt_ep)
    ld a,(iy+0)
    cp a,'-'
    jr z,.neg
    cp a,'+'
    jr z,.pos
    call mt_ev_pow
    jr .udone
.pos:
    inc iy
    ld (mt_ep),iy
    call mt_ev_unary
    jr .udone
.neg:
    inc iy
    ld (mt_ep),iy
    call mt_ev_unary
    jr c,.udone
    call mt_neg24
    or a,a
.udone:
    push af
    ld a,(mt_edep)
    dec a
    ld (mt_edep),a
    pop af
    ret
.ufail:
    scf
    ret

mt_ev_pow:
    call mt_ev_atom
    ret c
    ld iy,(mt_ep)
    ld a,(iy+0)
    cp a,'^'
    jr z,.do_pow
    or a,a
    ret
.do_pow:
    inc iy
    ld (mt_ep),iy
    push hl                     ; base num
    push de                     ; base den
    call mt_ev_unary
    jr c,.p_err2
    ; Require den == 1 and 0 <= num <= 16
    ld a,e
    cp a,1
    jr nz,.p_err2
    ld a,d
    or a,a
    jr nz,.p_err2
    ld (mt_tmp3),de
    ld a,(mt_tmp3+2)
    or a,a
    jr nz,.p_err2
    call mt_isneg24
    jr c,.p_err2
    ld de,17
    call mt_ucmp24
    jr nc,.p_err2
    ld a,l                      ; exp = 0..16
    pop de                      ; base den
    pop hl                      ; base num
    ld (mt_rn2),hl
    ld (mt_rd2),de
    ld hl,1
    ld de,1
    or a,a
    ret z                       ; x^0 = 1
    ld b,a
.plp:
    push bc
    call mt_rat_mul
    pop bc
    ret c
    djnz .plp
    or a,a
    ret
.p_err2:
    pop de
    pop hl
    scf
    ret

mt_ev_atom:
    ld iy,(mt_ep)
    ld a,(iy+0)
    or a,a
    jp z,.afail
    cp a,'('
    jr nz,.anum
    inc iy
    ld (mt_ep),iy
    ld a,(mt_edep)
    cp a,16
    jp nc,.afail
    inc a
    ld (mt_edep),a
    call mt_ev_expr
    push af
    ld a,(mt_edep)
    dec a
    ld (mt_edep),a
    pop af
    ret c
    ld iy,(mt_ep)
    ld a,(iy+0)
    cp a,')'
    jr nz,.afail
    inc iy
    ld (mt_ep),iy
    or a,a
    ret
.anum:
    call mt_isdigit
    jr nc,.afail
    ld hl,0
.dlp:
    ld iy,(mt_ep)
    ld a,(iy+0)
    call mt_isdigit
    jr nc,.adone
    ; hl = hl * 10 + digit
    ld de,10
    call mt_u24_mul
    ret c
    ld a,(iy+0)
    sub a,'0'
    ld de,0
    ld e,a
    add hl,de
    ld de,2000001
    call mt_ucmp24
    jr nc,.afail
    inc iy
    ld (mt_ep),iy
    jr .dlp
.adone:
    ld de,1
    or a,a
    ret
.afail:
    scf
    ret

; Rational add: (HL/DE) + (mt_rn2/mt_rd2) -> (HL/DE), CF=1 on overflow.
mt_rat_add:
    ld (mt_rn1),hl
    ld (mt_rd1),de
    ; Fast integer path: d1 == 1 and d2 == 1
    call mt_both_den1
    jr nz,.frac
    ld hl,(mt_rn1)
    ld de,(mt_rn2)
    add hl,de
    ld de,2000000
    call mt_chk_abs
    ret c
    ld de,1
    or a,a
    ret
.frac:
    call mt_chk_frac_bounds
    ret c
    ; num = n1*d2 + n2*d1, den = d1*d2
    ld hl,(mt_rn1)
    ld de,(mt_rd2)
    call mt_s24_mul
    ret c
    ld (mt_racc),hl
    ld hl,(mt_rn2)
    ld de,(mt_rd1)
    call mt_s24_mul
    ret c
    ld de,(mt_racc)
    add hl,de
    ld (mt_racc),hl
    ld hl,(mt_rd1)
    ld de,(mt_rd2)
    call mt_u24_mul
    ret c
    ex de,hl                    ; DE = den
    ld hl,(mt_racc)             ; HL = num
    jp mt_norm_rat

; Rational mul: (HL/DE) * (mt_rn2/mt_rd2) -> (HL/DE), CF=1 on overflow.
mt_rat_mul:
    ld (mt_rn1),hl
    ld (mt_rd1),de
    call mt_both_den1
    jr nz,.frac
    ld hl,(mt_rn1)
    ld de,(mt_rn2)
    call mt_s24_mul
    ret c
    ld de,2000000
    call mt_chk_abs
    ret c
    ld de,1
    or a,a
    ret
.frac:
    call mt_chk_frac_bounds
    ret c
    ld hl,(mt_rn1)
    ld de,(mt_rn2)
    call mt_s24_mul
    ret c
    ld (mt_racc),hl
    ld hl,(mt_rd1)
    ld de,(mt_rd2)
    call mt_u24_mul
    ret c
    ex de,hl
    ld hl,(mt_racc)
    jp mt_norm_rat

; Z if mt_rd1 == 1 and mt_rd2 == 1.
mt_both_den1:
    ld hl,(mt_rd1)
    ld de,1
    or a,a
    sbc hl,de
    ret nz
    ld hl,(mt_rd2)
    or a,a
    sbc hl,de
    ret

; Check |rn1|, |rn2|, rd1, rd2 <= 2000. CF=1 if any exceeds.
mt_chk_frac_bounds:
    ld de,2000
    ld hl,(mt_rn1)
    call mt_chk_abs
    ret c
    ld hl,(mt_rn2)
    call mt_chk_abs
    ret c
    ld hl,(mt_rd1)
    call mt_chk_abs
    ret c
    ld hl,(mt_rd2)
    jp mt_chk_abs

; Normalize (HL=num, DE=den): reduce by gcd, enforce bounds. CF=1 on error.
mt_norm_rat:
    ld a,d
    or a,e
    jr nz,.dnz
    ld (mt_tmp3),de
    ld a,(mt_tmp3+2)
    or a,a
    jp z,.nfail
.dnz:
    ex de,hl
    call mt_isneg24
    ex de,hl
    jr nc,.dp
    call mt_neg24
    ex de,hl
    call mt_neg24
    ex de,hl
.dp:
    ld (mt_fn),hl
    ld (mt_fd),de
    call mt_u24_gcd
    ld (mt_fg),hl
    ld hl,(mt_fn)
    call mt_abs24
    push af
    ld de,(mt_fg)
    call mt_u24_divmod
    pop af
    jr nc,.np
    call mt_neg24
.np:
    ld (mt_fn),hl
    ld hl,(mt_fd)
    ld de,(mt_fg)
    call mt_u24_divmod
    ld (mt_fd),hl
    ; Bounds check
    ld de,1
    or a,a
    sbc hl,de
    jr z,.chk_int
    ld de,2000
    ld hl,(mt_fn)
    call mt_chk_abs
    ret c
    ld hl,(mt_fd)
    call mt_chk_abs
    ret c
    jr .ok
.chk_int:
    ld de,2000000
    ld hl,(mt_fn)
    call mt_chk_abs
    ret c
.ok:
    ld hl,(mt_fn)
    ld de,(mt_fd)
    or a,a
    ret
.nfail:
    scf
    ret

; ------------------------------------------------------------ strings & scratch

mt_s_tell:     db "tell me the answer",0
mt_s_give:     db "give me the answer",0
mt_s_var:      db "variable",0
mt_s_unk:      db "unknown",0
mt_s_deriv:    db "derivative",0
mt_s_diff:     db "differentiate",0
mt_s_ddx:      db "d/dx",0
mt_s_integ:    db "integral",0
mt_s_intg2:    db "integrate",0
mt_s_anti:     db "antiderivative",0
mt_s_deg:      db "degree",0
mt_s_terms:    db "terms",0
mt_s_mono:     db "monomial",0
mt_s_bino:     db "binomial",0
mt_s_trino:    db "trinomial",0
mt_s_poly:     db "polynomial",0
mt_s_coeff:    db "coefficient",0
mt_s_fact:     db "factor",0
mt_s_solve:    db "solve",0
mt_s_roots:    db "roots",0
mt_s_zeros:    db "zeros",0
mt_s_find:     db "find ",0
mt_s_whatis:   db "what is",0
mt_s_calc:     db "calculate",0
mt_s_comp:     db "compute",0
mt_s_eval:     db "evaluate",0
mt_s_simp:     db "simplify",0
mt_s_eqs:      db "equals",0
mt_s_eqch:     db "=",0
mt_s_equat:    db "equation",0

mt_s_0vars:    db "0 variables in ",0
mt_s_const:    db ". Not a single letter. Brilliant.",0
mt_s_1var:     db "1 variable (",0
mt_s_nvars:    db " variables (",0
mt_s_in:       db ") in ",0
mt_s_noeq:     db " Also that's an expression, not an equation. You're welcome.",0
mt_s_hasdeg:   db " has degree ",0
mt_s_term_sp:  db " term (",0
mt_s_terms_sp: db " terms (",0
mt_s_rpcm:     db "), ",0
mt_s_var_dot:  db " variable. Fancy.",0
mt_s_vars_dot: db " variables. Fancy.",0
mt_s_dd:       db "d/d",0
mt_s_rpeq:     db ") = ",0
mt_s_intof:    db "Integral of ",0
mt_s_spd:      db " d",0
mt_s_eqsp:     db " = ",0
mt_s_cdot:     db "C. Riveting stuff.",0
mt_s_plusc:    db "+C. Don't forget the +C.",0
mt_s_inf:      db ": infinite solutions. Timey-wimey.",0
mt_s_nosol:    db ": no solution. Even I can't fix that.",0
mt_s_arrow:    db " -> ",0
mt_s_deq:      db ": D=",0
mt_s_noreal:   db " < 0, no real roots. Imaginary, like your study habits.",0
mt_s_dbl:      db ": D=0, double root ",0
mt_s_cmroots:  db ", roots ",0
mt_s_and:      db " and ",0
mt_s_pmsq:     db "+/-sqrt(",0
mt_s_rprpsl:   db "))/",0
mt_s_drvq:     db ". Calculus on 48 MHz. Geronimo.",0
mt_s_slvq:     db ". You're literally holding a graphing calculator.",0
mt_s_dblq:     db ". Twice the fun.",0
mt_s_easyq:    db ". Easy.",0
mt_s_irrq:     db ". Not pretty, still right.",0
mt_s_evq:      db ". Glad we spun up a neural network for that.",0

mt_txt:    dl 0
mt_ndl:    dl 0
mt_tokp:   dl 0
mt_wp:     dl 0
mt_wnxt:   dl 0
mt_out0:   dl 0
mt_outp:   dl 0
mt_oute:   dl 0
mt_savep:  dl 0
mt_tmp3:   dl 0
mt_mul_a:  dl 0
mt_mul_b:  dl 0
mt_div_n:  dl 0
mt_div_d:  dl 0
mt_sq_n:   dl 0
mt_sq_r:   dl 0
mt_sq_b:   dl 0
mt_fn:     dl 0
mt_fd:     dl 0
mt_fg:     dl 0
mt_pp:     dl 0
mt_pvbuf:  dl 0
mt_pcbuf:  dl 0
mt_tcoeff: dl 0
mt_tp:     dl 0
mt_eqp:    dl 0
mt_dp:     dl 0
mt_qa:     dl 0
mt_qb:     dl 0
mt_qc:     dl 0
mt_la:     dl 0
mt_lb:     dl 0
mt_disc:   dl 0
mt_qs:     dl 0
mt_qden:   dl 0
mt_qn1:    dl 0
mt_qn2:    dl 0
mt_qr1:    dl 0
mt_qr2:    dl 0
mt_ep:     dl 0
mt_rn1:    dl 0
mt_rd1:    dl 0
mt_rn2:    dl 0
mt_rd2:    dl 0
mt_racc:   dl 0
mt_flags:  db 0
mt_smath:  db 0
mt_ntok:   db 0
mt_ri:     db 0
mt_rl:     db 0
mt_bl:     db 0
mt_br:     db 0
mt_nterms: db 0
mt_maxdeg: db 0
mt_nvars:  db 0
mt_tsign:  db 0
mt_hdig:   db 0
mt_hvar:   db 0
mt_tdeg:   db 0
mt_vch:    db 0
mt_tcnt:   db 0
mt_trem:   db 0
mt_fdeg:   db 0
mt_fneg:   db 0
mt_any:    db 0
mt_var:    db 0
mt_eqcnt:  db 0
mt_ldeg:   db 0
mt_edep:   db 0
