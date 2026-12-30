; ------------------------------------------------------------ ML-DSA-44
; FIPS 204 verification for dev packs. The kernels are lwip-ce's
; src/tls/core/primitives/mldsa.s (verify subset), converted from GAS syntax
; and otherwise unchanged; md_verify is mldsa.c's verify_core and
; tls_mldsa44_verify (pure, external interface) by hand. The NTT overlay runs
; from the cursor RAM like sha3_f, so NORMAL callers run gen_hot afterwards.
; Kernels take C-style stack arguments and keep IX, IY.

MLDSA_Q := 8380417
MLDSA_F_MONT2 := 229344  ; 256^-1 * 2^46 mod q: d_mont gives * f * 2^23
MLDSA_F_MONT1 := 32768  ; 256^-1 * 2^23 mod q: d_mont gives * f
MLDSA_TAU := 39


mldsa_load:
    ld hl,md_image
    ld de,CURSOR_RAM
    ld bc,md_code
    ldir
    xor a,a
    ld (d_t + 3),a  ; d_t+3 is the permanent zero byte
    ret

md_ntt:
    push ix
    push iy
    call mldsa_load
    ld iy,0
    add iy,sp
    ld hl,(iy+9)
    ld (d_f),hl
    ld hl,md_zetas + 3  ; k starts at 1
    ld (d_z),hl
    call d_ntt
    jp mldsa_exit

md_invntt:
    push ix
    push iy
    call mldsa_load
    ld hl,MLDSA_F_MONT2
mldsa_invntt_common:
    ld (d_scale),hl
    ld iy,0
    add iy,sp
    ld hl,(iy+9)
    ld (d_f),hl
    ld hl,md_zetas + 3 * 256  ; k starts at 255 (pre-decrement)
    ld (d_z),hl
    call d_invntt
    jr mldsa_exit

md_pointwise_acc:
    push ix
    push iy
    call mldsa_load
    ld iy,0
    add iy,sp
    ld hl,(iy+9)
    ld (d_f),hl  ; acc
    ld ix,(iy+12)  ; a
    ld iy,(iy+15)  ; b
    call d_pointwise
    jr mldsa_exit

md_sparse_acc:
    push ix
    push iy
    call mldsa_load
    ld iy,0
    add iy,sp
    ld hl,(iy+9)
    ld (d_f),hl  ; out
    ld hl,(iy+12)
    ld (d_start),hl  ; in
    ld hl,(iy+15)
    ld (d_z),hl  ; cpos
    ld hl,(iy+18)
    ld (d_len3),hl  ; csgn
    call d_sparse
mldsa_exit:
 ; wipe operand scratch (holds secret-derived values)
    ld hl,d_wipe_start
    ld de,d_wipe_start + 1
    ld bc,d_wipe_end - d_wipe_start - 1
    ld (hl),0
    ldir
    pop iy
    pop ix
    ret

; ---------------------------------------------------------------------------
; Coefficient-wise kernels (normal .text; contract in mldsa.c, which holds
; the C reference). Each sets up IX as a frame: arguments at (ix+9),
; (ix+12), ...; 9 bytes of locals at (ix-9)..(ix-1), zeroed on exit:
;   (ix-3)..(ix-1)  mask scratch (g_addqmask) / constants
;   (ix-4)          256-iteration counter (starts at 0)
;   (ix-6)..(ix-5)  per-routine bytes
;   (ix-9)..(ix-7)  per-routine pointer
; Secret-dependent selects use sbc a,a masks; only public values (loop
; counters, flags passed by the caller, rejection-sampling outcomes and
; verify-side data) are branched on.
; ---------------------------------------------------------------------------

; Frame entry: IX = frame, 9 zeroed local bytes. Called, so it pops its own
; return address and jumps back.
g_enter:
    pop de  ; return address
    push ix
    push iy
    ld ix,0
    add ix,sp
    ld hl,0
    push hl
    push hl
    push hl
    ex de,hl
    jp (hl)

; Frame exit: wipes the locals, returns from the kernel (HL preserved).
g_exit:
    ld de,0
    ld (ix-3),de
    ld (ix-6),de
    ld (ix-9),de
    ld sp,ix
    pop iy
    pop ix
    ret

; HL += q iff HL < 0 (signed, HL > -q). Clobbers AF, DE.
g_fixneg:
    push hl
    add hl,hl
    sbc a,a  ; $FF iff negative
    pop hl
; HL += q & A (A = 0 or $FF; q = $7FE001). Clobbers AF, DE.
g_addqmask:
    ld e,a
    and a,$7F
    ld (ix-1),a
    ld a,e
    and a,$E0
    ld (ix-2),a
    ld a,e
    and a,$01
    ld (ix-3),a
    ld de,(ix-3)
    add hl,de
    ret

; void tls_mldsa_unpack(uint24_t out[256], const uint8_t *in, unsigned bits,
;                       int b, int canon)
; Bit-serial from the last field down: C holds the current input byte
; shifted left with a sentinel 1 below its unread bits (C = 0 after a shift
; means the sentinel left and a new byte is due); each bit goes into HL
; with adc hl,hl, so a field arrives MSB first. DE walks the input down.
md_unpack:
    call g_enter
    ld hl,(ix+15)  ; bits
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl  ; 32 * bits = input bytes
    ld de,(ix+12)
    add hl,de
    dec hl
    ex de,hl  ; DE = last input byte
    ld iy,(ix+9)
    ld bc,3 * 255
    add iy,bc  ; IY = &out[255]
    ld c,0  ; no bits buffered
.u_field:
    or a,a
    sbc hl,hl
    ld b,(ix+15)
.u_bit:
    sla c
    jr z,.u_refill
.u_got:
    adc hl,hl
    djnz .u_bit
    push de
    ex de,hl
    ld hl,(ix+18)
    or a,a
    sbc hl,de  ; b - field
    bit 0,(ix+21)
    call nz,g_fixneg  ; canonical
    ld (iy+0),hl
    lea iy,iy-3
    pop de
    dec (ix-4)
    jr nz,.u_field
    jp g_exit
.u_refill:
    ld a,(de)
    dec de
    ld c,a
    scf
    rl c  ; carry = MSB, sentinel in bit 0
    jr .u_got

; void tls_mldsa_pack(uint8_t *out, const uint24_t in[256], unsigned bits, int b)
; From the last field down: each field is shifted left by 24 - bits so its
; MSB is bit 23, then its bits leave through carry into C (rl c), which
; holds a sentinel 1 that falls out when 8 bits are in. DE walks the
; output down from its last byte.
md_pack:
    call g_enter
    ld a,24
    sub a,(ix+15)
    ld (ix-5),a  ; 24 - bits
    ld a,(ix+18)
    or a,(ix+19)
    or a,(ix+20)
    ld (ix-6),a  ; nonzero iff b != 0
    ld hl,(ix+15)
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    ld de,(ix+9)
    add hl,de
    dec hl
    ex de,hl  ; DE = last output byte
    ld iy,(ix+12)
    ld bc,3 * 255
    add iy,bc  ; IY = &in[255]
    ld c,1  ; sentinel
.p_field:
    ld hl,(iy+0)
    ld a,(ix-6)
    or a,a
    jr z,.p_have
    push de
    ex de,hl
    ld hl,(ix+18)
    or a,a
    sbc hl,de  ; b - in[k]
    pop de
.p_have:
    lea iy,iy-3
    ld b,(ix-5)
.p_align:
    add hl,hl
    djnz .p_align
    ld b,(ix+15)
.p_bit:
    add hl,hl
    rl c
    jr c,.p_store
.p_next:
    djnz .p_bit
    dec (ix-4)
    jr nz,.p_field
    jp g_exit
.p_store:
    ld a,c
    ld (de),a
    dec de
    ld c,1
    jr .p_next

; void tls_mldsa_decompose_poly(uint24_t hi[256], uint24_t r[256], int keep)
;   x  = (r + gamma2 - 1) >> 11
;   r1 = (11x + ((3x) >> 8)) >> 10            (= (x * 2819) >> 18)
;   r0 = r - r1 * 190464                      (190464 = 744 << 8)
;   r1 = 44 -> r1 = 0, r0 -= 1
; >> 8 of a 24-bit value: push hl / inc sp / pop hl / dec sp (low 16 bits).
; The pop reads one byte above the pushed value and leaves it below SP for
; an instant, where an interrupt may overwrite it: that byte must be dead,
; so a junk slot is kept on top of the stack and r is re-read from memory.
md_decompose_poly:
    call g_enter
    ld hl,(ix+9)
    ld (ix-9),hl  ; hi
    push hl  ; junk slot (see above)
    ld iy,(ix+12)  ; r
.d_loop:
    ld hl,(iy+0)
    ld de,95231  ; gamma2 - 1
    add hl,de
    push hl
    inc sp
    pop hl
    dec sp  ; HL = (r + gamma2 - 1) >> 8 (low 16)
    srl h
    rr l
    srl h
    rr l
    srl h
    rr l  ; x <= 4138
    ld d,h
    ld e,l
    add hl,hl
    add hl,de  ; 3x
    ld a,h  ; (3x) >> 8
    ex de,hl  ; DE = 3x, HL = x
    add hl,hl
    add hl,hl
    add hl,hl  ; 8x
    add hl,de  ; 11x
    ld e,a
    ld d,0
    add hl,de  ; < 2^16
    ld a,h
    rrca
    rrca
    and a,$3F  ; r1 <= 44
    ld e,a
    ld b,a
    ld c,$E8
    mlt bc  ; r1 * $E8, BCU = 0
    add a,a
    add a,b
    ld b,a  ; BC = r1 * 744 < 2^15
    push bc
    dec sp
    pop hl  ; H = C, HLU = B, L = junk
    inc sp
    ld l,0  ; HL = r1 * 190464
    ex de,hl  ; DE = r1 * 190464, L = r1
    ld c,l
    ld hl,(iy+0)  ; r
    or a,a
    sbc hl,de  ; r0 in (-gamma2, gamma2]
    ld a,43
    sub a,c  ; borrow iff r1 = 44
    ex de,hl
    sbc hl,hl  ; m = -borrow
    ld a,l
    cpl
    and a,c  ; r1 & ~m
    add hl,de  ; r0 + m
    bit 0,(ix+15)
    jr nz,.d_keep
    ld (iy+0),hl
.d_keep:
    ld hl,(ix-9)
    ld (hl),a
    inc hl
    ld (hl),0
    inc hl
    ld (hl),0
    inc hl
    ld (ix-9),hl
    lea iy,iy+3
    dec (ix-4)
    jp nz,.d_loop
    jp g_exit

; unsigned tls_mldsa_rej_parse(uint24_t a[256], unsigned n, const uint8_t buf[168])
; Public data. Each candidate is written to a[n] first and kept (n + 1) only
; if < q; a[256] is never written.
md_rej_parse:
    call g_enter
    ld hl,(ix+12)
    push hl
    pop de
    add hl,hl
    add hl,de
    ld de,(ix+9)
    add hl,de
    push hl
    pop iy  ; &a[n]
    ld de,(ix+12)  ; n
    ld hl,(ix+15)  ; buf
    ld b,56
.r_loop:
    ld a,d
    dec a
    jr z,.r_done  ; n = 256
    ld a,(hl)
    ld (iy+0),a
    inc hl
    ld a,(hl)
    ld (iy+1),a
    ld c,a
    inc hl
    ld a,(hl)
    inc hl
    and a,$7F
    ld (iy+2),a
    cp a,$7F  ; q = $7FE001
    jr c,.r_ok
    ld a,c
    cp a,$E0
    jr c,.r_ok
    jr nz,.r_next
    ld a,(iy+0)
    or a,a
    jr nz,.r_next
.r_ok:
    lea iy,iy+3
    inc de
.r_next:
    djnz .r_loop
.r_done:
    ex de,hl
    jp g_exit

; void tls_mldsa_fold_t1(uint24_t acc[256], const uint24_t ct1[256])
; Public data (verify). x = ct1[n], |x| < 2^16: x = hi 2^10 + lo,
; x 2^13 = lo 2^13 + hi 2^23 = lo 2^13 + hi (2^13 - 1) (mod q).
md_fold_t1:
    call g_enter
    ld hl,(ix+9)
    ld (ix-9),hl  ; acc
    ld iy,(ix+12)  ; ct1
.f_loop:
    ld a,(iy+2)  ; $00 or $FF
    and a,$C0
    ld c,a
    ld a,(iy+1)
    rrca
    rrca
    and a,$3F
    or a,c  ; hi = x >> 10 in [-64, 63]
    ld (ix-5),a
    or a,a
    sbc hl,hl
    ld a,(iy+0)
    ld l,a
    ld a,(iy+1)
    and a,3
    ld h,a  ; lo
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl  ; lo << 13 <= q - 1
    ex de,hl
    ld a,(ix-5)
    bit 7,a
    jr z,.f_abs
    neg
.f_abs:
    or a,a
    sbc hl,hl
    ld l,a  ; |hi| <= 64
    push hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    pop bc
    or a,a
    sbc hl,bc  ; |hi| * 8191
    ex de,hl  ; HL = lo << 13, DE = |hi| * 8191
    bit 7,(ix-5)
    jr nz,.f_neg
    add hl,de  ; < q + 2^19
    ld de,MLDSA_Q
    or a,a
    sbc hl,de
    jr nc,.f_term
    add hl,de
    jr .f_term
.f_neg:
    or a,a
    sbc hl,de  ; > -q
    jr nc,.f_term
    ld de,MLDSA_Q
    add hl,de
.f_term:     ; HL = x 2^13 mod q
    ex de,hl
    ld hl,(ix-9)
    ld hl,(hl)
    add hl,de  ; < 2q
    ld de,MLDSA_Q
    or a,a
    sbc hl,de
    jr nc,.f_store
    add hl,de
.f_store:
    ex de,hl
    ld hl,(ix-9)
    ld (hl),de
    inc hl
    inc hl
    inc hl
    ld (ix-9),hl
    lea iy,iy+3
    dec (ix-4)
    jp nz,.f_loop
    jp g_exit

md_zetas:  ; zeta^BitRev8(k) * 2^23 mod q, zeta = 1753
 dl 8191, 4337571, 4152377, 4140091, 7267856, 3795857, 3533777, 7792080
 dl 7680160, 3490981, 5548051, 6297595, 6471454, 4037262, 7191630, 3557091
 dl 6945356, 6549201, 1503747, 1971164, 1832143, 5759350, 2493053, 2172826
 dl 683319, 4591870, 4334787, 5886079, 7516345, 7823867, 8371882, 966259
 dl 6699798, 7856828, 5030987, 5162816, 4137859, 7653209, 715236, 5523664
 dl 2005723, 6344840, 5932198, 7310896, 6914, 7119494, 5831596, 2666931
 dl 7378650, 4874454, 7896224, 2725992, 7356083, 7999772, 6871435, 1905914
 dl 1441970, 1670574, 2260648, 7029453, 3346691, 7589759, 2819343, 3448184
 dl 4624468, 6265959, 794849, 7965277, 6855356, 301413, 937227, 1126296
 dl 2272696, 2328044, 6506489, 4351935, 6279082, 5526218, 4706889, 884120
 dl 4426025, 6201552, 7468004, 5783208, 1516428, 7145603, 6595502, 8228267
 dl 6251266, 3876817, 7414660, 144757, 572134, 722827, 2573395, 6773559
 dl 369934, 4452614, 8004947, 1970211, 4190295, 5268348, 3078951, 2724820
 dl 876598, 6318032, 3014941, 1041205, 2427131, 539732, 5746653, 8246901
 dl 6613043, 8242533, 5211196, 160064, 5969615, 4713638, 4110938, 1803100
 dl 7777312, 4710889, 3075597, 8344869, 5722904, 1629220, 6949313, 645852
 dl 5978406, 2723744, 4914925, 138401, 2317728, 86223, 1582918, 7816947
 dl 4370778, 1985283, 4449683, 2674846, 5754661, 4248338, 2780222, 550275
 dl 6843584, 7958480, 4617553, 2718688, 2046968, 6118482, 4124652, 4254660
 dl 7838993, 4347790, 6223809, 2003160, 2137261, 4876639, 1798979, 1007793
 dl 3781677, 3994353, 3121527, 7946505, 4606122, 7408177, 5126575, 3601357
 dl 4637696, 1691161, 7426014, 2343095, 3739825, 2032069, 7059465, 7237774
 dl 3790019, 5272939, 6012205, 1826286, 6132153, 3162675, 2966326, 5661276
 dl 5267893, 3750689, 7359120, 3418119, 457423, 5125748, 6242666, 2385895
 dl 2829165, 5879857, 2221075, 1355859, 8301507, 410718, 397199, 4998893
 dl 3338013, 8178470, 127680, 2762585, 3743225, 8078519, 4846089, 7865632
 dl 6936100, 1919807, 1199658, 6039471, 1706095, 5899061, 5319963, 1454394
 dl 5264279, 7922431, 8252630, 2346511, 5681279, 1672764, 2497089, 7378455
 dl 3202193, 3264115, 3854033, 1048079, 4341843, 194510, 412555, 8152187
 dl 3059983, 4979239, 5528863, 6681876, 5889224, 7543492, 621475, 598128
 dl 2547668, 1321441, 572058, 4038431, 5974679, 8296669, 7696111, 1417091
 dl 7069894, 3477672, 2913410, 4727692, 891563, 6680880, 5399788, 822261

virtual at CURSOR_RAM
md_area::
d_base:

; HL in [0, 2q) -> HL mod q. Clobbers AF, BC; preserves DE.
d_csub:
    ld bc,MLDSA_Q
    or a,a
    sbc hl,bc
 ; fall through
; HL += q iff carry (the borrow of the preceding subtraction), branch-free.
; Clobbers AF, BC; preserves DE.
d_fix:
    sbc a,a  ; m = $FF iff borrow
    ld b,a
    and a,$7F
    ld (d_t + 2),a
    ld a,b
    ld bc,(d_t)  ; BCU = $7F & m
    ld c,a
    and a,$E0
    ld b,a  ; B = $E0 & m
    ld a,c
    and a,$01
    ld c,a  ; BC = q & m (q = $7FE001)
    add hl,bc
    ret

; HL = a, DE = b (both < q)  ->  HL = a*b*2^-23 mod q.
; Clobbers AF, BC, DE; preserves IX, IY.
d_mont:
    ld (d_a),hl
    ld (d_b),de  ; D = b1, E = b0 kept through c2
 ; c0 = a0 b0
    ld b,l
    ld c,e
    mlt bc
    ld a,c
    ld (d_p),a  ; P byte 0
    or a,a
    sbc hl,hl
    ld l,b  ; R = c0 >> 8
 ; c1 = a0 b1 + a1 b0
    ld a,(d_a)
    ld b,a
    ld c,d
    mlt bc
    add hl,bc
    ld a,(d_a + 1)
    ld b,a
    ld c,e
    mlt bc
    add hl,bc
    ld (d_t),hl
    ld a,l
    ld (d_p + 1),a  ; P byte 1
    ld hl,(d_t + 1)  ; R >>= 8
 ; c2 = a0 b2 + a1 b1 + a2 b0
    ld a,(d_a)
    ld b,a
    ld a,(d_b + 2)
    ld c,a
    mlt bc
    add hl,bc
    ld a,(d_a + 1)
    ld b,a
    ld c,d
    mlt bc
    add hl,bc
    ld a,(d_a + 2)
    ld b,a
    ld c,e
    mlt bc
    add hl,bc
    ld (d_t),hl
    ld a,l
    ld (d_p + 2),a  ; P byte 2: P_lo complete
    ld hl,(d_t + 1)  ; R >>= 8
 ; c3 = a1 b2 + a2 b1
    ld a,(d_a + 1)
    ld b,a
    ld a,(d_b + 2)
    ld c,a
    mlt bc
    add hl,bc
    ld a,(d_a + 2)
    ld b,a
    ld c,d
    mlt bc
    add hl,bc
 ; P_hi = R + (a2 b2 << 8)
    ld a,(d_a + 2)
    ld b,a
    ld a,(d_b + 2)
    ld c,a
    mlt bc  ; < 2^14
    ld (d_t + 1),bc  ; writes d_t+3 = BCU = 0
    xor a,a
    ld (d_t),a
    ld bc,(d_t)  ; c4 << 8
    add hl,bc
 ; HL = P >> 24 < 2^22. Reduction (R = 2^23); d_p becomes m in place.
    ld a,(d_p + 2)
    rla   ; carry = P bit 23
    adc hl,hl
    ld (d_ph),hl  ; P >> 23
    ld hl,(d_p)  ; L = p0, H = p1
    ld a,h
    and a,3
    ld h,a
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl  ; (x mod 2^10) << 5 (16 bits)
    ld a,(d_p + 2)
    and a,$7F
    ld c,a  ; x byte 2
    ld a,(d_p + 1)
    add a,l
    ld l,a
    ld (d_p + 1),a  ; m byte 1
    ld a,c
    adc a,h  ; M byte 2: bit 7 = k
    ld c,a
    and a,$7F
    ld h,a
    ld (d_p + 2),a  ; m byte 2: d_p = m
    srl h
    rr l
    srl h
    rr l  ; m >> 10
    ld de,0
    ld e,l
    ld d,h
    ld hl,(d_ph)
    ld a,c
    rla   ; carry = k
    adc hl,de  ; (P >> 23) + (m >> 10) + k < 2^24
    ld de,(d_p)  ; m
    or a,a
    sbc hl,de  ; t, borrow iff t < 0
    jp d_fix

; Forward NTT (Algorithm 41) on d_f, zetas from d_z upward.
d_ntt:
    ld a,1
    ld (d_grp),a
    ld a,128
    ld (d_len),a
.nlen:
    call d_setlen
.ngrp:
    ld hl,(d_z)
    ld de,(hl)
    inc hl
    inc hl
    inc hl
    ld (d_z),hl
    ld (d_zeta),de
    call d_setgrp
.nbf:
    ld hl,(iy+0)  ; f[j + len]
    ld de,(d_zeta)
    call d_mont  ; t = zeta * f[j + len]
    ex de,hl
    ld hl,(ix+0)  ; f[j]
    push hl
    add hl,de
    call d_csub
    ld (ix+0),hl  ; f[j] + t
    pop hl
    or a,a
    sbc hl,de
    call d_fix
    ld (iy+0),hl  ; f[j] - t
    lea ix,ix+3
    lea iy,iy+3
    ld hl,d_jcnt
    dec (hl)
    jr nz,.nbf
    ld (d_start),iy  ; next group starts after the upper half
    ld hl,d_gcnt
    dec (hl)
    jr nz,.ngrp
    ld hl,d_grp
    sla (hl)
    ld hl,d_len
    srl (hl)
    jr nz,.nlen
    ret

; Inverse NTT (Algorithm 42) on d_f, zetas from d_z downward (negated),
; then * f * 2^23.
d_invntt:
    ld a,128
    ld (d_grp),a
    ld a,1
    ld (d_len),a
.ilen:
    call d_setlen
.igrp:
    ld hl,(d_z)
    dec hl
    dec hl
    dec hl
    ld (d_z),hl
    ld de,(hl)
    ld hl,MLDSA_Q
    or a,a
    sbc hl,de  ; -zeta mod q (zetas[k] != 0 for k >= 1)
    ld (d_zeta),hl
    call d_setgrp
.ibf:
    ld hl,(ix+0)  ; f[j]
    ld de,(iy+0)  ; f[j + len]
    push hl
    add hl,de
    call d_csub
    ld (ix+0),hl  ; f[j] + f[j + len]
    pop hl
    or a,a
    sbc hl,de
    call d_fix  ; f[j] - f[j + len]
    ld de,(d_zeta)
    call d_mont
    ld (iy+0),hl
    lea ix,ix+3
    lea iy,iy+3
    ld hl,d_jcnt
    dec (hl)
    jr nz,.ibf
    ld (d_start),iy
    ld hl,d_gcnt
    dec (hl)
    jr nz,.igrp
    ld hl,d_grp
    srl (hl)
    ld hl,d_len
    sla (hl)
    jr nz,.ilen
    ld ix,(d_f)
    xor a,a
    ld (d_jcnt),a  ; 256 iterations
.iscale:
    ld hl,(ix+0)
    ld de,(d_scale)
    call d_mont
    ld (ix+0),hl
    lea ix,ix+3
    ld hl,d_jcnt
    dec (hl)
    jr nz,.iscale
    ret

; Layer setup: d_len3 = 3 * len, d_start = f, d_gcnt = groups.
d_setlen:
    ld hl,0
    ld a,(d_len)
    ld l,a
    ld de,0
    ld e,l
    add hl,hl
    add hl,de
    ld (d_len3),hl
    ld hl,(d_f)
    ld (d_start),hl
    ld a,(d_grp)
    ld (d_gcnt),a
    ret

; Group setup: IX = &f[start], IY = &f[start + len], d_jcnt = len.
d_setgrp:
    ld ix,(d_start)
    ld de,(d_len3)
    lea iy,ix+0
    add iy,de
    ld a,(d_len)
    ld (d_jcnt),a
    ret

; acc (d_f) += a (IX) o b (IY) * 2^-23, 256 coefficients.
d_pointwise:
    xor a,a
    ld (d_jcnt),a  ; 256 iterations
.pw:
    ld hl,(ix+0)
    ld de,(iy+0)
    call d_mont
    ex de,hl
    ld hl,(d_f)
    push hl
    ld hl,(hl)
    add hl,de
    call d_csub
    ex de,hl
    pop hl
    ld (hl),de
    inc hl
    inc hl
    inc hl
    ld (d_f),hl
    lea ix,ix+3
    lea iy,iy+3
    ld hl,d_jcnt
    dec (hl)
    jr nz,.pw
    ret

; out (d_f) += c * in (d_start); c = tau terms +-X^m, m from d_z (cpos),
; sign from d_len3 (csgn). X^m * in puts in[k] at k + m, negated past X^255.
; Each term is two loops totalling exactly 256 add/subs; the split and the
; add/sub order depend only on c. B counts (0 means 256).
d_sparse:
    ld a,MLDSA_TAU
    ld (d_gcnt),a
.sp:
    ld hl,(d_z)
    ld a,(hl)  ; m
    inc hl
    ld (d_z),hl
    ld (d_jcnt),a
    ld hl,0
    ld l,a
    ld de,0
    ld e,a
    add hl,hl
    add hl,de  ; 3m
    ld de,(d_f)
    add hl,de
    push hl
    pop ix  ; &out[m]
    ld iy,(d_start)  ; &in[0]
    ld hl,(d_len3)
    ld c,(hl)  ; sign
    inc hl
    ld (d_len3),hl
    ld a,(d_jcnt)
    neg
    ld b,a  ; 256 - m (0 -> 256)
    bit 7,c
    jr nz,.sneg
.pa:      ; out[k + m] += in[k]
    ld hl,(ix+0)
    ld de,(iy+0)
    add hl,de
    ld (ix+0),hl
    lea ix,ix+3
    lea iy,iy+3
    djnz .pa
    ld ix,(d_f)
    ld a,(d_jcnt)
    or a,a
    jr z,.snext
    ld b,a
.ps:      ; out[k] -= in[256 - m + k]
    ld hl,(ix+0)
    ld de,(iy+0)
    or a,a
    sbc hl,de
    ld (ix+0),hl
    lea ix,ix+3
    lea iy,iy+3
    djnz .ps
    jr .snext
.sneg:
.na:      ; out[k + m] -= in[k]
    ld hl,(ix+0)
    ld de,(iy+0)
    or a,a
    sbc hl,de
    ld (ix+0),hl
    lea ix,ix+3
    lea iy,iy+3
    djnz .na
    ld ix,(d_f)
    ld a,(d_jcnt)
    or a,a
    jr z,.snext
    ld b,a
.ns:      ; out[k] += in[256 - m + k]
    ld hl,(ix+0)
    ld de,(iy+0)
    add hl,de
    ld (ix+0),hl
    lea ix,ix+3
    lea iy,iy+3
    djnz .ns
.snext:
    ld hl,d_gcnt
    dec (hl)
    jp nz,.sp
    ret

md_code := $-$$
; Scratch (not copied; lives in the overlay tail after the code).
d_f: rb 3
d_z: rb 3
d_start: rb 3
d_len3: rb 3
d_len: rb 1
d_grp: rb 1
d_gcnt: rb 1
d_jcnt: rb 1
d_scale: rb 3
d_wipe_start:
d_zeta: rb 3
d_t: rb 4  ; d_t+3 must stay 0 (set on load, wiped to 0)
d_a: rb 3
d_b: rb 3
d_p: rb 3
d_ph: rb 3
d_wipe_end:
md_end := $-$$
    load md_bytes: md_code from $$
end virtual
assert md_end <= HOT_LIMIT
md_image: db md_bytes

; ------------------------------------------------------------ verify
MD_PK_LEN  := 1312
MD_SIG_LEN := 2420
MD_H_OFF   := 32+4*576             ; hint bytes in the signature
MD_LIM     := 131072-78            ; gamma1 - beta

; Workspace (MD_WS bytes, caller's): offsets, in md_vars order.
W_VHAT  := 0                       ; NTT(z), 4 polynomials
W_APOLY := W_VHAT+4*768            ; A[i][j], then -t1 row
W_ACC   := W_APOLY+768             ; row accumulator, then w1'
W_W1    := W_ACC+768               ; c * -t1, then r1
W_XBUF  := W_W1+768                ; one SHAKE128 block / w1Encode row
W_C     := W_XBUF+192              ; c in {-1, 0, 1}
W_CPOS  := W_C+256
W_CSGN  := W_CPOS+39
W_XOF   := W_CSGN+39               ; sponge: RejNTTPoly, SampleInBall
W_H     := W_XOF+SH_SIZE           ; sponge: mu, then c~'
W_MU    := W_H+SH_SIZE
W_SEED  := W_MU+64
W_CT2   := W_SEED+34
W_SIGNS := W_CT2+32
MD_WS   := W_SIGNS+8

md_offs:
    dl W_VHAT, W_APOLY, W_ACC, W_W1, W_XBUF, W_C, W_CPOS, W_CSGN
    dl W_XOF+2, W_H+2, W_MU, W_SEED, W_CT2, W_SIGNS
md_vars:
md_vhat:  dl 0
md_apoly: dl 0
md_acc:   dl 0
md_w1:    dl 0
md_xbuf:  dl 0
md_c:     dl 0
md_cpos:  dl 0
md_csgn:  dl 0
md_xof:   dl 0                     ; sponge states (context + 2)
md_h:     dl 0
md_mu:    dl 0
md_seed:  dl 0
md_ct2:   dl 0
md_signs: dl 0
MD_NVARS := ($-md_vars)/3
; Inputs.
md_pk:   dl 0                      ; 1312-byte public key
md_sig:  dl 0                      ; 2420-byte signature
md_msg:  dl 0                      ; message, md_mlen bytes (< 65536)
md_mlen: dl 0
md_ctx:  dl 0                       ; context string, md_clen bytes (set by
md_clen: db 0                       ; the caller: no static pointers, see keys.inc)
; State.
md_sp:   dl 0
md_hint: dl 0
md_t1p:  dl 0
md_zp:   dl 0
md_vp:   dl 0
md_n:    dl 0
md_i:    db 0
md_j:    db 0
md_byte: db 0
md_pre:  db 0, 0
md_dctx: db 'libaice-dev-pack-v1'
md_dctx_len := $-md_dctx

; HL = workspace (MD_WS bytes). A = 0 (Z) if md_sig is a valid signature of
; md_msg under md_pk with context md_ctx; else A = 6 (NZ). Public data only.
; Keeps IX, IY; clobbers the cursor RAM.
md_verify:
    push ix
    push iy
    ld (md_sp),sp
    ld ix,md_offs
    ld iy,md_vars
    ld b,MD_NVARS
.ptr:
    push hl
    ld de,(ix+0)
    add hl,de
    ld (iy+0),hl
    pop hl
    lea ix,ix+3
    lea iy,iy+3
    djnz .ptr
    ; tr = H(pk, 64); mu = H(tr || 0 || |ctx| || ctx || M, 64)
    ld iy,(md_h)
    ld a,136
    call sh_init
    ld hl,(md_pk)
    ld bc,MD_PK_LEN
    call sh_absorb
    call sh_final
    ld de,(md_mu)
    ld bc,64
    call sh_squeeze
    ld a,136
    call sh_init
    ld hl,(md_mu)
    ld bc,64
    call sh_absorb
    ld a,(md_clen)
    ld (md_pre+1),a
    ld hl,md_pre
    ld bc,2
    call sh_absorb
    ld bc,0
    ld a,(md_clen)
    ld c,a
    ld hl,(md_ctx)
    call sh_absorb
    ld hl,(md_mlen)
    push hl
    pop bc
    ld hl,(md_msg)
    call sh_absorb
    call sh_final
    ld de,(md_mu)
    ld bc,64
    call sh_squeeze
    ; HintBitUnpack must succeed (Algorithm 21): ends non-decreasing and
    ; <= 80, positions strictly increasing per row, unused bytes zero.
    ld hl,(md_sig)
    ld de,MD_H_OFF
    add hl,de
    ld (md_hint),hl
    push hl
    pop iy
    lea iy,iy+80                   ; the 4 row ends
    ld e,0                         ; index
    ld b,4
.hrow:
    ld c,(iy+0)                    ; end
    ld a,c
    cp a,e
    jp c,md_bad
    cp a,81
    jp nc,md_bad
    ld d,e                         ; first of the row
.hpos:
    ld a,e
    cp a,c
    jr z,.hnext
    cp a,d
    jr z,.hstep
    dec hl
    ld a,(hl)
    inc hl
    cp a,(hl)
    jp nc,md_bad                   ; y[index - 1] >= y[index]
.hstep:
    inc hl
    inc e
    jr .hpos
.hnext:
    inc iy
    djnz .hrow
.hzero:
    ld a,e
    cp a,80
    jr z,.zhat
    ld a,(hl)
    or a,a
    jp nz,md_bad
    inc hl
    inc e
    jr .hzero
.zhat:
    ; z = BitUnpack(gamma1 - 1, gamma1), ||z|| < gamma1 - beta, vhat = NTT(z)
    ld hl,(md_sig)
    ld de,32
    add hl,de
    ld (md_zp),hl
    ld hl,(md_vhat)
    ld (md_vp),hl
    ld a,4
.zrow:
    ld (md_j),a
    ld hl,1
    push hl                        ; canonical
    ld hl,131072
    push hl
    ld hl,18
    push hl
    ld hl,(md_zp)
    push hl
    ld hl,(md_vp)
    push hl
    call md_unpack
    ld hl,15
    add hl,sp
    ld sp,hl
    ld iy,(md_vp)
    ld b,0
.zchk:
    ld hl,(iy+0)                   ; lim <= z <= q - lim is too large
    ld de,-MD_LIM
    add hl,de
    ld de,MLDSA_Q-2*MD_LIM+1
    or a,a
    sbc hl,de
    jp c,md_bad
    lea iy,iy+3
    djnz .zchk
    ld hl,(md_vp)
    push hl
    call md_ntt
    pop hl
    ld de,768
    add hl,de
    ld (md_vp),hl
    ld hl,(md_zp)
    ld de,576
    add hl,de
    ld (md_zp),hl
    ld a,(md_j)
    dec a
    jr nz,.zrow
    ; c = SampleInBall(c~) (Algorithm 29), then its sparse form.
    ld iy,(md_xof)
    ld a,136
    call sh_init
    ld hl,(md_sig)
    ld bc,32
    call sh_absorb
    call sh_final
    ld de,(md_signs)
    ld bc,8
    call sh_squeeze
    ld hl,(md_c)
    ld b,0
.cz:
    ld (hl),0
    inc hl
    djnz .cz
    ld a,256-39
.ball:
    ld (md_i),a
.draw:
    ld de,md_byte
    ld bc,1
    call sh_squeeze
    ld a,(md_i)
    ld hl,md_byte
    cp a,(hl)
    jr c,.draw                     ; j > i
    ld hl,(md_c)
    ld de,0
    ld e,a
    add hl,de
    ex de,hl                       ; DE = &c[i]
    ld hl,(md_c)
    ld bc,0
    ld a,(md_byte)
    ld c,a
    add hl,bc                      ; HL = &c[j]
    ld a,(hl)
    ld (de),a
    ld a,(md_i)
    sub a,256-39                   ; sign bit i + tau - 256
    ld c,a
    rrca
    rrca
    rrca
    and a,31
    push hl
    ld hl,(md_signs)
    ld de,0
    ld e,a
    add hl,de
    ld e,(hl)
    pop hl
    ld a,c
    and a,7
    ld b,a
    ld a,e
    jr z,.bit
.shr:
    rrca
    djnz .shr
.bit:
    and a,1
    add a,a
    neg
    inc a                          ; 0 -> 1, 1 -> -1
    ld (hl),a
    ld a,(md_i)
    inc a
    jr nz,.ball
    ld hl,(md_c)
    ld de,(md_cpos)
    ld iy,(md_csgn)
    ld bc,0                        ; B: 256 coefficients, C: n
.cl:
    ld a,(hl)
    or a,a
    jr z,.cn
    ld (iy+0),a
    inc iy
    ld a,c
    ld (de),a
    inc de
.cn:
    inc hl
    inc c
    djnz .cl
    ; Rows: w1' = UseHint(h, NTT^-1(A o NTT(z)) - c t1 2^d), absorbed as
    ; w1Encode after mu; c~' must equal c~.
    ld iy,(md_h)
    ld a,136
    call sh_init
    ld hl,(md_mu)
    ld bc,64
    call sh_absorb
    ld hl,(md_pk)
    ld de,32
    add hl,de
    ld (md_t1p),hl
    xor a,a
.row:
    ld (md_i),a
    ld hl,(md_acc)
    call md_zero
    xor a,a
.col:
    ld (md_j),a
    call md_rejntt
    ld a,(md_j)
    ld hl,(md_vhat)
    ld de,768
    or a,a
    jr z,.vj
    ld b,a
.vjl:
    add hl,de
    djnz .vjl
.vj:
    push hl
    ld hl,(md_apoly)
    push hl
    ld hl,(md_acc)
    push hl
    call md_pointwise_acc
    pop hl
    pop hl
    pop hl
    ld a,(md_j)
    inc a
    cp a,4
    jr nz,.col
    ld hl,(md_acc)
    push hl
    call md_invntt
    pop hl
    ld hl,0
    push hl                        ; not canonical
    push hl                        ; b = 0: -t1
    ld hl,10
    push hl
    ld hl,(md_t1p)
    push hl
    ld hl,(md_apoly)
    push hl
    call md_unpack
    ld hl,15
    add hl,sp
    ld sp,hl
    ld hl,(md_w1)
    call md_zero
    ld hl,(md_csgn)
    push hl
    ld hl,(md_cpos)
    push hl
    ld hl,(md_apoly)
    push hl
    ld hl,(md_w1)
    push hl
    call md_sparse_acc
    ld hl,12
    add hl,sp
    ld sp,hl
    ld hl,(md_w1)
    push hl
    ld hl,(md_acc)
    push hl
    call md_fold_t1
    pop hl
    pop hl
    ld hl,0
    push hl
    ld hl,(md_acc)
    push hl
    ld hl,(md_w1)
    push hl
    call md_decompose_poly         ; w1 = r1, acc = r0
    ld hl,9
    add hl,sp
    ld sp,hl
    ; hint row i: positions y[i ? y[80 + i - 1] : 0 .. y[80 + i])
    ld iy,(md_hint)
    ld de,0
    ld a,(md_i)
    ld e,a
    add iy,de
    ld c,(iy+80)                   ; end
    or a,a
    jr z,.p0
    ld a,(iy+79)
.p0:
    ld d,a                         ; p
    ld hl,(md_hint)
    push de
    ld de,0
    ld e,a
    add hl,de                      ; &y[p]
    pop de
    ld e,0                         ; n
    ld ix,(md_acc)
    ld iy,(md_w1)
.n:
    ld a,d
    cp a,c
    jr nc,.nohint
    ld a,(hl)
    cp a,e
    jr nz,.nohint
    inc hl
    inc d
    ld a,(ix+2)                    ; UseHint (Algorithm 40)
    bit 7,a
    jr nz,.down
    or a,(ix+1)
    or a,(ix+0)
    jr z,.down                     ; r0 <= 0
    ld a,(iy+0)
    inc a
    cp a,44
    jr nz,.store
    xor a,a
    jr .store
.down:
    ld a,(iy+0)
    sub a,1
    jr nc,.store
    ld a,43
    jr .store
.nohint:
    ld a,(iy+0)
.store:
    ld (ix+0),a
    ld (ix+1),0
    ld (ix+2),0
    lea ix,ix+3
    lea iy,iy+3
    inc e
    jr nz,.n
    ld hl,0
    push hl
    ld hl,6
    push hl
    ld hl,(md_acc)
    push hl
    ld hl,(md_xbuf)
    push hl
    call md_pack
    ld hl,12
    add hl,sp
    ld sp,hl
    ld iy,(md_h)
    ld hl,(md_xbuf)
    ld bc,192
    call sh_absorb
    ld hl,(md_t1p)
    ld de,320
    add hl,de
    ld (md_t1p),hl
    ld a,(md_i)
    inc a
    cp a,4
    jp nz,.row
    call sh_final
    ld de,(md_ct2)
    ld bc,32
    call sh_squeeze
    ld hl,(md_sig)
    ld de,(md_ct2)
    ld b,32
.cmp:
    ld a,(de)
    cp a,(hl)
    jr nz,md_bad
    inc hl
    inc de
    djnz .cmp
    pop iy
    pop ix
    xor a,a
    ret
md_bad:
    ld sp,(md_sp)
    pop iy
    pop ix
    ld a,6
    or a,a
    ret

; HL = 768 bytes to zero.
md_zero:
    ld (hl),0
    push hl
    pop de
    inc de
    ld bc,767
    ldir
    ret

; md_apoly = RejNTTPoly(rho || j || i) (Algorithm 30), a SHAKE128 block at
; a time.
md_rejntt:
    ld hl,(md_pk)
    ld de,(md_seed)
    ld bc,32
    ldir
    ld a,(md_j)
    ld (de),a
    inc de
    ld a,(md_i)
    ld (de),a
    push iy
    ld iy,(md_xof)
    ld a,168
    call sh_init
    ld hl,(md_seed)
    ld bc,34
    call sh_absorb
    call sh_final
    ld hl,0
    ld (md_n),hl
.blk:
    ld de,(md_xbuf)
    ld bc,168
    call sh_squeeze
    ld hl,(md_xbuf)
    push hl
    ld hl,(md_n)
    push hl
    ld hl,(md_apoly)
    push hl
    call md_rej_parse
    pop de
    pop de
    pop de
    ld (md_n),hl
    ld de,256
    or a,a
    sbc hl,de
    jr nz,.blk
    pop iy
    ret

include 'keys.inc'

if defined GEN_TEST
; Test builds: void ai_TestKey(const void *pk), key ID MD_NKEYS - 1 (a
; throwaway key the test signs packs with); NULL removes it.
ai_TestKey:
    pop de
    pop hl
    push hl
    push de
    ld (md_tkey),hl
    ret
md_tkey: dl 0

; Test builds: uint8_t ai_MlDsaVerify(const void *pk, const void *sig,
;     const void *msg, size_t mlen, const void *ctx, uint8_t clen, void *ws)
; ws: MD_WS bytes. 0 if valid.
ai_MlDsaVerify:
    push ix
    ld ix,0
    add ix,sp
    ld hl,(ix+6)
    ld (md_pk),hl
    ld hl,(ix+9)
    ld (md_sig),hl
    ld hl,(ix+12)
    ld (md_msg),hl
    ld hl,(ix+15)
    ld (md_mlen),hl
    ld hl,(ix+18)
    ld (md_ctx),hl
    ld a,(ix+21)
    ld (md_clen),a
    ld hl,(ix+24)
    call md_verify
    pop ix
    ret
end if
