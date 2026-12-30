; ------------------------------------------------------------ SHA-3
; Keccak-f[1600] (FIPS 202) and the SHAKE128/SHAKE256 sponges for ML-DSA-44
; verification. The permutation is the compact in-place path of lwip-ce's
; src/tls/core/primitives/keccak.s, converted from GAS syntax: it runs from
; the cursor RAM (copied in on each call), so callers in a NORMAL reply must
; run gen_hot again afterwards. Only public data passes through here (pack
; bodies, public keys, signatures), so scratch is not wiped.

virtual at CURSOR_RAM
kc_area::
ks_permute:
    ld a,24
    ld (ks_round),a
.sround:
    ; ---- theta 1: C[x] byte-wise into Cx+8 .. Cx+47 ----
    ld ix,(ks_S)
    ld de,80
    add ix,de
    ld hl,ks_Cx+8
    ld b,40
.sth1:
    ld a,(ix-80)
    xor a,(ix-40)
    xor a,(ix+0)
    xor a,(ix+40)
    xor a,(ix+80)
    ld (hl),a
    inc hl
    inc ix
    djnz .sth1
    ; ring ends: Cx[0] = C4,Cx[6] = C0
    ld hl,ks_Cx+40
    ld de,ks_Cx
    ld bc,8
    ldir
    ld hl,ks_Cx+8
    ld de,ks_Cx+48
    ld c,8
    ldir
    ; ---- theta 2: D[x] = Cx[x] ^ ROL1(Cx[x+2]),applied to column x ----
    ld ix,(ks_S)
    ld de,80
    add ix,de
    ld iy,ks_Cx
    ld c,5
.sth2x:
    ld e,(iy+23)  ; byte 7 of Cx[x+2]
    ld b,8
.sth2j:
    ld a,e
    rla    ; CF = msb of previous byte
    ld a,(iy+16)
    ld e,a
    rla
    xor a,(iy+0)
    ld d,a
    ld a,(ix-80)
    xor a,d
    ld (ix-80),a
    ld a,(ix-40)
    xor a,d
    ld (ix-40),a
    ld a,(ix+0)
    xor a,d
    ld (ix+0),a
    ld a,(ix+40)
    xor a,d
    ld (ix+40),a
    ld a,(ix+80)
    xor a,d
    ld (ix+80),a
    inc ix
    inc iy
    djnz .sth2j
    dec c
    jr nz,.sth2x

    ; ---- rho + pi ----
    ld hl,(ks_S)
    ld de,8
    add hl,de
    ld de,ks_cur
    ld bc,8
    ldir    ; cur = lane 1
    ld hl,(ks_rp)
    ld b,24
.srp:
    push bc
    ld a,(hl)
    inc hl
    ld (ks_dst),a
    ld a,(hl)
    inc hl
    ld (ks_tq),a
    ld a,(hl)   ; 1 << s
    inc hl
    push hl
    ld ix,ks_cur
    ld iy,ks_T
    ld e,a
    ld c,a
    ld b,(ix+7)
    mlt bc
    ld d,b   ; carry-in: byte7 >> (8-s)
    ld b,(ix+0)
    ld c,e
    mlt bc
    ld a,c
    or a,d
    ld (iy+0),a
    ld (iy+8),a
    ld d,b
    ld b,(ix+1)
    ld c,e
    mlt bc
    ld a,c
    or a,d
    ld (iy+1),a
    ld (iy+9),a
    ld d,b
    ld b,(ix+2)
    ld c,e
    mlt bc
    ld a,c
    or a,d
    ld (iy+2),a
    ld (iy+10),a
    ld d,b
    ld b,(ix+3)
    ld c,e
    mlt bc
    ld a,c
    or a,d
    ld (iy+3),a
    ld (iy+11),a
    ld d,b
    ld b,(ix+4)
    ld c,e
    mlt bc
    ld a,c
    or a,d
    ld (iy+4),a
    ld (iy+12),a
    ld d,b
    ld b,(ix+5)
    ld c,e
    mlt bc
    ld a,c
    or a,d
    ld (iy+5),a
    ld (iy+13),a
    ld d,b
    ld b,(ix+6)
    ld c,e
    mlt bc
    ld a,c
    or a,d
    ld (iy+6),a
    ld (iy+14),a
    ld d,b
    ld b,(ix+7)
    ld c,e
    mlt bc
    ld a,c
    or a,d
    ld (iy+7),a
    ld (iy+15),a
    ld d,b
    ld hl,(ks_S)
    ld de,0
    ld a,(ks_dst)
    ld e,a
    add hl,de   ; &A[dst]
    push hl
    ld de,ks_cur
    ld bc,8
    ldir    ; cur = old A[dst]
    pop de
    ld hl,ks_T
    ld a,(ks_tq)
    ld c,a   ; bc = 8 - q (b and bcu are 0 after ldir)
    add hl,bc
    ld c,8
    ldir    ; A[dst] = ROL(T,8q)
    pop hl
    pop bc
    dec b
    jp nz,.srp

    ; ---- chi ----
    ld ix,(ks_S)
    ld iyh,5
.schiy:
    ld iyl,8
.schij:
    ld b,(ix+0)
    ld c,(ix+8)
    ld d,(ix+16)
    ld e,(ix+24)
    ld h,(ix+32)
    ld a,c
    cpl
    and a,d
    xor a,b
    ld (ix+0),a
    ld a,d
    cpl
    and a,e
    xor a,c
    ld (ix+8),a
    ld a,e
    cpl
    and a,h
    xor a,d
    ld (ix+16),a
    ld a,h
    cpl
    and a,b
    xor a,e
    ld (ix+24),a
    ld a,b
    cpl
    and a,c
    xor a,h
    ld (ix+32),a
    inc ix
    dec iyl
    jr nz,.schij
    ld de,32
    add ix,de
    dec iyh
    jr nz,.schiy

    ; ---- iota ----
    ld hl,(ks_rc)
    ld ix,(ks_S)
    ld a,(hl)
    xor a,(ix+0)
    ld (ix+0),a
    inc hl
    ld a,(hl)
    xor a,(ix+1)
    ld (ix+1),a
    inc hl
    ld a,(hl)
    xor a,(ix+3)
    ld (ix+3),a
    inc hl
    ld a,(hl)
    xor a,(ix+7)
    ld (ix+7),a
    inc hl
    ld (ks_rc),hl

    ld hl,ks_round
    dec (hl)
    jp nz,.sround
    ret

kc_code := $-$$
; Scratch (not copied).
ks_S:   dl 0
ks_rc:  dl 0
ks_rp:  dl 0
ks_round: db 0
ks_dst: db 0
ks_tq:  db 0
ks_Cx:  rb 56
ks_T:   rb 16
ks_cur: rb 8
kc_end := $-$$
    load kc_bytes: kc_code from $$
end virtual
assert kc_end <= HOT_LIMIT

; HL = 200-byte state, permuted in place. Keeps IX, IY.
sha3_f:
    push ix
    push iy
    push hl
    ld hl,kc_image
    ld de,CURSOR_RAM
    ld bc,kc_code
    ldir
    pop hl
    ld (ks_S),hl
    ld hl,kc_rc
    ld (ks_rc),hl
    ld hl,kc_rhopi
    ld (ks_rp),hl
    call ks_permute
    pop iy
    pop ix
    ret
kc_image: db kc_bytes

kc_rhopi:
    db 80, 8, 2
    db 56, 8, 8
    db 88, 8, 64
    db 136, 7, 4
    db 144, 7, 128
    db 24, 6, 32
    db 40, 5, 16
    db 128, 4, 16
    db 64, 3, 32
    db 168, 2, 128
    db 192, 8, 4
    db 32, 7, 64
    db 120, 5, 8
    db 184, 3, 2
    db 152, 1, 1
    db 104, 7, 1
    db 96, 5, 2
    db 16, 3, 8
    db 160, 1, 64
    db 112, 6, 4
    db 176, 4, 128
    db 72, 1, 32
    db 48, 6, 16
    db 8, 3, 16
kc_rc:
    db 0x01, 0x00, 0x00, 0x00
    db 0x82, 0x80, 0x00, 0x00
    db 0x8a, 0x80, 0x00, 0x80
    db 0x00, 0x80, 0x80, 0x80
    db 0x8b, 0x80, 0x00, 0x00
    db 0x01, 0x00, 0x80, 0x00
    db 0x81, 0x80, 0x80, 0x80
    db 0x09, 0x80, 0x00, 0x80
    db 0x8a, 0x00, 0x00, 0x00
    db 0x88, 0x00, 0x00, 0x00
    db 0x09, 0x80, 0x80, 0x00
    db 0x0a, 0x00, 0x80, 0x00
    db 0x8b, 0x80, 0x80, 0x00
    db 0x8b, 0x00, 0x00, 0x80
    db 0x89, 0x80, 0x00, 0x80
    db 0x03, 0x80, 0x00, 0x80
    db 0x02, 0x80, 0x00, 0x80
    db 0x80, 0x00, 0x00, 0x80
    db 0x0a, 0x80, 0x00, 0x00
    db 0x0a, 0x00, 0x80, 0x80
    db 0x81, 0x80, 0x80, 0x80
    db 0x80, 0x80, 0x00, 0x80
    db 0x01, 0x00, 0x80, 0x00
    db 0x08, 0x80, 0x80, 0x80

; Sponge contexts: position, rate, 200 state bytes. IY = the state (context
; + 2), so the position and rate are at IY - 2 and IY - 1.
SH_POS  := -2
SH_RATE := -1
SH_SIZE := 202

; IY = context, A = rate (168 SHAKE128, 136 SHAKE256): empty state.
sh_init:
    ld (iy+SH_RATE),a
    ld (iy+SH_POS),0
    lea hl,iy+0
    ld b,200
.zero:
    ld (hl),0
    inc hl
    djnz .zero
    ret

; IY = context: absorb BC bytes at HL (BC may be 0). Keeps IY.
sh_absorb:
    ld a,b
    or a,c
    ret z
    push bc
    ld a,(iy+SH_POS)
    push hl
    lea hl,iy+0
    ld de,0
    ld e,a
    add hl,de
    pop de
    ld a,(de)
    xor a,(hl)
    ld (hl),a
    ex de,hl
    inc hl
    ld a,(iy+SH_POS)
    inc a
    ld (iy+SH_POS),a
    cp a,(iy+SH_RATE)
    call z,sh_block
    pop bc
    dec bc
    jr sh_absorb

; Permute the full block, position back to 0. Keeps HL, IY.
sh_block:
    push hl
    lea hl,iy+0
    call sha3_f
    pop hl
    ld (iy+SH_POS),0
    ret

; IY = context: SHAKE padding (0x1F ... 0x80), then squeezing starts.
sh_final:
    ld a,(iy+SH_POS)
    lea hl,iy+0
    ld de,0
    ld e,a
    add hl,de
    ld a,(hl)
    xor a,$1F
    ld (hl),a
    ld a,(iy+SH_RATE)
    dec a
    lea hl,iy+0
    ld e,a
    add hl,de
    ld a,(hl)
    xor a,$80
    ld (hl),a
    lea hl,iy+0
    call sha3_f
    ld (iy+SH_POS),0
    ret

; IY = context: squeeze BC bytes (BC may be 0) to DE. Keeps IY.
sh_squeeze:
    ld a,b
    or a,c
    ret z
    push bc
    ld a,(iy+SH_POS)
    cp a,(iy+SH_RATE)
    jr nz,.have
    ex de,hl
    call sh_block
    ex de,hl
    xor a,a
.have:
    lea hl,iy+0
    push de
    ld de,0
    ld e,a
    add hl,de
    pop de
    ld a,(hl)
    ld (de),a
    inc de
    inc (iy+SH_POS)
    pop bc
    dec bc
    jr sh_squeeze

if defined GEN_TEST
; Test builds: void ai_Shake(int rate, const void *in, size_t len,
;                            void *out, size_t outlen)
ai_Shake:
    push ix
    ld ix,0
    add ix,sp
    push iy
    ld iy,sh_test+2
    ld a,(ix+6)
    call sh_init
    ld hl,(ix+9)
    ld bc,(ix+12)
    call sh_absorb
    call sh_final
    ld de,(ix+15)
    ld bc,(ix+18)
    call sh_squeeze
    pop iy
    pop ix
    ret
sh_test: rb SH_SIZE
end if
