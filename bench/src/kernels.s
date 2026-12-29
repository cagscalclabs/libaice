    .assume ADL = 1
    .section .text

; Candidate inner loops for the generative engine. Benchmark only.

; void mv4(const uint8_t *w, const uint8_t *act, uint24_t *out, uint24_t rows, uint24_t bytes)
; int4 weights offset by 8, low nibble first. Unsigned activations. bytes % 8 == 0.
    .global _mv4
_mv4:
    push iy
    push ix
    ld ix,0
    add ix,sp
    ld de,(ix+9)
    ld hl,(ix+15)
    ld (outp),hl
    ld a,(ix+18)
    ld (rowc),a
mv4_row:
    ld iy,(ix+12)
    ld hl,0
    ld a,(ix+21)
    srl a
    srl a
    srl a
    ld (cnt),a
mv4_blk:
    .rept 8
    ld a,(de)
    and a,15
    ld c,a
    ld b,(iy+0)
    mlt bc
    add hl,bc
    ld a,(de)
    inc de
    rrca
    rrca
    rrca
    rrca
    and a,15
    ld c,a
    ld b,(iy+1)
    mlt bc
    add hl,bc
    lea iy,iy+2
    .endr
    ld a,(cnt)
    dec a
    ld (cnt),a
    jp nz,mv4_blk
    push de
    ex de,hl
    ld hl,(outp)
    ld (hl),de
    inc hl
    inc hl
    inc hl
    ld (outp),hl
    pop de
    ld a,(rowc)
    dec a
    ld (rowc),a
    jp nz,mv4_row
    pop ix
    pop iy
    ret

; void tern_tables(const int8_t *act, uint8_t *tables, uint24_t groups)
; For each group of 5 activations, all 243 signed sums as int16, low bytes in
; one 256-byte page and high bytes in the next. Trit 0, 1, 2 mean 0, +1, -1.
; tables is 256-aligned and must not cross a 64 KiB boundary.
    .global _tern_tables
_tern_tables:
    push iy
    push ix
    ld ix,0
    add ix,sp
    ld hl,(ix+9)
    ld (actp),hl
    ld hl,(ix+12)
    ld (base),hl
    ld a,(ix+15)
    ld (grpc),a
tt_group:
    call build
    ld hl,(base)
    ld de,512
    add hl,de
    ld (base),hl
    ld a,(grpc)
    dec a
    ld (grpc),a
    jr nz,tt_group
    pop ix
    pop iy
    ret

build:
    ld iy,vhi
    ld hl,(base)
    xor a,a
    ld (hl),a
    inc h
    ld (hl),a
    inc a
    ld (size),a
b_digit:
    ld hl,(actp)
    ld a,(hl)
    inc hl
    ld (actp),hl
    ld c,a
    rlca
    sbc a,a
    ld (iy+0),a
    ld a,(size)
    ld b,a
    ld hl,(base)
    ld de,(base)
    ld e,a
b_plus:
    ld a,(hl)
    add a,c
    ld (de),a
    inc h
    inc d
    ld a,(hl)
    adc a,(iy+0)
    ld (de),a
    dec h
    dec d
    inc l
    inc e
    djnz b_plus
    ld a,(size)
    ld b,a
    add a,a
    ld hl,(base)
    ld de,(base)
    ld e,a
b_minus:
    ld a,(hl)
    sub a,c
    ld (de),a
    inc h
    inc d
    ld a,(hl)
    sbc a,(iy+0)
    ld (de),a
    dec h
    dec d
    inc l
    inc e
    djnz b_minus
    ld a,(size)
    ld b,a
    add a,a
    add a,b
    ld (size),a
    cp a,243
    jr nz,b_digit
    ret

; void tern_rows(const uint8_t *codes, const uint8_t *tables, int16_t *out, uint24_t rows)
; Row-major codes, 26 groups (130 inputs) per row. One lookup per 5 weights.
    .global _tern_rows
_tern_rows:
    push iy
    push ix
    ld ix,0
    add ix,sp
    ld de,(ix+9)
    ld iy,(ix+15)
    ld a,(ix+18)
    ld (rowc),a
tr_row:
    ld hl,(ix+12)
    ld bc,0
    .rept 26
    ld a,(de)
    inc de
    ld l,a
    ld a,c
    add a,(hl)
    ld c,a
    inc h
    ld a,b
    adc a,(hl)
    ld b,a
    inc h
    .endr
    ld (iy+0),c
    ld (iy+1),b
    lea iy,iy+2
    ld a,(rowc)
    dec a
    ld (rowc),a
    jp nz,tr_row
    pop ix
    pop iy
    ret

    .section .bss
outp: .ds 3
actp: .ds 3
base: .ds 3
rowc: .ds 1
cnt: .ds 1
grpc: .ds 1
size: .ds 1
vhi: .ds 1
