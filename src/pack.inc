; Fixed names and fixed layouts only. FILEIOC read-only mode. Never accept
; instructions, offsets, response data or caller privileges from an AppVar.
; The core uses AIWORDS when present and its embedded copy otherwise.
open_pack:
    ld a,(domain)
    or a,a
    jr nz,.named
    ld de,read_mode
    push de
    ld hl,pack_names
    push hl
    call ti_Open
    pop hl
    pop hl
    or a,a
    ret z
    jr .opened
.named:
    ld hl,(ix+15)
    call nonzero
    jp z,bad_config
    ld bc,8
    add hl,bc
    jp c,bad_config
    ld de,pack_names+9
    ld c,1
.try:
    ld hl,(ix+15)
    push de
.compare:
    ld a,(de)
    cp (hl)
    jp nz,.miss
    inc de
    inc hl
    or a,a
    jr nz,.compare
    pop hl
    ld a,c
    ld (domain),a
    ld de,read_mode
    push de
    push hl
    call ti_Open
    pop hl
    pop hl
    or a,a
    jp z,.missing
.opened:
    ld (handle),a
    ld hl,0
    ld l,a
    push hl
    ; HL = expected header. Size is its payload length plus the header.
    ld a,(domain)
    rlca
    rlca
    rlca
    rlca
    ld bc,0
    ld c,a
    ld hl,pack_headers+8
    add hl,bc
    ld de,0
    ld e,(hl)
    inc hl
    ld d,(hl)
    ld (pack_size),de
    call ti_GetSize
    ld de,(pack_size)
    or a,a
    sbc hl,de
    ld de,16
    sbc hl,de
    jp nz,.bad
    call ti_GetDataPtr
    call nonzero
    jp z,.bad
    ld a,(domain)
    rlca
    rlca
    rlca
    rlca
    ld bc,0
    ld c,a
    ex de,hl
    ld hl,pack_headers
    add hl,bc
    ld b,16
.header:
    ld a,(de)
    cp (hl)
    jp nz,.bad
    inc de
    inc hl
    djnz .header
    ld (model_base),de
    dec hl
    ld b,(hl)
    dec hl
    ld c,(hl)
    push bc
    ; Sum the whole payload once per session and address. The header is
    ; compared every time. Archived data does not change in place.
    ld a,(domain)
    ld bc,0
    ld c,a
    ld b,3
    mlt bc
    ld hl,verified_at
    add hl,bc
    push hl
    ld hl,(hl)
    or a,a
    sbc hl,de
    pop hl
    pop bc
    jr z,.known
    push hl
    push bc
    ex de,hl
    ld bc,(pack_size)
    call check_bytes_sum
    pop bc
    pop hl
    ld a,b
    cp d
    jp nz,.bad
    ld a,c
    cp e
    jp nz,.bad
    ld de,(model_base)
    ld (hl),de
.known:
    pop hl
    xor a,a
    ret
.bad:
    pop hl
    call close_pack
    jp corrupt
.miss:
    pop de
    ld hl,9
    add hl,de
    ex de,hl
    inc c
    ld a,c
    cp PACK_COUNT+1
    jp c,.try
.missing:
    ld a,6
    ret
read_mode: db 'r',0
pack_size: dl 0
verified_at: rb 3*(PACK_COUNT+1)

close_pack:
    ld hl,embeddings
    ld (model_base),hl
    ld a,(handle)
    or a,a
    ret z
    ld hl,0
    ld l,a
    xor a,a
    ld (handle),a
    push hl
    call ti_Close
    pop de
    call nonzero
    jr z,.failed
    xor a,a
    ret
.failed:
    ld a,7
    ret
