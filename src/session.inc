; All pointers here refer to library RAM or caller-owned session RAM.
; model_base points into an open AppVar only between open_pack and close_pack.
session: db 255
hints: db 0
domain: db 0
handle: db 0
model_base: dl 0
ring_start: dl 0
ring_end: dl 0
cursor: dl 0
used_bytes: dl 0
; The built-in 256-byte buffer lives in the LCD cursor image RAM (see
; libaice.asm); only NORMAL sessions put code there.
internal := CURSOR_RAM+HOT_LIMIT-256

old_Init:
    ld a,(session)
    inc a
    jr nz,already_open
    ld hl,internal
    ld de,256
    jr configure

old_InitEx:
    pop bc
    pop hl
    pop de
    push de
    push hl
    push bc
configure:
    call nonzero
    jr z,bad_config
    bit 0,e
    jr nz,bad_config
    push hl
    ld hl,32768
    or a,a
    sbc hl,de
    pop hl
    jr c,bad_config
    push hl
    add hl,de
    pop bc
    jr c,bad_config
    or a,a
    sbc hl,bc
    jr z,bad_config
    add hl,bc
    ld a,(session)
    inc a
    jr z,new_context
    ld de,(ring_end)
    or a,a
    sbc hl,de
    jr nz,bad_config
    ld hl,(ring_start)
    or a,a
    sbc hl,bc
    jr nz,bad_config
already_open:
    xor a,a
    ret
bad_config:
    ld a,2
    ret
new_context:
    ld (ring_start),bc
    ld (ring_end),hl
    ld hl,embeddings
    ld (model_base),hl
    call check_model
    ld a,e
    cp MODEL_A
    jr nz,corrupt
    ld a,d
    cp MODEL_B
    jr nz,corrupt
    if defined VERIFY_KERNEL
        call verify_kernel
        or a,a
        ret nz
    end if
    jr reset_session
corrupt:
    ld a,5
    ret

; Modulo-256 sums detect accidental changes. They confer no permissions.
check_model:
    ld bc,MODEL_SIZE
check_bytes_sum:
    ld de,0
.sum:
    ld a,(hl)
    add a,e
    ld e,a
    add a,d
    ld d,a
    inc hl
    dec bc
    ld a,b
    or c
    jr nz,.sum
    ret

old_Forget:
    ld a,(session)
    inc a
    jr nz,reset_session
    ld a,3
    ret
reset_session:
    ld hl,(ring_start)
    ld (cursor),hl
    ld hl,0
    ld (used_bytes),hl
    xor a,a
    ld (session),a
    ld (hints),a
    ret

; Pack checks are cached by data address until Close, so ai_Init (a new
; conversation) does not re-sum packs that were already checked.
old_Close:
    ld hl,verified_at
    ld b,3*(PACK_COUNT+1)
    xor a,a
.unverify:
    ld (hl),a
    inc hl
    djnz .unverify
; Ends the session, keeping the pack check cache.
old_End:
    ld a,255
    ld (session),a
    ld hl,0
    ld (cursor),hl
    ld (ring_start),hl
    ld (ring_end),hl
    ld (used_bytes),hl
    xor a,a
    ld (hints),a
    ret

; Search backwards for the latest matching record. C is the key and B the
; mask (F0 for previous action in domain, FF for previous wording variant).
; Returns HL at matching key and carry set. Check record IDs before use.
recall:
    ld hl,(cursor)
    ld de,(used_bytes)
.loop:
    ld a,d
    or e
    ret z
    push de
    ld de,(ring_start)
    or a,a
    sbc hl,de
    add hl,de
    jr nz,.prev
    ld hl,(ring_end)
.prev:
    pop de
    dec hl
    dec hl
    dec de
    dec de
    ld a,(hl)
    and b
    cp c
    jr nz,.loop
    scf
    ret

remember:
    ld hl,(cursor)
    ld a,(ix-17)
    ld (hl),a
    inc hl
    ld a,(ix-31)
    ld (hl),a
    inc hl
    ld de,(ring_end)
    or a,a
    sbc hl,de
    add hl,de
    jr nz,.store
    ld hl,(ring_start)
.store:
    ld (cursor),hl
    ld hl,(ring_end)
    ld de,(ring_start)
    or a,a
    sbc hl,de
    ld de,(used_bytes)
    or a,a
    sbc hl,de
    ret z
    inc de
    inc de
    ld (used_bytes),de
    ret
