    .assume ADL = 1
    .section .text
    .global _turn
; Private demo entry point. Caller supplies a readable string and a state byte.
; const char *turn(const char *prompt, uint8_t *state)
_turn:
    push ix
    ld ix,0
    add ix,sp
    ld hl,(ix+9)
    ld a,(hl)
    cp STATE_COUNT
    jr nc,.invalid
    ld hl,(ix+6)
    ld b,161
    ld c,0
.scan:
    ld a,(hl)
    or a,a
    jr z,.end
    cp 32
    jr c,.invalid
    jr z,.space
    cp 127
    jr nc,.invalid
    inc c
.space:
    inc hl
    djnz .scan
.invalid:
    ld hl,0
    pop ix
    ret
.end:
    ld a,c
    or a,a
    jr z,.invalid
    ld hl,phrases
.entry:
    ld c,(hl)
    ld a,c
    or a,a
    jp z,.select
    inc hl
    ld b,(hl)
    inc hl
    ld de,(ix+6)
.match:
    ld a,(hl)
    or a,a
    jr z,.suffix
    bit 7,c
    jr z,.literal
    cp 35                     ; # one or more digits
    jr z,.required
    cp 37                     ; % optional digits
    jr z,.digits
    cp 64                     ; @ one letter
    jr z,.letter
    cp 126                    ; ~ optional spaces
    jr z,.spaces
    cp 38                     ; & plus or minus
    jr z,.sign
    cp 94                     ; ^ optional minus
    jr nz,.literal
    ld a,(de)
    cp 45
    jr z,.consume
    jr .advance
.sign:
    ld a,(de)
    cp 43
    jr z,.consume
    cp 45
    jr z,.consume
    jr .skip
.letter:
    ld a,(de)
    or 32
    cp 97
    jr c,.skip
    cp 123
    jr nc,.skip
    jr .consume
.spaces:
    ld a,(de)
    cp 32
    jr nz,.advance
    inc de
    jr .spaces
.required:
    ld a,(de)
    sub 48
    cp 10
    jr nc,.skip
.digits:
    ld a,(de)
    sub 48
    cp 10
    jr nc,.advance
    inc de
    jr .digits
.literal:
    ld a,(de)
    cp 65
    jr c,.compare
    cp 91
    jr nc,.compare
    add a,32
.compare:
    cp (hl)
    jr nz,.skip
.consume:
    inc de
.advance:
    inc hl
    dec b
    jp .match
.suffix:
    ld a,(de)
    or a,a
    jp z,.select
    cp 46
    jr z,.punct
    bit 7,c
    jr nz,.skip
    cp 33
    jr z,.punct
    cp 63
    jr nz,.skip
.punct:
    inc de
    ld a,(de)
    or a,a
    jp z,.select
.skip:
    ld de,0
    ld e,b
    add hl,de
    jp .entry
.select:
    ; Six intents per state. Strip the pattern flag from the intent ID.
    ld de,(ix+9)
    ld a,(de)
    ld b,a
    add a,a
    add a,b
    add a,a
    res 7,c
    add a,c
    ld hl,0
    ld l,a
    ld bc,transitions
    add hl,bc
    ld a,(hl)
    ld (de),a
    ld hl,0
    ld l,a
    ld bc,offsets
    add hl,bc
    ld a,(hl)
    ld hl,0
    ld l,a
    ld bc,catalog
    add hl,bc
    pop ix
    ret

    .section .rodata
    .include "obj/tables.inc"
