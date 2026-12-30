; LCD cursor image RAM, 1024 bytes: NORMAL copies hot code (gen.inc) into the
; first 1015, MINIMAL keeps its built-in 256-byte buffer at 759 instead; the
; last 9 are per-call scratch (api_buf) for both.
CURSOR_RAM := $E30800
HOT_LIMIT := 1015
include 'library.inc'
include 'include_library.inc'
library LIBAICE, 1
include_library 'fileioc.lib'

    export ai_Init
    export ai_SetDirections
    export ai_Request
    export ai_Forget
    export ai_Close
    export ai_SaveContext
    export ai_LoadContext
; Test builds only (gentest): the generative engine's hidden state.
if defined GEN_TEST
    export ai_GenState
    export ai_Shake
    export ai_MlDsaVerify
    export ai_TestKey
end if
if defined GEN_PROFILE
    export ai_GenProfile
end if

include 'api.inc'
include 'session.inc'
include 'pack.inc'
include 'gen.inc'
include 'sha3.inc'
include 'mldsa.inc'

; IX-80..-57 hidden units, -13 token count, -26 built-in feature count, -14 word count, -15 past
; operation, -16 question, -17..-32 scoring scratch, -48..-33 feature IDs.
; IX-304..-144 holds lowercase input including NUL.
old_PromptEx:
    ld a,1
    jr prompt_start
old_Prompt:
    xor a,a
prompt_start:
    ld (domain),a
    ld a,(session)
    inc a
    jr z,closed
    cp 17
    jp nc,corrupt
    ld a,(hints)
    cp 3
    jp nc,corrupt
    push ix
    ld ix,0
    add ix,sp
    ld hl,-304
    add hl,sp
    ld sp,hl
    ex de,hl
    ld hl,(ix+6)
    call nonzero
    jr z,invalid
    ; Check wrap once. If HL+160 carries, allow only bytes through $FFFFFF.
    ld bc,160
    add hl,bc
    ld hl,(ix+6)
    ld b,161
    jr nc,span_ready
    ld a,l
    neg
    ld b,a
span_ready:
    ld c,0
copy_text:
    ld a,(hl)
    or a,a
    jr z,copied
    cp 32
    jr c,invalid
    cp 127
    jr nc,invalid
    cp 32
    jr z,store_char
    inc c
    cp 'A'
    jr c,store_char
    cp 'Z'+1
    jr nc,store_char
    or 32
store_char:
    ld (de),a
    inc de
    inc hl
    djnz copy_text
invalid:
    ld a,2
    jr finish
closed:
    ld a,3
    ret
bad_model:
    ld a,5
    jr finish
small:
    ld a,4
finish:
    ld sp,ix
    pop ix
    ret

; Z if all 24 bits of HL are zero. Preserve HL, DE and BC.
nonzero:
    push de
    ld de,0
    or a,a
    sbc hl,de
    pop de
    ret
copied:
    ld (de),a
    ld a,c
    or a,a
    jr z,invalid
    ld hl,(ix+9)
    call nonzero
    jr z,invalid
    ld de,(ix+12)
    add hl,de
    jr c,invalid
    call open_pack
    or a,a
    jp nz,finish
    call clear_lanes
    ld a,(domain)
    rlca
    rlca
    rlca
    rlca
    ld (ix-32),a
    ld c,a
    ld b,240
    call recall
    ld a,0
    jr nc,no_history
    ld a,(hl)
    and 15
no_history:
    ld (ix-33),a
    ld hl,0
    add hl,sp
    call scan
    or a,a
    jr z,classified
    call classify
classified:
    ld (ix-17),a
    call close_pack
    or a,a
    jp nz,finish
    ld a,(ix-17)
    cp 16
    jp nc,bad_model
    cp 2
    jr c,render
    cp 4
    jr nc,render
    ld c,a
    ld a,(hints)
    cp 2
    ld a,c
    jr c,render
    ld a,4
render:
    or (ix-32)
    ld (ix-17),a
    ld c,a
    ld b,255
    call recall
    ld a,0
    jr nc,variant
    inc hl
    ld a,(hl)
    cp 3
    jp nc,bad_model
    inc a
    cp 3
    jr c,variant
    xor a,a
variant:
    ld (ix-31),a
    ld hl,0
    ld l,a
    ld bc,0
    ld c,(ix-17)
    ld b,3
    mlt bc
    add hl,bc
    add hl,hl
    ld de,replies
    add hl,de
    ld de,0
    ld e,(hl)
    inc hl
    ld d,(hl)
    ld hl,catalog
    add hl,de
    ld bc,0
    ld c,(hl)
    inc hl
    push hl
    ld hl,(ix+12)
    or a,a
    sbc hl,bc
    pop hl
    jp c,small
    ld de,(ix+9)
    ldir
    call remember
    ld a,(ix-17)
    and 15
    ld (session),a
    cp 2
    jr z,consume
    cp 3
    jr nz,success
consume:
    ld hl,hints
    inc (hl)
success:
    xor a,a
    jp finish

; Skip ASCII spaces and leave the next character in A.
spaces:
    ld a,(hl)
    cp 32
    ret nz
    inc hl
    jr spaces

digits:
    ld a,(hl)
    sub '0'
    cp 10
    ret nc
    inc hl
    jr digits

; Recognize a math feature, never compute a result. Z means exact match.
equation:
    call digits
    ld a,(hl)
    sub 'a'
    cp 26
    jr nc,no_match
    inc hl
    call spaces
    cp '+'
    jr z,operator_found
    cp '-'
    ret nz
operator_found:
    inc hl
    call spaces
    sub '0'
    cp 10
    jr nc,no_match
    call digits
    call spaces
    cp '='
    ret nz
    inc hl
    call spaces
    cp '-'
    jr nz,rhs
    inc hl
rhs:
    ld a,(hl)
    sub '0'
    cp 10
    jr nc,no_match
    call digits
    call spaces
    or a,a
    ret
no_match:
    ld a,1
    or a,a
    ret

scan:
    xor a,a
    ld (ix-13),a
    ld (ix-26),a
    ld (ix-14),a
    ld (ix-15),a
    ld (ix-16),a
    call spaces
    push hl
    ld de,solve_prefix
    ld b,6
prefix:
    ld a,(de)
    cp (hl)
    jr nz,bare_math
    inc hl
    inc de
    djnz prefix
    call spaces
    jr try_math
bare_math:
    pop hl
    push hl
try_math:
    call equation
    pop hl
    jr nz,next_word
    ld (ix-48),MATH_ROW
    ld (ix-13),1
    ld (ix-26),1
    ld a,1
    ret
solve_prefix: db 'solve '
neutral:
    xor a,a
    ret
next_word:
    call spaces
    or a,a
    jr z,word_end
    cp '?'
    jr nz,other_punct
    ld (ix-16),1
    jr final_punct
other_punct:
    cp '.'
    jr z,final_punct
    cp '!'
    jr nz,word
final_punct:
    inc hl
    call spaces
    or a,a
    jp nz,neutral
word_end:
    ld a,(ix-15)
    and (ix-16)
    jp nz,neutral
    ld a,(ix-13)
    ret
word:
    inc (ix-14)
    ld b,a
    ld a,(ix-14)
    cp 33
    jp nc,neutral
    ld a,b
    sub 'a'
    cp 26
    jr c,lookup
    ld a,(ix-15)
    or a,a
    jp z,neutral
    ld a,(hl)
    cp '-'
    jr nz,number
    inc hl
number:
    ld a,(hl)
    sub '0'
    cp 10
    jp nc,neutral
    call digits
    jp delimiter
lookup:
    ; Index by first letter. Bucket offsets are relative, no relocations per word.
    add a,a
    ex de,hl
    ld hl,0
    ld l,a
    ld bc,lex_index
    add hl,bc
    ld bc,0
    ld c,(hl)
    inc hl
    ld b,(hl)
    ld hl,lex
    add hl,bc
    ex de,hl
candidate:
    ld a,(de)
    or a,a
    jp z,archived
    ld b,a
    inc de
    ld a,(de)
    ld c,a
    inc de
    ld a,(de)
    inc de
    push hl
    ld (ix-30),a
    and 127
    jr z,compare_word
    dec a
    ld h,a
    ld a,(domain)
    cp h
    jr nz,skip_tail
    pop hl
    push hl
compare_word:
    ld a,(de)
    cp (hl)
    jr nz,skip_tail
    inc de
    inc hl
    djnz compare_word
    call is_delimiter
    jr z,found
skip_tail:
    pop hl
    ld a,b
    or a,a
    jr z,candidate
skip_byte:
    inc de
    djnz skip_byte
    jr candidate
found:
    pop de
    bit 7,(ix-30)
    jr z,feature
    ld (ix-15),1
feature:
    ld a,c
    or a,a
    jp z,next_word
    ld a,(ix-13)
    cp 15
    jp nc,neutral
    inc (ix-13)
    push hl
    lea hl,ix-48
    ld de,0
    ld e,(ix-26)
    inc (ix-26)
    add hl,de
    ld (hl),c
    pop hl
    jp next_word

; HL is at a word missing from the built-in list. Look it up in the open model
; AppVar and add its shared row to the hidden lanes right away. The words are
; pinned by the header checksum, so every bucket is known to end in zero.
archived:
    ld a,(handle)
    or a,a
    jp z,neutral
    ld a,(ix-13)
    cp 15
    jp nc,neutral
    ld a,(hl)
    sub 'a'
    add a,a
    ld bc,0
    ld c,a
    inc hl
    push hl
    ld hl,(model_base)
    ld de,MODEL_SIZE+256*12
    add hl,de
    push hl
    add hl,bc
    ld de,0
    ld e,(hl)
    inc hl
    ld d,(hl)
    pop hl
    add hl,de
    pop de
.entry:
    ld a,(hl)
    or a,a
    jp z,neutral
    inc hl
    ld b,a
    ld a,(de)       ; Reject most entries on the second letter alone.
    cp (hl)
    jr nz,.skip_all
    push de
    jr .test
.compare:
    ld a,(de)
    cp (hl)
    jr nz,.skip
    inc de
    inc hl
.test:
    djnz .compare
    ex de,hl
    call is_delimiter
    ex de,hl
    jr z,.found
.skip:
    pop de
    inc b
.skip_all:
    ld a,b
    ld bc,0
    ld c,a
    add hl,bc
    jr .entry
.found:
    pop bc
    inc (ix-13)
    push de
    ld b,(hl)
    ld c,12
    mlt bc
    ld hl,(model_base)
    ld de,MODEL_SIZE
    add hl,de
    ld de,0
    ld e,c
    ld d,b
    add hl,de
    call add_row
    pop hl
    jp next_word

delimiter:
    call is_delimiter
    jp z,next_word
    jp neutral
is_delimiter:
    ld a,(hl)
    or a,a
    ret z
    cp 32
    ret z
    cp '.'
    ret z
    cp '!'
    ret z
    cp '?'
    ret

; The input projection is a sum of sparse embedding rows. At most sixteen
; signed int4 contributions per lane including context: -128..112, no wrap.
; Lanes may already hold archived word rows. Order does not affect the sums.
clear_lanes:
    lea hl,ix-80
    ld de,0
    repeat 8
        ld (hl),de
        inc hl
        inc hl
        inc hl
    end repeat
    ret

classify:
    ld hl,(model_base)
    ld de,CONTEXT_OFFSET
    add hl,de
    ld bc,0
    ld c,(ix-33)
    ld b,12
    mlt bc
    add hl,bc
    call add_row
    lea de,ix-48
    ld a,(ix-26)
    or a,a
    jr z,activate
    ld b,a
row_loop:
    ld a,(de)
    inc de
    ld hl,(model_base)
    push de
    ld de,0
    ld e,a
    ld d,12
    mlt de
    add hl,de
    call add_row
    pop de
    djnz row_loop

activate:
    ; Clipped ReLU. Keep activation bytes in the same stack lanes.
    repeat 24
        ld a,(ix-81+%)
        add a,a
        sbc a,a
        cpl
        and (ix-81+%)
        cp 16
        jr c,$+4
        ld a,15
        ld (ix-81+%),a
    end repeat
    ld hl,0
    ld (ix-22),hl
    ld (ix-25),hl
    xor a,a
    ld (ix-18),a
    ld (ix-19),a
    if defined VERIFY_KERNEL
        lea hl,ix-128
        ld (ix-30),hl
    end if
    ld hl,(model_base)
    ld de,HEAD_OFFSET
    add hl,de
    ex de,hl
class_loop:
    ; The exporter offsets signed weights by eight. This adds the same
    ; 8*sum(hidden) to every score. 24*15*15=5400 fits the accumulator.
    ld hl,0
    ld bc,0
    repeat 12
        ld a,(de)
        and 15
        ld c,a
        ld b,(ix-82+2*%)
        mlt bc
        add hl,bc
        ld a,(de)
        inc de
        rrca
        rrca
        rrca
        rrca
        and 15
        ld c,a
        ld b,(ix-81+2*%)
        mlt bc
        add hl,bc
    end repeat
    if defined VERIFY_KERNEL
        ld bc,(ix-30)
        push hl
        push de
        ex de,hl
        push bc
        pop hl
        ld (hl),de
        inc hl
        inc hl
        inc hl
        ld (ix-30),hl
        pop de
        pop hl
    end if
    ld bc,(ix-22)
    push hl
    or a,a
    sbc hl,bc
    pop hl
    jr c,runner
    jr z,runner
    ld (ix-25),bc
    ld (ix-22),hl
    ld a,(ix-18)
    ld (ix-19),a
    jr next_class
runner:
    ld bc,(ix-25)
    push hl
    or a,a
    sbc hl,bc
    pop hl
    jr c,next_class
    ld (ix-25),hl
next_class:
    inc (ix-18)
    ld a,(ix-18)
    cp 16
    jp c,class_loop
    ld hl,(ix-22)
    ld bc,(ix-25)
    or a,a
    sbc hl,bc
    ld bc,MARGIN
    sbc hl,bc
    jp c,neutral
    ld a,(ix-19)
    ret

; Low nibble first. Export already toggled each sign bit. Subtract 8.
add_row:
    repeat 12
        ld a,(hl)
        and 15
        sub 8
        add a,(ix-82+2*%)
        ld (ix-82+2*%),a
        ld a,(hl)
        inc hl
        rrca
        rrca
        rrca
        rrca
        and 15
        sub 8
        add a,(ix-81+2*%)
        ld (ix-81+2*%),a
    end repeat
    ret

include '../bin/network.inc'

; Instrumented test build only. No additional exports or exposed scores.
if defined VERIFY_KERNEL
verify_kernel:
    push ix
    ld ix,0
    add ix,sp
    ld hl,-144
    add hl,sp
    ld sp,hl
    ld hl,golden
verify_case:
    ld a,(hl)
    cp 255
    jp z,verified
    ld (ix-33),a
    inc hl
    ld a,(hl)
    ld (ix-26),a
    inc hl
    ld bc,0
    ld c,a
    lea de,ix-48
    ldir
    push hl
    call clear_lanes
    call classify
    pop hl
    cp (hl)
    jp nz,failed
    inc hl
    lea de,ix-80
    ld b,24
    call check_bytes
    jp nz,failed
    lea de,ix-128
    ld b,48
    call check_bytes
    jp nz,failed
    jr verify_case
check_bytes:
    ld a,(de)
    cp (hl)
    ret nz
    inc hl
    inc de
    djnz check_bytes
    ret
failed:
    ld a,255
    ld (session),a
    ld a,5
    jp finish
verified:
    xor a,a
    jp finish
golden:
    include '../bin/golden.inc'
end if
