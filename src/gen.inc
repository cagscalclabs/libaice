; Generative engine: integer GRU language model read from the AILANG pack.
; Bit-exact with host/lm/intref.py, which defines every format and rounding
; used here. Pack bytes are data only: every length, offset and table entry
; is checked before use, and nothing in a pack is executed.
;
; Provisional exports until the API in API.md wraps them:
;   uint8_t ai_GenStart(void *ram, size_t bytes, uint24_t seed)
;   uint8_t ai_GenReply(const char *input, char *output, size_t capacity, uint8_t raw_numbers)
;   const int8_t *ai_GenState(void)      hidden state, 192 bytes, for tests

GEN_H      := 192
GEN_EMB    := 64
GEN_VMAX   := 1024
GEN_TOPK   := 20
GEN_RECENT := 24
GEN_PEN    := 24194
GEN_TEMPQ  := 93
GEN_LBMAX  := 8000
GEN_CHARS  := 69            ; printable ASCII without uppercase

TOK_PAD  := 0
TOK_USER := 1
TOK_BOT  := 2
TOK_END  := 3
TOK_NUM  := 4

SEC_VOCAB := 1
SEC_FIRST := 2
SEC_EMBED := 3
SEC_EMAG  := 4
SEC_IX    := 5
SEC_IXP   := 6
SEC_HH    := 7
SEC_HHP   := 8
SEC_OUT   := 9
SEC_OUTP  := 10
SEC_LBIAS := 11
SEC_ATTN  := 12
SEC_XPERT := 13             ; subject packs only
SEC_TABLES := 14
SEC_COUNT := 14
NEED_COUNT := 12            ; sections every language pack has
GEN_TCRC  := $AB6E1065      ; CRC-32 of the TABLES section (intref.tables)

; Attention section: codes then params of KEY, QUERY (32 x 192, int8 units),
; CTX (64 x 64) and COPY (1 x 192).
GEN_MEM  := 128             ; user tokens remembered
GEN_KEY  := 32
GEN_ENT  := 2+GEN_KEY       ; token, then key + 128 per dimension
A_KEY    := 0
A_KEYP   := A_KEY+GEN_KEY*39
A_Q      := A_KEYP+GEN_KEY*4
A_QP     := A_Q+GEN_KEY*39
A_CTX    := A_QP+GEN_KEY*4
A_CTXP   := A_CTX+GEN_EMB*13
A_COPY   := A_CTXP+GEN_EMB*4
A_COPYP  := A_COPY+39
A_SIZE   := A_COPYP+4
; Subject expert, U = 64 or 192: XW codes (U rows of 39 groups) and params
; (int8 units), then XP codes (64 rows of U/5 groups, rounded up) and params.
X_SIZE0  := 64*39+64*4+64*13+64*4
X_SIZE1  := 192*39+192*4+64*39+64*4

; Work area in caller RAM, from a 512-aligned base. Each 512-byte table is
; one group of five inputs: 243 int16 sums, low bytes then high bytes.
T_TAB   := $0000            ; 39 tables
T_GI    := $4E00            ; 576 int16; with T_GH also 1024 int16 for logits
T_GH    := $5280            ; 576 int16
T_L     := $5700            ; 1024 int24 logits
T_H     := $6300            ; 192 int8 hidden state, then 3 zero bytes
T_VEC   := $63C8            ; 65 int8 table inputs
T_TXT   := $6410            ; 162 normalized input bytes
T_TOK   := $64B4            ; 161 int16 prompt tokens
T_OUT   := $65F6            ; 64 int16 reply tokens
T_TOPID := $6676            ; 20 int16
T_TOPL  := $669E            ; 20 int24
T_TOPW  := $66DA            ; 20 int16
T_MEM   := $6704            ; 128 attention entries
T_AW    := $7804            ; 128 uint8 attention weights
T_Q     := $7884            ; 32 int8 query
T_ACC   := $78A4            ; 65 int24 context sums
T_BAN   := $7968            ; 1024 bits: tokens a subject pack may not use
T_TABB  := 11264            ; layout B: tables after the other areas (T_GI on)
GEN_SIZE := T_TABB+T_GI      ; $7A00; covers both layouts
assert $79E8-T_GI <= T_TABB


; Profiling (build with -i 'GEN_PROFILE := 1'): CPU cycles per kernel from
; timer 1, which the caller runs in CPU-clock, count-up mode. Buckets:
; 0 tables, 1 rows, 2 row scaling, 3 gates, 4 logit assembly, 5 sampling,
; 6 tokenizer, 7 piece lookup.
macro prof_in
    if defined GEN_PROFILE
        push hl
        ld hl,($F20000)
        ld (prof_t0),hl
        pop hl
    end if
end macro
macro prof_out n
    if defined GEN_PROFILE
        push af
        push hl
        push de
        ld hl,($F20000)
        ld de,(prof_t0)
        or a,a
        sbc hl,de
        ld de,(prof+4*n)
        add hl,de
        ld (prof+4*n),hl
        ld a,(prof+4*n+3)
        adc a,0
        ld (prof+4*n+3),a
        pop de
        pop hl
        pop af
    end if
end macro

; ---------------------------------------------------------------- exports

ai_GenStart:
    push ix
    ld ix,0
    add ix,sp
    xor a,a
    ld (gen_ready),a
    ld (gen_ghok),a
    ld (gen_mlen),a
    ld (gen_pend),a
    ld hl,(ix+6)
    call nonzero
    jp z,gen_arg
    ld de,(ix+9)
    add hl,de
    jp c,gen_arg
    ld (gen_limit),hl
    ld hl,(ix+6)
    ld de,511
    add hl,de
    jp c,gen_arg
    ld l,0
    res 0,h
    ld (gen_base),hl
    ld (gen_tab),hl
    ld de,GEN_SIZE
    add hl,de
    jp c,gen_small
    ex de,hl
    ld hl,(gen_limit)
    or a,a
    sbc hl,de
    jp c,gen_small
    ld hl,(gen_base)
    ld (hl),0
    push hl
    pop de
    inc de
    ld bc,GEN_SIZE-1
    ldir
    ; The 39 tables (20 KB) must not cross a 64 KiB bank for the fast row
    ; kernels. Layout A: tables first. Layout B: the other areas first, the
    ; tables at +11264. If both cross, layout A with the checked kernel.
    ld hl,(gen_tab)
    call gen_cross
    if ~ defined GEN_LAYOUTB        ; test builds can force layout B
        jr z,.laid
    end if
    ld hl,(gen_tab)
    ld de,T_TABB
    add hl,de
    call gen_cross
    jr nz,.laid
    ld (gen_tab),hl
    ld de,-(T_GI+T_TABB)
    add hl,de
    ld (gen_base),hl
    xor a,a
.laid:
    if defined GEN_BANKTEST
        ld a,1                  ; test builds: always the bank-checked kernel
    end if
    ld (gen_bank),a
    ld hl,(ix+12)
    call nonzero
    jr nz,.seeded
    inc hl
.seeded:
    ld (gen_rng),hl
    ld hl,0
    ld (gen_dsrc),hl
    ld (gen_xvat),hl            ; signatures and CRCs are checked once per session
    call gen_open
    or a,a
    call z,gen_bans
    or a,a
    call z,gen_dirs
    push af
    call gen_close
    pop af
    or a,a
    jr nz,gen_done
    ld a,1
    ld (gen_ready),a
    xor a,a
gen_done:
    ld sp,ix
    pop ix
    ret
gen_arg:
    ld a,2
    jr gen_done
gen_small:
    ld a,4
    jr gen_done

; HL = start of the tables -> A = 0 (Z) if [HL, HL + 39 * 512) stays in
; one 64 KiB bank. Keeps HL.
gen_cross:
    push hl
    ld (gen_tmp),hl
    ld a,(gen_tmp+2)
    ld de,T_GI-1
    add hl,de
    ld (gen_tmp),hl
    ld hl,gen_tmp+2
    sub a,(hl)
    pop hl
    ret

if defined GEN_PROFILE
ai_GenProfile:
    ld hl,prof
    ret
prof_t0: dl 0
prof: rb 32
end if

ai_GenState:
    ld hl,(gen_base)
    ld de,T_H
    add hl,de
    ret

ai_GenReply:
    push ix
    ld ix,0
    add ix,sp
    push iy
    ld a,(gen_ready)
    or a,a
    ld a,3
    jp z,gen_reply_done
    call gen_hot
    ld a,(ix+15)
    and a,1
    ld (gen_raw),a
    ld a,(ix+15)
    and a,2
    ld (gen_fonly),a
    ; Output: non-NULL, capacity 1..65535, no wrap.
    ld hl,(ix+9)
    call nonzero
    jp z,gen_reply_arg
    ld hl,(ix+12)
    call nonzero
    jp z,gen_reply_arg
    ld de,65536
    or a,a
    sbc hl,de
    jp nc,gen_reply_arg
    ld hl,(ix+9)
    ld de,(ix+12)
    add hl,de
    jp c,gen_reply_arg
    ; Input: non-NULL, readable through 161 bytes without wrap.
    ld hl,(ix+6)
    call nonzero
    jp z,gen_reply_arg
    ld de,161
    add hl,de
    jp c,gen_reply_arg
    call gen_normalize
    jp nz,gen_reply_arg
    call gen_open
    or a,a
    jp nz,gen_reply_done
    prof_in
    call gen_encode
    prof_out 6
    ld hl,(gen_ntok)
    ld (api_prog+PG_INTOT),hl
    ld hl,0
    ld (api_rep),hl
    call gen_guard
    sbc a,a
    ld (gen_forced),a
    ; Prompt: <user> tokens <bot>.
    ld hl,TOK_USER
    call gen_step
    ld hl,(gen_base)
    ld de,T_TOK
    add hl,de
    ld (gen_feed),hl
.feed:
    ld hl,(gen_ntok)
    call nonzero
    jr z,.fed
    dec hl
    ld (gen_ntok),hl
    ld hl,(gen_feed)
    ld e,(hl)
    inc hl
    ld d,(hl)
    inc hl
    ld (gen_feed),hl
    ex de,hl
    call gen_u16
    ld (gen_ftok),hl
    call gen_step
    ld a,(gen_arch)
    cp a,2
    jr nz,.read
    ld hl,(gen_ftok)
    ld (gen_ptok),hl
    ld a,1
    ld (gen_pend),a
.read:
    call api_in
    or a,a
    jr z,.feed
    ld hl,0
    ld (gen_tlen),hl
    jp .cancel
.fed:
    ld hl,TOK_BOT
    call gen_step
    ; An answer request under a subject pack: the reply is the fixed hint,
    ; fed through the model like sampled tokens (intref.GUARD).
    ld a,(gen_forced)
    or a,a
    jr z,.free
    ld hl,gen_hint
    ld de,(gen_base)
    push de
    ld de,T_TXT
    ex (sp),hl
    add hl,de
    ex de,hl
    pop hl
    ld bc,gen_hint_len
    ldir
    call gen_encode
    ld hl,(gen_base)
    ld de,T_TOK
    add hl,de
    ld (gen_feed),hl
.free:
    xor a,a
    ld (gen_nout),a
    ld hl,0
    ld (gen_tlen),hl
    ld a,(gen_fonly)            ; directions: no reply, just <end>
    or a,a
    jp nz,.ended
.gen:
    ld a,(gen_nout)
    ld hl,gen_maxrep
    cp a,(hl)
    jp nc,.ended
    ld a,(gen_forced)
    or a,a
    jr z,.sample
    ld hl,(gen_ntok)
    call nonzero
    jp z,.ended
    dec hl
    ld (gen_ntok),hl
    ld hl,(gen_feed)
    ld e,(hl)
    inc hl
    ld d,(hl)
    inc hl
    ld (gen_feed),hl
    ex de,hl
    call gen_u16
    jr .chosen
.sample:
    call gen_logits
    prof_in
    call gen_sample
    prof_out 5
.chosen:
    ld de,TOK_END
    or a,a
    sbc hl,de
    jp z,.ended
    add hl,de
    ld (gen_tok),hl
    prof_in
    call gen_piece
    prof_out 7
    ld b,(hl)
    inc hl
    ; The reply's first piece loses its leading space.
    push hl
    ld hl,(gen_tlen)
    call nonzero
    pop hl
    jr nz,.fit
    ld a,(hl)
    cp a,' '
    jr nz,.fit
    inc hl
    dec b
.fit:
    ; Stop when tlen + len + 1 > capacity.
    push hl
    ld hl,(gen_tlen)
    ld (api_prev),hl
    ld hl,(gen_tlen)
    ld de,0
    ld e,b
    add hl,de
    inc hl
    ex de,hl
    ld hl,(ix+12)
    or a,a
    sbc hl,de
    pop hl
    jr c,.ended
    ld a,b
    or a,a
    jr z,.copied
    push hl
    ld hl,(ix+9)
    ld de,(gen_tlen)
    add hl,de
    ex de,hl
    pop hl
    ld bc,0
    ld c,a
    push bc
    ldir
    pop bc
    ld hl,(gen_tlen)
    add hl,bc
    ld (gen_tlen),hl
.copied:
    ld a,(gen_nout)
    ld hl,0
    ld l,a
    add hl,hl
    ld de,(gen_base)
    add hl,de
    ld de,T_OUT
    add hl,de
    ld de,(gen_tok)
    ld (hl),e
    inc hl
    ld (hl),d
    ld hl,gen_nout
    inc (hl)
    ld hl,(gen_tok)
    call gen_step
    call api_piece
    or a,a
    jp z,.gen
.cancel:
    ld a,AI_ERR_CANCELLED
    ld (api_res),a
.ended:
    ld hl,TOK_END
    call gen_step
    ld hl,(ix+9)
    ld de,(gen_tlen)
    add hl,de
    ld (hl),0
    ld hl,(ix+9)
    call gen_caps
    call gen_close
    call api_last
    xor a,a
gen_reply_done:
    pop iy
    ld sp,ix
    pop ix
    ret
gen_reply_arg:
    ld a,2
    jr gen_reply_done

; Identity of the open packs for saves: AILANG's body CRC, XOR the subject
; pack's if one is open, into api_buf. Z if the packs opened.
gen_packcrc:
    call gen_open
    or a,a
    ret nz
    ld hl,gen_lcrc
    ld de,api_buf
    ld bc,4
    ldir
    ld a,(api_pack)
    or a,a
    jr z,.done
    ld hl,(gen_body)
    ld de,(gen_blen)
    add hl,de
    ld de,-4
    add hl,de
    ld de,api_buf
    ld b,4
.x:
    ld a,(de)
    xor a,(hl)
    ld (de),a
    inc hl
    inc de
    djnz .x
.done:
    jp gen_close

; New conversation on the same pack: zero state and attention memory.
gen_forget:
    ld hl,(gen_base)
    ld de,T_H
    add hl,de
    ld b,GEN_H+3
.zero:
    ld (hl),0
    inc hl
    djnz .zero
    xor a,a
    ld (gen_mlen),a
    ld (gen_pend),a
    ld (gen_ghok),a
    ret

; HL = 16-bit value with garbage in the upper byte -> clean 24-bit.
gen_u16:
    ld (gen_tmp),hl
    xor a,a
    ld (gen_tmp+2),a
    ld hl,(gen_tmp)
    ret

; ------------------------------------------------------------ input text

; Lowercase into T_TXT, collapse spaces, strip ends. NZ on bad input.
gen_normalize:
    ld hl,(gen_base)
    ld de,T_TXT
    add hl,de
    ex de,hl
    push de
    ld hl,(ix+6)
    ld b,161
    ld c,1
.char:
    ld a,(hl)
    or a,a
    jr z,.end
    cp a,32
    jr c,.bad
    cp a,127
    jr nc,.bad
    inc hl
    cp a,32
    jr nz,.letter
    bit 0,c
    jr nz,.next
    ld c,1
    ld (de),a
    inc de
    jr .next
.letter:
    ld c,0
    cp a,'A'
    jr c,.store
    cp a,'Z'+1
    jr nc,.store
    or a,32
.store:
    ld (de),a
    inc de
.next:
    djnz .char
.bad:
    pop de
    or a,1
    ret
.end:
    pop hl
    bit 0,c
    jr z,.term
    ; Ends in a space or is empty. Drop the space if there is one.
    push de
    ex de,hl
    or a,a
    sbc hl,de
    pop de
    jr z,.empty
    dec de
.term:
    xor a,a
    ld (de),a
    ret
.empty:
    or a,1
    ret

; T_TXT -> T_TOK, count in gen_ntok. Greedy longest match, as intref.encode.
gen_encode:
    ld hl,0
    ld (gen_ntok),hl
    ld hl,(gen_base)
    ld de,T_TOK
    add hl,de
    push hl
    pop iy
    ld hl,(gen_base)
    ld de,T_TXT
    add hl,de
.pos:
    ld a,(hl)
    or a,a
    ret z
    ld c,a
    ld a,(gen_raw)
    or a,a
    jr nz,.piece
    ld a,c
    sub a,'0'
    cp a,10
    jr nc,.piece
    call digits
.more:
    ld a,(hl)
    cp a,'.'
    jr z,.sep
    cp a,','
    jr nz,.number
.sep:
    inc hl
    ld a,(hl)
    dec hl
    sub a,'0'
    cp a,10
    jr nc,.number
    inc hl
    call digits
    jr .more
.number:
    ld de,TOK_NUM
    jr .emit
.piece:
    ; FIRST entry for this character: id (2), offset (3).
    push hl
    ld a,c
    sub a,32
    ld bc,0
    ld c,a
    ld b,5
    mlt bc
    ld hl,(gen_sec+3*SEC_FIRST)
    add hl,bc
    ld de,0
    ld e,(hl)
    inc hl
    ld d,(hl)
    inc hl
    ld (gen_id),de
    ld hl,(hl)
    ld de,(gen_sec+3*SEC_VOCAB)
    add hl,de
    ld (gen_cand),hl
    pop hl
.candidate:
    ; Compare piece [len][chars] at gen_cand with the text at HL.
    push hl
    ex de,hl
    ld hl,(gen_cand)
    ld b,(hl)
    inc hl
.cmp:
    ld a,(de)
    cp a,(hl)
    jr nz,.miss
    ; Without raw numbers a number is one <num>: no piece may cover a digit
    ; (intref sees "\0" there, which no piece holds).
    sub a,'0'
    cp a,10
    jr nc,.char
    ld a,(gen_raw)
    or a,a
    jr z,.miss
.char:
    inc hl
    inc de
    djnz .cmp
    ; Match: HL text advanced by len. DE = text + len.
    pop hl
    ex de,hl
    ld de,(gen_id)
    jr .emit
.miss:
    pop hl
    push hl
    ld hl,(gen_cand)
    ld de,0
    ld e,(hl)
    inc de
    add hl,de
    ld (gen_cand),hl
    ld hl,(gen_id)
    inc hl
    ld (gen_id),hl
    pop hl
    jr .candidate
.emit:
    ld (iy+0),e
    ld (iy+1),d
    lea iy,iy+2
    push hl
    ld hl,(gen_ntok)
    inc hl
    ld (gen_ntok),hl
    pop hl
    jp .pos

; ------------------------------------------------------------ model step

; One token through the GRU. HL = token id. When gen_logits already computed
; gh from the current state (gen_ghok), the recurrent half is skipped.
gen_step:
    push hl
    ld a,(gen_pend)
    or a,a
    jr nz,.tables
    ld a,(gen_ghok)
    or a,a
    jr nz,.cached
.tables:
    ld hl,(gen_base)
    ld de,T_H
    add hl,de
    ld de,(gen_tab)
    ld b,39
    prof_in
    call gen_build
    prof_out 0
    ld a,(gen_pend)
    or a,a
    call nz,gen_key
    call gen_hh
.cached:
    pop hl
    ; Embedding row: 13 code bytes at EMBED + 13*t, magnitude EMAG[t].
    push hl
    ld de,(gen_sec+3*SEC_EMAG)
    add hl,de
    ld a,(hl)
    ld (gen_mag),a
    pop hl
    push hl
    pop de
    add hl,hl
    add hl,de
    add hl,hl
    add hl,hl
    add hl,de
    ld de,(gen_sec+3*SEC_EMBED)
    add hl,de
    push hl
    ld hl,(gen_base)
    ld de,T_VEC
    add hl,de
    ex de,hl
    pop hl
    ld c,13
.byte:
    ld a,(hl)
    inc hl
    push hl
    ld b,5
.trit:
    ; q = code / 3 = (code * 171) >> 9, digit = code - 3q
    ld hl,0
    ld l,a
    ld h,171
    mlt hl
    srl h
    ld l,a
    ld a,h
    add a,a
    add a,h
    neg
    add a,l
    jr z,.zero
    dec a
    ld a,(gen_mag)
    jr z,.put
    neg
    jr .put
.zero:
    xor a,a
.put:
    ld (de),a
    inc de
    ld a,h
    djnz .trit
    pop hl
    dec c
    jr nz,.byte
    ; gi = IX * x
    ld hl,(gen_base)
    ld de,T_VEC
    add hl,de
    ld de,(gen_tab)
    ld b,13
    prof_in
    call gen_build
    prof_out 0
    ld hl,576
    ld de,(gen_sec+3*SEC_IX)
    ld bc,T_GI
    prof_in
    call gen_rows13
    prof_out 1
    ld bc,T_GI
    ld de,(gen_sec+3*SEC_IXP)
    ld hl,576
    prof_in
    call gen_params
    prof_out 2
    xor a,a
    ld (gen_ghok),a
    prof_in
    call gen_gates
    prof_out 3
    ret

; gh = HH * h from the tables currently built for h.
gen_hh:
    ld hl,576
    ld de,(gen_sec+3*SEC_HH)
    ld bc,T_GH
    prof_in
    call gen_rows39
    prof_out 1
    ld bc,T_GH
    ld de,(gen_sec+3*SEC_HHP)
    ld hl,576
    prof_in
    call gen_params
    prof_out 2
    ret

; Gates, as intref.step. Rows are interleaved per unit (r, z, n), so unit j
; reads gi and gh at 6j. Updates T_H in place.
gen_gates:
    push ix
    ld hl,(gen_base)
    ld de,T_GI
    add hl,de
    push hl
    pop ix
    ld hl,(gen_base)
    ld de,T_GH
    add hl,de
    push hl
    pop iy
    ld hl,(gen_base)
    ld de,T_H
    add hl,de
    ld (gg_h),hl
    ld a,GEN_H
    ld (gg_cnt),a
.unit:
    ld l,(ix+0)
    ld h,(ix+1)
    ld e,(iy+0)
    ld d,(iy+1)
    call gen_addsat
    call gen_sig16
    ld (gg_r),a
    ld l,(ix+2)
    ld h,(ix+3)
    ld e,(iy+2)
    ld d,(iy+3)
    call gen_addsat
    call gen_sig16
    ld (gg_z),a
    ld c,(iy+4)
    ld b,(iy+5)
    ld a,(gg_r)
    call gen_mulr8
    ld e,(ix+4)
    ld d,(ix+5)
    call gen_addsat
    call gen_tanh16
    ld (gg_n),a
    ld e,a
    rla
    sbc a,a
    ld d,a
    ld hl,(gg_h)
    ld a,(hl)
    ld l,a
    rla
    sbc a,a
    ld h,a
    ld a,l
    sub a,e
    ld c,a
    ld a,h
    sbc a,d
    ld b,a
    ld a,(gg_z)
    call gen_mulr8
    ld a,(gg_n)
    add a,l
    ld hl,(gg_h)
    ld (hl),a
    inc hl
    ld (gg_h),hl
    lea ix,ix+6
    lea iy,iy+6
    ld hl,gg_cnt
    dec (hl)
    jp nz,.unit
    pop ix
    ret

; Logits for the current state into T_L. Also leaves gh for the next step.
gen_logits:
    ld hl,(gen_base)
    ld de,T_H
    add hl,de
    ld de,(gen_tab)
    ld b,39
    prof_in
    call gen_build
    prof_out 0
    ld hl,GEN_EMB
    ld de,(gen_sec+3*SEC_OUT)
    ld bc,T_GI
    prof_in
    call gen_rows39
    prof_out 1
    ld bc,T_GI
    ld de,(gen_sec+3*SEC_OUTP)
    ld hl,GEN_EMB
    prof_in
    call gen_params
    prof_out 2
    ld a,(api_pack)
    or a,a
    call nz,gen_xw
    ld a,(gen_mlen)
    or a,a
    call nz,gen_query
    call gen_hh
    ld a,1
    ld (gen_ghok),a
    ld a,(gen_mlen)
    or a,a
    jr z,.plain
    prof_in
    call gen_attend
    prof_out 4
.plain:
    ld a,(api_pack)
    or a,a
    call nz,gen_xp
    ; e = TANH(pre) into T_VEC, T_VEC[64] = 0
    push ix
    ld hl,(gen_base)
    ld de,T_GI
    add hl,de
    push hl
    pop ix
    ld hl,(gen_base)
    ld de,T_VEC
    add hl,de
    ld b,GEN_EMB
.e:
    push hl
    push bc
    ld l,(ix+0)
    ld h,(ix+1)
    call gen_tanh16
    pop bc
    pop hl
    ld (hl),a
    inc hl
    lea ix,ix+2
    djnz .e
    ld (hl),0
    pop ix
    ; S_v = EMBED_v . e into T_L + 1024, then L_v = EMAG_v * S_v + 256 * LBIAS_v
    ; into T_L. Writing 3v never passes the unread S at 1024 + 2v.
    ld hl,(gen_base)
    ld de,T_VEC
    add hl,de
    ld de,(gen_tab)
    ld b,13
    prof_in
    call gen_build
    prof_out 0
    ld hl,(gen_vocab)
    ld de,(gen_sec+3*SEC_EMBED)
    ld bc,T_L+1024
    prof_in
    call gen_rows13
    prof_out 1
    prof_in
    push ix
    ld hl,(gen_base)
    ld de,T_L+1024
    add hl,de
    push hl
    pop ix
    ld hl,(gen_base)
    ld de,T_L
    add hl,de
    push hl
    pop iy
    ld hl,(gen_sec+3*SEC_EMAG)
    ld (gg_h),hl
    ld hl,(gen_sec+3*SEC_LBIAS)
    dec hl
    ld (gg_gh),hl
    ld hl,(gen_vocab)
    ld (gen_cnt),hl
.v:
    ; |S| <= 64 * 127, so B * EMAG fits signed 16 bits. gl_t+0 stays 0.
    ld hl,(gg_h)
    ld a,(hl)
    inc hl
    ld (gg_h),hl
    ld b,(ix+1)
    ld hl,0
    ld h,b
    ld l,a
    mlt hl
    bit 7,b
    jr z,.bpos
    ld e,a
    ld a,h
    sub a,e
    ld h,a
    ld a,e
.bpos:
    ld (gl_t+1),hl
    ld de,0
    ld e,(ix+0)
    ld d,a
    mlt de
    ld hl,(gl_t)
    add hl,de
    ex de,hl
    ; 256 * LBIAS_v: the int16 read one byte early, low byte cleared
    ld hl,(gg_gh)
    inc hl
    inc hl
    ld (gg_gh),hl
    dec hl
    dec hl
    ld hl,(hl)
    ld l,0
    add hl,de
    ld (iy+0),hl
    lea ix,ix+2
    lea iy,iy+3
    ld hl,(gen_cnt)
    dec hl
    ld (gen_cnt),hl
    ld a,h
    or a,l
    jr nz,.v
    pop ix
    prof_out 4
    ld a,(api_pack)
    or a,a
    ret z
    jp gen_mask

; The open packs' directions (subject pack first, else AILANG's) become the
; session's, fed before the next request. Text is checked when stored.
gen_dirs:
    ld hl,(gen_dsrc)
    call nonzero
    ret z
    ld b,(hl)                   ; 1..160, from gen_parse
    ld de,api_dirs
    ld a,b
    ld (de),a
.copy:
    inc hl
    inc de
    ld a,(hl)
    cp a,32
    jr c,.bad
    cp a,127
    jr nc,.bad
    ld (de),a
    djnz .copy
    ld a,1
    ld (api_dpend),a
    xor a,a
    ret
.bad:
    xor a,a
    ld (api_dirs),a
    ld a,6
    ret

; ------------------------------------------------------------ subject expert
; Carry set if a subject pack is open and the normalized input (T_TXT) holds
; one of the answer-request phrases (intref.GUARD).
gen_guard:
    ld a,(api_pack)
    or a,a
    ret z
    ld a,(gen_flags)            ; dev flag 2: answer requests reach the model
    and a,4
    ret nz
    ld hl,gen_asks
.phrase:
    ld a,(hl)
    or a,a
    ret z
    ld de,(gen_base)
    push hl
    ld hl,T_TXT
    add hl,de
    ex de,hl
    pop hl
.start:
    ld a,(de)
    or a,a
    jr z,.next
    push hl
    push de
.cmp:
    ld a,(hl)
    or a,a
    jr z,.found
    ex de,hl
    cp a,(hl)
    ex de,hl
    jr nz,.no
    inc hl
    inc de
    jr .cmp
.no:
    pop de
    pop hl
    inc de
    jr .start
.found:
    pop de
    pop hl
    scf
    ret
.next:
    xor a,a
    ld bc,64
    cpir
    jr .phrase
gen_asks:
    db 'just tell me',0, 'the answer',0, 'do it for me',0, 'solve it for me',0
    db 'do my homework',0, 'just give me',0, 0
gen_hint: db 'what have you tried so far?',0
gen_hint_len := $-gen_hint

; With a subject pack open (unsigned: no numerals), tokens holding a digit or
; one of +*/=^<>% are never sampled or copied: a bit per token in T_BAN.
gen_bans:
    ld a,(api_pack)
    or a,a
    ret z
    ld a,(gen_flags)            ; dev flag 1: numerals
    and a,2
    ld a,0
    ret nz
    ld hl,(gen_sec+3*SEC_VOCAB)
    ld bc,TOK_NUM+1
.tok:
    push hl
    ld hl,(gen_vocab)
    or a,a
    sbc hl,bc
    pop hl
    jr nz,.word
    xor a,a
    ret
.word:
    ld d,(hl)
    inc hl
.ch:
    ld a,(hl)
    inc hl
    push hl
    push bc
    ld hl,gen_masked
    ld bc,18
    cpir
    pop bc
    pop hl
    jr nz,.ok
    ; set bit C&7 of T_BAN[BC >> 3]
    push hl
    push bc
    ld a,c
    and a,7
    ld e,a
    srl b
    rr c
    srl b
    rr c
    srl b
    rr c
    ld hl,(gen_base)
    add hl,bc
    ld bc,T_BAN
    add hl,bc
    ld a,1
    inc e
.sh:
    dec e
    jr z,.put
    add a,a
    jr .sh
.put:
    or a,(hl)
    ld (hl),a
    pop bc
    pop hl
.ok:
    dec d
    jr nz,.ch
    inc bc
    jr .tok
gen_masked: db '0123456789+*/=^<>%'

; Carry set if token DE is banned. Keeps DE.
gen_banned:
    push de
    ld a,e
    and a,7
    inc a
    srl d
    rr e
    srl d
    rr e
    srl d
    rr e
    ld hl,(gen_base)
    add hl,de
    ld de,T_BAN
    add hl,de
    ld e,a
    ld a,(hl)
.bit:
    rrca
    dec e
    jr nz,.bit
    pop de
    ret

; Banned logits to -8,000,000: below the top-k floor, never chosen.
gen_mask:
    push iy
    ld hl,(gen_base)
    ld de,T_L
    add hl,de
    push hl
    pop iy
    ld hl,(gen_base)
    ld de,T_BAN
    add hl,de
    ld c,128
    ld de,-8000000
.byte:
    ld a,(hl)
    inc hl
    ld b,8
.bit:
    rra
    jr nc,.next
    ld (iy+0),de
.next:
    lea iy,iy+3
    djnz .bit
    dec c
    jr nz,.byte
    pop iy
    ret

; intref Model.logits: pre = sat16(pre + XP act8(XW h)), after attention.
T_XW := T_L+1536                ; U int16
T_XU := T_L+1920                ; U int8, then zeros to a whole group
T_XP := T_L+2176                ; 64 int16

; XW h from the h tables, before gen_hh is done with them.
gen_xw:
    ld hl,(gen_xu)
    ld de,(gen_xwc)
    ld bc,T_XW
    call gen_rows39
    ld hl,(gen_xu)
    ld de,(gen_xwp)
    ld bc,T_XW
    jp gen_params

gen_xp:
    ld hl,(gen_base)
    ld de,T_XU
    add hl,de
    ex de,hl
    ld hl,(gen_base)
    ld bc,T_XW
    add hl,bc
    ld a,(gen_xu)
    ld b,a
    ld c,0
    call gen_act8
    xor a,a
    ld (de),a
    inc de
    ld (de),a
    inc de
    ld (de),a
    ld hl,(gen_base)
    ld de,T_XU
    add hl,de
    ld de,(gen_tab)
    ld a,(gen_xg)
    ld b,a
    call gen_build
    ld hl,GEN_EMB
    ld de,(gen_xpc)
    ld bc,T_XP
    ld a,(gen_xg)
    cp a,13
    jr z,.narrow
    call gen_rows39
    jr .scale
.narrow:
    call gen_rows13
.scale:
    ld hl,GEN_EMB
    ld de,(gen_xpp)
    ld bc,T_XP
    call gen_params
    ; T_GI[i] = sat16(T_GI[i] + T_XP[i])
    push ix
    ld hl,(gen_base)
    ld de,T_XP
    add hl,de
    push hl
    pop ix
    ld b,GEN_EMB
.add:
    push bc
    ld de,T_GI-T_XP
    lea hl,ix+0
    add hl,de
    push hl
    ld e,(ix+0)
    ld d,(ix+1)
    ld a,(hl)
    inc hl
    ld h,(hl)
    ld l,a
    call gen_addsat
    ex de,hl
    pop hl
    ld (hl),e
    inc hl
    ld (hl),d
    lea ix,ix+2
    pop bc
    djnz .add
    pop ix
    ret

; Section pointers and sizes of the expert, after gen_open. U = 64: XW
; params at +2496, XP codes +256 later, XP params +832; U = 192: +7488,
; +768, +2496.
gen_xset:
    push ix
    ld hl,gen_xoff
    ld a,(gen_xarch)
    or a,a
    jr z,.arch
    ld hl,gen_xoff+11
.arch:
    ld a,(hl)
    inc hl
    ld (gen_xu),a
    ld a,(hl)
    inc hl
    ld (gen_xg),a
    ld de,(gen_sec+3*SEC_XPERT)
    ld (gen_xwc),de
    ld ix,gen_xwp
    ld b,3
.ptr:
    push bc
    ld bc,0
    ld c,(hl)
    inc hl
    ld b,(hl)
    inc hl
    inc hl
    ex de,hl
    add hl,bc
    ex de,hl
    ld (ix+0),de
    lea ix,ix+3
    pop bc
    djnz .ptr
    pop ix
    xor a,a
    ret
gen_xoff:
    db 64, 13
    dl 64*39, 64*4, 64*13
    db 192, 39
    dl 192*39, 192*4, 64*39

; ------------------------------------------------------------ attention
; Arch 2 (host/lm/intref.py, Model.look): keys of the last 128 user tokens,
; query from the state, integer softmax weights, an int8 context into the
; output layer, and a copy gate for gen_sample.

; Clamp B int16 values at HL to int8 and store A-biased bytes at DE.
; C = 0 stores int8, C = 128 stores k + 128.
gen_act8:
    push bc
    ld c,(hl)
    inc hl
    ld b,(hl)
    inc hl
    ld a,b
    or a,a
    jr z,.small
    inc a
    jr z,.minus
    bit 7,b
    ld a,127
    jr z,.put
    ld a,-127
    jr .put
.small:
    ld a,c
    cp a,128
    jr c,.put
    ld a,127
    jr .put
.minus:
    ld a,c
    cp a,129
    jr nc,.put
    ld a,-127
.put:
    pop bc
    add a,c
    ld (de),a
    inc de
    djnz gen_act8
    ret

; Key of the pending user token from the h tables into the memory.
gen_key:
    ld hl,GEN_KEY
    ld de,(gen_sec+3*SEC_ATTN)
    ld bc,T_GI
    call gen_rows39
    ld hl,(gen_sec+3*SEC_ATTN)
    ld de,A_KEYP
    add hl,de
    ex de,hl
    ld bc,T_GI
    ld hl,GEN_KEY
    call gen_params
    ld a,(gen_mlen)
    cp a,GEN_MEM
    jr c,.room
    ; Full: drop the oldest entry. DE ends at the last slot.
    ld hl,(gen_base)
    ld de,T_MEM
    add hl,de
    push hl
    pop de
    ld bc,GEN_ENT
    add hl,bc
    ld bc,GEN_ENT*(GEN_MEM-1)
    ldir
    jr .fill
.room:
    inc a
    ld (gen_mlen),a
    dec a
    ld hl,0
    ld l,a
    ld h,GEN_ENT
    mlt hl
    ld de,(gen_base)
    add hl,de
    ld de,T_MEM
    add hl,de
    ex de,hl
.fill:
    ld hl,(gen_ptok)
    ex de,hl
    ld (hl),e
    inc hl
    ld (hl),d
    inc hl
    ex de,hl
    ld hl,(gen_base)
    ld bc,T_GI
    add hl,bc
    ld b,GEN_KEY
    ld c,128
    call gen_act8
    xor a,a
    ld (gen_pend),a
    ret

; Query into T_Q and copy gate into gen_gate, from the h tables.
gen_query:
    ld hl,GEN_KEY
    ld de,(gen_sec+3*SEC_ATTN)
    ex de,hl
    ld bc,A_Q
    add hl,bc
    ex de,hl
    ld bc,T_GI+128
    call gen_rows39
    ld hl,(gen_sec+3*SEC_ATTN)
    ld de,A_QP
    add hl,de
    ex de,hl
    ld bc,T_GI+128
    ld hl,GEN_KEY
    call gen_params
    ld hl,(gen_base)
    ld de,T_Q
    add hl,de
    ex de,hl
    ld hl,(gen_base)
    ld bc,T_GI+128
    add hl,bc
    ld b,GEN_KEY
    ld c,0
    call gen_act8
    ld hl,(gen_sec+3*SEC_ATTN)
    ld de,A_COPY
    add hl,de
    ex de,hl
    ld hl,1
    ld bc,T_GI+320
    call gen_rows39
    ld hl,(gen_sec+3*SEC_ATTN)
    ld de,A_COPYP
    add hl,de
    ex de,hl
    ld hl,1
    ld bc,T_GI+320
    call gen_params
    ld hl,(gen_base)
    ld de,T_GI+320
    add hl,de
    ld a,(hl)
    inc hl
    ld h,(hl)
    ld l,a
    call gen_sig16
    ld (gen_gate),a
    ret

; Weights into T_AW and context added to the output pre-activations at T_GI.
gen_attend:
    push ix
    ; score_m = sum q_i (k_i + 128), into T_L as int24. The 128 sum q
    ; offset is the same for every entry and cancels in best - score.
    ld hl,(gen_base)
    ld de,T_MEM+2
    add hl,de
    push hl
    pop iy
    ld hl,(gen_base)
    ld de,T_L
    add hl,de
    ld (ga_out),hl
    ld a,(gen_mlen)
    ld (ga_cnt),a
.score:
    ld hl,(gen_base)
    ld de,T_Q
    add hl,de
    push hl
    pop ix
    ld de,0
    ld b,GEN_KEY
.term:
    ld a,(ix+0)
    ld hl,0
    or a,a
    jp p,.qpos
    neg
    ld h,a
    ld l,(iy+0)
    mlt hl
    ex de,hl
    or a,a
    sbc hl,de
    ex de,hl
    jr .tnext
.qpos:
    ld h,a
    ld l,(iy+0)
    mlt hl
    add hl,de
    ex de,hl
.tnext:
    inc ix
    inc iy
    djnz .term
    ld hl,(ga_out)
    ld (hl),de
    inc hl
    inc hl
    inc hl
    ld (ga_out),hl
    lea iy,iy+2
    ld hl,ga_cnt
    dec (hl)
    jr nz,.score
    ; best = max score
    ld hl,(gen_base)
    ld de,T_L
    add hl,de
    push hl
    pop iy
    ld de,(iy+0)
    ld a,(gen_mlen)
    ld b,a
.max:
    ld hl,(iy+0)
    or a,a
    sbc hl,de
    jp m,.less
    ld de,(iy+0)
.less:
    lea iy,iy+3
    djnz .max
    ld (ga_best),de
    ; w_m = EXP[(min(best - score, 360000) * 46) >> 16] >> 4
    ld hl,(gen_base)
    ld de,T_L
    add hl,de
    push hl
    pop iy
    ld hl,(gen_base)
    ld de,T_AW
    add hl,de
    ld (ga_out),hl
    ld hl,0
    ld (ga_total),hl
    ld a,(gen_mlen)
    ld (ga_cnt),a
.weight:
    ld hl,(ga_best)
    ld de,(iy+0)
    or a,a
    sbc hl,de
    ld de,360000
    or a,a
    sbc hl,de
    jr c,.near
    ld hl,0
.near:
    add hl,de
    add hl,hl
    push hl
    add hl,hl
    push hl
    add hl,hl
    push hl
    add hl,hl
    add hl,hl
    pop de
    add hl,de
    pop de
    add hl,de
    pop de
    add hl,de
    ld (gen_tmp),hl
    ld a,(gen_tmp+2)
    call gen_exp
    ex de,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,hl
    ld a,h
    ld hl,(ga_out)
    ld (hl),a
    inc hl
    ld (ga_out),hl
    ld hl,(ga_total)
    ld de,0
    ld e,a
    add hl,de
    ld (ga_total),hl
    lea iy,iy+3
    ld hl,ga_cnt
    dec (hl)
    jr nz,.weight
    ; acc_i = sum_m w_m * EMAG_t * trit_ti, int24 at T_ACC (65 slots)
    ld hl,(gen_base)
    ld de,T_ACC
    add hl,de
    ld (hl),0
    push hl
    pop de
    inc de
    ld bc,3*65-1
    ldir
    ld hl,(gen_base)
    ld de,T_MEM
    add hl,de
    ld (ga_ent),hl
    ld hl,(gen_base)
    ld de,T_AW
    add hl,de
    ld (ga_out),hl
    ld a,(gen_mlen)
    ld (ga_cnt),a
.entry:
    ld hl,(ga_out)
    ld a,(hl)
    inc hl
    ld (ga_out),hl
    or a,a
    jp z,.enext
    ld (ga_w),a
    ld hl,(ga_ent)
    ld de,0
    ld e,(hl)
    inc hl
    ld d,(hl)
    ; p = w * EMAG[t]; BC = -p
    ld hl,(gen_sec+3*SEC_EMAG)
    add hl,de
    ld a,(hl)
    ld hl,0
    ld l,a
    ld a,(ga_w)
    ld h,a
    mlt hl
    ld (ga_p),hl
    ; codes at EMBED + 13 t
    ex de,hl
    push hl
    pop de
    add hl,hl
    add hl,de
    add hl,hl
    add hl,hl
    add hl,de
    ld de,(gen_sec+3*SEC_EMBED)
    add hl,de
    ld (ga_code),hl
    ld hl,(gen_base)
    ld de,T_ACC
    add hl,de
    push hl
    pop iy
    ld a,13
    ld (ga_bytes),a
.cbyte:
    ld hl,(ga_code)
    ld a,(hl)
    inc hl
    ld (ga_code),hl
    ld c,5
.ctrit:
    ld hl,0
    ld l,a
    ld h,171
    mlt hl
    srl h
    ld l,a
    ld a,h
    ld (ga_q),a
    add a,a
    add a,h
    neg
    add a,l
    jr z,.czero
    ld de,(ga_p)
    dec a
    ld hl,(iy+0)
    jr z,.cplus
    or a,a
    sbc hl,de
    jr .cput
.cplus:
    add hl,de
.cput:
    ld (iy+0),hl
.czero:
    lea iy,iy+3
    ld a,(ga_q)
    dec c
    jr nz,.ctrit
    ld hl,ga_bytes
    dec (hl)
    jr nz,.cbyte
.enext:
    ld hl,(ga_ent)
    ld de,GEN_ENT
    add hl,de
    ld (ga_ent),hl
    ld hl,ga_cnt
    dec (hl)
    jp nz,.entry
    ; ctx_i = sign * ((2 |acc_i| + total) // (2 total)) into T_VEC, then
    ; T_VEC[64] = 0. Quotients are at most 127: D_j = 2 total << j, j < 7.
    ld hl,(ga_total)
    add hl,hl
    ld ix,ga_dsh
    ld b,7
.dsh:
    ld (ix+0),hl
    lea ix,ix+3
    add hl,hl
    djnz .dsh
    ld hl,(gen_base)
    ld de,T_ACC
    add hl,de
    push hl
    pop iy
    ld hl,(gen_base)
    ld de,T_VEC
    add hl,de
    ld (ga_out),hl
    ld a,GEN_EMB
    ld (ga_cnt),a
.div:
    ld hl,(iy+0)
    ld (gen_tmp),hl
    ld a,(gen_tmp+2)
    ld (ga_sign),a
    bit 7,a
    jr z,.dpos
    ex de,hl
    ld hl,0
    or a,a
    sbc hl,de
.dpos:
    add hl,hl
    ld de,(ga_total)
    add hl,de
    ld ix,ga_dsh+18
    ld c,0
    ld b,7
.dbit:
    sla c
    ld de,(ix+0)
    or a,a
    sbc hl,de
    jr nc,.dset
    add hl,de
    jr .dnext
.dset:
    inc c
.dnext:
    lea ix,ix-3
    djnz .dbit
    ld a,(ga_sign)
    bit 7,a
    ld a,c
    jr z,.dst
    neg
.dst:
    ld hl,(ga_out)
    ld (hl),a
    inc hl
    ld (ga_out),hl
    lea iy,iy+3
    ld hl,ga_cnt
    dec (hl)
    jr nz,.div
    ld hl,(ga_out)
    ld (hl),0
    ; CTX ctx into T_GI+192, added to OUT h at T_GI with saturation
    ld hl,(gen_base)
    ld de,T_VEC
    add hl,de
    ld de,(gen_tab)
    ld b,13
    call gen_build
    ld hl,(gen_sec+3*SEC_ATTN)
    ld de,A_CTX
    add hl,de
    ex de,hl
    ld hl,GEN_EMB
    ld bc,T_GI+192
    call gen_rows13
    ld hl,(gen_sec+3*SEC_ATTN)
    ld de,A_CTXP
    add hl,de
    ex de,hl
    ld hl,GEN_EMB
    ld bc,T_GI+192
    call gen_params
    ld hl,(gen_base)
    ld de,T_GI
    add hl,de
    push hl
    pop ix
    ld de,192
    add hl,de
    push hl
    pop iy
    ld b,GEN_EMB
.add:
    push bc
    ld l,(ix+0)
    ld h,(ix+1)
    ld e,(iy+0)
    ld d,(iy+1)
    call gen_addsat
    ld (ix+0),l
    ld (ix+1),h
    lea ix,ix+2
    lea iy,iy+2
    pop bc
    djnz .add
    pop ix
    ret

; HL = total (1..2^23) -> HL = r, uniform in [0, total), by redrawing
; (rand & mask) with mask the smallest 2^k - 1 >= total.
gen_rdraw:
    ld (gc_total),hl
    ld hl,0
.mask:
    ld de,(gc_total)
    or a,a
    sbc hl,de
    add hl,de
    jr nc,.masked
    add hl,hl
    inc hl
    jr .mask
.masked:
    ld (gs_mask),hl
.again:
    call gen_rand
    ld a,(gen_rng)
    ld hl,gs_mask
    and a,(hl)
    ld (gen_tmp),a
    ld a,(gen_rng+1)
    inc hl
    and a,(hl)
    ld (gen_tmp+1),a
    ld a,(gen_rng+2)
    inc hl
    and a,(hl)
    ld (gen_tmp+2),a
    ld hl,(gen_tmp)
    ld de,(gc_total)
    or a,a
    sbc hl,de
    jr nc,.again
    ld hl,(gen_tmp)
    ret

; Copy branch: a user token by attention weight, skipping banned tokens
; and the last 24 reply tokens. Carry set and HL = token, or carry clear
; when nothing is left. Zeroes the skipped weights in T_AW.
gen_copy:
    ld a,(gen_nout)
    sub a,GEN_RECENT
    jr nc,.from
    xor a,a
.from:
    ld (gc_from),a
    ld hl,(gen_base)
    ld de,T_MEM
    add hl,de
    ld (ga_ent),hl
    ld hl,(gen_base)
    ld de,T_AW
    add hl,de
    ld (ga_out),hl
    ld hl,0
    ld (ga_total),hl
    ld a,(gen_mlen)
    ld (ga_cnt),a
.m:
    ld hl,(ga_out)
    ld a,(hl)
    or a,a
    jr z,.mnext
    ld hl,(ga_ent)
    ld de,0
    ld e,(hl)
    inc hl
    ld d,(hl)
    ld a,d
    or a,a
    jr nz,.allowed
    ld a,e
    cp a,TOK_NUM+1
    jr nc,.allowed
    cp a,TOK_END
    jr nz,.drop
.allowed:
    call gen_banned
    jr c,.drop
    ld a,(gc_from)
    ld b,a
.recent:
    ld a,(gen_nout)
    cp a,b
    jr z,.keep
    ld a,b
    push de
    call gs_out
    pop de
    or a,a
    sbc hl,de
    jr z,.drop
    inc b
    jr .recent
.drop:
    ld hl,(ga_out)
    ld (hl),0
    jr .mnext
.keep:
    ld hl,(ga_out)
    ld a,(hl)
    ld hl,(ga_total)
    ld de,0
    ld e,a
    add hl,de
    ld (ga_total),hl
.mnext:
    ld hl,(ga_out)
    inc hl
    ld (ga_out),hl
    ld hl,(ga_ent)
    ld de,GEN_ENT
    add hl,de
    ld (ga_ent),hl
    ld hl,ga_cnt
    dec (hl)
    jr nz,.m
    ld hl,(ga_total)
    call nonzero
    jr nz,.draw
    or a,a
    ret
.draw:
    call gen_rdraw
    ex de,hl
    ld hl,(gen_base)
    ld bc,T_AW
    add hl,bc
    ld (ga_out),hl
    ld hl,(gen_base)
    ld bc,T_MEM
    add hl,bc
    ld (ga_ent),hl
    ex de,hl
.walk:
    push hl
    ld hl,(ga_out)
    ld de,0
    ld e,(hl)
    inc hl
    ld (ga_out),hl
    pop hl
    or a,a
    sbc hl,de
    jr c,.picked
    push hl
    ld hl,(ga_ent)
    ld de,GEN_ENT
    add hl,de
    ld (ga_ent),hl
    pop hl
    jr .walk
.picked:
    ld hl,(ga_ent)
    ld de,0
    ld e,(hl)
    inc hl
    ld d,(hl)
    ex de,hl
    scf
    ret

; ------------------------------------------------------------ sampling

; T_L -> HL = token, as intref.sample with temperature 0.7.
gen_sample:
    ; With attention memory: one draw against the copy gate first.
    ld a,(gen_mlen)
    or a,a
    jr z,.vocab
    call gen_rand
    ld a,(gen_gate)
    ld b,a
    ld a,(gen_rng)
    cp a,b
    jr nc,.vocab
    call gen_copy
    ret c
.vocab:
    ; Penalize each distinct token among the last 24 reply tokens once.
    ld a,(gen_nout)
    sub a,GEN_RECENT
    jr nc,.start
    xor a,a
.start:
    ld (gs_from),a
    ld (gs_i),a
.pen:
    ld a,(gs_i)
    ld hl,gen_nout
    cp a,(hl)
    jr nc,.top
    call gs_out
    ld (gs_t),hl
    ld a,(gs_from)
    ld (gs_j),a
.dup:
    ld a,(gs_j)
    ld hl,gs_i
    cp a,(hl)
    jr nc,.fresh
    call gs_out
    ld de,(gs_t)
    or a,a
    sbc hl,de
    jr z,.seen
    ld hl,gs_j
    inc (hl)
    jr .dup
.fresh:
    ld hl,(gs_t)
    call gs_logit
    push hl
    ld hl,(hl)
    ld de,GEN_PEN
    or a,a
    sbc hl,de
    ex de,hl
    pop hl
    ld (hl),de
.seen:
    ld hl,gs_i
    inc (hl)
    jr .pen
.top:
    ; Top 20 by logit, ties to the lower id. Of ids 0..4 only <end>.
    xor a,a
    ld (gs_cnt),a
    ld hl,-4000000
    ld (gs_thr),hl
    ld hl,(gen_base)
    ld de,T_L+3*TOK_END
    add hl,de
    ld hl,(hl)
    ld (gs_lv),hl
    ld hl,TOK_END
    ld (gs_t),hl
    call gs_insert
    ld hl,(gen_base)
    ld de,T_L+3*(TOK_NUM+1)
    add hl,de
    push hl
    pop iy
    ld hl,(gen_vocab)
    ld bc,-(TOK_NUM+1)
    add hl,bc
    push hl
    pop bc
    ld de,(gs_thr)
.cand:
    ld hl,(iy+0)
    or a,a
    sbc hl,de
    jr z,.next
    jp p,.ins
.next:
    lea iy,iy+3
    dec bc
    ld a,b
    or a,c
    jr nz,.cand
    jr .weights
.ins:
    push bc
    ld hl,(gen_vocab)
    or a,a
    sbc hl,bc
    ld (gs_t),hl
    ld hl,(iy+0)
    ld (gs_lv),hl
    call gs_insert
    pop bc
    ld de,(gs_thr)
    jr .next
.weights:
    ; w_i = EXP[min(255, (min(best - L_i, 180000) * 93) >> 16)]
    xor a,a
    call gs_topl
    ld hl,(hl)
    ld (gs_lv),hl
    ld hl,0
    ld (gs_total),hl
    xor a,a
    ld (gs_i),a
.w:
    ld a,(gs_i)
    ld hl,gs_cnt
    cp a,(hl)
    jp nc,.draw
    call gs_topl
    ld de,(hl)
    ld hl,(gs_lv)
    or a,a
    sbc hl,de
    ld de,180000
    or a,a
    sbc hl,de
    jr c,.under
    ld hl,0
.under:
    add hl,de
    ld (gen_tmp),hl
    ; t2 + ((t0 >> 8) + t1) >> 8, with t_k = d_k * 93
    ld hl,0
    ld a,(gen_tmp)
    ld l,a
    ld h,GEN_TEMPQ
    mlt hl
    ld de,0
    ld e,h
    ld hl,0
    ld a,(gen_tmp+1)
    ld l,a
    ld h,GEN_TEMPQ
    mlt hl
    add hl,de
    ld e,h
    ld hl,0
    ld a,(gen_tmp+2)
    ld l,a
    ld h,GEN_TEMPQ
    mlt hl
    add hl,de
    ld de,256
    or a,a
    sbc hl,de
    jr c,.small
    ld hl,255
    jr .index
.small:
    add hl,de
.index:
    ld a,l
    call gen_exp
    push de
    ld a,(gs_i)
    call gs_topw
    pop de
    ld (hl),e
    inc hl
    ld (hl),d
    ld hl,(gs_total)
    add hl,de
    ld (gs_total),hl
    ld hl,gs_i
    inc (hl)
    jp .w
.draw:
    ; mask = smallest 2^k - 1 >= total; draw until (rand & mask) < total.
    ld hl,0
.mask:
    ld de,(gs_total)
    or a,a
    sbc hl,de
    add hl,de
    jr nc,.masked
    add hl,hl
    inc hl
    jr .mask
.masked:
    ld (gs_mask),hl
.again:
    call gen_rand
    ld a,(gen_rng)
    ld hl,gs_mask
    and a,(hl)
    ld (gen_tmp),a
    ld a,(gen_rng+1)
    inc hl
    and a,(hl)
    ld (gen_tmp+1),a
    ld a,(gen_rng+2)
    inc hl
    and a,(hl)
    ld (gen_tmp+2),a
    ld hl,(gen_tmp)
    ld de,(gs_total)
    or a,a
    sbc hl,de
    jr nc,.again
    ld hl,(gen_tmp)
    xor a,a
    ld (gs_i),a
.walk:
    push hl
    ld a,(gs_i)
    call gs_topw
    ld de,0
    ld e,(hl)
    inc hl
    ld d,(hl)
    pop hl
    or a,a
    sbc hl,de
    jr c,.picked
    ld a,(gs_i)
    inc a
    ld (gs_i),a
    jr .walk
.picked:
    ld a,(gs_i)
    call gs_topid
    ld de,0
    ld e,(hl)
    inc hl
    ld d,(hl)
    ex de,hl
    ret

; Insert (gs_t, gs_lv) into the sorted top-k list. Logits are never closer
; than 4M to the -4M threshold, so subtraction cannot overflow.
gs_insert:
    ld a,(gs_cnt)
    cp a,GEN_TOPK
    jr nc,.full
    inc a
    ld (gs_cnt),a
    dec a
    jr .m
.full:
    ld a,GEN_TOPK-1
.m:
    ; m = slot to fill; walk back while L[pos-1] < new.
    ld (gs_m),a
    call gs_topl
    ld a,(gs_m)
    ld b,a
    ld de,(gs_lv)
.scan:
    ld a,b
    or a,a
    jr z,.at
    dec hl
    dec hl
    dec hl
    push hl
    ld hl,(hl)
    or a,a
    sbc hl,de
    pop hl
    jp p,.at
    dec b
    jr .scan
.at:
    ld a,b
    ld (gs_pos),a
    ld a,(gs_m)
    sub a,b
    jr z,.place
    ; move entries [pos, m) up by one
    ld (gs_n),a
    ld a,(gs_m)
    call gs_topl
    dec hl
    push hl
    pop de
    inc de
    inc de
    inc de
    ld a,(gs_n)
    ld c,a
    add a,a
    add a,c
    ld bc,0
    ld c,a
    lddr
    ld a,(gs_m)
    call gs_topid
    dec hl
    push hl
    pop de
    inc de
    inc de
    ld a,(gs_n)
    add a,a
    ld bc,0
    ld c,a
    lddr
.place:
    ld a,(gs_pos)
    call gs_topl
    ld de,(gs_lv)
    ld (hl),de
    ld a,(gs_pos)
    call gs_topid
    ld de,(gs_t)
    ld (hl),e
    inc hl
    ld (hl),d
    ld a,(gs_cnt)
    cp a,GEN_TOPK
    ret nz
    ld a,GEN_TOPK-1
    call gs_topl
    ld hl,(hl)
    ld (gs_thr),hl
    ret

; A = index -> HL = token from T_OUT
gs_out:
    ld hl,0
    ld l,a
    add hl,hl
    ld de,(gen_base)
    add hl,de
    ld de,T_OUT
    add hl,de
    ld de,0
    ld e,(hl)
    inc hl
    ld d,(hl)
    ex de,hl
    ret
; HL = token -> HL = address of its logit
gs_logit:
    push hl
    pop de
    add hl,hl
    add hl,de
    ld de,(gen_base)
    add hl,de
    ld de,T_L
    add hl,de
    ret
; A = index -> HL = address in the top-k arrays
gs_topl:
    ld hl,0
    ld l,a
    push hl
    pop de
    add hl,hl
    add hl,de
    ld de,T_TOPL
    jr gs_addr
gs_topid:
    ld hl,0
    ld l,a
    add hl,hl
    ld de,T_TOPID
    jr gs_addr
gs_topw:
    ld hl,0
    ld l,a
    add hl,hl
    ld de,T_TOPW
gs_addr:
    add hl,de
    ld de,(gen_base)
    add hl,de
    ret

; 24 steps of the Galois LFSR x^24 + x^23 + x^22 + x^17 + 1.
gen_rand:
    ld b,24
.step:
    ld hl,gen_rng+2
    srl (hl)
    dec hl
    rr (hl)
    dec hl
    rr (hl)
    jr nc,.next
    ld a,(gen_rng+2)
    xor a,$E1
    ld (gen_rng+2),a
.next:
    djnz .step
    ret

; HL = token -> HL = its [len][chars] entry in VOCAB.
gen_piece:
    ld (gp_t),hl
    ld hl,(gen_sec+3*SEC_FIRST)
    ld b,96
.c:
    ld de,0
    ld e,(hl)
    inc hl
    ld d,(hl)
    inc hl
    ld a,d
    or a,e
    jr z,.next
    push hl
    ld hl,(gp_t)
    or a,a
    sbc hl,de
    pop hl
    jr c,.next
    ld (gp_id),de
    push hl
    ld hl,(hl)
    ld (gp_off),hl
    pop hl
.next:
    inc hl
    inc hl
    inc hl
    djnz .c
    ld hl,(gp_t)
    ld de,(gp_id)
    or a,a
    sbc hl,de
    ld (gen_cnt),hl
    ld hl,(gen_sec+3*SEC_VOCAB)
    ld de,(gp_off)
    add hl,de
.walk:
    push hl
    ld hl,(gen_cnt)
    call nonzero
    pop hl
    ret z
    ld de,0
    ld e,(hl)
    inc de
    add hl,de
    push hl
    ld hl,(gen_cnt)
    dec hl
    ld (gen_cnt),hl
    pop hl
    jr .walk

; Capitalize the NUL-terminated reply at HL in place, as tokenizer.capitalize:
; a lone "i" becomes "I", then the first letter and each letter after
; [.!?] and spaces become uppercase.
gen_caps:
    push hl
    ld c,0                  ; previous character was a word character
.i:
    ld a,(hl)
    or a,a
    jr z,.sentences
    cp a,'i'
    jr nz,.word
    bit 0,c
    jr nz,.word
    inc hl
    ld a,(hl)
    dec hl
    call gen_isword
    ld a,'i'
    jr nz,.word
    ld (hl),'I'
    ld a,'I'
.word:
    call gen_isword
    ld c,0
    jr z,.nonword
    ld c,1
.nonword:
    inc hl
    jr .i
.sentences:
    pop hl
    call .upper
.s:
    ld a,(hl)
    or a,a
    ret z
    inc hl
    cp a,'.'
    jr z,.end
    cp a,'!'
    jr z,.end
    cp a,'?'
    jr nz,.s
.end:
    ld a,(hl)
    cp a,' '
    jr nz,.s
.spaces:
    inc hl
    ld a,(hl)
    cp a,' '
    jr z,.spaces
    call .upper
    jr .s
.upper:
    ld a,(hl)
    sub a,'a'
    cp a,26
    ret nc
    add a,'A'
    ld (hl),a
    ret

; NZ if A is [A-Za-z0-9_]. Preserves A.
gen_isword:
    push bc
    ld b,a
    cp a,'_'
    jr z,.yes
    sub a,'0'
    cp a,10
    jr c,.yes
    ld a,b
    or a,32
    sub a,'a'
    cp a,26
    jr c,.yes
    ld a,b
    pop bc
    cp a,a
    ret
.yes:
    ld a,b
    pop bc
    or a,a
    ret

; ------------------------------------------------------------ kernels

; Grow the table: entries [size, 2 size) = [0, size) + c and [2 size, 3 size)
; = [0, size) - c, with hi the sign byte of c as an immediate.
; One group: add table[code] to B:C. A crossing into the next 64 KiB bank
; between groups carries into the upper byte of HL.
macro gen_group check
    local ok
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
    if check
        jr nz,ok
        push bc
        ld bc,$010000
        add hl,bc
        pop bc
    end if
ok:
end macro

; HL = rows, DE = codes, BC = output offset in the work area. Tables at base.
; When the tables cross a 64 KiB bank (gen_bank set by ai_GenStart), the
; checked kernel here carries into the upper byte of HL between groups.
; Otherwise the unchecked loop runs from cursor RAM (hot_rows*, below).
macro gen_rows_def name, groups
name:
    ld a,groups
    jr gen_rows
end macro
gen_rows_def gen_rows13, 13
gen_rows_def gen_rows39, 39

; A = groups (13 or 39). Without a bank crossing this runs the unrolled loop
; in cursor RAM. Otherwise a compact loop carries into the upper byte of HL;
; slower, but only for context buffers that put the tables across 64 KiB.
gen_rows:
    ld (hot_cnt),hl
    ld (gen_gcnt),a
    ld hl,(gen_base)
    add hl,bc
    push iy
    push hl
    pop iy
    ld a,(gen_bank)
    or a,a
    jr nz,.chk
    ld a,(gen_gcnt)
    cp a,13
    jp z,hot_gen_rows13
    jp hot_gen_rows39
.chk:
    ld hl,(gen_tab)
    ld bc,0
    ld a,(gen_gcnt)
    ld (gen_gleft),a
.group:
    gen_group 1
    ld a,(gen_gleft)
    dec a
    ld (gen_gleft),a
    jr nz,.group
    ld (iy+0),c
    ld (iy+1),b
    lea iy,iy+2
    ld hl,(hot_cnt)
    dec hl
    ld (hot_cnt),hl
    ld a,h
    or a,l
    jr nz,.chk
    pop iy
    ret

; Code run from the LCD cursor image RAM, where instruction fetches are about
; a fifth faster than in RAM. Assembled for CURSOR_RAM and kept free of
; library addresses (so it needs no relocation); gen_hot copies it in at the
; start of every reply, so a caller that uses the cursor in between is fine.
macro hot_rows_def name, groups
name:
    ld hl,(hot_base)
    ld bc,0
    repeat groups
        gen_group 0
    end repeat
    ld (iy+0),c
    ld (iy+1),b
    lea iy,iy+2
    ld hl,(hot_cnt)
    dec hl
    ld (hot_cnt),hl
    ld a,h
    or a,l
    jp nz,name
    pop iy
    ret
end macro

virtual at CURSOR_RAM
hot_area::
; Lookup tables for B groups of five int8 inputs at HL, into DE (512-aligned).
; Each input digit fills the next 2 thirds of the table from the first: +x
; then -x, with the sign byte of x patched into the adc/sbc immediates.
gen_build:
    ld (gb_act),hl
    ld (gb_base),de
    ld a,b
    ld (gb_cnt),a
.group:
    ld hl,(gb_base)
    xor a,a
    ld (hl),a
    inc h
    ld (hl),a
    inc a
    ld (gb_size),a
.digit:
    ld hl,(gb_act)
    ld a,(hl)
    inc hl
    ld (gb_act),hl
    ld c,a
    rla
    sbc a,a
    ld (.hi1),a
    ld (.hi2),a
    ld a,(gb_size)
    ld b,a
    ld hl,(gb_base)
    push hl
    pop de
    ld e,a
.plus:
    ld a,(hl)
    add a,c
    ld (de),a
    inc h
    inc d
    ld a,(hl)
    db $CE                      ; adc a,n
.hi1: db 0
    ld (de),a
    dec h
    dec d
    inc l
    inc e
    djnz .plus
    ld a,(gb_size)
    ld b,a
    add a,a
    ld hl,(gb_base)
    push hl
    pop de
    ld e,a
.minus:
    ld a,(hl)
    sub a,c
    ld (de),a
    inc h
    inc d
    ld a,(hl)
    db $DE                      ; sbc a,n
.hi2: db 0
    ld (de),a
    dec h
    dec d
    inc l
    inc e
    djnz .minus
    ld a,(gb_size)
    ld b,a
    add a,a
    add a,b
    ld (gb_size),a
    cp a,243
    jr nz,.digit
    ld hl,(gb_base)
    inc h
    inc h
    ld (gb_base),hl
    ld hl,gb_cnt
    dec (hl)
    jr nz,.group
    ret
    hot_rows_def hot_gen_rows13, 13
    hot_rows_def hot_gen_rows39, 39
; In place: v = sat16(rshift(v * M, k) + bias). BC = offset of int16 values
; in the work area, DE = params (M, k, bias16 per row), HL = rows.
; Fast path, k = 7..15, on m = |S| * M (< 2^23, so m >> 7 fits 16 bits):
;   positive  Q = ((m >> (k-1)) + 1) >> 1           = rshift(m, k)
;   negative  Q = -(((m-1) >> (k-1)) + 1) >> 1)     = rshift(-m, k)
; computed as v7 = m >> 7, shifted k-7 more, plus the last bit shifted out.
gen_params:
    ld (hp_cnt),hl
    push ix
    push iy
    ld hl,(hot_work)
    add hl,bc
    push hl
    pop ix
    push de
    pop iy
.row:
    ld a,(iy+1)
    sub a,7
    jr c,.slow
    ld (hp_k),a
    ld e,(iy+0)
    ld c,(ix+0)
    ld b,(ix+1)
    bit 7,b
    jr nz,.neg
    call .pos_q
    bit 7,h
    jr nz,.slow
    jr .bias
.neg:
    xor a,a
    sub a,c
    ld c,a
    sbc a,a
    sub a,b
    ld b,a
    call .neg_q
    bit 7,h
    jr nz,.slow
    xor a,a
    sub a,l
    ld l,a
    sbc a,a
    sub a,h
    ld h,a
.bias:
    ld e,(iy+2)
    ld d,(iy+3)
    call gen_addsat
.store:
    ld (ix+0),l
    ld (ix+1),h
    lea ix,ix+2
    lea iy,iy+4
    ld hl,(hp_cnt)
    dec hl
    ld (hp_cnt),hl
    ld a,h
    or a,l
    jr nz,.row
    pop iy
    pop ix
    ret
.slow:
    jp hot_slow                 ; library code: needs gen_mul and friends
; B:C = |S|, E = M -> HL = Q (upper byte 0)
.pos_q:
    ld hl,0
    ld h,b
    ld l,e
    mlt hl
    ld b,e
    mlt bc
    jr .q
.neg_q:
    ld hl,0
    ld h,b
    ld l,e
    mlt hl
    ld b,e
    mlt bc
    ; m - 1; m >= 1 because S != 0 and M >= 1
    ld a,c
    sub a,1
    ld c,a
    jr nc,.q
    ld a,b
    or a,a
    jr z,.dect
    dec b
    jr .q
.dect:
    dec hl
.q:
    ; m = 256 t + B:C. v7 = 2 (t + B) + bit 7 of C.
    ld a,l
    add a,b
    ld l,a
    jr nc,.nc
    inc h
.nc:
    sla c
    adc hl,hl
    ld a,(hp_k)
    or a,a
    jr nz,.shr
    sla c
    jr .round
.shr:
    srl h
    rr l
    dec a
    jr nz,.shr
.round:
    ld de,0
    adc hl,de
    ret

; HL = sat16(HL + DE), 16-bit signed, -32767..32767.
gen_addsat:
    ld a,l
    add a,e
    ld l,a
    ld a,h
    adc a,d
    ld h,a
    jp pe,.ovf
    cp a,$80
    ret nz
    ld a,l
    or a,a
    ret nz
    inc l
    ret
.ovf:
    bit 7,d
    jr nz,.neg
    ld hl,32767
    ret
.neg:
    ld hl,-32767
    ret

hot_code := $-$$
; Jumps into the library, completed from hot_vecs by gen_hot.
hot_slow: rb 4
hot_size := $-$$
; Reply-time variables, not copied. They may overlap api_buf (save/load only).
hot_base: dl 0                  ; the tables (gen_tab)
hot_work: dl 0                  ; the work area (gen_base)
hot_cnt: dl 0
gb_act: dl 0
gb_base: dl 0
gb_cnt: db 0
gb_size: db 0
hot_end := $-$$
; gen_params never runs inside the row or table kernels: it shares their counters.
hp_cnt := hot_cnt
hp_k := gb_cnt
    load hot_bytes: hot_code from $$
end virtual
repeat 1, n: hot_size
    display "hot code: ", `n, " bytes", 10
end repeat
assert hot_size <= HOT_LIMIT & hot_end <= 1024

gen_hot:
    ld hl,hot_image
    ld de,CURSOR_RAM
    ld bc,hot_size
    ldir
    ld hl,(gen_tab)
    ld (hot_base),hl
    ld hl,(gen_base)
    ld (hot_work),hl
    ret
hot_image: db hot_bytes
hot_vecs: jp gen_params_slow

; gen_params rows outside the fast path, k < 7 or a 16-bit overflow.
gen_params_slow:
    ld c,(ix+0)
    ld b,(ix+1)
    ld e,(iy+0)
    call gen_mul
    ld a,(iy+1)
    call gen_rshift
    push hl
    lea hl,iy+2
    call gen_lds16
    pop de
    add hl,de
    call gen_sat16
    jp gen_params.store

; A = SIG[clamp((p >> 3) + 256, 0, 511)] for 16-bit p in HL. Clobbers BC.
gen_sig16:
    sra h
    rr l
    sra h
    rr l
    sra h
    rr l
    ld bc,(gen_tsig)
    call gen_half
    ret nc
    ; SIG[511 - j] = min(255, 256 - SIG[j])
    or a,a
    jr z,.top
    neg
    ret
.top:
    ld a,255
    ret
; A = TANH[clamp((p >> 2) + 256, 0, 511)]. TANH[511 - j] = -TANH[j].
gen_tanh16:
    sra h
    rr l
    sra h
    rr l
    ld bc,(gen_ttanh)
    call gen_half
    ret nc
    neg
    ret
; HL = v (16-bit) -> index v + 256 clamped to 0..511. The tables at BC
; hold entries 0..255; for 256..511 A = T[511 - index] with carry set.
gen_half:
    bit 7,h
    jr z,.upper
    inc h
    ld a,l
    jr z,.look
    xor a,a
    jr .look
.upper:
    ld a,h
    or a,a
    ld a,l
    cpl
    jr z,.mirror
    xor a,a
.mirror:
    call .look
    scf
    ret
.look:
    push hl
    ld hl,0
    ld l,a
    add hl,bc
    ld a,(hl)
    pop hl
    ret

; A = index 0..255 -> DE = EXP[A] (clean 24-bit). High bytes are 0 from 45.
gen_exp:
    ld hl,(gen_texplo)
    ld de,0
    ld e,a
    add hl,de
    ld e,(hl)
    cp a,45
    ret nc
    ld hl,(gen_texphi)
    push de
    ld de,0
    ld e,a
    add hl,de
    pop de
    ld d,(hl)
    ret

; HL = rshift(B:C * A, 8), 16-bit signed result. B:C int16, A uint8.
gen_mulr8:
    ld e,a
    bit 7,b
    jr z,.pos
    xor a,a
    sub a,c
    ld c,a
    sbc a,a
    sub a,b
    ld b,a
    call .mag
    ld a,c
    add a,127
    call .hi
    xor a,a
    sub a,l
    ld l,a
    sbc a,a
    sub a,h
    ld h,a
    ret
.pos:
    call .mag
    ld a,c
    add a,128
.hi:
    ld a,l
    adc a,b
    ld l,a
    ld a,h
    adc a,0
    ld h,a
    ret
.mag:
    ld h,b
    ld l,e
    mlt hl
    ld b,e
    mlt bc
    ret

; ------------------------------------------------------------ arithmetic

; HL = (B:C as int16) * E (uint8), exact signed 24-bit. Needs |B:C| * E < 2^23.
gen_mul:
    bit 7,b
    jr z,.pos
    xor a,a
    sub a,c
    ld c,a
    sbc a,a
    sub a,b
    ld b,a
    call .pos
    ex de,hl
    ld hl,0
    or a,a
    sbc hl,de
    ret
.pos:
    ld hl,0
    ld h,b
    ld l,e
    mlt hl
    repeat 8
        add hl,hl
    end repeat
    ld a,c
    ld bc,0
    ld c,a
    ld b,e
    mlt bc
    add hl,bc
    ret

; HL = (HL + 2^(k-1)) >> k, arithmetic. A = k.
gen_rshift:
    or a,a
    ret z
    ld b,a
    ex de,hl
    ld hl,1
    dec a
    jr z,.half
.double:
    add hl,hl
    dec a
    jr nz,.double
.half:
    add hl,de
    jr gen_shift
gen_shift:
    ld (gen_tmp),hl
.bit:
    ld hl,gen_tmp+2
    sra (hl)
    dec hl
    rr (hl)
    dec hl
    rr (hl)
    djnz .bit
    ld hl,(gen_tmp)
    ret

; HL = int16 at (HL), sign-extended.
gen_lds16:
    ld a,(hl)
    inc hl
    ld h,(hl)
    ld l,a
    ld (gen_tmp),hl
    ld a,h
    rla
    sbc a,a
    ld (gen_tmp+2),a
    ld hl,(gen_tmp)
    ret

; Clamp signed 24-bit HL to -32767..32767.
gen_sat16:
    ld de,32767
    add hl,de
    ld (gen_tmp),hl
    ld a,(gen_tmp+2)
    bit 7,a
    jr nz,.low
    ld de,65535
    or a,a
    sbc hl,de
    jr nc,.high
    add hl,de
    ld de,32767
    or a,a
    sbc hl,de
    ret
.low:
    ld hl,-32767
    ret
.high:
    ld hl,32767
    ret

; ------------------------------------------------------------ pack

; Open AILANG, then the subject pack named in api_pack if any. A = 0 if
; both are good (both stay open until gen_close); else both are closed and
; A = 8 without AILANG, 6 for a missing or bad pack.
gen_open:
    xor a,a
    ld (gen_pm),a
    ld hl,gen_name
    call gen_open1
    or a,a
    ret nz
    ld hl,(gen_sec+3*SEC_TABLES)
    ld (gen_tsig),hl
    ld de,256
    add hl,de
    ld (gen_ttanh),hl
    add hl,de
    ld (gen_texplo),hl
    add hl,de
    ld (gen_texphi),hl
    ld hl,(gen_body)
    ld de,(gen_blen)
    add hl,de
    ld de,-4
    add hl,de
    ld de,gen_lcrc
    ld bc,4
    ldir
    ld a,(api_pack)
    or a,a
    ret z
    ld a,1
    ld (gen_pm),a
    ld hl,api_pack
    call gen_open1
    or a,a
    ret nz
    jp gen_xset
gen_open1:
    ld (gen_pname),hl
    ld de,read_mode
    push de
    push hl
    call ti_Open
    pop hl
    pop hl
    or a,a
    jr nz,.opened
    ld a,(gen_pm)
    or a,a
    ld a,8
    ret z
    call gen_close
    ld a,6
    ret
.opened:
    ld hl,gen_handle
    ld bc,0
    ld c,a
    ld a,(gen_pm)
    or a,a
    jr z,.slot
    inc hl
.slot:
    ld (hl),c
    push bc
    call ti_GetSize
    ld (gen_size),hl
    call ti_GetDataPtr
    pop de
    ld (gen_data),hl
    call nonzero
    jr z,.bad
    call gen_parse
    or a,a
    ret z
.bad:
    call gen_close
    ld a,6
    ret

; Close both packs. A = 0.
gen_close:
    ld hl,gen_handle
    call .one
    inc hl
.one:
    ld a,(hl)
    or a,a
    ret z
    ld (hl),0
    push hl
    ld de,0
    ld e,a
    push de
    call ti_Close
    pop de
    pop hl
    xor a,a
    ret

; Check the format 3 language pack header and section table. A = 0 if good.
gen_parse:
    ld hl,(gen_size)
    ld de,1024
    or a,a
    sbc hl,de
    jp c,gen_bad
    ld hl,(gen_data)
    ld de,gen_magic
    ld b,5
.magic:
    ld a,(de)
    cp a,(hl)
    jp nz,gen_bad
    inc hl
    inc de
    djnz .magic
    ld a,(gen_pm)               ; type: 2 language; subject: 0 educational, 1 dev
    or a,a
    ld a,2
    jr z,.type
    ld a,(hl)
    cp a,2
    jp nc,gen_bad
.type:
    cp a,(hl)
    jp nz,gen_bad
    ld (gen_ptype),a
    inc hl
    ld bc,6
    dec a
    jr nz,.unsigned
    ld (gen_sig),hl             ; dev: the signature, then the body
    ld bc,MD_SIG_LEN
    add hl,bc
    ld bc,6+MD_SIG_LEN
.unsigned:
    ld (gen_body),hl
    ld de,(hl)
    ld (gen_blen),de
    ld hl,(gen_size)
    or a,a
    sbc hl,bc
    or a,a
    sbc hl,de
    jp nz,gen_bad
    ex de,hl
    ld de,1018
    or a,a
    sbc hl,de
    jp c,gen_bad
    ; Header fields. The body is at least 1018 bytes, so these stay inside.
    ld hl,(gen_body)
    inc hl
    inc hl
    inc hl
    xor a,a
    ld (gen_flags),a
    ld a,(gen_ptype)
    dec a
    jr z,.dev
    ld a,(hl)
    inc hl
    or a,(hl)
    inc hl
    or a,(hl)                   ; flags and key id must be zero
    inc hl
    jp nz,gen_bad
    jr .flagged
.dev:
    ld a,(hl)                   ; capability flags: bits 0..3 only
    ld (gen_flags),a
    and a,$F0
    inc hl
    or a,(hl)
    inc hl
    jp nz,gen_bad
    ld a,(hl)                   ; key id
    inc hl
    ld (gen_keyid),a
    cp a,MD_NKEYS
    jp nc,gen_bad
.flagged:
    inc hl
    inc hl
    ld de,(gen_pname)
    ld b,8
.name:
    ld a,(de)
    cp a,(hl)
    jp nz,gen_bad
    inc hl
    inc de
    djnz .name
    ld a,(hl)                   ; subjects 1..8
    inc hl
    or a,a
    jp z,gen_bad
    cp a,9
    jp nc,gen_bad
    call .skip
    ld a,(hl)                   ; title 0..24
    inc hl
    cp a,25
    jp nc,gen_bad
    call .skip
    ld a,(hl)                   ; directions 0..160
    cp a,161
    jp nc,gen_bad
    or a,a
    jr z,.nodirs
    ld (gen_dsrc),hl            ; the subject pack's win: it is parsed last
.nodirs:
    inc hl
    call .skip
    ld a,(gen_pm)
    or a,a
    jp nz,.xhead
    ld a,(hl)                   ; architecture 1, or 2 with attention
    inc hl
    ld (gen_arch),a
    dec a
    cp a,2
    jp nc,gen_bad
    ld de,4
    add hl,de
    ld de,0                     ; vocabulary 6..1024
    ld e,(hl)
    inc hl
    ld d,(hl)
    inc hl
    ld (gen_vocab),de
    push hl
    ex de,hl
    ld de,6
    or a,a
    sbc hl,de
    pop hl
    jp c,gen_bad
    push hl
    ld hl,(gen_vocab)
    ld de,GEN_VMAX+1
    or a,a
    sbc hl,de
    pop hl
    jp nc,gen_bad
.dims:
    ld a,(hl)
    inc hl
    cp a,GEN_EMB
    jp nz,gen_bad
    ld a,(hl)
    inc hl
    cp a,GEN_H
    jp nz,gen_bad
    ld a,(hl)
    inc hl
    cp a,1
    jp nz,gen_bad
    ld a,(hl)                   ; maximum reply tokens 1..64
    inc hl
    or a,a
    jp z,gen_bad
    cp a,65
    jp nc,gen_bad
    ld c,a
    ld a,(gen_pm)
    or a,a
    jr nz,.parts
    ld a,c
    ld (gen_maxrep),a
.parts:
    ld a,(hl)                   ; parts: none yet
    inc hl
    or a,a
    jp nz,gen_bad
    ld a,(hl)                   ; sections 1..16
    inc hl
    or a,a
    jp z,gen_bad
    cp a,17
    jp nc,gen_bad
    ld (gen_cnt),a
    ; Data must start after the table: offset of HL + 8 * count.
    push hl
    ld de,(gen_body)
    or a,a
    sbc hl,de
    ld de,0
    ld e,a
    ex de,hl
    add hl,hl
    add hl,hl
    add hl,hl
    add hl,de
    ld (gen_dmin),hl
    ; Clear section slots (the subject pack adds its own).
    ld a,(gen_pm)
    or a,a
    jr nz,.section_pop
    ld hl,gen_sec
    ld (hl),0
    push hl
    pop de
    inc de
    ld bc,6*(SEC_COUNT+1)-1
    ldir
.section_pop:
    pop hl
.section:
    ld a,(hl)                   ; type 1..11, once each
    inc hl
    or a,a
    jp z,gen_bad
    cp a,SEC_COUNT+1
    jp nc,gen_bad
    ld bc,0
    ld c,a
    cp a,SEC_XPERT              ; in subject packs only, and only that
    ld a,(gen_pm)
    jr z,.xsec
    xor a,1
.xsec:
    or a,a
    jp z,gen_bad
    ld a,(hl)                   ; part 0
    inc hl
    or a,a
    jp nz,gen_bad
    ld de,(hl)                  ; offset (24-bit; the next byte is overwritten below)
    inc hl
    inc hl
    inc hl
    ld (gen_soff),de
    ld de,(hl)
    inc hl
    inc hl
    inc hl
    ld (gen_slen),de
    push hl
    ; offset >= data start, offset + length <= body length - 4
    ld hl,(gen_soff)
    ld de,(gen_dmin)
    or a,a
    sbc hl,de
    jp c,.bad_pop
    ld hl,(gen_soff)
    ld de,(gen_slen)
    add hl,de
    jp c,.bad_pop
    ex de,hl
    ld hl,(gen_blen)
    push bc
    ld bc,4
    or a,a
    sbc hl,bc
    pop bc
    or a,a
    sbc hl,de
    jp c,.bad_pop
    ; Slot must be empty; store pointer and length.
    ld b,3
    mlt bc
    ld hl,gen_sec
    add hl,bc
    push hl
    ld hl,(hl)
    call nonzero
    pop hl
    jp nz,.bad_pop
    ld de,(gen_body)
    push hl
    ld hl,(gen_soff)
    add hl,de
    ex de,hl
    pop hl
    ld (hl),de
    ld de,3*(SEC_COUNT+1)
    add hl,de
    ld de,(gen_slen)
    ld (hl),de
    pop hl
    ld a,(gen_cnt)
    dec a
    ld (gen_cnt),a
    jp nz,.section
    ld a,(gen_pm)
    or a,a
    jp nz,.xtail
    ; Every section present with its exact length (VOCAB checked below).
    ld hl,gen_need
    ld b,NEED_COUNT
.need:
    push bc
    ld a,(hl)
    inc hl
    ld e,(hl)
    inc hl
    ld d,(hl)
    inc hl
    push hl
    ; A = section, D:E = fixed length, or E = $FF: vocab-sized (D bytes per token), $FE: any.
    ld bc,0
    ld c,a
    ld b,3
    mlt bc
    ld hl,gen_sec
    add hl,bc
    push hl
    ld hl,(hl)
    call nonzero
    pop hl
    jp z,.bad_need
    ld bc,3*(SEC_COUNT+1)
    add hl,bc
    ld hl,(hl)
    ld a,e
    cp a,$FE
    jr z,.ok
    cp a,$FF
    jr nz,.fixed
    push hl
    ld b,d
    ld hl,0
    ld de,(gen_vocab)
.mulv:
    add hl,de
    djnz .mulv
    ex de,hl
    pop hl
    jr .cmp
.fixed:
    call gen_u16_de
.cmp:
    or a,a
    sbc hl,de
    jp nz,.bad_need
.ok:
    pop hl
    pop bc
    djnz .need
    ; ATTN: exactly in arch 2, with its fixed length.
    ld hl,(gen_sec+3*SEC_ATTN)
    call nonzero
    ld a,(gen_arch)
    jr z,.noattn
    cp a,2
    jp nz,gen_bad
    ld hl,(gen_sec+3*(SEC_COUNT+1+SEC_ATTN))
    ld de,A_SIZE
    or a,a
    sbc hl,de
    jp nz,gen_bad
    jr .attn
.noattn:
    cp a,1
    jp nz,gen_bad
.attn:
    ; CRC and content checks once per data address.
    ld hl,(gen_body)
    ld de,(gen_vat)
    or a,a
    sbc hl,de
    jr nz,.verify
    ld hl,(gen_blen)
    ld de,(gen_vlen)
    or a,a
    sbc hl,de
    jr z,.good
.verify:
    ld hl,0
    ld (gen_vat),hl
    call gen_verify
    or a,a
    ret nz
    ld hl,(gen_body)
    ld (gen_vat),hl
    ld hl,(gen_blen)
    ld (gen_vlen),hl
.good:
    xor a,a
    ret
.xhead:
    ; Subject pack: expert architecture, bound to this AILANG, same vocabulary.
    ld a,(hl)
    inc hl
    sub a,3                     ; 3: U = 64, 4: U = 192
    cp a,2
    jp nc,gen_bad
    ld (gen_xarch),a
    ld de,gen_lcrc
    ld b,4
.lcrc:
    ld a,(de)
    cp a,(hl)
    jp nz,gen_bad
    inc hl
    inc de
    djnz .lcrc
    ld de,(hl)
    inc hl
    inc hl
    push hl
    ld hl,(gen_vocab)
    or a,a
    sbc.s hl,de
    pop hl
    jp nz,gen_bad
    jp .dims
.xtail:
    ld hl,(gen_sec+3*(SEC_COUNT+1+SEC_XPERT))
    ld de,X_SIZE0
    ld a,(gen_xarch)
    or a,a
    jr z,.xsize
    ld de,X_SIZE1
.xsize:
    or a,a
    sbc hl,de
    jp nz,gen_bad
    ; body CRC once per data address
    ld hl,(gen_body)
    ld de,(gen_xvat)
    or a,a
    sbc hl,de
    jr nz,.xverify
    ld hl,(gen_blen)
    ld de,(gen_xvlen)
    or a,a
    sbc hl,de
    jr nz,.xverify
    xor a,a
    ret
.xverify:
    call gen_bcrc
    jp nz,gen_bad
    ld a,(gen_ptype)
    dec a
    jr nz,.xcache
    call gen_sigok
    jp nz,gen_bad
.xcache:
    ld hl,(gen_body)
    ld (gen_xvat),hl
    ld hl,(gen_blen)
    ld (gen_xvlen),hl
    xor a,a
    ret
.bad_need:
    pop hl
    pop bc
    jp gen_bad
.bad_pop:
    pop hl
    jp gen_bad
.skip:
    ld de,0
    ld e,a
    add hl,de
    ret

gen_bad:
    ld a,6
    ret

; Dev pack: ML-DSA-44 signature over the body under key gen_keyid, with the
; gen_tab area as workspace. Z (A = 0) if valid. Runs gen_hot again.
gen_sigok:
    ld a,(gen_keyid)
    call md_key
    call nonzero
    jr z,.none
    ld (md_pk),hl
    ld hl,(gen_sig)
    ld (md_sig),hl
    ld hl,(gen_body)
    ld (md_msg),hl
    ld hl,(gen_blen)
    ld (md_mlen),hl
    ld hl,md_dctx
    ld (md_ctx),hl
    ld a,md_dctx_len
    ld (md_clen),a
    ld hl,(gen_tab)
    call md_verify
    push af
    call gen_hot
    pop af
    ret
.none:
    ld a,6
    or a,a
    ret

; DE = D:E as clean 24-bit.
gen_u16_de:
    ld (gen_tmp),de
    xor a,a
    ld (gen_tmp+2),a
    ld de,(gen_tmp)
    ret

; Body CRC-32, vocabulary structure, logit bias range. A = 0 if good.
gen_verify:
    call gen_bcrc
    jr nz,gen_vbad
    call gen_vcheck
    or a,a
    jr nz,gen_vbad
    ; TABLES: exactly intref.tables()
    push iy
    ld iy,813
    ld hl,(gen_sec+3*SEC_TABLES)
    call gen_crc32
    pop iy
    ld hl,gen_tcrc
    ld a,c
    cp a,(hl)
    jr nz,gen_vbad
    inc hl
    ld a,b
    cp a,(hl)
    jr nz,gen_vbad
    inc hl
    ld a,e
    cp a,(hl)
    jr nz,gen_vbad
    inc hl
    ld a,d
    cp a,(hl)
    jr nz,gen_vbad
    ; |LBIAS| <= 8000
    ld hl,(gen_sec+3*SEC_LBIAS)
    ld de,(gen_vocab)
    ld (gen_cnt),de
.bias:
    push hl
    call gen_lds16
    ld de,GEN_LBMAX
    add hl,de
    ld de,2*GEN_LBMAX+1
    or a,a
    sbc hl,de
    pop hl
    jr nc,gen_vbad
    inc hl
    inc hl
    push hl
    ld hl,(gen_cnt)
    dec hl
    ld (gen_cnt),hl
    call nonzero
    pop hl
    jr nz,.bias
    xor a,a
    ret
gen_vbad:
    ld a,6
    or a,a
    ret
gen_tcrc: dd GEN_TCRC

; Z (A = 0) if the body's CRC-32 matches its last 4 bytes, else NZ.
gen_bcrc:
    push iy
    ld hl,(gen_blen)
    ld de,4
    or a,a
    sbc hl,de
    push hl
    pop iy
    ld hl,(gen_body)
    call gen_crc32
    pop iy
    ; HL now points at the stored CRC, little-endian.
    ld a,(hl)
    cp a,c
    jr nz,gen_vbad
    inc hl
    ld a,(hl)
    cp a,b
    jr nz,gen_vbad
    inc hl
    ld a,(hl)
    cp a,e
    jr nz,gen_vbad
    inc hl
    ld a,(hl)
    cp a,d
    jr nz,gen_vbad
    xor a,a
    ret

macro gen_crcbit
    local skip
    srl d
    rr e
    rr b
    rr c
    jr nc,skip
    ld a,d
    xor a,$ED
    ld d,a
    ld a,e
    xor a,$B8
    ld e,a
    ld a,b
    xor a,$83
    ld b,a
    ld a,c
    xor a,$20
    ld c,a
skip:
end macro

; CRC-32 (IEEE) of IY bytes (1..65535) at HL. Result D:E:B:C. HL ends past the data.
gen_crc32:
    ld bc,$FFFFFF
    ld de,$FFFFFF
.byte:
    ld a,(hl)
    inc hl
    xor a,c
    ld c,a
    repeat 8
        gen_crcbit
    end repeat
    dec iy
    ld a,iyh
    or a,iyl
    jp nz,.byte
    ld a,c
    cpl
    ld c,a
    ld a,b
    cpl
    ld b,a
    ld a,e
    cpl
    ld e,a
    ld a,d
    cpl
    ld d,a
    ret

; Vocabulary entries sorted by first character, longest first, every
; allowed character present with a single-character piece last, FIRST
; entries matching, entries for other characters zero.
gen_vcheck:
    ld hl,(gen_sec+3*SEC_VOCAB)
    ld (gv_p),hl
    ld de,(gen_sec+3*(SEC_COUNT+1+SEC_VOCAB))
    add hl,de
    ld (gv_end),hl
    ld hl,5
    ld (gv_id),hl
    xor a,a
    ld (gv_c),a
    ld (gv_len),a
    ld (gv_groups),a
.entry:
    ld hl,(gv_id)
    ld de,(gen_vocab)
    or a,a
    sbc hl,de
    jp nc,.done
    ; length 1..16 and entry inside the section
    ld hl,(gv_p)
    ld de,(gv_end)
    or a,a
    sbc hl,de
    jp nc,.bad
    ld hl,(gv_p)
    ld a,(hl)
    or a,a
    jp z,.bad
    cp a,17
    jp nc,.bad
    ld (gv_l),a
    ld de,0
    ld e,a
    inc de
    add hl,de
    ld de,(gv_end)
    ex de,hl
    or a,a
    sbc hl,de
    jp c,.bad
    ; characters printable and not uppercase
    ld hl,(gv_p)
    inc hl
    ld a,(gv_l)
    ld b,a
.chars:
    ld a,(hl)
    inc hl
    cp a,32
    jp c,.bad
    cp a,127
    jp nc,.bad
    sub a,'A'
    cp a,26
    jp c,.bad
    djnz .chars
    ld hl,(gv_p)
    inc hl
    ld a,(hl)
    ld hl,gv_c
    cp a,(hl)
    jr z,.same
    jp c,.bad
    ; New group: previous group ended with a single character.
    ld c,a
    ld a,(hl)
    or a,a
    jr z,.first
    ld a,(gv_len)
    cp a,1
    jp nz,.bad
.first:
    ld a,c
    ld (gv_c),a
    ld hl,gv_groups
    inc (hl)
    ; FIRST[c - 32] == (id, offset)
    sub a,32
    ld bc,0
    ld c,a
    ld b,5
    mlt bc
    ld hl,(gen_sec+3*SEC_FIRST)
    add hl,bc
    ld de,(gv_id)
    ld a,(hl)
    cp a,e
    jp nz,.bad
    inc hl
    ld a,(hl)
    cp a,d
    jp nz,.bad
    inc hl
    push hl
    ld hl,(gv_p)
    ld de,(gen_sec+3*SEC_VOCAB)
    or a,a
    sbc hl,de
    ex de,hl
    pop hl
    ld a,(hl)
    cp a,e
    jp nz,.bad
    inc hl
    ld a,(hl)
    cp a,d
    jp nz,.bad
    inc hl
    ld (gen_tmp),de
    ld a,(gen_tmp+2)
    cp a,(hl)
    jp nz,.bad
    jr .advance
.same:
    ld a,(gv_l)
    ld hl,gv_len
    cp a,(hl)
    jr z,.advance
    jp nc,.bad
.advance:
    ld a,(gv_l)
    ld (gv_len),a
    ld hl,(gv_p)
    ld de,0
    ld e,a
    inc de
    add hl,de
    ld (gv_p),hl
    ld hl,(gv_id)
    inc hl
    ld (gv_id),hl
    jp .entry
.done:
    ld hl,(gv_p)
    ld de,(gv_end)
    or a,a
    sbc hl,de
    jr nz,.bad
    ld a,(gv_len)
    cp a,1
    jr nz,.bad
    ld a,(gv_groups)
    cp a,GEN_CHARS
    jr nz,.bad
    ; FIRST entries for A..Z and DEL are zero.
    ld hl,(gen_sec+3*SEC_FIRST)
    ld de,5*('A'-32)
    add hl,de
    ld b,5*26
    call .zeros
    jr nz,.bad
    ld hl,(gen_sec+3*SEC_FIRST)
    ld de,5*(127-32)
    add hl,de
    ld b,5
    call .zeros
    jr nz,.bad
    xor a,a
    ret
.bad:
    ld a,6
    ret
.zeros:
    ld a,(hl)
    inc hl
    or a,a
    ret nz
    djnz .zeros
    ret

; ------------------------------------------------------------ data

; Required sections: type, then length as 16-bit, or $FF n: n bytes per
; token, $FE: any (structure checked separately).
gen_need:
    db SEC_VOCAB, $FE, 0
    db SEC_FIRST
    dw 96*5
    db SEC_EMBED, $FF, 13
    db SEC_EMAG, $FF, 1
    db SEC_IX
    dw 576*13
    db SEC_IXP
    dw 576*4
    db SEC_HH
    dw 576*39
    db SEC_HHP
    dw 576*4
    db SEC_OUT
    dw 64*39
    db SEC_OUTP
    dw 64*4
    db SEC_LBIAS, $FF, 2
    db SEC_TABLES
    dw 813

gen_magic: db 'LAIP',3
gen_name: db 'AILANG',0,0

gen_ready: db 0
gen_raw: db 0
gen_forced: db 0
gen_fonly: db 0
gen_dsrc: dl 0
gen_handle: db 0,0                 ; AILANG, subject pack
gen_pm: db 0                       ; parsing: 0 AILANG, 1 subject pack
gen_pname: dl 0
gen_lcrc: rb 4
gen_xarch: db 0
gen_xu: dl 0                     ; U, then XP groups
gen_xg: db 0
gen_xwc: dl 0
gen_xwp: dl 0
gen_xpc: dl 0
gen_xpp: dl 0
gen_xvat: dl 0
gen_ptype: db 0                    ; 0 educational, 1 dev, 2 language
gen_flags: db 0                    ; capability flags of the open subject pack
gen_keyid: db 0
gen_sig: dl 0
gen_xvlen: dl 0
gen_tsig: dl 0
gen_ttanh: dl 0
gen_texplo: dl 0
gen_texphi: dl 0
gen_maxrep: db 0
gen_nout: db 0
gen_mag: db 0
gen_ghok: db 0
gen_arch: db 0
gen_mlen: db 0
gen_pend: db 0
gen_gate: db 0
gen_ftok: dl 0
gen_ptok: dl 0
ga_out: dl 0
ga_ent: dl 0
ga_code: dl 0
ga_best: dl 0
ga_total: dl 0
ga_p: dl 0
ga_cnt: db 0
ga_bytes: db 0
ga_w: db 0
ga_q: db 0
ga_sign: db 0
ga_dsh: dl 0,0,0,0,0,0,0
gc_from: db 0
gc_total: dl 0
gen_bank: db 0
gen_tab: dl 0                    ; the 39 tables: gen_base + T_TAB, or layout B
gen_gcnt: db 0
gen_gleft: db 0
gl_t: db 0,0,0,0
gen_base: dl 0
gen_limit: dl 0
gen_rng: dl 0
gen_data: dl 0
gen_size: dl 0
gen_body: dl 0
gen_blen: dl 0
gen_vat: dl 0
gen_vlen: dl 0
gen_vocab: dl 0
gen_dmin: dl 0
gen_soff: dl 0
gen_slen: dl 0
gen_cnt: dl 0
gen_tmp: rb 4
gen_ntok: dl 0
gen_feed: dl 0
gen_tlen: dl 0
gen_tok: dl 0
gen_id: dl 0
gen_cand: dl 0
gen_sec: rb 6*(SEC_COUNT+1)  ; pointers, then lengths
gp_t: dl 0
gp_id: dl 0
gp_off: dl 0
gg_gh: dl 0
gg_h: dl 0
gg_cnt: db 0
gg_r: db 0
gg_z: db 0
gg_n: db 0
gs_from: db 0
gs_i: db 0
gs_j: db 0
gs_cnt: db 0
gs_pos: db 0
gs_m: db 0
gs_n: db 0
gs_t: dl 0
gs_lv: dl 0
gs_total: dl 0
gs_mask: dl 0
gs_thr: dl 0
gv_p: dl 0
gv_end: dl 0
gv_id: dl 0
gv_c: db 0
gv_len: db 0
gv_l: db 0
gv_groups: db 0

