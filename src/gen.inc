; Generative engine: integer GRU language model read from the AILANG pack.
; Bit-exact with host/lm/intref.py, which defines every format and rounding
; used here. Pack bytes are data only: every length, offset and table entry
; is checked before use, and nothing in a pack is executed.
;
; Provisional exports until the API in API.md wraps them:
;   uint8_t ai_GenStart(void *ram, size_t bytes, uint24_t seed)
;   uint8_t ai_GenReply(const char *input, char *output, size_t capacity, uint8_t raw_numbers)
;   const int8_t *ai_GenState(void)      hidden state, 192 bytes, for tests

if defined SNARK_H128
GEN_H      := 128
GEN_H3     := 384
GEN_HG     := 26
GEN_HS0    := 13
GEN_HS1    := 13
GEN_HOFF1  := 65
else
GEN_H      := 192
GEN_H3     := 576
GEN_HG     := 39
GEN_HS0    := 20
GEN_HS1    := 19
GEN_HOFF1  := 100
end if
GEN_EMB    := 64
GEN_VMAX   := 1024
GEN_H6     := 220
GEN_EMB6   := 128
GEN_VMAX6  := 2048
GEN_TOPK   := 20
GEN_RECENT := 24
GEN_PEN    := 24194
GEN_PEN6   := 19355         ; arch 6: 1.2 nats repetition penalty
GEN_TEMPQ  := 93            ; arch 1..5: temperature 0.7
GEN_TEMPQ6 := 186           ; arch 6: temperature 0.35
GEN_MINPGAP := 40736        ; arch 5: min-p 0.08
GEN_MINPGAP6 := 30599       ; arch 6: min-p 0.15
GEN_LBMAX  := 8000
GEN_CHARS  := 69            ; printable ASCII without uppercase

TOK_PAD  := 0
TOK_USER := 1
TOK_BOT  := 2
TOK_END  := 3
TOK_NUM  := 4               ; <num> in arch 1..5, <unk> in arch 6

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
SEC_NGRAM := 15             ; optional pruned 2/3-gram boost table (AISUBJ or AILANG)
SEC_FACTS := 16             ; optional verified Tiny RAG fact/hint cards (AISUBJ)
SEC_IX2   := 17             ; arch 6 layer 2 IX codes
SEC_IX2P  := 18             ; arch 6 layer 2 IX params
SEC_HH2   := 19             ; arch 6 layer 2 HH codes
SEC_HH2P  := 20             ; arch 6 layer 2 HH params
SEC_COUNT := 20
NEED_COUNT := 12            ; sections arch 1/2/5 language pack has
NEED6_COUNT := 17           ; sections arch 6 language pack has
GEN_TCRC  := $AB6E1065      ; CRC-32 of the TABLES section (intref.tables)
NGRAM_MAX := 4096
FACTS_MAX := 512
FACTS_MAXKW := 32
FACTS_MAXTXT := 120
FACTS_MINSCORE := 2

; Attention section: codes then params of KEY, QUERY (32 x 192, int8 units),
; CTX (64 x 64) and COPY (1 x 192).
GEN_MEM  := 128             ; tokens remembered
GEN_KEY  := 32
GEN_ENT  := 2+GEN_KEY       ; token, then key + 128 per dimension
A_KEY    := 0
A_KEYP   := A_KEY+GEN_KEY*GEN_HG
A_Q      := A_KEYP+GEN_KEY*4
A_QP     := A_Q+GEN_KEY*GEN_HG
A_CTX    := A_QP+GEN_KEY*4
A_CTXP   := A_CTX+GEN_EMB*13
A_COPY   := A_CTXP+GEN_EMB*4
A_COPYP  := A_COPY+GEN_HG
A_SIZE   := A_COPYP+4
; Arch 6 attention section: KEY, QUERY (32 x 220, 44 groups), CTX (128 x 128, 26 groups), no COPY.
A6_KEY   := 0
A6_KEYP  := A6_KEY+GEN_KEY*44
A6_Q     := A6_KEYP+GEN_KEY*4
A6_QP    := A6_Q+GEN_KEY*44
A6_CTX   := A6_QP+GEN_KEY*4
A6_CTXP  := A6_CTX+GEN_EMB6*26
A6_SIZE  := A6_CTXP+GEN_EMB6*4
; Subject expert, U = 64 or 192: XW codes and params (int8 units), then XP codes and params.
X_SIZE0  := 64*39+64*4+64*13+64*4
X_SIZE1  := 192*39+192*4+64*39+64*4
X6_SIZE0 := 64*44+64*4+128*13+128*4

; Work area in caller RAM, from a 512-aligned base. Each 512-byte table is
; one group of five inputs: 243 int16 sums, low bytes then high bytes.
; 2-stripe LUTs hold 22 groups (11,264 B) at a time; since T_TABB > T_GI,
; at least one of layout A or B never crosses a 64 KiB bank.
T_TAB   := $0000            ; 22 tables (11,264 bytes)
T_GI    := $2C00            ; 660 int16 (1,320 bytes)
T_GH    := $3128            ; 660 int16 (1,320 bytes)
T_L     := $3650            ; 2048 int24 logits (6,144 bytes; aliases T_TXT, T_TOK, T_ACC, T_XW/XU/XP)
T_TXT   := T_L              ; 162 normalized input bytes (normalize/encode only)
T_TOK   := T_L+$A4          ; 161 int16 prompt tokens (encode/feed only)
T_ACC   := T_L+$200         ; 130 int24 context sums (gen_attend after weights)
T_H     := $4E50            ; 220 int8 h1 (arch 1..5 uses first 192 + 3 zero bytes)
T_H2    := $4F2C            ; 220 int8 h2 (arch 6; contiguous with T_H = 440 B state)
T_HS    := $5008            ; 220 int8 sat8(h1 + h2) (arch 6)
T_VEC   := $50E4            ; 130 int8 table inputs
T_OUT   := $5166            ; 192 int16 reply tokens (384 bytes)
T_TOPID := $52E6            ; 20 int16
T_TOPL  := $530E            ; 20 int24
T_TOPW  := $534A            ; 20 int16
T_MEM   := $5372            ; 128 attention entries (34 bytes each)
T_AW    := $6472            ; 128 uint8 attention weights
T_Q     := $64F2            ; 32 uint8 query + 128
T_KSUM  := $6512            ; 128 int24 (128 * sum(k_u))
T_TABB  := $3C00            ; layout B: tables after the other areas (15,360 bytes)
GEN_SIZE := T_TABB+T_GI     ; $6800 (26,624 bytes); covers both layouts
assert $6692-T_GI <= T_TABB & T_TABB > T_GI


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
    ; The 20 tables (10 KB) must not cross a 64 KiB bank for the fast row
    ; kernels. Layout A: tables first. Layout B: the other areas first, the
    ; tables at +11264. Since 11264 > 10240, at least one layout always fits.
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
    ld (gen_vat),hl
    ld (gen_xvat),hl            ; CRCs are checked once per session
    ld (gen_pvat),hl
    ld (gen_pvat+3),hl
    ld (gen_pvat+6),hl
    call gen_open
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
    ; Deterministic symbolic math router (<2 ms, exact 24-bit arithmetic).
    ld a,(gen_fonly)
    or a,a
    jr nz,.skip_math
    call gen_math_solve
    jr nz,.skip_math
    ; HL = length in MT_OUT (>0). Clamp to capacity - 1, copy to output, return.
    ex de,hl                    ; DE = len
    ld hl,(ix+12)
    dec hl                      ; HL = capacity - 1
    or a,a
    sbc hl,de
    jr c,.mcap
    ex de,hl                    ; HL = len <= cap-1
    jr .mlen
.mcap:
    add hl,de                   ; HL = cap-1
.mlen:
    ld (gen_tlen),hl
    call nonzero
    jr z,.mterm
    push hl
    pop bc
    ld hl,(gen_base)
    ld de,MT_OUT
    add hl,de
    ld de,(ix+9)
    ldir
.mterm:
    ld hl,(ix+9)
    ld de,(gen_tlen)
    add hl,de
    ld (hl),0
    ld hl,0
    ld (api_prog+PG_INTOT),hl
    ld (api_rep),hl
    ld iy,(ix-3)
    call api_last
    xor a,a
    jp gen_reply_done
.skip_math:
    call gen_open
    or a,a
    jp nz,gen_reply_done
    ; Optional SEC_FACTS (section 16): match normalized prompt against verified
    ; cards (subject pack first, then AILANG general cards). Returns in <3 ms!
    xor a,a
    ld (gf_best),a
    ld a,(gen_fonly)
    or a,a
    jr nz,.no_fact
    call gen_fact_match
    ld a,(gf_best)
    cp a,FACTS_MINSCORE
    jr c,.no_fact
    ld hl,(ix+12)
    dec hl                      ; HL = capacity - 1
    ld de,0
    ld a,(gf_blen)
    ld e,a                      ; DE = card text_len (1..120)
    or a,a
    sbc hl,de
    jr c,.fcap_fast
    ex de,hl
    jr .flen_fast
.fcap_fast:
    add hl,de
.flen_fast:
    ld (gen_tlen),hl
    call nonzero
    jr z,.fterm_fast
    push hl
    pop bc
    ld de,(ix+9)
    ld hl,(gf_bptr)
    ldir
.fterm_fast:
    ld hl,(ix+9)
    ld de,(gen_tlen)
    add hl,de
    ld (hl),0
    ld hl,(ix+9)
    call gen_caps
    ld hl,0
    ld (api_prog+PG_INTOT),hl
    ld (api_rep),hl
    ld iy,(ix-3)
    call gen_close
    call api_last
    xor a,a
    jp gen_reply_done
.no_fact:
    prof_in
    call gen_encode
    prof_out 6
    ld hl,(gen_ntok)
    ld (api_prog+PG_INTOT),hl
    ld hl,0
    ld (api_rep),hl
    ; Prompt: <user> tokens <bot>. Track last prompt token for SEC_NGRAM.
    ld hl,TOK_USER
    ld (gen_prev2),hl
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
    ld (gen_prev2),hl
    call gen_step
    ld a,(gen_arch)
    cp a,2
    jr z,.pend_u
    cp a,5
    jr z,.pend5
    cp a,6
    jr c,.read
    ; arch 6/7: remember only content words (token >= 5, excluding specials/UNK)
    ld hl,(gen_ftok)
    ld a,h
    or a,a
    jr nz,.pend_s
    ld a,l
    cp a,TOK_NUM+1
    jr c,.read
    jr .pend_s
.pend5:
    ld hl,(gen_ftok)
    ld a,(gen_fonly)
    or a,a
    jr nz,.pend_s               ; arch 5 directions turn: bit 15 = 0 (not copyable)
    set 7,h                     ; arch 5 user prompt: bit 15 = 1 (COPY_FLAG)
    jr .pend_s
.pend_u:
    ld hl,(gen_ftok)
.pend_s:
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
    ld (gen_prev1),hl
    call gen_step
    xor a,a
    ld (gen_nout),a
    ld hl,0
    ld (gen_tlen),hl
    ld a,(gen_fonly)            ; directions: no reply, just <end>
    or a,a
    jp nz,.ended
    ; SEC_FACTS match: emit verified card verbatim and sync GRU/attention state.
    ld a,(gf_best)
    cp a,FACTS_MINSCORE
    jp c,.gen
    ld hl,(ix+12)
    dec hl                      ; HL = capacity - 1
    ld de,0
    ld a,(gf_blen)
    ld e,a                      ; DE = card text_len (1..120)
    or a,a
    sbc hl,de
    jr c,.fcap
    ex de,hl
    jr .flen
.fcap:
    add hl,de
.flen:
    ld (gen_tlen),hl
    call nonzero
    jp z,.ended
    push hl
    pop bc
    ld de,(ix+9)
    ld hl,(gf_bptr)
    ldir
    ld hl,(gen_base)
    ld de,T_TXT
    add hl,de
    ex de,hl
    ld hl,(gf_bptr)
    ld bc,(gen_tlen)
    ldir
    dec de
    ld a,(de)
    cp a,' '
    jr z,.fstrip
    inc de
.fstrip:
    xor a,a
    ld (de),a
    ld a,(gen_raw)
    push af
    ld a,1
    ld (gen_raw),a
    call gen_encode
    pop af
    ld (gen_raw),a
    ld hl,(gen_base)
    ld de,T_TOK
    add hl,de
    ld (gen_feed),hl
.ffeed:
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
    ld (gen_ftok),hl
    call gen_step
    ld a,(gen_arch)
    cp a,5
    jr z,.ffpend
    cp a,6
    jr c,.ffeed
    ld hl,(gen_ftok)
    ld a,h
    or a,a
    jr nz,.ffpend6
    ld a,l
    cp a,TOK_NUM+1
    jr c,.ffeed
.ffpend6:
    ld (gen_ptok),hl
    ld a,1
    ld (gen_pend),a
    jr .ffeed
.ffpend:
    ld hl,(gen_ftok)            ; arch 5 bot reply token: bit 15 = 0 (not copyable)
    ld (gen_ptok),hl
    ld a,1
    ld (gen_pend),a
    jr .ffeed
.gen:
    ld a,(gen_nout)
    ld hl,gen_maxrep
    cp a,(hl)
    jp nc,.ended
    call gen_logits
if ~ defined SNARK_STANDALONE
    ld hl,(gen_ngcnt)
    call nonzero
    call nz,gen_ngram
end if
    prof_in
    call gen_sample
    prof_out 5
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
    xor a,a
    ld (gen_wsp),a
    ld a,(gen_arch)
    cp a,6
    jr nc,.wspace
    ; Subword arch 1..5: the reply's first piece loses its leading space.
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
    jr .fit
.wspace:
    ; Whole-word arch 6: prepend ' ' unless first token, closing/attach punct,
    ; after (-/, or -// after [a-z0-9_)].
    push hl
    ld hl,(gen_tlen)
    call nonzero
    jr z,.wsp_no
    ; prev = output[tlen - 1]
    dec hl
    ld de,(ix+9)
    add hl,de
    ld c,(hl)                   ; C = prev char
    pop hl
    push hl
    ld a,(hl)                   ; A = w[0]
    cp a,'.'
    jr z,.wsp_no
    cp a,','
    jr z,.wsp_no
    cp a,'?'
    jr z,.wsp_no
    cp a,'!'
    jr z,.wsp_no
    cp a,':'
    jr z,.wsp_no
    cp a,';'
    jr z,.wsp_no
    cp a,')'
    jr z,.wsp_no
    ld e,a                      ; E = w[0]
    ld a,c                      ; A = prev
    cp a,'('
    jr z,.wsp_no
    cp a,'-'
    jr z,.wsp_no
    cp a,'/'
    jr z,.wsp_no
    ld a,e
    cp a,'-'
    jr z,.wsp_hy
    cp a,'/'
    jr nz,.wsp_yes
.wsp_hy:
    ld a,c
    cp a,')'
    jr z,.wsp_no
    call gen_isword
    jr nz,.wsp_no
.wsp_yes:
    ld a,1
    ld (gen_wsp),a
.wsp_no:
    pop hl
.fit:
    ; Stop when tlen + gen_wsp + len + 1 > capacity.
    push hl
    ld hl,(gen_tlen)
    ld (api_prev),hl
    ld de,0
    ld a,(gen_wsp)
    add a,b
    ld e,a
    add hl,de
    inc hl
    ex de,hl
    ld hl,(ix+12)
    or a,a
    sbc hl,de
    pop hl
    jp c,.ended
    ld a,(gen_wsp)
    or a,a
    jr z,.nocsp
    push hl
    ld hl,(ix+9)
    ld de,(gen_tlen)
    add hl,de
    ld (hl),' '
    ld hl,(gen_tlen)
    inc hl
    ld (gen_tlen),hl
    pop hl
.nocsp:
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
    ld hl,(gen_prev1)
    ld (gen_prev2),hl
    ld hl,(gen_tok)
    ld (gen_prev1),hl
    call gen_step
    ld a,(gen_arch)
    cp a,5
    jr z,.pend_bot
    cp a,6
    jr c,.after_step
.pend_bot:
    ld hl,(gen_tok)             ; arch 5/6/7 bot reply token: bit 15 = 0
    ld a,(gen_arch)
    cp a,6
    jr c,.pend_b5
    ld a,h
    or a,a
    jr nz,.pend_b5
    ld a,l
    cp a,TOK_NUM+1
    jr c,.after_step
.pend_b5:
    ld (gen_ptok),hl
    ld a,1
    ld (gen_pend),a
.after_step:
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
    ld iy,(ix-3)
    call gen_close
    call api_last
    xor a,a
gen_reply_done:
    push af
    call gen_unhot
    pop af
    ld iy,(ix-3)
    ld sp,ix
    pop ix
    ret
gen_reply_arg:
    ld a,2
    jr gen_reply_done

if ~ defined SNARK_STANDALONE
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
end if

; New conversation on the same pack: zero state and attention memory.
gen_forget:
    ld hl,(gen_base)
    ld de,T_H
    add hl,de
    ld (hl),0
    push hl
    pop de
    inc de
    ld bc,3*GEN_H6-1            ; clears T_H, T_H2, and T_HS (660 bytes)
    ldir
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

; T_TXT -> T_TOK, count in gen_ntok. Dispatches to whole-word encoder for arch 6,
; or greedy longest match for arch 1..5 (bit-exact with intref.encode).
gen_encode:
    ld a,(gen_arch)
    cp a,6
    jp nc,gen_encode6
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

; Arch 6 whole-word encoder: WORD_TOK_RE = [a-z0-9]+(?:'[a-z]+)?|[.,?!:;()\-+=*/]
; Looks up exact lowercase word in VOCAB via FIRST; unknown words emit TOK_NUM (4 = UNK).
gen_encode6:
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
.wpos:
    ld a,(hl)
    or a,a
    ret z
    call .walnum
    jr c,.word
    call .wpunct
    jr c,.punct
    inc hl
    jr .wpos
.punct:
    ld (gen_cand),hl            ; save word start
    inc hl
    push hl
    ld hl,(gen_cand)
    ld a,1
    call .wlookup
    pop hl
    jp .wemit
.word:
    ld (gen_cand),hl            ; save word start
.wal:
    inc hl
    ld a,(hl)
    call .walnum
    jr c,.wal
    ; Optional apostrophe + [a-z]+ contraction (e.g. don't, i'm, what's)
    cp a,39                     ; '\''
    jr nz,.wgot
    inc hl
    ld a,(hl)
    dec hl
    call .walpha
    jr nc,.wgot
    inc hl                      ; consume '\''
.wcon:
    inc hl
    ld a,(hl)
    call .walpha
    jr c,.wcon
.wgot:
    push hl                     ; save text cursor past word
    ld (gen_feed),hl            ; word end pointer (gen_feed is dead during encode)
    ld de,(gen_cand)
    or a,a
    sbc hl,de
    ld de,17
    or a,a
    sbc hl,de
    jr nc,.wsplit_try
    add hl,de
    ld a,l
    ld hl,(gen_cand)
    call .wlookup
    jr nz,.wsplit_try
    pop hl
    jp .wemit
.wsplit_try:
    ; OOV fallback: split into [0-9]+ and [a-z]+ runs if >= 2 runs exist (e.g. 9x -> 9, x).
    ld hl,(gen_cand)
    ld de,(gen_feed)
    ld c,0                      ; run count
.wcnt:
    push hl
    or a,a
    sbc hl,de
    pop hl
    jr nc,.wcnt_done
    ld a,(hl)
    call .wdigit
    jr c,.wc_dig
    call .walpha
    jr c,.wc_alp
    inc hl
    jr .wcnt
.wc_dig:
    inc c
.wc_d2:
    inc hl
    push hl
    or a,a
    sbc hl,de
    pop hl
    jr nc,.wcnt_done
    ld a,(hl)
    call .wdigit
    jr c,.wc_d2
    jr .wcnt
.wc_alp:
    inc c
.wc_a2:
    inc hl
    push hl
    or a,a
    sbc hl,de
    pop hl
    jr nc,.wcnt_done
    ld a,(hl)
    call .walpha
    jr c,.wc_a2
    jr .wcnt
.wcnt_done:
    ld a,c
    cp a,2
    jr c,.wemit_unk
    ; Emit each [0-9]+ or [a-z]+ run via .wlookup.
    ld hl,(gen_cand)
.ws_lp:
    ld de,(gen_feed)
    push hl
    or a,a
    sbc hl,de
    pop hl
    jr nc,.ws_done
    ld a,(hl)
    call .wdigit
    jr c,.ws_dig
    call .walpha
    jr c,.ws_alp
    inc hl
    jr .ws_lp
.ws_dig:
    push hl                     ; run start
.ws_d2:
    inc hl
    ld de,(gen_feed)
    push hl
    or a,a
    sbc hl,de
    pop hl
    jr nc,.ws_emit
    ld a,(hl)
    call .wdigit
    jr c,.ws_d2
    jr .ws_emit
.ws_alp:
    push hl                     ; run start
.ws_a2:
    inc hl
    ld de,(gen_feed)
    push hl
    or a,a
    sbc hl,de
    pop hl
    jr nc,.ws_emit
    ld a,(hl)
    call .walpha
    jr c,.ws_a2
.ws_emit:
    pop de                      ; DE = run start, HL = run end
    push hl                     ; save run end
    or a,a
    sbc hl,de                   ; HL = run len
    ld a,l
    ex de,hl                    ; HL = run start
    call .wlookup               ; DE = token id (or TOK_NUM)
    ld (iy+0),e
    ld (iy+1),d
    lea iy,iy+2
    ld hl,(gen_ntok)
    inc hl
    ld (gen_ntok),hl
    pop hl                      ; restore run end
    jr .ws_lp
.ws_done:
    pop hl                      ; restore text cursor past word
    jp .wpos
.wemit_unk:
    pop hl
    ld de,TOK_NUM
.wemit:
    ld (iy+0),e
    ld (iy+1),d
    lea iy,iy+2
    push hl
    ld hl,(gen_ntok)
    inc hl
    ld (gen_ntok),hl
    pop hl
    jp .wpos

; Lookup word at HL (length A) in VOCAB via FIRST.
; Returns DE = token ID and Z if found, DE = TOK_NUM and NZ if miss.
.wlookup:
    cp a,17
    jp nc,.wl_miss
    or a,a
    jp z,.wl_miss
    ld (gen_wlen),a
    ld (gen_cand2),hl
    ld a,(hl)
    ld (gen_wc0),a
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
    ld a,d
    or a,e
    jp z,.wl_miss
    ld (gen_id),de
    ld hl,(hl)
    ld de,(gen_sec+3*SEC_VOCAB)
    add hl,de                   ; HL = vocab cursor
.wscan:
    ld a,(hl)                   ; piece length
    ld b,a
    ld a,(gen_wlen)
    cp a,b
    jr z,.wcmp
    jp nc,.wl_miss              ; piece_len < word_len -> miss
    inc hl
    ld a,(hl)
    dec hl
    ld c,a
    ld a,(gen_wc0)
    cp a,c
    jp nz,.wl_miss
    jr .wnext
.wcmp:
    inc hl
    ld a,(hl)
    ld c,a
    ld a,(gen_wc0)
    cp a,c
    jp nz,.wl_miss
    push hl
    ld de,(gen_cand2)
.wchr:
    ld a,(de)
    cp a,(hl)
    jr nz,.wdiff
    inc hl
    inc de
    djnz .wchr
    pop hl
    ld de,(gen_id)
    xor a,a                     ; Z = found
    ret
.wdiff:
    pop hl
    dec hl
.wnext:
    ld de,0
    ld e,(hl)
    inc de
    add hl,de
    push hl
    ld hl,(gen_id)
    inc hl
    ld (gen_id),hl
    ld de,(gen_vocab)
    or a,a
    sbc hl,de
    pop hl
    jr c,.wscan
.wl_miss:
    ld de,TOK_NUM
    or a,1                      ; NZ = miss
    ret
.wdigit:
    cp a,'0'
    jr c,.wno
    cp a,'9'+1
    ret c
    or a,a
    ret
.walnum:
    cp a,'0'
    jr c,.wno
    cp a,'9'+1
    ret c
.walpha:
    cp a,'a'
    jr c,.wno
    cp a,'z'+1
    ret c
.wno:
    or a,a
    ret
.wpunct:
    push hl
    push bc
    ld hl,.wptab
    ld b,13
.wpl:
    cp a,(hl)
    jr z,.wpyes
    inc hl
    djnz .wpl
    pop bc
    pop hl
    or a,a
    ret
.wpyes:
    pop bc
    pop hl
    scf
    ret
.wptab: db '.,?!:;()-+=*/'

; ------------------------------------------------------------ model step

; One token through the GRU. HL = token id. When gen_logits already computed
; gh from the current state (gen_ghok), the recurrent half is skipped.
gen_step:
if ~ defined SNARK_STANDALONE
    ld a,(gen_arch)
    cp a,6
    jp z,gen_step6
end if
    push hl
    ld a,(gen_pend)
    or a,a
    jr nz,.tables
    ld a,(gen_ghok)
    or a,a
    jp nz,.cached
.tables:
    ; Stripe 0
    ld hl,(gen_base)
    ld de,T_H
    add hl,de
    ld de,(gen_tab)
    ld b,GEN_HS0
    prof_in
    call gen_build
    prof_out 0
    ld a,(gen_pend)
    or a,a
    call nz,gen_key0
    call gen_hh0
    ; Stripe 1
    ld hl,(gen_base)
    ld de,T_H+GEN_HOFF1
    add hl,de
    ld de,(gen_tab)
    ld b,GEN_HS1
    prof_in
    call gen_build
    prof_out 0
    ld a,(gen_pend)
    or a,a
    call nz,gen_key1
    call gen_hh1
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
    or a,a
    jr nz,.unpack
    repeat 5
        ld (de),a
        inc de
    end repeat
    dec c
    jr nz,.byte
    jr .ix
.unpack:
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
.ix:
    ; gi = IX * x
    ld hl,(gen_base)
    ld de,T_VEC
    add hl,de
    ld de,(gen_tab)
    ld b,13
    prof_in
    call gen_build
    prof_out 0
    ld hl,GEN_H3
    ld de,(gen_sec+3*SEC_IX)
    ld bc,T_GI
    prof_in
    call gen_rows13
    prof_out 1
    ld bc,T_GI
    ld de,(gen_sec+3*SEC_IXP)
    ld hl,GEN_H3
    prof_in
    call gen_params
    prof_out 2
    xor a,a
    ld (gen_ghok),a
    prof_in
    call gen_gates
    prof_out 3
    ret

; gh = HH * h in two stripes.
gen_hh0:
    ld hl,GEN_H3
    ld de,(gen_sec+3*SEC_HH)
    ld bc,T_GH
    prof_in
    call gen_rows20
    prof_out 1
    ret
gen_hh1:
    ld hl,GEN_H3
    ld de,(gen_sec+3*SEC_HH)
    ld bc,T_GH
    prof_in
    call gen_rows19
    prof_out 1
    ld bc,T_GH
    ld de,(gen_sec+3*SEC_HHP)
    ld hl,GEN_H3
    prof_in
    call gen_params
    prof_out 2
    ret

if ~ defined SNARK_STANDALONE
; Arch 6 (WordGRU): 2-layer residual GRU (H=220, E=128) + pending key commit.
gen_step6:
    push hl
    ld a,(gen_pend)
    or a,a
    call nz,gen_key6_flush
    pop hl
    ; Embedding row: 26 code bytes at EMBED + 26*t, magnitude EMAG[t].
    push hl
    ld de,(gen_sec+3*SEC_EMAG)
    add hl,de
    ld a,(hl)
    ld (gen_mag),a
    pop hl
    push hl
    pop de
    add hl,hl
    add hl,de                   ; 3t
    add hl,hl
    add hl,hl                   ; 12t
    add hl,de                   ; 13t
    add hl,hl                   ; 26t
    ld de,(gen_sec+3*SEC_EMBED)
    add hl,de
    push hl
    ld hl,(gen_base)
    ld de,T_VEC
    add hl,de
    ex de,hl
    pop hl
    ld c,26
.byte6:
    ld a,(hl)
    inc hl
    or a,a
    jr nz,.unpack6
    repeat 5
        ld (de),a
        inc de
    end repeat
    dec c
    jr nz,.byte6
    jr .ix1
.unpack6:
    push hl
    ld b,5
.trit6:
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
    jr z,.zero6
    dec a
    ld a,(gen_mag)
    jr z,.put6
    neg
    jr .put6
.zero6:
    xor a,a
.put6:
    ld (de),a
    inc de
    ld a,h
    djnz .trit6
    pop hl
    dec c
    jr nz,.byte6
.ix1:
    ; Zero trailing pad positions T_VEC[128..129]
    ld hl,(gen_base)
    ld de,T_VEC+128
    add hl,de
    ld (hl),0
    inc hl
    ld (hl),0
    ; Layer 1 IX1 (660 x 26 = 13 + 13)
    ld hl,(gen_base)
    ld de,T_VEC
    add hl,de
    ld de,(gen_tab)
    ld b,13
    prof_in
    call gen_build
    prof_out 0
    ld hl,660
    ld de,(gen_sec+3*SEC_IX)
    ld bc,T_GI
    prof_in
    call gen_rows13a
    prof_out 1
    ld hl,(gen_base)
    ld de,T_VEC+65
    add hl,de
    ld de,(gen_tab)
    ld b,13
    prof_in
    call gen_build
    prof_out 0
    ld hl,660
    ld de,(gen_sec+3*SEC_IX)
    ld bc,T_GI
    prof_in
    call gen_rows13b
    prof_out 1
    ld bc,T_GI
    ld de,(gen_sec+3*SEC_IXP)
    ld hl,660
    prof_in
    call gen_params
    prof_out 2
    ; Layer 1 HH1 (660 x 44 = 22 + 22)
    ld hl,(gen_base)
    ld de,T_H
    add hl,de
    ld de,(gen_tab)
    ld b,22
    prof_in
    call gen_build
    prof_out 0
    ld hl,660
    ld de,(gen_sec+3*SEC_HH)
    ld bc,T_GH
    prof_in
    call gen_rows22a
    prof_out 1
    ld hl,(gen_base)
    ld de,T_H+110
    add hl,de
    ld de,(gen_tab)
    ld b,22
    prof_in
    call gen_build
    prof_out 0
    ld hl,660
    ld de,(gen_sec+3*SEC_HH)
    ld bc,T_GH
    prof_in
    call gen_rows22b
    prof_out 1
    ld bc,T_GH
    ld de,(gen_sec+3*SEC_HHP)
    ld hl,660
    prof_in
    call gen_params
    prof_out 2
    ; Update T_H (layer 1, 220 units)
    ld hl,(gen_base)
    ld de,T_H
    add hl,de
    ld a,GEN_H6
    prof_in
    call gen_gates_ex
    prof_out 3
    ; Layer 2 IX2 (660 x 44 = 22 + 22, reads NEW T_H)
    ld hl,(gen_base)
    ld de,T_H
    add hl,de
    ld de,(gen_tab)
    ld b,22
    prof_in
    call gen_build
    prof_out 0
    ld hl,660
    ld de,(gen_sec+3*SEC_IX2)
    ld bc,T_GI
    prof_in
    call gen_rows22a
    prof_out 1
    ld hl,(gen_base)
    ld de,T_H+110
    add hl,de
    ld de,(gen_tab)
    ld b,22
    prof_in
    call gen_build
    prof_out 0
    ld hl,660
    ld de,(gen_sec+3*SEC_IX2)
    ld bc,T_GI
    prof_in
    call gen_rows22b
    prof_out 1
    ld bc,T_GI
    ld de,(gen_sec+3*SEC_IX2P)
    ld hl,660
    prof_in
    call gen_params
    prof_out 2
    ; Layer 2 HH2 (660 x 44 = 22 + 22, reads OLD T_H2)
    ld hl,(gen_base)
    ld de,T_H2
    add hl,de
    ld de,(gen_tab)
    ld b,22
    prof_in
    call gen_build
    prof_out 0
    ld hl,660
    ld de,(gen_sec+3*SEC_HH2)
    ld bc,T_GH
    prof_in
    call gen_rows22a
    prof_out 1
    ld hl,(gen_base)
    ld de,T_H2+110
    add hl,de
    ld de,(gen_tab)
    ld b,22
    prof_in
    call gen_build
    prof_out 0
    ld hl,660
    ld de,(gen_sec+3*SEC_HH2)
    ld bc,T_GH
    prof_in
    call gen_rows22b
    prof_out 1
    ld bc,T_GH
    ld de,(gen_sec+3*SEC_HH2P)
    ld hl,660
    prof_in
    call gen_params
    prof_out 2
    ; Update T_H2 (layer 2, 220 units)
    ld hl,(gen_base)
    ld de,T_H2
    add hl,de
    ld a,GEN_H6
    prof_in
    call gen_gates_ex
    prof_out 3
    ; Compute residual T_HS = sat8(T_H + T_H2)
    jp gen_hs_sync

; T_HS[j] = clamp(T_H[j] + T_H2[j], -127, 127) for j = 0..219.
gen_hs_sync:
    push ix
    ld hl,(gen_base)
    ld de,T_H
    add hl,de
    push hl
    pop ix                      ; IX = T_H
    ld de,220
    add hl,de
    push hl
    pop iy                      ; IY = T_H2
    add hl,de                   ; HL = T_HS
    ld b,GEN_H6
.hs:
    ld a,(ix+0)
    ld e,(iy+0)
    add a,e
    jp pe,.hovf
    cp a,$80
    jr nz,.hput
    ld a,-127
    jr .hput
.hovf:
    bit 7,e
    ld a,127
    jr z,.hput
    ld a,-127
.hput:
    ld (hl),a
    inc hl
    inc ix
    inc iy
    djnz .hs
    pop ix
    ret
end if

; Gates, as intref.step. Rows are interleaved per unit (r, z, n), so unit j
; reads gi and gh at 6j. Updates state vector (HL, A units) in place.
gen_gates:
    ld hl,(gen_base)
    ld de,T_H
    add hl,de
    ld a,GEN_H
gen_gates_ex:
    ld (gg_h),hl
    ld (gg_cnt),a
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

; Logits for the current state into T_L. Also leaves gh for the next step (arch 1..5).
gen_logits:
if ~ defined SNARK_STANDALONE
    ld a,(gen_arch)
    cp a,6
    jp z,gen_logits6
end if
    ; Stripe 0
    ld hl,(gen_base)
    ld de,T_H
    add hl,de
    ld de,(gen_tab)
    ld b,GEN_HS0
    prof_in
    call gen_build
    prof_out 0
    ld hl,GEN_EMB
    ld de,(gen_sec+3*SEC_OUT)
    ld bc,T_GI
    prof_in
    call gen_rows20
    prof_out 1
if ~ defined SNARK_STANDALONE
    ld a,(api_pack)
    or a,a
    call nz,gen_xw0
end if
    ld a,(gen_pend)
    or a,a
    call nz,gen_key0
    ld a,(gen_mlen)
    ld hl,gen_pend
    or a,(hl)
    call nz,gen_query0
    call gen_hh0
    ; Stripe 1
    ld hl,(gen_base)
    ld de,T_H+GEN_HOFF1
    add hl,de
    ld de,(gen_tab)
    ld b,GEN_HS1
    prof_in
    call gen_build
    prof_out 0
    ld hl,GEN_EMB
    ld de,(gen_sec+3*SEC_OUT)
    ld bc,T_GI
    prof_in
    call gen_rows19
    prof_out 1
    ld bc,T_GI
    ld de,(gen_sec+3*SEC_OUTP)
    ld hl,GEN_EMB
    prof_in
    call gen_params
    prof_out 2
if ~ defined SNARK_STANDALONE
    ld a,(api_pack)
    or a,a
    call nz,gen_xw1
end if
    ld a,(gen_pend)
    or a,a
    call nz,gen_key1
    ld a,(gen_mlen)
    or a,a
    call nz,gen_query1
    call gen_hh1
    ld a,1
    ld (gen_ghok),a
    ld a,(gen_mlen)
    or a,a
    jr z,.plain
    prof_in
    call gen_attend
    prof_out 4
.plain:
if ~ defined SNARK_STANDALONE
    ld a,(api_pack)
    or a,a
    call nz,gen_xp
end if
    ; e = TANH(pre) into T_VEC (arch 5: post-tanh sum of OUT, CTX, XP clamped
    ; once to [-127, 127]), T_VEC[64] = 0.
    push ix
    ld hl,(gen_base)
    ld de,T_GI
    add hl,de
    push hl
    pop ix
    ld hl,(gen_base)
    ld de,T_VEC
    add hl,de
    ld a,(gen_arch)
    cp a,5
    jr z,.ev2
    cp a,7
    jr z,.ev2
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
    jp .embed
.ev2:
    ld (gg_h),hl
    ld a,GEN_EMB
    ld (gg_cnt),a
.ev2_loop:
    ; out term: DE = sign_extend_16(TANH(T_GI[i]))
    ld l,(ix+0)
    ld h,(ix+1)
    call gen_tanh16
    ld e,a
    rla
    sbc a,a
    ld d,a
    ; ctx term (if gen_mlen != 0): T_GI+192
    ld a,(gen_mlen)
    or a,a
    jr z,.ev2_xp
    push de
    lea hl,ix+0
    ld de,192
    add hl,de
    ld e,(hl)
    inc hl
    ld h,(hl)
    ld l,e
    call gen_tanh16
    ld l,a
    rla
    sbc a,a
    ld h,a
    pop de
    add hl,de
    ex de,hl
.ev2_xp:
    ; expert term (if api_pack != 0): T_XP
    ld a,(api_pack)
    or a,a
    jr z,.ev2_clamp
    push de
    lea hl,ix+0
    ld de,T_XP-T_GI
    add hl,de
    ld e,(hl)
    inc hl
    ld h,(hl)
    ld l,e
    call gen_tanh16
    ld l,a
    rla
    sbc a,a
    ld h,a
    pop de
    add hl,de
    ex de,hl
.ev2_clamp:
    ; Clamp signed int16 DE in [-381, 381] to [-127, 127].
    ld a,d
    or a,a
    jr z,.ev2_p0
    inc a
    jr z,.ev2_m0
    bit 7,d
    ld a,127
    jr z,.ev2_put
    ld a,-127
    jr .ev2_put
.ev2_p0:
    ld a,e
    cp a,128
    jr c,.ev2_put
    ld a,127
    jr .ev2_put
.ev2_m0:
    ld a,e
    cp a,129
    jr nc,.ev2_put
    ld a,-127
.ev2_put:
    ld hl,(gg_h)
    ld (hl),a
    inc hl
    ld (gg_h),hl
    lea ix,ix+2
    ld hl,gg_cnt
    dec (hl)
    jp nz,.ev2_loop
    ld hl,(gg_h)
    ld (hl),0
    pop ix
.embed:
    ; S_v = EMBED_v . e into T_L + 2048, then L_v = EMAG_v * S_v + 256 * LBIAS_v
    ; into T_L. Writing 3v never passes the unread S at 2048 + 2v (for all V <= 2048).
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
    ld bc,T_L+2048
    prof_in
    call gen_rows13
    prof_out 1
    prof_in
    push ix
    ld hl,(gen_base)
    ld de,T_L+2048
    add hl,de
    push hl
    pop ix
    ld hl,(gen_base)
    ld de,T_L
    add hl,de
    push hl
    pop iy
    ld hl,(gen_sec+3*SEC_EMAG)
    ld (hot_emag),hl
    ld hl,(gen_sec+3*SEC_LBIAS)
    dec hl
    ld (hot_lbias),hl
    ld hl,(gen_vocab)
    ld (hot_cnt),hl
    call hot_logit_v
    pop ix
    prof_out 4
    ret

if ~ defined SNARK_STANDALONE
; Arch 6 logits from T_HS (2 stripes of 22): OUT, XW, QUERY, KEY, then attend,
; commit pending key (strict causal tril(-1)), XP, post-tanh combine, EMBED dot.
gen_logits6:
    ld a,(gen_mlen)
    ld (ga_hasctx),a
    ; Stripe 0 of T_HS (groups 0..21)
    ld hl,(gen_base)
    ld de,T_HS
    add hl,de
    ld de,(gen_tab)
    ld b,22
    prof_in
    call gen_build
    prof_out 0
    ld hl,GEN_EMB6
    ld de,(gen_sec+3*SEC_OUT)
    ld bc,T_GI
    prof_in
    call gen_rows22a
    prof_out 1
    ld a,(api_pack)
    or a,a
    jr z,.no_xw0
    ld hl,64
    ld de,(gen_xwc)
    ld bc,T_XW
    call gen_rows22a
.no_xw0:
    ld a,(ga_hasctx)
    or a,a
    jr z,.no_q0
    ld hl,(gen_sec+3*SEC_ATTN)
    ld de,A6_Q
    add hl,de
    ex de,hl
    ld hl,GEN_KEY
    ld bc,T_GI+512
    call gen_rows22a
.no_q0:
    ld a,(gen_pend)
    or a,a
    jr z,.no_k0
    ld hl,GEN_KEY
    ld de,(gen_sec+3*SEC_ATTN)
    ld bc,T_GI+576
    call gen_rows22a
.no_k0:
    ; Stripe 1 of T_HS (groups 22..43)
    ld hl,(gen_base)
    ld de,T_HS+110
    add hl,de
    ld de,(gen_tab)
    ld b,22
    prof_in
    call gen_build
    prof_out 0
    ld hl,GEN_EMB6
    ld de,(gen_sec+3*SEC_OUT)
    ld bc,T_GI
    prof_in
    call gen_rows22b
    prof_out 1
    ld bc,T_GI
    ld de,(gen_sec+3*SEC_OUTP)
    ld hl,GEN_EMB6
    prof_in
    call gen_params
    prof_out 2
    ld a,(api_pack)
    or a,a
    jr z,.no_xw1
    ld hl,64
    ld de,(gen_xwc)
    ld bc,T_XW
    call gen_rows22b
    ld hl,64
    ld de,(gen_xwp)
    ld bc,T_XW
    call gen_params
.no_xw1:
    ld a,(ga_hasctx)
    or a,a
    jr z,.no_q1
    ld hl,(gen_sec+3*SEC_ATTN)
    ld de,A6_Q
    add hl,de
    ex de,hl
    ld hl,GEN_KEY
    ld bc,T_GI+512
    call gen_rows22b
    ld hl,(gen_sec+3*SEC_ATTN)
    ld de,A6_QP
    add hl,de
    ex de,hl
    ld hl,GEN_KEY
    ld bc,T_GI+512
    call gen_params
    ld hl,(gen_base)
    ld de,T_Q
    add hl,de
    ex de,hl
    ld hl,(gen_base)
    ld bc,T_GI+512
    add hl,bc
    ld b,GEN_KEY
    ld c,128
    call gen_act8
.no_q1:
    ld a,(gen_pend)
    or a,a
    jr z,.no_k1
    ld hl,GEN_KEY
    ld de,(gen_sec+3*SEC_ATTN)
    ld bc,T_GI+576
    call gen_rows22b
    ld hl,(gen_sec+3*SEC_ATTN)
    ld de,A6_KEYP
    add hl,de
    ex de,hl
    ld hl,GEN_KEY
    ld bc,T_GI+576
    call gen_params
.no_k1:
    ; Attend over existing T_MEM (strict causal tril(-1): pending key NOT in T_MEM yet)
    ld a,(ga_hasctx)
    or a,a
    jr z,.no_att6
    prof_in
    call gen_attend6
    prof_out 4
.no_att6:
    ; Now commit pending key from T_GI+576 into T_MEM and clear gen_pend.
    ld a,(gen_pend)
    or a,a
    call nz,gen_key6_commit
    ; Expert XP (128 x 13)
    ld a,(api_pack)
    or a,a
    call nz,gen_xp6
    ; Post-tanh combine for E=128 into T_VEC[0..127], T_VEC[128..129]=0
    push ix
    ld hl,(gen_base)
    ld de,T_GI
    add hl,de
    push hl
    pop ix
    ld hl,(gen_base)
    ld de,T_VEC
    add hl,de
    ld (gg_h),hl
    ld a,GEN_EMB6
    ld (gg_cnt),a
.ev6_loop:
    ld l,(ix+0)
    ld h,(ix+1)
    call gen_tanh16
    ld e,a
    rla
    sbc a,a
    ld d,a
    ld a,(ga_hasctx)
    or a,a
    jr z,.ev6_xp
    push de
    lea hl,ix+0
    ld de,256                   ; CTX is at T_GI + 256 (128 int16)
    add hl,de
    ld e,(hl)
    inc hl
    ld h,(hl)
    ld l,e
    call gen_tanh16
    ld l,a
    rla
    sbc a,a
    ld h,a
    pop de
    add hl,de
    ex de,hl
.ev6_xp:
    ld a,(api_pack)
    or a,a
    jr z,.ev6_clamp
    push de
    lea hl,ix+0
    ld de,T_XP-T_GI
    add hl,de
    ld e,(hl)
    inc hl
    ld h,(hl)
    ld l,e
    call gen_tanh16
    ld l,a
    rla
    sbc a,a
    ld h,a
    pop de
    add hl,de
    ex de,hl
.ev6_clamp:
    ld a,d
    or a,a
    jr z,.ev6_p0
    inc a
    jr z,.ev6_m0
    bit 7,d
    ld a,127
    jr z,.ev6_put
    ld a,-127
    jr .ev6_put
.ev6_p0:
    ld a,e
    cp a,128
    jr c,.ev6_put
    ld a,127
    jr .ev6_put
.ev6_m0:
    ld a,e
    cp a,129
    jr nc,.ev6_put
    ld a,-127
.ev6_put:
    ld hl,(gg_h)
    ld (hl),a
    inc hl
    ld (gg_h),hl
    lea ix,ix+2
    ld hl,gg_cnt
    dec (hl)
    jp nz,.ev6_loop
    ld hl,(gg_h)
    ld (hl),0
    inc hl
    ld (hl),0
    pop ix
    ; S_v = EMBED_v . e (2 stripes of 13) into T_L+2048, then hot_logit_v into T_L.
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
    ld bc,T_L+2048
    prof_in
    call gen_rows13a
    prof_out 1
    ld hl,(gen_base)
    ld de,T_VEC+65
    add hl,de
    ld de,(gen_tab)
    ld b,13
    prof_in
    call gen_build
    prof_out 0
    ld hl,(gen_vocab)
    ld de,(gen_sec+3*SEC_EMBED)
    ld bc,T_L+2048
    prof_in
    call gen_rows13b
    prof_out 1
    prof_in
    push ix
    ld hl,(gen_base)
    ld de,T_L+2048
    add hl,de
    push hl
    pop ix
    ld hl,(gen_base)
    ld de,T_L
    add hl,de
    push hl
    pop iy
    ld hl,(gen_sec+3*SEC_EMAG)
    ld (hot_emag),hl
    ld hl,(gen_sec+3*SEC_LBIAS)
    dec hl
    ld (hot_lbias),hl
    ld hl,(gen_vocab)
    ld (hot_cnt),hl
    call hot_logit_v
    pop ix
    prof_out 4
    ret

end if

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

; intref Model.logits: pre = sat16(pre + XP act8(XW h)), after attention.
T_XW := T_L+1536                ; U int16
T_XU := T_L+1920                ; U int8, then zeros to a whole group
T_XP := T_L+2176                ; 64 int16

if ~ defined SNARK_STANDALONE
; XW h from the h tables in two stripes.
gen_xw0:
    ld hl,(gen_xu)
    ld de,(gen_xwc)
    ld bc,T_XW
    jp gen_rows20
gen_xw1:
    ld hl,(gen_xu)
    ld de,(gen_xwc)
    ld bc,T_XW
    call gen_rows19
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
    ld a,(gen_xg)
    cp a,13
    jr z,.narrow
    ; U = 192: 2 stripes (20 + 19 groups)
    ld hl,(gen_base)
    ld de,T_XU
    add hl,de
    ld de,(gen_tab)
    ld b,20
    call gen_build
    ld hl,GEN_EMB
    ld de,(gen_xpc)
    ld bc,T_XP
    call gen_rows20
    ld hl,(gen_base)
    ld de,T_XU+100
    add hl,de
    ld de,(gen_tab)
    ld b,19
    call gen_build
    ld hl,GEN_EMB
    ld de,(gen_xpc)
    ld bc,T_XP
    call gen_rows19
    jr .scale
.narrow:
    ld hl,(gen_base)
    ld de,T_XU
    add hl,de
    ld de,(gen_tab)
    ld b,13
    call gen_build
    ld hl,GEN_EMB
    ld de,(gen_xpc)
    ld bc,T_XP
    call gen_rows13
.scale:
    ld hl,GEN_EMB
    ld de,(gen_xpp)
    ld bc,T_XP
    call gen_params
    ; Arch 5 & 7 combine post-tanh in gen_logits (keeps T_XP intact).
    ld a,(gen_arch)
    cp a,5
    ret z
    cp a,7
    ret z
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

; Arch 6 expert XP: U=64 -> E=128 (13 groups) into T_XP.
gen_xp6:
    ld hl,(gen_base)
    ld de,T_XU
    add hl,de
    ex de,hl
    ld hl,(gen_base)
    ld bc,T_XW
    add hl,bc
    ld b,64
    ld c,0
    call gen_act8
    xor a,a
    ld (de),a
    ld hl,(gen_base)
    ld de,T_XU
    add hl,de
    ld de,(gen_tab)
    ld b,13
    call gen_build
    ld hl,GEN_EMB6
    ld de,(gen_xpc)
    ld bc,T_XP
    call gen_rows13
    ld hl,GEN_EMB6
    ld de,(gen_xpp)
    ld bc,T_XP
    jp gen_params

; Section pointers and sizes of the expert, after gen_open.
gen_xset:
    push ix
    ld a,(gen_arch)
    cp a,6
    jr z,.arch6
    ld hl,gen_xoff
    ld a,(gen_xarch)
    or a,a
    jr z,.arch
    ld hl,gen_xoff+11
    jr .arch
.arch6:
    ld hl,gen_xoff6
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
gen_xoff6:
    db 64, 13
    dl 64*44, 64*4, 128*13

; ------------------------------------------------------------ attention
; Arch 2 (host/lm/intref.py, Model.look): keys of the last 128 user tokens,
; query from the state, integer softmax weights, an int8 context into the
; output layer, and a copy gate for gen_sample.

end if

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

; HL = ptr to 32 uint8 k_u bytes -> DE = 128 * sum(k_u) (24-bit). Advances HL by 32.
gen_ksum1:
    ld de,0
    ld b,GEN_KEY
.s:
    ld a,e
    add a,(hl)
    ld e,a
    jr nc,.nc
    inc d
.nc:
    inc hl
    djnz .s
    ex de,hl
    repeat 7
        add hl,hl
    end repeat
    ex de,hl
    ret

; Recompute T_KSUM[0..gen_mlen-1] from T_MEM (after ai_LoadContext).
gen_ksums:
    ld a,(gen_mlen)
    or a,a
    ret z
    ld (ga_cnt),a
    ld hl,(gen_base)
    ld de,T_MEM
    add hl,de
    ld (ga_ent),hl
    ld hl,(gen_base)
    ld de,T_KSUM
    add hl,de
    ld (ga_out),hl
.loop:
    ld hl,(ga_ent)
    inc hl
    inc hl
    call gen_ksum1
    ld (ga_ent),hl
    ld hl,(ga_out)
    ld (hl),de
    inc hl
    inc hl
    inc hl
    ld (ga_out),hl
    ld hl,ga_cnt
    dec (hl)
    jr nz,.loop
    ret

; Key of the pending token from the h tables into memory (2 stripes).
; Uses T_GI+384 so it never collides with OUT/QUERY/CTX/COPY in gen_logits.
gen_key0:
    ld hl,GEN_KEY
    ld de,(gen_sec+3*SEC_ATTN)
    ld bc,T_GI+384
    jp gen_rows20
gen_key1:
    ld hl,GEN_KEY
    ld de,(gen_sec+3*SEC_ATTN)
    ld bc,T_GI+384
    call gen_rows19
    ld hl,(gen_sec+3*SEC_ATTN)
    ld de,A_KEYP
    add hl,de
    ex de,hl
    ld bc,T_GI+384
    ld hl,GEN_KEY
    call gen_params
    ld a,(gen_mlen)
    cp a,GEN_MEM
    jr c,.room
    ; Full: drop the oldest entry in T_MEM and T_KSUM.
    ld hl,(gen_base)
    ld de,T_MEM
    add hl,de
    push hl
    pop de
    ld bc,GEN_ENT
    add hl,bc
    ld bc,GEN_ENT*(GEN_MEM-1)
    ldir
    push de
    ld hl,(gen_base)
    ld de,T_KSUM
    add hl,de
    push hl
    pop de
    inc hl
    inc hl
    inc hl
    ld bc,3*(GEN_MEM-1)
    ldir
    ld (ga_out),de
    pop de
    jr .fill
.room:
    ld c,a
    inc a
    ld (gen_mlen),a
    ld hl,0
    ld l,c
    push hl
    pop de
    add hl,hl
    add hl,de                   ; 3 * slot
    ld de,(gen_base)
    add hl,de
    ld de,T_KSUM
    add hl,de
    ld (ga_out),hl
    ld hl,0
    ld l,c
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
    push hl                     ; save k_u start for gen_ksum1
    ex de,hl
    ld hl,(gen_base)
    ld bc,T_GI+384
    add hl,bc
    ld b,GEN_KEY
    ld c,128
    call gen_act8
    pop hl
    call gen_ksum1
    ld hl,(ga_out)
    ld (hl),de
    xor a,a
    ld (gen_pend),a
    ret

if ~ defined SNARK_STANDALONE
; Arch 6: flush pending key from T_HS (2 stripes of 22) -> T_GI+576, then commit.
gen_key6_flush:
    ld hl,(gen_base)
    ld de,T_HS
    add hl,de
    ld de,(gen_tab)
    ld b,22
    prof_in
    call gen_build
    prof_out 0
    ld hl,GEN_KEY
    ld de,(gen_sec+3*SEC_ATTN)
    ld bc,T_GI+576
    prof_in
    call gen_rows22a
    prof_out 1
    ld hl,(gen_base)
    ld de,T_HS+110
    add hl,de
    ld de,(gen_tab)
    ld b,22
    prof_in
    call gen_build
    prof_out 0
    ld hl,GEN_KEY
    ld de,(gen_sec+3*SEC_ATTN)
    ld bc,T_GI+576
    prof_in
    call gen_rows22b
    prof_out 1
    ld hl,(gen_sec+3*SEC_ATTN)
    ld de,A6_KEYP
    add hl,de
    ex de,hl
    ld hl,GEN_KEY
    ld bc,T_GI+576
    prof_in
    call gen_params
    prof_out 2
; Commit pending key already scaled in T_GI+576 into T_MEM/T_KSUM and clear gen_pend.
gen_key6_commit:
    ld a,(gen_mlen)
    cp a,GEN_MEM
    jr c,.room6
    ld hl,(gen_base)
    ld de,T_MEM
    add hl,de
    push hl
    pop de
    ld bc,GEN_ENT
    add hl,bc
    ld bc,GEN_ENT*(GEN_MEM-1)
    ldir
    push de
    ld hl,(gen_base)
    ld de,T_KSUM
    add hl,de
    push hl
    pop de
    inc hl
    inc hl
    inc hl
    ld bc,3*(GEN_MEM-1)
    ldir
    ld (ga_out),de
    pop de
    jr .fill6
.room6:
    ld c,a
    inc a
    ld (gen_mlen),a
    ld hl,0
    ld l,c
    push hl
    pop de
    add hl,hl
    add hl,de
    ld de,(gen_base)
    add hl,de
    ld de,T_KSUM
    add hl,de
    ld (ga_out),hl
    ld hl,0
    ld l,c
    ld h,GEN_ENT
    mlt hl
    ld de,(gen_base)
    add hl,de
    ld de,T_MEM
    add hl,de
    ex de,hl
.fill6:
    ld hl,(gen_ptok)
    ex de,hl
    ld (hl),e
    inc hl
    ld (hl),d
    inc hl
    push hl
    ex de,hl
    ld hl,(gen_base)
    ld bc,T_GI+576
    add hl,bc
    ld b,GEN_KEY
    ld c,128
    call gen_act8
    pop hl
    call gen_ksum1
    ld hl,(ga_out)
    ld (hl),de
    xor a,a
    ld (gen_pend),a
    ret
end if

; Query into T_Q (biased +128) and copy gate into gen_gate, from h tables (2 stripes).
gen_query0:
    ld hl,(gen_sec+3*SEC_ATTN)
    ld bc,A_Q
    add hl,bc
    ex de,hl
    ld hl,GEN_KEY
    ld bc,T_GI+128
    call gen_rows20
    ld a,(gen_arch)
    cp a,7
    ret z
    ld hl,(gen_sec+3*SEC_ATTN)
    ld de,A_COPY
    add hl,de
    ex de,hl
    ld hl,1
    ld bc,T_GI+320
    jp gen_rows20
gen_query1:
    ld hl,(gen_sec+3*SEC_ATTN)
    ld bc,A_Q
    add hl,bc
    ex de,hl
    ld hl,GEN_KEY
    ld bc,T_GI+128
    call gen_rows19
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
    ld c,128                    ; store q + 128 for unsigned dot product
    call gen_act8
    ld a,(gen_arch)
    cp a,7
    ret z
    ld hl,(gen_sec+3*SEC_ATTN)
    ld de,A_COPY
    add hl,de
    ex de,hl
    ld hl,1
    ld bc,T_GI+320
    call gen_rows19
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
    ; score_m = sum (q_i + 128)(k_i + 128) - 128 sum(k_i + 128), bit-exact with
    ; sum q_i (k_i + 128). Runs in cursor RAM via hot_att_score.
    ld hl,(gen_base)
    ld de,T_Q
    add hl,de
    ld (hot_q),hl
    ld hl,(gen_base)
    ld de,T_KSUM
    add hl,de
    push hl
    pop iy
    ld hl,(gen_base)
    ld de,T_L
    add hl,de
    ex de,hl
    ld hl,(gen_base)
    ld bc,T_MEM+2
    add hl,bc
    ld a,(gen_mlen)
    call hot_att_score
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
    res 7,d                     ; mask & $7FFF (TOK_MASK)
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
    ld de,(ga_p)                ; keep p in DE across all 65 trits
    ld a,13
    ld (ga_bytes),a
.cbyte:
    ld hl,(ga_code)
    ld a,(hl)
    inc hl
    ld (ga_code),hl
    or a,a
    jr nz,.cnz
    lea iy,iy+15
    jr .cnext
.cnz:
    ld c,5
.ctrit:
    ld hl,0
    ld l,a
    ld h,171
    mlt hl
    srl h
    ld l,a
    ld b,h                      ; keep q in B (zero RAM spill)
    ld a,h
    add a,a
    add a,h
    neg
    add a,l
    jr z,.czero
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
    ld a,b
    dec c
    jr nz,.ctrit
.cnext:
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
    ; Arch 5 & 7 combine post-tanh in gen_logits (keeps T_GI+192 intact).
    ld a,(gen_arch)
    cp a,5
    jr z,.keep_ctx
    cp a,7
    jr nz,.add_init
.keep_ctx:
    pop ix
    ret
.add_init:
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

if ~ defined SNARK_STANDALONE
; Arch 6 attention: E=128 (26 code bytes/row), CTX (128 x 26) -> T_GI+256.
gen_attend6:
    push ix
    ld hl,(gen_base)
    ld de,T_Q
    add hl,de
    ld (hot_q),hl
    ld hl,(gen_base)
    ld de,T_KSUM
    add hl,de
    push hl
    pop iy
    ld hl,(gen_base)
    ld de,T_L
    add hl,de
    ex de,hl
    ld hl,(gen_base)
    ld bc,T_MEM+2
    add hl,bc
    ld a,(gen_mlen)
    call hot_att_score
    ; best = max score
    ld hl,(gen_base)
    ld de,T_L
    add hl,de
    push hl
    pop iy
    ld de,(iy+0)
    ld a,(gen_mlen)
    ld b,a
.max6:
    ld hl,(iy+0)
    or a,a
    sbc hl,de
    jp m,.less6
    ld de,(iy+0)
.less6:
    lea iy,iy+3
    djnz .max6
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
.weight6:
    ld hl,(ga_best)
    ld de,(iy+0)
    or a,a
    sbc hl,de
    ld de,360000
    or a,a
    sbc hl,de
    jr c,.near6
    ld hl,0
.near6:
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
    jr nz,.weight6
    ; acc_i = sum_m w_m * EMAG_t * trit_ti, int24 at T_ACC (130 slots)
    ld hl,(gen_base)
    ld de,T_ACC
    add hl,de
    ld (hl),0
    push hl
    pop de
    inc de
    ld bc,3*130-1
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
.entry6:
    ld hl,(ga_out)
    ld a,(hl)
    inc hl
    ld (ga_out),hl
    or a,a
    jp z,.enext6
    ld (ga_w),a
    ld hl,(ga_ent)
    ld de,0
    ld e,(hl)
    inc hl
    ld d,(hl)
    res 7,d
    ld hl,(gen_sec+3*SEC_EMAG)
    add hl,de
    ld a,(hl)
    ld hl,0
    ld l,a
    ld a,(ga_w)
    ld h,a
    mlt hl
    ld (ga_p),hl
    ; codes at EMBED + 26*t
    ex de,hl
    push hl
    pop de
    add hl,hl
    add hl,de
    add hl,hl
    add hl,hl
    add hl,de
    add hl,hl                   ; 26*t
    ld de,(gen_sec+3*SEC_EMBED)
    add hl,de
    ld (ga_code),hl
    ld hl,(gen_base)
    ld de,T_ACC
    add hl,de
    push hl
    pop iy
    ld de,(ga_p)
    ld a,26
    ld (ga_bytes),a
.cbyte6:
    ld hl,(ga_code)
    ld a,(hl)
    inc hl
    ld (ga_code),hl
    or a,a
    jr nz,.cnz6
    lea iy,iy+15
    jr .cnext6
.cnz6:
    ld c,5
.ctrit6:
    ld hl,0
    ld l,a
    ld h,171
    mlt hl
    srl h
    ld l,a
    ld b,h
    ld a,h
    add a,a
    add a,h
    neg
    add a,l
    jr z,.czero6
    dec a
    ld hl,(iy+0)
    jr z,.cplus6
    or a,a
    sbc hl,de
    jr .cput6
.cplus6:
    add hl,de
.cput6:
    ld (iy+0),hl
.czero6:
    lea iy,iy+3
    ld a,b
    dec c
    jr nz,.ctrit6
.cnext6:
    ld hl,ga_bytes
    dec (hl)
    jr nz,.cbyte6
.enext6:
    ld hl,(ga_ent)
    ld de,GEN_ENT
    add hl,de
    ld (ga_ent),hl
    ld hl,ga_cnt
    dec (hl)
    jp nz,.entry6
    ; ctx_i = sign * ((2 |acc_i| + total) // (2 total)) into T_VEC[0..127]
    ld hl,(ga_total)
    add hl,hl
    ld ix,ga_dsh
    ld b,7
.dsh6:
    ld (ix+0),hl
    lea ix,ix+3
    add hl,hl
    djnz .dsh6
    ld hl,(gen_base)
    ld de,T_ACC
    add hl,de
    push hl
    pop iy
    ld hl,(gen_base)
    ld de,T_VEC
    add hl,de
    ld (ga_out),hl
    ld a,GEN_EMB6
    ld (ga_cnt),a
.div6:
    ld hl,(iy+0)
    ld (gen_tmp),hl
    ld a,(gen_tmp+2)
    ld (ga_sign),a
    bit 7,a
    jr z,.dpos6
    ex de,hl
    ld hl,0
    or a,a
    sbc hl,de
.dpos6:
    add hl,hl
    ld de,(ga_total)
    add hl,de
    ld ix,ga_dsh+18
    ld c,0
    ld b,7
.dbit6:
    sla c
    ld de,(ix+0)
    or a,a
    sbc hl,de
    jr nc,.dset6
    add hl,de
    jr .dnext6
.dset6:
    inc c
.dnext6:
    lea ix,ix-3
    djnz .dbit6
    ld a,(ga_sign)
    bit 7,a
    ld a,c
    jr z,.dst6
    neg
.dst6:
    ld hl,(ga_out)
    ld (hl),a
    inc hl
    ld (ga_out),hl
    lea iy,iy+3
    ld hl,ga_cnt
    dec (hl)
    jr nz,.div6
    ld hl,(ga_out)
    ld (hl),0
    inc hl
    ld (hl),0
    ; CTX (128 x 26 = 13 + 13) into T_GI+256
    ld hl,(gen_base)
    ld de,T_VEC
    add hl,de
    ld de,(gen_tab)
    ld b,13
    call gen_build
    ld hl,(gen_sec+3*SEC_ATTN)
    ld de,A6_CTX
    add hl,de
    ex de,hl
    ld hl,GEN_EMB6
    ld bc,T_GI+256
    call gen_rows13a
    ld hl,(gen_base)
    ld de,T_VEC+65
    add hl,de
    ld de,(gen_tab)
    ld b,13
    call gen_build
    ld hl,(gen_sec+3*SEC_ATTN)
    ld de,A6_CTX
    add hl,de
    ex de,hl
    ld hl,GEN_EMB6
    ld bc,T_GI+256
    call gen_rows13b
    ld hl,(gen_sec+3*SEC_ATTN)
    ld de,A6_CTXP
    add hl,de
    ex de,hl
    ld hl,GEN_EMB6
    ld bc,T_GI+256
    call gen_params
    pop ix
    ret

end if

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
    jp z,.mnext
    ld hl,(ga_ent)
    ld de,0
    ld e,(hl)
    inc hl
    ld d,(hl)
    ld a,(gen_arch)
    cp a,5
    jr nz,.chk_ban
    bit 7,d                     ; arch 5: only copyable user tokens (bit 15 = 1)
    jr z,.drop
    res 7,d
.chk_ban:
    ld a,d
    or a,a
    jr nz,.allowed
    ld a,e
    cp a,TOK_NUM+1
    jr nc,.allowed
    cp a,TOK_END
    jr nz,.drop
.allowed:
    ; Arch 5: skip tokens blocked by no-repeat 3-gram list in T_GI[0..gs_ngcnt-1].
    ld a,(gs_ngcnt)
    or a,a
    jr z,.chk_rec
    ld b,a
    ld hl,(gen_base)
    push de
    ld de,T_GI
    add hl,de
    pop de
.ngchk:
    ld a,(hl)
    inc hl
    cp a,e
    jr nz,.ngnext
    ld a,(hl)
    cp a,d
    jr z,.drop
.ngnext:
    inc hl
    djnz .ngchk
.chk_rec:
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
    jr z,.is_recent
    inc b
    jr .recent
.is_recent:
    ld a,(gen_arch)
    cp a,5
    jr nz,.drop
    ; arch 5: soft downweight (wi >>= 2) for recent tokens instead of hard drop
    ld hl,(ga_out)
    ld a,(hl)
    srl a
    srl a
    ld (hl),a
    jr .keep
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
    jp nz,.m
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
    res 7,d
    ex de,hl
    scf
    ret

; Arch 5 effective copy gate: A = (gen_gate * user_w_sum) // total_w (0 if total_w == 0).
gen_effg:
    push ix
    ld hl,(gen_base)
    ld de,T_MEM
    add hl,de
    ld (ga_ent),hl
    ld hl,(gen_base)
    ld de,T_AW
    add hl,de
    ld (ga_out),hl
    ld hl,0
    ld (ga_total),hl            ; total_w
    ld (gc_total),hl            ; user_w_sum
    ld a,(gen_mlen)
    ld (ga_cnt),a
.sum:
    ld hl,(ga_out)
    ld de,0
    ld e,(hl)
    inc hl
    ld (ga_out),hl
    ld hl,(ga_total)
    add hl,de
    ld (ga_total),hl
    ld hl,(ga_ent)
    inc hl
    bit 7,(hl)
    jr z,.snext
    ld hl,(gc_total)
    add hl,de
    ld (gc_total),hl
.snext:
    ld hl,(ga_ent)
    ld de,GEN_ENT
    add hl,de
    ld (ga_ent),hl
    ld hl,ga_cnt
    dec (hl)
    jr nz,.sum
    ld hl,(ga_total)
    call nonzero
    jr nz,.div
    pop ix
    xor a,a
    ret
.div:
    ; D_j = total_w << j for j = 0..7 (total_w <= 32,640 -> D_7 <= 4,177,920 < 2^23).
    ld ix,ga_dsh
    ld b,8
.dsh:
    ld (ix+0),hl
    lea ix,ix+3
    add hl,hl
    djnz .dsh
    ; prod = gen_gate * user_w_sum (uint8 * uint16 -> unsigned 24-bit in HL).
    ld hl,(gc_total)
    ld b,h
    ld c,l
    ld a,(gen_gate)
    ld e,a
    ld hl,0
    ld h,b
    ld l,e
    mlt hl
    xor a,a
    ld (gen_tmp),a
    ld (gen_tmp+1),hl
    ld b,e
    mlt bc
    ld hl,(gen_tmp)
    add hl,bc
    ; 8-bit restoring division: prod // total_w -> C in 0..255.
    ld ix,ga_dsh+21
    ld c,0
    ld b,8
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
    ld a,c
    pop ix
    ret

; ------------------------------------------------------------ SEC_NGRAM (15) & SEC_FACTS (16)

if ~ defined SNARK_STANDALONE
; Apply pruned trigram/bigram boost table (SEC_NGRAM) in place to T_L.
; Arch 1..5: 10-bit tokens, key = (prev2<<10)|prev1, slot = (boost6<<10)|tok10.
; Arch 6:    11-bit tokens, key = (prev2<<11)|prev1, slot = (boost5<<11)|tok11.
gen_ngram:
    ld a,(gen_arch)
    cp a,6
    jr nc,.key11
    ; 10-bit trigram key
    ld hl,(gen_prev1)
    ld a,l
    ld (gn_key),a
    ld a,h
    and a,3
    ld c,a
    ld hl,(gen_prev2)
    add hl,hl
    add hl,hl
    ld a,l
    or a,c
    ld (gn_key+1),a
    ld a,h
    and a,$0F
    ld (gn_key+2),a
    call .bsearch
    jr c,.apply
    ld hl,(gen_prev2)
    call nonzero
    ret z
    ld hl,(gen_prev1)
    ld a,h
    and a,3
    ld h,a
    ld (gn_key),hl
    xor a,a
    ld (gn_key+2),a
    call .bsearch
    ret nc
    jr .apply
.key11:
    ; 11-bit trigram key: b0 = prev1_lo, b1 = (prev2<<3)_lo | (prev1_hi & 7), b2 = (prev2<<3)_hi & $3F
    ld hl,(gen_prev1)
    ld a,l
    ld (gn_key),a
    ld a,h
    and a,7
    ld c,a
    ld hl,(gen_prev2)
    add hl,hl
    add hl,hl
    add hl,hl
    ld a,l
    or a,c
    ld (gn_key+1),a
    ld a,h
    and a,$3F
    ld (gn_key+2),a
    call .bsearch
    jr c,.apply
    ld hl,(gen_prev2)
    call nonzero
    ret z
    ld hl,(gen_prev1)
    ld a,h
    and a,7
    ld h,a
    ld (gn_key),hl
    xor a,a
    ld (gn_key+2),a
    call .bsearch
    ret nc
.apply:
    ; HL points at matched 12-byte entry; slots are at HL+3 .. HL+10.
    inc hl
    inc hl
    inc hl
    ld b,4
.slot:
    push bc
    ld e,(hl)
    inc hl
    ld d,(hl)
    inc hl
    ld a,d
    or a,e
    jr z,.snext
    push hl
    push de
    ld a,(gen_arch)
    cp a,6
    jr nc,.s11
    ; 10-bit: tok = slot & $3FF, boost = ((d & $FC) >> 1) * 256
    ld a,d
    and a,3
    ld h,a
    ld l,e
    call gen_u16
    call gs_logit
    pop de
    ld a,d
    and a,$FC
    jr .sadd
.s11:
    ; 11-bit: tok = slot & $7FF, boost = ((d & $F8) >> 1) * 256 = boost5 * 1024
    ld a,d
    and a,7
    ld h,a
    ld l,e
    call gen_u16
    call gs_logit
    pop de
    ld a,d
    and a,$F8
.sadd:
    srl a
    ld de,0
    ld d,a
    push hl
    ld hl,(hl)
    add hl,de
    ex de,hl
    pop hl
    ld (hl),de
    pop hl
.snext:
    pop bc
    djnz .slot
    ret

; Binary search gn_key in SEC_NGRAM sorted 12-byte entries.
; Returns Carry set and HL = entry pointer if found, else Carry clear.
.bsearch:
    ld hl,0
    ld (gn_lo),hl
    ld hl,(gen_ngcnt)
    ld (gn_hi),hl
.bsloop:
    ld hl,(gn_hi)
    ld de,(gn_lo)
    or a,a
    sbc hl,de
    ret z                       ; lo == hi -> not found (Carry clear)
    ret c
    ; mid = (lo + hi) >> 1
    ld hl,(gn_lo)
    ld de,(gn_hi)
    add hl,de
    srl h
    rr l
    ld (gn_mid),hl
    ; entry ptr = sec_ngram + 4 + 12 * mid
    push hl
    pop de
    add hl,hl                   ; 2*mid
    add hl,de                   ; 3*mid
    add hl,hl                   ; 6*mid
    add hl,hl                   ; 12*mid
    ld de,(gen_sec+3*SEC_NGRAM)
    add hl,de
    inc hl
    inc hl
    inc hl
    inc hl
    ; Compare entry key at (HL) vs gn_key (unsigned 24-bit).
    push hl
    ld hl,(hl)
    ld de,(gn_key)
    or a,a
    sbc hl,de
    pop hl
    jr z,.bsfound
    jr c,.bsright               ; entry_key < target -> lo = mid + 1
    ; entry_key > target -> hi = mid
    ld hl,(gn_mid)
    ld (gn_hi),hl
    jr .bsloop
.bsright:
    ld hl,(gn_mid)
    inc hl
    ld (gn_lo),hl
    jr .bsloop
.bsfound:
    scf
    ret

; Optional SEC_FACTS (section 16): match normalized prompt in T_TXT against
end if

; Flash fact cards using DJB2-16 word hashes (stored in dead T_GI, 64 B).
; Checks subject pack's SEC_FACTS first (if open), then falls back to AILANG's SEC_FACTS.
; Sets gf_best, gf_bptr, gf_blen without modifying T_TXT, T_H, or T_MEM.
gen_fact_match:
    ; Quick exit if neither subject nor language pack has SEC_FACTS.
    ld hl,(gen_fcnt)
    call nonzero
    jr nz,.has_any
    ld hl,(gen_lfcnt)
    call nonzero
    ret z
.has_any:
    ; Step 1: extract up to 32 unique DJB2-16 hashes of [a-z0-9]{2,} from T_TXT -> T_GI.
    xor a,a
    ld (gf_nh),a
    ld hl,(gen_base)
    ld de,T_TXT
    add hl,de
    ld (gf_p),hl
.scan:
    ld a,(gf_nh)
    cp a,32
    jp nc,.match
    ld hl,(gf_p)
.skip:
    ld a,(hl)
    or a,a
    jp z,.match
    call .isalnum
    jr c,.word
    inc hl
    jr .skip
.word:
    ; Compute DJB2-16 starting from 5381 ($1505) over maximal [a-z0-9] run.
    ld de,$1505                 ; DE = h
    ld c,0                      ; word length
.wchar:
    ld a,(hl)
    call .isalnum
    jr nc,.wend
    inc hl
    inc c
    ; h = ((h * 33) + a) & $FFFF (16-bit in HL/DE; save HL ptr on stack)
    push hl
    ld h,d
    ld l,e
    repeat 5
        add hl,hl
    end repeat
    add hl,de
    ld de,0
    ld e,a
    add hl,de
    ex de,hl                    ; DE = new h
    pop hl
    jr .wchar
.wend:
    ld (gf_p),hl
    ld a,c
    cp a,2
    jr c,.scan
    ld (gf_hash),de
    ; Dedup gf_hash (16-bit) in T_GI[0..gf_nh-1].
    ld a,(gf_nh)
    or a,a
    jr z,.addh
    ld b,a
    ld hl,(gen_base)
    ld de,T_GI
    add hl,de
    ld de,(gf_hash)
.hchk:
    ld a,(hl)
    inc hl
    cp a,e
    jr nz,.hnext
    ld a,(hl)
    cp a,d
    jr z,.scan                  ; duplicate hash
.hnext:
    inc hl
    djnz .hchk
.addh:
    ld a,(gf_nh)
    ld hl,0
    ld l,a
    add hl,hl
    ld de,(gen_base)
    add hl,de
    ld de,T_GI
    add hl,de
    ld de,(gf_hash)
    ld (hl),e
    inc hl
    ld (hl),d
    ld hl,gf_nh
    inc (hl)
    jp .scan
.isalnum:
    cp a,'0'
    jr c,.noal
    cp a,'9'+1
    ret c
    cp a,'a'
    jr c,.noal
    cp a,'z'+1
    ret c
.noal:
    or a,a
    ret
.match:
    ld a,(gf_nh)
    or a,a
    ret z
    xor a,a
    ld (gf_best),a
    ; Try active SEC_FACTS (subject pack if open, else AILANG).
    ld hl,(gen_fcnt)
    call nonzero
    jr z,.try_lang
    ld hl,(gen_sec+3*SEC_FACTS)
    ld de,(gen_fcnt)
    call .scan_bank
    ld a,(gf_best)
    cp a,FACTS_MINSCORE
    ret nc
.try_lang:
    ; Fallback to AILANG's general SEC_FACTS if present and distinct.
    ld hl,(gen_lfcnt)
    call nonzero
    ret z
    ld hl,(gen_lfacts)
    ld de,(gen_sec+3*SEC_FACTS)
    or a,a
    sbc hl,de
    ret z
    ld hl,(gen_lfacts)
    ld de,(gen_lfcnt)
.scan_bank:
    ld (gf_bank),hl
    inc hl
    inc hl
    inc hl
    inc hl
    ld (gf_dir),hl
    ld (gf_rem),de
.card:
    ld hl,(gf_rem)
    call nonzero
    jp z,.matched
    dec hl
    ld (gf_rem),hl
    ; Read directory entry: offset (3), n_kw (1), text_len (1), flags (1)
    ld hl,(gf_dir)
    ld de,(hl)                  ; offset (24-bit)
    inc hl
    inc hl
    inc hl
    ld a,(hl)                   ; n_kw
    ld (gf_kw),a
    inc hl
    ld a,(hl)                   ; text_len
    ld (gf_tlen),a
    inc hl
    inc hl                      ; skip flags
    ld (gf_dir),hl
    ld hl,(gf_bank)
    add hl,de
    ld (gf_cptr),hl
    xor a,a
    ld (gf_score),a
.kwloop:
    ld a,(gf_kw)
    or a,a
    jr z,.kwdone
    dec a
    ld (gf_kw),a
    ld hl,(gf_cptr)
    ld e,(hl)
    inc hl
    ld d,(hl)
    inc hl
    ld a,(hl)                   ; weight (1..3)
    inc hl
    ld (gf_cptr),hl
    ld (gf_w),a
    ; Search DE in T_GI[0..gf_nh-1]
    ld hl,(gen_base)
    ld bc,T_GI
    add hl,bc
    ld a,(gf_nh)
    ld b,a
.kfind:
    ld a,(hl)
    inc hl
    cp a,e
    jr nz,.knext
    ld a,(hl)
    cp a,d
    jr z,.khit
.knext:
    inc hl
    djnz .kfind
    jr .kwloop
.khit:
    ld a,(gf_w)
    ld hl,gf_score
    add a,(hl)
    ld (hl),a
    jr .kwloop
.kwdone:
    ; Strict > so lowest card index wins ties; gf_cptr now points at card text.
    ld a,(gf_best)
    ld c,a
    ld a,(gf_score)
    cp a,c
    jp z,.card
    jp c,.card
    ld (gf_best),a
    ld hl,(gf_cptr)
    ld (gf_bptr),hl
    ld a,(gf_tlen)
    ld (gf_blen),a
    jp .card
.matched:
    ret

; ------------------------------------------------------------ sampling

; T_L -> HL = token, as intref.sample.
gen_sample:
    ; Arch 5 & 6: collect unique no-repeat 3-gram blocked tokens into T_GI[0..gs_ngcnt-1]
    ; before the copy branch so both gen_copy and vocab sampling enforce it.
    xor a,a
    ld (gs_ngcnt),a
    ld a,(gen_arch)
    cp a,5
    jr nc,.ng_do
    jp .copy_chk
.ng_do:
    ld a,(gen_nout)
    cp a,3
    jp c,.copy_chk
    sub a,2
    ld (gs_m),a                 ; limit = nout - 2
    call gs_out
    ld (gs_lv),hl               ; p0 = out[nout - 2]
    ld a,(gs_m)
    inc a
    call gs_out
    ld (gs_thr),hl              ; p1 = out[nout - 1]
    xor a,a
    ld (gs_i),a                 ; j = 0 .. nout - 3
.ng_scan:
    ld a,(gs_i)
    ld hl,gs_m
    cp a,(hl)
    jp nc,.copy_chk
    call gs_out
    ld de,(gs_lv)
    or a,a
    sbc hl,de
    jr nz,.ng_next
    ld a,(gs_i)
    inc a
    call gs_out
    ld de,(gs_thr)
    or a,a
    sbc hl,de
    jr nz,.ng_next
    ; Match at (j, j+1): candidate blocked token is out[j+2]
    ld a,(gs_i)
    add a,2
    call gs_out
    ld (gs_t),hl
    ; Ignore specials already banned (0, 1, 2, 4)
    ld a,h
    or a,a
    jr nz,.ng_dedup
    ld a,l
    cp a,TOK_NUM+1
    jr nc,.ng_dedup
    cp a,TOK_END
    jr nz,.ng_next
.ng_dedup:
    ld a,(gs_ngcnt)
    or a,a
    jr z,.ng_add
    ld b,a
    ld hl,(gen_base)
    ld de,T_GI
    add hl,de
    ld de,(gs_t)
.ng_chk:
    ld a,(hl)
    inc hl
    cp a,e
    jr nz,.ng_cnext
    ld a,(hl)
    cp a,d
    jr z,.ng_next               ; already collected
.ng_cnext:
    inc hl
    djnz .ng_chk
.ng_add:
    ld a,(gs_ngcnt)
    ld hl,0
    ld l,a
    add hl,hl
    ld de,(gen_base)
    add hl,de
    ld de,T_GI
    add hl,de
    ld de,(gs_t)
    ld (hl),e
    inc hl
    ld (hl),d
    ld hl,gs_ngcnt
    inc (hl)
.ng_next:
    ld hl,gs_i
    inc (hl)
    jp .ng_scan
.copy_chk:
    ; With attention memory (arch 2 & 5 only; arch 6/7 have no copy gate):
    ld a,(gen_arch)
    cp a,6
    jr nc,.vocab
    ld a,(gen_mlen)
    or a,a
    jr z,.vocab
    ld a,(gen_arch)
    cp a,5
    jr nz,.g2
    call gen_effg
    jr .gdraw
.g2:
    ld a,(gen_gate)
.gdraw:
    push af
    call gen_rand
    pop bc                      ; B = effective copy gate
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
    jr nc,.ng_apply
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
    ld a,(gen_arch)
    cp a,6
    jr c,.subpen
    ld de,GEN_PEN6
.subpen:
    or a,a
    sbc hl,de
    ex de,hl
    pop hl
    ld (hl),de
.seen:
    ld hl,gs_i
    inc (hl)
    jr .pen
.ng_apply:
    ld a,(gs_ngcnt)
    or a,a
    jr z,.top
    ; Guard: apply only if gs_cnt < gen_vocab - 4 (at least 1 unbanned remains).
    ld hl,(gen_vocab)
    ld de,4
    or a,a
    sbc hl,de
    ld de,0
    ld e,a
    or a,a
    sbc hl,de
    jr c,.top
    jr z,.top
    ld b,a
    ld hl,(gen_base)
    ld de,T_GI
    add hl,de
.ng_ban:
    push bc
    ld de,0
    ld e,(hl)
    inc hl
    ld d,(hl)
    inc hl
    push hl
    ex de,hl
    call gs_logit
    ld de,-4000000
    ld (hl),de
    pop hl
    pop bc
    djnz .ng_ban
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
    ; w_i = EXP[min(255, (min(best - L_i, 180000) * temp_q) >> 16)]
    ld a,(gen_arch)
    cp a,6
    ld a,GEN_TEMPQ
    jr c,.tqset
    ld a,GEN_TEMPQ6
.tqset:
    ld (gs_tq),a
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
    ; Arch 5 & 6 Min-P: zero weight if i >= 1 and best - L[i] > MINP_GAP.
    ld a,(gen_arch)
    cp a,5
    jr z,.minp5
    cp a,6
    jr c,.expw
    ld de,GEN_MINPGAP6+1
    jr .minp_chk
.minp5:
    ld de,GEN_MINPGAP+1
.minp_chk:
    ld a,(gs_i)
    or a,a
    jr z,.expw
    push hl
    or a,a
    sbc hl,de
    pop hl
    jr c,.expw
    ld de,0
    jr .setw
.expw:
    ld de,180000
    or a,a
    sbc hl,de
    jr c,.under
    ld hl,0
.under:
    add hl,de
    ld (gen_tmp),hl
    ; t2 + ((t0 >> 8) + t1) >> 8, with t_k = d_k * gs_tq
    ld a,(gs_tq)
    ld c,a
    ld hl,0
    ld a,(gen_tmp)
    ld l,a
    ld h,c
    mlt hl
    ld de,0
    ld e,h
    ld hl,0
    ld a,(gen_tmp+1)
    ld l,a
    ld h,c
    mlt hl
    add hl,de
    ld e,h
    ld hl,0
    ld a,(gen_tmp+2)
    ld l,a
    ld h,c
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
.setw:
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
;   gen_rows13:  13 contiguous groups, stride 0, init 0.
;   gen_rows20:  stripe 0 (20 of 39), stride +19, init 0.
;   gen_rows19:  stripe 1 (19 of 39), codes+20, stride +20, accumulate.
;   gen_rows13a: stripe 0 (13 of 26), stride +13, init 0.
;   gen_rows13b: stripe 1 (13 of 26), codes+13, stride +13, accumulate.
;   gen_rows22a: stripe 0 (22 of 44), stride +22, init 0.
;   gen_rows22b: stripe 1 (22 of 44), codes+22, stride +22, accumulate.
gen_rows13:
    ld a,0
    ld (gen_racc),a
    push hl
    ld hl,0
    ld (gen_rstride),hl
    pop hl
    ld a,13
    jr gen_rows
if defined SNARK_H128
gen_rows20 := gen_rows13a
gen_rows19 := gen_rows13b
else
gen_rows20:
    ld a,0
    ld (gen_racc),a
    push hl
    ld hl,19
    ld (gen_rstride),hl
    pop hl
    ld a,20
    jr gen_rows
gen_rows19:
    ld a,1
    ld (gen_racc),a
    push hl
    ld hl,20
    ld (gen_rstride),hl
    add hl,de
    ex de,hl
    pop hl
    ld a,19
    jr gen_rows
end if
gen_rows13a:
    ld a,0
    ld (gen_racc),a
    push hl
    ld hl,13
    ld (gen_rstride),hl
    pop hl
    ld a,13
    jr gen_rows
gen_rows13b:
    ld a,1
    ld (gen_racc),a
    push hl
    ld hl,13
    ld (gen_rstride),hl
    add hl,de
    ex de,hl
    pop hl
    ld a,13
    jr gen_rows
if ~ defined SNARK_STANDALONE
gen_rows22a:
    ld a,0
    ld (gen_racc),a
    push hl
    ld hl,22
    ld (gen_rstride),hl
    pop hl
    ld a,22
    jr gen_rows
gen_rows22b:
    ld a,1
    ld (gen_racc),a
    push hl
    ld hl,22
    ld (gen_rstride),hl
    add hl,de
    ex de,hl
    pop hl
    ld a,22
end if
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
    push ix
    ld ix,(hot_cnt)
    ld hl,(gen_rstride)
    ld (hot_stride),hl
    ld a,(gen_gcnt)
    cp a,13
    ld hl,hot_g13
    jr z,.gset
    cp a,19
    ld hl,hot_g19
    jr z,.gset
    cp a,20
    ld hl,hot_g20
    jr z,.gset
    ld hl,hot_g22
.gset:
    ld a,(gen_racc)
    or a,a
    jr nz,.acc
    ld (hot_jmp_z+1),hl
    ld hl,hot_loop_z
    ld (hot_next+1),hl
    jp hot_start_z
.acc:
    ld (hot_jmp_a+1),hl
    ld hl,hot_loop_a
    ld (hot_next+1),hl
    jp hot_start_a
.chk:
    ld hl,(gen_tab)
    ld a,(gen_racc)
    or a,a
    jr nz,.chk_acc
    ld bc,0
    jr .chk_go
.chk_acc:
    ld c,(iy+0)
    ld b,(iy+1)
.chk_go:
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
    ld hl,(gen_rstride)
    add hl,de
    ex de,hl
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
virtual at CURSOR_RAM
hot_area::
; Lookup tables for B groups of five int8 inputs at HL, into DE (512-aligned).
; Direct digit-0 store, zero-skip LDIR fast path, and 3x unrolled +x/-x loops
; (size is always 3, 9, 27, 81) using IXL for sign_hi (zero SMC, zero EXX).
gen_build:
    push ix
    ld (gb_act),hl
    ld (gb_base),de
    ld a,b
    ld (gb_cnt),a
.group:
    ; Digit 0: store 0, +x0, -x0 directly (size starts at 3).
    ld hl,(gb_act)
    ld c,(hl)
    inc hl
    ld (gb_act),hl
    ld hl,(gb_base)
    xor a,a
    ld (hl),a                   ; lo[0] = 0
    inc l
    ld (hl),c                   ; lo[1] = x0
    inc l
    sub a,c                     ; -x0, carry set iff c != 0
    ld (hl),a                   ; lo[2] = -x0
    push af                     ; save carry
    ld a,c
    rla
    sbc a,a                     ; sign(x0)
    ld b,a
    inc h
    ld l,0
    ld (hl),0                   ; hi[0] = 0
    inc l
    ld (hl),b                   ; hi[1] = sign(x0)
    inc l
    pop af                      ; restore borrow
    ld a,0
    sbc a,b                     ; hi[2] = 0 - sign(x0) - borrow
    ld (hl),a
    ld a,3
    ld (gb_size),a
    ld a,1
    ld (gb_b3),a
.digit:
    ld hl,(gb_act)
    ld a,(hl)
    inc hl
    ld (gb_act),hl
    or a,a
    jr nz,.nz
    ; x == 0: copy [0..size-1] twice via a single 2*size LDIR per page.
    ld a,(gb_size)
    add a,a
    ld bc,0
    ld c,a
    ld hl,(gb_base)
    push hl
    pop de
    ld a,(gb_size)
    ld e,a
    push bc
    ldir
    pop bc
    ld hl,(gb_base)
    inc h
    push hl
    pop de
    ld a,(gb_size)
    ld e,a
    ldir
    jr .next_d
.nz:
    ld c,a
    rla
    sbc a,a
    ld ixl,a                    ; IXL = sign_hi (documented eZ80, zero SMC)
    ld a,(gb_size)
    ld hl,(gb_base)
    push hl
    pop de
    ld e,a
    ld a,(gb_b3)                ; b = size / 3 (1, 3, 9, 27)
    ld b,a
.plus:
    repeat 3
        ld a,(hl)
        add a,c
        ld (de),a
        inc h
        inc d
        ld a,(hl)
        adc a,ixl
        ld (de),a
        dec h
        dec d
        inc l
        inc e
    end repeat
    djnz .plus
    ; DE is already base + 2*size; reset L = 0 and run minus.
    ld l,0
    ld a,(gb_b3)
    ld b,a
.minus:
    repeat 3
        ld a,(hl)
        sub a,c
        ld (de),a
        inc h
        inc d
        ld a,(hl)
        sbc a,ixl
        ld (de),a
        dec h
        dec d
        inc l
        inc e
    end repeat
    djnz .minus
.next_d:
    ld a,(gb_size)
    ld (gb_b3),a                ; next b3 = old size (3, 9, 27)
    ld b,a
    add a,a
    add a,b
    ld (gb_size),a
    cp a,243
    jp nz,.digit
    ld hl,(gb_base)
    ld de,512
    add hl,de
    ld (gb_base),hl
    ld hl,gb_cnt
    dec (hl)
    jp nz,.group
    pop ix
    ret

; Tail-shared unrolled 22 / 20 / 19 / 13 group row kernel (22 groups total).
; IX = row counter (1..2048); zero memory traffic per row.
hot_loop_z:
    ld hl,(hot_stride)
    add hl,de
    ex de,hl
hot_start_z:
    ld hl,(hot_base)
    ld bc,0
hot_jmp_z:
    jp hot_g13                  ; patched by gen_rows
hot_loop_a:
    ld hl,(hot_stride)
    add hl,de
    ex de,hl
hot_start_a:
    ld hl,(hot_base)
    ld c,(iy+0)
    ld b,(iy+1)
hot_jmp_a:
    jp hot_g13                  ; patched by gen_rows
hot_g22:
    repeat 2
        gen_group 0
    end repeat
hot_g20:
    gen_group 0
hot_g19:
    repeat 6
        gen_group 0
    end repeat
hot_g13:
    repeat 13
        gen_group 0
    end repeat
    ld (iy+0),c
    ld (iy+1),b
    lea iy,iy+2
    dec ix
    ld a,ixh
    or a,ixl
hot_next:
    jp nz,hot_loop_z            ; patched by gen_rows
    pop ix
    pop iy
    ret

; In place: v = sat16(rshift(v * M, k) + bias). BC = offset of int16 values
; in the work area, DE = params (M, k, bias16 per row), HL = rows.
; Two's-complement high product H16 = (b_s*M) + ((c_u*M)>>8), specialized for
; k = 9 (51%), k = 8 (38%), k = 7 (11%), and k = 10..15. Bit-exact with intref.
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
    jp c,hot_slow
    ld d,a                      ; D = k - 7
    ld e,(iy+0)                 ; E = M
    ld b,(ix+1)                 ; B = S_hi (signed)
    ld h,b
    ld l,e
    mlt hl
    bit 7,b
    jr z,.pos
    ld a,h
    sub a,e
    ld h,a
.pos:
    ld c,(ix+0)                 ; C = S_lo
    ld b,e                      ; B = M
    mlt bc
    ld a,l
    add a,b
    ld l,a
    jr nc,.nc
    inc h
.nc:
    ld a,d
    cp a,2
    jr z,.k9
    jr c,.k78
    dec a                       ; k >= 10: shift k - 8 times
.shr:
    sra h
    rr l
    dec a
    jr nz,.shr
    jr .round
.k78:
    or a,a
    jr z,.k7
    sla c                       ; k == 8: bit 7 of C -> carry
    jr .round
.k7:
    ld a,h
    add a,$3F
    cp a,$7E
    jp nc,hot_slow
    sla c
    rl l
    rl h
    sla c
    jr .round
.k9:
    sra h
    rr l
.round:
    jr nc,.bias
    inc hl
.bias:
    ld e,(iy+2)
    ld d,(iy+3)
    ld a,l
    add a,e
    ld l,a
    ld a,h
    adc a,d
    ld h,a
    jp pe,.ovf
    cp a,$80
    jr nz,.store
    ld a,l
    or a,a
    jr nz,.store
    inc l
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
    jp nz,.row
    pop iy
    pop ix
    ret
.ovf:
    bit 7,d
    jr nz,.ovf_neg
    ld hl,32767
    jr .store
.ovf_neg:
    ld hl,-32767
    jr .store

; Attention scores in cursor RAM: HL = T_MEM+2, DE = T_L, IY = T_KSUM, A = mlen,
; hot_q = T_Q (q+128). 4x unrolled unsigned MACs, zero shadow registers.
hot_att_score:
    ld (hot_out),de
    ld (gb_cnt),a
    push ix
.entry:
    ld de,(hot_q)
    ld ix,0
    ld bc,0
    ld a,8
    ld (gb_size),a
.term:
    repeat 4
        ld b,(hl)
        inc hl
        ld a,(de)
        inc de
        ld c,a
        mlt bc
        add ix,bc
    end repeat
    ld a,(gb_size)
    dec a
    ld (gb_size),a
    jr nz,.term
    inc hl
    inc hl
    ex de,hl
    lea hl,ix+0
    ld bc,(iy+0)
    or a,a
    sbc hl,bc
    lea iy,iy+3
    ex de,hl
    push hl
    ld hl,(hot_out)
    ld (hl),de
    inc hl
    inc hl
    inc hl
    ld (hot_out),hl
    pop hl
    ld a,(gb_cnt)
    dec a
    ld (gb_cnt),a
    jr nz,.entry
    pop ix
    ret

; Logit assembly in cursor RAM: IX = T_L+1024, IY = T_L, hot_emag = EMAG,
; hot_lbias = LBIAS-1, hot_cnt = vocab.
hot_logit_v:
    xor a,a
    ld (hot_glt),a
.v:
    ld hl,(hot_emag)
    ld a,(hl)
    inc hl
    ld (hot_emag),hl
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
    ld (hot_glt+1),hl
    ld de,0
    ld e,(ix+0)
    ld d,a
    mlt de
    ld hl,(hot_glt)
    add hl,de
    ex de,hl
    ld hl,(hot_lbias)
    ld bc,(hl)
    inc hl
    inc hl
    ld (hot_lbias),hl
    ld c,0
    ex de,hl
    add hl,bc
    ld (iy+0),hl
    lea ix,ix+2
    lea iy,iy+3
    ld hl,(hot_cnt)
    dec hl
    ld (hot_cnt),hl
    ld a,h
    or a,l
    jr nz,.v
    ret

hot_code := $-$$
; Jumps into the library, completed from hot_vecs by gen_hot.
hot_slow: rb 4
hot_size := $-$$
; Reply-time variables, not copied.
hot_base: dl 0                  ; the tables (gen_tab)
hot_work: dl 0                  ; the work area (gen_base)
hot_cnt: dl 0
gb_act: dl 0
gb_base: dl 0
gb_cnt: db 0
gb_size: db 0
gb_b3: db 0
hot_glt: db 0,0,0,0
; Disjoint aliases (never live concurrently with gen_build / each other):
hp_cnt := hot_cnt
hot_stride := gb_act
hot_q := gb_act
hot_out := gb_base
hot_emag := gb_act
hot_lbias := gb_base
hot_end := $-$$
    load hot_bytes: hot_code from $$
end virtual
repeat 1, n: hot_size
    display "hot code: ", `n, " bytes", 10
end repeat
assert hot_size <= HOT_LIMIT & hot_end <= HOT_LIMIT

; Save & disable PL111 hardware cursor ($E30C00 bit 0), copy hot code into
; cursor RAM ($E30800).
gen_hot:
    ld a,($E30C00)
    bit 0,a
    jr z,.copy
    ld (gen_crsr),a
    res 0,a
    ld ($E30C00),a
.copy:
    ld hl,hot_image
    ld de,CURSOR_RAM
    ld bc,hot_size
    ldir
    ld hl,(gen_tab)
    ld (hot_base),hl
    ld hl,(gen_base)
    ld (hot_work),hl
    ret

; Restore PL111 hardware cursor enable if gen_hot disabled it.
gen_unhot:
    ld a,(gen_crsr)
    bit 0,a
    ret z
    ld ($E30C00),a
    xor a,a
    ld (gen_crsr),a
    ret
hot_image: db hot_bytes
hot_vecs: jp gen_params_slow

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
.look:
    ld hl,0
    ld l,a
    add hl,bc
    ld a,(hl)
    or a,a
    ret
.upper:
    ld a,h
    or a,a
    ld a,l
    cpl
    jr z,.mirror
    xor a,a
.mirror:
    ld hl,0
    ld l,a
    add hl,bc
    ld a,(hl)
    scf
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
    ; Save AILANG's optional SEC_FACTS before opening any subject pack.
    ld hl,0
    ld (gen_lfacts),hl
    ld (gen_lfcnt),hl
    ld hl,(gen_sec+3*SEC_FACTS)
    call nonzero
    jr z,.no_lf
    ld (gen_lfacts),hl
    ld de,0
    ld e,(hl)
    inc hl
    ld d,(hl)
    ld (gen_lfcnt),de
.no_lf:
if ~ defined SNARK_STANDALONE
    ld a,(api_pack)
    or a,a
    jr z,gen_opt_counts
    ld a,1
    ld (gen_pm),a
    ld hl,api_pack
    call gen_open1
    or a,a
    ret nz
    call gen_xset
end if
gen_opt_counts:
    ld hl,0
    ld (gen_ngcnt),hl
    ld (gen_fcnt),hl
    ld hl,(gen_sec+3*SEC_NGRAM)
    call nonzero
    jr z,.fc
    ld de,0
    ld e,(hl)
    inc hl
    ld d,(hl)
    ld (gen_ngcnt),de
.fc:
    ld hl,(gen_sec+3*SEC_FACTS)
    call nonzero
    jr z,.ok
    ld de,0
    ld e,(hl)
    inc hl
    ld d,(hl)
    ld (gen_fcnt),de
.ok:
    xor a,a
    ret
if defined EMBED_MODEL
gen_open1:
    ld (gen_pname),hl
    ld hl,snark_model_bin
    ld (gen_data),hl
    ld hl,snark_model_size
    ld (gen_size),hl
    call gen_parse
    or a,a
    ret z
    ld a,6
    ret

; Close both packs. A = 0.
gen_close:
    xor a,a
    ret
else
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
    push af
    call gen_close
    pop af
    cp a,8
    ret z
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
end if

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
    ld a,(gen_pm)               ; type: 2 language, 0 subject
    or a,a
    ld a,2
    jr z,.type
    xor a,a
.type:
    cp a,(hl)
    jp nz,gen_bad
    inc hl
    ld bc,6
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
    ld a,(hl)
    inc hl
    or a,(hl)
    inc hl
    or a,(hl)                   ; reserved: must be zero
    inc hl
    jp nz,gen_bad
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
    ld a,(hl)                   ; architecture 1, 2 (attn), 5 (attn v2), or 6 (word2)
    inc hl
    ld (gen_arch),a
    cp a,5
    jr z,.arch_ok
    cp a,6
    jr z,.arch_ok
    cp a,7
    jr z,.arch_ok
    dec a
    cp a,2
    jp nc,gen_bad
.arch_ok:
    ld de,4
    add hl,de
    ld de,0                     ; vocabulary 6..1024 (or 6..2048 for arch 6)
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
    ld a,(gen_arch)
    cp a,6
    jr c,.vchk_max
    ld de,GEN_VMAX6+1
.vchk_max:
    or a,a
    sbc hl,de
    pop hl
    jp nc,gen_bad
    ; Check E, H, L according to gen_arch and save them for subject packs.
    ld a,(gen_arch)
    cp a,6
    jr z,.dims6
    ld a,(hl)
    inc hl
    cp a,GEN_EMB
    jp nz,gen_bad
    ld (gen_emb),a
    ld a,(hl)
    inc hl
    cp a,GEN_H
    jp nz,gen_bad
    ld (gen_h),a
    ld a,(hl)
    inc hl
    cp a,1
    jp nz,gen_bad
    ld (gen_layers),a
    jr .maxrep
.dims6:
    ld a,(hl)
    inc hl
    cp a,GEN_EMB6
    jp nz,gen_bad
    ld (gen_emb),a
    ld a,(hl)
    inc hl
    cp a,GEN_H6
    jp nz,gen_bad
    ld (gen_h),a
    ld a,(hl)
    inc hl
    cp a,2
    jp nz,gen_bad
    ld (gen_layers),a
    jr .maxrep
.xdims:
    ; Subject pack dims must match the open AILANG.
    ld a,(hl)
    inc hl
    ld de,gen_emb
    ex de,hl
    cp a,(hl)
    ex de,hl
    jp nz,gen_bad
    ld a,(hl)
    inc hl
    ld de,gen_h
    ex de,hl
    cp a,(hl)
    ex de,hl
    jp nz,gen_bad
    ld a,(hl)
    inc hl
    ld de,gen_layers
    ex de,hl
    cp a,(hl)
    ex de,hl
    jp nz,gen_bad
.maxrep:
    ld a,(hl)                   ; maximum reply tokens 1..192
    inc hl
    or a,a
    jp z,gen_bad
    cp a,193
    jp nc,gen_bad
    ld c,a
    ld a,(gen_pm)
    or a,a
    jr nz,.parts
    ld a,c
    ld (gen_maxrep),a
.parts:
    ; Parts: 0..3 for AILANG, 0 for subject packs.
    ld a,(hl)
    inc hl
    ld (gen_k),a
    ld a,(gen_pm)
    or a,a
    jr z,.parts_lang
    ld a,(gen_k)
    or a,a
    jp nz,gen_bad
    jr .sections_hdr
.parts_lang:
    ; Part 0 = this main AppVar.
    ld de,(gen_body)
    ld (gen_pbody),de
    ld de,(gen_blen)
    ld (gen_pblen),de
    ld a,(gen_k)
    or a,a
    jr z,.sections_hdr
    cp a,4
    jp nc,gen_bad
    ld a,1
    ld (gen_pidx),a
.part_loop:
    ; Each part descriptor is 8-byte name + 4-byte expected CRC-32.
    push hl
    ld de,gen_pbuf
    ld bc,8
    ldir
    xor a,a
    ld (de),a
    ld de,gen_pcrc
    ld bc,4
    ldir
    pop hl
    ld de,12
    add hl,de
    push hl                     ; save main header cursor
    call gen_open_part
    pop hl
    or a,a
    ret nz                      ; propagates 8 (missing part) or 6 (damaged part)
    ld a,(gen_pidx)
    inc a
    ld (gen_pidx),a
    ld de,gen_k
    ex de,hl
    cp a,(hl)
    ex de,hl
    jr c,.part_loop
    jr z,.part_loop
.sections_hdr:
    ld a,(hl)                   ; sections 1..SEC_COUNT
    inc hl
    or a,a
    jp z,gen_bad
    cp a,SEC_COUNT+1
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
    ; Clear section slots (the subject pack adds/overrides its own).
    ld a,(gen_pm)
    or a,a
    jr nz,.xclear
    ld hl,gen_sec
    ld (hl),0
    push hl
    pop de
    inc de
    ld bc,6*(SEC_COUNT+1)-1
    ldir
    jr .section_pop
.xclear:
    xor a,a
    ld (gen_xseen),a
.section_pop:
    pop hl
.section:
    ld a,(hl)                   ; section type 1..SEC_COUNT
    inc hl
    or a,a
    jp z,gen_bad
    cp a,SEC_COUNT+1
    jp nc,gen_bad
    ld bc,0
    ld c,a
    ld a,(gen_pm)
    or a,a
    jr nz,.xallow
    ; AILANG: reject subject-only section (SEC_XPERT); SEC_FACTS is allowed!
    ld a,c
    cp a,SEC_XPERT
    jp z,gen_bad
    jr .sec_part
.xallow:
    ; AISUBJ: allow SEC_XPERT (bit 0), SEC_NGRAM (bit 1), SEC_FACTS (bit 2), once each.
    ld a,c
    cp a,SEC_XPERT
    jr z,.xbit0
    cp a,SEC_NGRAM
    jr z,.xbit1
    cp a,SEC_FACTS
    jp nz,gen_bad
    ld a,4
    jr .xbit
.xbit1:
    ld a,2
    jr .xbit
.xbit0:
    ld a,1
.xbit:
    ld d,a
    ld a,(gen_xseen)
    and a,d
    jp nz,gen_bad               ; duplicate section inside AISUBJ
    ld a,(gen_xseen)
    or a,d
    ld (gen_xseen),a
.sec_part:
    ld a,(hl)                   ; part index 0..gen_k (must be 0 for AISUBJ)
    inc hl
    ld (gen_spart),a
    ld de,gen_k
    ex de,hl
    cp a,(hl)
    ex de,hl
    jr z,.spart_ok
    jp nc,gen_bad
.spart_ok:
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
    ; Look up part base (gen_pbody[p]) and max end (gen_blen-4 for p=0, gen_pblen[p] for p>0).
    ld a,(gen_spart)
    or a,a
    jr nz,.sec_in_part
    ; Part 0 (main body): offset >= gen_dmin, offset + len <= gen_blen - 4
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
    ld de,(gen_body)
    jr .sec_have_base
.sec_in_part:
    ; Part p (1..3): offset >= 12, offset + len <= gen_pblen[p]
    push bc
    ld b,3
    ld c,a
    mlt bc
    ld hl,gen_pbody
    add hl,bc
    ld de,(hl)
    ld (gen_sbase),de
    ld hl,gen_pblen
    add hl,bc
    ld de,(hl)
    ld (gen_sblen),de
    pop bc
    ld hl,(gen_soff)
    ld de,12
    or a,a
    sbc hl,de
    jp c,.bad_pop
    ld hl,(gen_soff)
    ld de,(gen_slen)
    add hl,de
    jp c,.bad_pop
    ex de,hl
    ld hl,(gen_sblen)
    or a,a
    sbc hl,de
    jp c,.bad_pop
    ld de,(gen_sbase)
.sec_have_base:
    ; Store pointer and length (AILANG rejects duplicate slot; AISUBJ already
    ; checked duplicates via gen_xseen and may override AILANG's SEC_NGRAM).
    push de                     ; save part body base
    ld b,3
    mlt bc
    ld hl,gen_sec
    add hl,bc
    ld a,(gen_pm)
    or a,a
    jr nz,.store_sec
    push hl
    ld hl,(hl)
    call nonzero
    pop hl
    jr z,.store_sec
    pop de
    jp .bad_pop
.store_sec:
    pop de                      ; DE = part body base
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
    ; Every required section present with its exact length (VOCAB checked below).
    ld a,(gen_arch)
    cp a,6
    jr z,.need6
    ld hl,gen_need
    ld b,NEED_COUNT
    jr .need
.need6:
if defined SNARK_STANDALONE
    jp gen_bad
else
    ld hl,gen_need6
    ld b,NEED6_COUNT
end if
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
    ; Arch 6 already checked ATTN + IX2..HH2P in gen_need6.
    ld a,(gen_arch)
    cp a,6
    jr z,.attn
    ; Arch 1/2/5 must not carry layer-2 sections.
    ld hl,(gen_sec+3*SEC_IX2)
    call nonzero
    jp nz,gen_bad
    ld hl,(gen_sec+3*SEC_IX2P)
    call nonzero
    jp nz,gen_bad
    ld hl,(gen_sec+3*SEC_HH2)
    call nonzero
    jp nz,gen_bad
    ld hl,(gen_sec+3*SEC_HH2P)
    call nonzero
    jp nz,gen_bad
    ; ATTN: arch 2/5 have A_SIZE (with copy gate), arch 7 has A_COPY (no copy gate).
    ld hl,(gen_sec+3*SEC_ATTN)
    call nonzero
    ld a,(gen_arch)
    jr z,.noattn
    cp a,7
    jr z,.attn_len7
    cp a,2
    jr z,.attn_len
    cp a,5
    jp nz,gen_bad
.attn_len:
    ld hl,(gen_sec+3*(SEC_COUNT+1+SEC_ATTN))
    ld de,A_SIZE
    or a,a
    sbc hl,de
    jp nz,gen_bad
    jr .attn
.attn_len7:
    ld hl,(gen_sec+3*(SEC_COUNT+1+SEC_ATTN))
    ld de,A_COPY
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
    jp .xdims
.xtail:
    ld a,(gen_xseen)
    bit 0,a
    jp z,gen_bad
    ld hl,(gen_sec+3*(SEC_COUNT+1+SEC_XPERT))
    ld a,(gen_arch)
    cp a,6
    jr z,.xsize6
    ld de,X_SIZE0
    ld a,(gen_xarch)
    or a,a
    jr z,.xsize
    ld de,X_SIZE1
    jr .xsize
.xsize6:
    ld a,(gen_xarch)
    or a,a
    jp nz,gen_bad               ; arch 6 supports U = 64 experts
    ld de,X6_SIZE0
.xsize:
    or a,a
    sbc hl,de
    jp nz,gen_bad
    ; body CRC + optional section checks once per data address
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
if ~ defined SNARK_STANDALONE
    ld a,(gen_xseen)
    bit 1,a
    jr z,.xchkf
    call gen_ngcheck
    or a,a
    jp nz,gen_bad
end if
.xchkf:
    ld a,(gen_xseen)
    bit 2,a
    jr z,.xok
    call gen_fcheck
    or a,a
    jp nz,gen_bad
.xok:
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

; Open & validate part AppVar named in gen_pbuf (part index gen_pidx = 1..3,
; expected whole-file CRC-32 in gen_pcrc). Closes handle immediately to stay
; well within fileioc's 5-slot limit; caches CRC per (data_ptr, size).
; Returns A = 0 on success, 8 if missing, 6 if damaged/mismatched.
if defined EMBED_MODEL
gen_open_part:
    ld a,6
    ret
else
gen_open_part:
    ld de,read_mode
    ld hl,gen_pbuf
    push de
    push hl
    call ti_Open
    pop hl
    pop hl
    or a,a
    jr nz,.opened
    ld a,8                      ; missing part -> AI_ERR_NO_LANGUAGE
    ret
.opened:
    ld bc,0
    ld c,a
    push bc
    call ti_GetSize
    ld (gen_psize),hl
    call ti_GetDataPtr
    ld (gen_pdata),hl
    call ti_Close               ; release slot immediately; pointer stays valid
    pop bc
    ld hl,(gen_pdata)
    call nonzero
    jp z,gen_bad
    ; Minimum part file: 6-byte prefix + 12-byte part header = 18 bytes.
    ld hl,(gen_psize)
    ld de,18
    or a,a
    sbc hl,de
    jp c,gen_bad
    ; Prefix: 'LAIP', 3, 3 (type = part)
    ld hl,(gen_pdata)
    ld de,gen_magic
    ld b,5
.pmagic:
    ld a,(de)
    cp a,(hl)
    jp nz,gen_bad
    inc hl
    inc de
    djnz .pmagic
    ld a,(hl)
    cp a,3
    jp nz,gen_bad
    inc hl
    ; Body starts at pdata + 6; body_len == psize - 6 >= 12
    ld (gen_sbase),hl
    ld de,(hl)
    ld (gen_sblen),de
    push hl
    ld hl,(gen_psize)
    ld bc,6
    or a,a
    sbc hl,bc
    or a,a
    sbc hl,de
    pop hl
    jp nz,gen_bad
    ; Back-reference: main name (8 bytes) == gen_name ('AILANG\0\0'), part_num == gen_pidx
    inc hl
    inc hl
    inc hl
    ld de,gen_name
    ld b,8
.pback:
    ld a,(de)
    cp a,(hl)
    jp nz,gen_bad
    inc hl
    inc de
    djnz .pback
    ld a,(gen_pidx)
    cp a,(hl)
    jp nz,gen_bad
    ; Store gen_pbody[pidx] and gen_pblen[pidx]
    ld bc,0
    ld c,a
    ld b,3
    mlt bc
    ld hl,gen_pbody
    add hl,bc
    ld de,(gen_sbase)
    ld (hl),de
    ld hl,gen_pblen
    add hl,bc
    ld de,(gen_sblen)
    ld (hl),de
    ; Cached CRC-32 check over whole part file (gen_pdata, gen_psize)
    ld a,(gen_pidx)
    dec a
    ld bc,0
    ld c,a
    ld b,3
    mlt bc
    ld hl,gen_pvat
    add hl,bc
    ld de,(hl)
    ld hl,(gen_pdata)
    or a,a
    sbc hl,de
    jr nz,.pverify
    ld hl,gen_pvlen
    add hl,bc
    ld de,(hl)
    ld hl,(gen_psize)
    or a,a
    sbc hl,de
    jr z,.pgood
.pverify:
    ; Invalidate cache slot first
    ld hl,gen_pvat
    add hl,bc
    ld de,0
    ld (hl),de
    push iy
    ld hl,(gen_psize)
    push hl
    pop iy
    ld hl,(gen_pdata)
    call gen_crc32
    pop iy
    ld hl,gen_pcrc
    ld a,c
    cp a,(hl)
    jp nz,gen_bad
    inc hl
    ld a,b
    cp a,(hl)
    jp nz,gen_bad
    inc hl
    ld a,e
    cp a,(hl)
    jp nz,gen_bad
    inc hl
    ld a,d
    cp a,(hl)
    jp nz,gen_bad
    ; Cache verified (gen_pdata, gen_psize)
    ld a,(gen_pidx)
    dec a
    ld bc,0
    ld c,a
    ld b,3
    mlt bc
    ld hl,gen_pvat
    add hl,bc
    ld de,(gen_pdata)
    ld (hl),de
    ld hl,gen_pvlen
    add hl,bc
    ld de,(gen_psize)
    ld (hl),de
.pgood:
    xor a,a
    ret


; DE = D:E as clean 24-bit.
end if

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
if ~ defined SNARK_STANDALONE
    call gen_ngcheck
    or a,a
    jr nz,gen_vbad
end if
    xor a,a
    ret
gen_vbad:
    ld a,6
    or a,a
    ret
gen_tcrc: dd GEN_TCRC

if ~ defined SNARK_STANDALONE
; Validate SEC_NGRAM (section 15) if present: header, exact length 4+12*count,
; strictly ascending keys <= $0FFFFF, valid slots (boost6 1..63, tok < vocab), pad 0.
gen_ngcheck:
    ld hl,(gen_sec+3*SEC_NGRAM)
    call nonzero
    ld a,0
    ret z
    ; len >= 4
    ld hl,(gen_sec+3*(SEC_COUNT+1+SEC_NGRAM))
    ld de,4
    or a,a
    sbc hl,de
    jp c,.bad
    ld hl,(gen_sec+3*SEC_NGRAM)
    ld de,0
    ld e,(hl)
    inc hl
    ld d,(hl)                   ; DE = count
    inc hl
    ld a,(hl)
    inc hl
    or a,(hl)                   ; reserved == 0
    jp nz,.bad
    inc hl
    ld (gf_p),hl                ; entry cursor
    ; count <= NGRAM_MAX (4096)
    push de
    ex de,hl
    ld de,NGRAM_MAX+1
    or a,a
    sbc hl,de
    pop de
    jp nc,.bad
    ; sec_len == 4 + 12 * count
    push de
    push de
    pop hl
    add hl,hl
    add hl,de
    add hl,hl
    add hl,hl
    ld de,4
    add hl,de
    ex de,hl
    ld hl,(gen_sec+3*(SEC_COUNT+1+SEC_NGRAM))
    or a,a
    sbc hl,de
    pop de
    jp nz,.bad
    ld (gf_rem),de
    xor a,a
    ld (gf_nh),a                ; 0 = first entry (no prev_key yet)
.entry:
    ld hl,(gf_rem)
    call nonzero
    ld a,0
    ret z
    dec hl
    ld (gf_rem),hl
    ld hl,(gf_p)
    ld de,(hl)                  ; uint24 key
    inc hl
    inc hl
    inc hl
    ; key <= $0FFFFF (arch 1..5, byte 2 < 16) or <= $3FFFFF (arch 6, byte 2 < 64)
    ld (gn_key),de
    ld a,(gen_arch)
    cp a,6
    ld c,16
    jr c,.kmax
    ld c,64
.kmax:
    ld a,(gn_key+2)
    cp a,c
    jr nc,.bad
    ld a,(gf_nh)
    or a,a
    jr z,.first
    ; Strictly ascending: key > prev_key (prev_key < key -> carry set on prev - key)
    push hl
    ld hl,(gn_lo)               ; prev_key
    or a,a
    sbc hl,de
    pop hl
    jr nc,.bad
.first:
    ld a,1
    ld (gf_nh),a
    ld (gn_lo),de               ; prev_key = key
    ; Validate 4 uint16 slots
    ld b,4
.slot:
    ld e,(hl)
    inc hl
    ld d,(hl)
    inc hl
    ld a,d
    or a,e
    jr z,.snext
    ld a,(gen_arch)
    cp a,6
    jr nc,.slot11
    ; 10-bit: boost6 = d >> 2 >= 1, tok = (d & 3):e < gen_vocab
    ld a,d
    and a,$FC
    jr z,.bad
    push hl
    ld a,d
    and a,3
    ld d,a
    jr .slot_tok
.slot11:
    ; 11-bit: boost5 = d >> 3 >= 1, tok = (d & 7):e < gen_vocab
    ld a,d
    and a,$F8
    jr z,.bad
    push hl
    ld a,d
    and a,7
    ld d,a
.slot_tok:
    call gen_u16_de
    ld hl,(gen_vocab)
    or a,a
    sbc hl,de
    pop hl
    jr c,.bad
    jr z,.bad
.snext:
    djnz .slot
    ; byte 11 == 0 (padding)
    ld a,(hl)
    inc hl
    or a,a
    jr nz,.bad
    ld (gf_p),hl
    jp .entry
.bad:
    ld a,6
    ret

end if

; Validate SEC_FACTS (section 16): header, directory bounds, n_kw 1..32,
; text_len 1..120, flags 0, weights 1..3, lowercase printable ASCII text.
gen_fcheck:
    ld hl,(gen_sec+3*SEC_FACTS)
    call nonzero
    ld a,0
    ret z
    ld hl,(gen_sec+3*(SEC_COUNT+1+SEC_FACTS))
    ld de,4
    or a,a
    sbc hl,de
    jp c,.bad
    ld hl,(gen_sec+3*SEC_FACTS)
    ld de,0
    ld e,(hl)
    inc hl
    ld d,(hl)                   ; DE = count
    inc hl
    ld a,(hl)
    inc hl
    or a,(hl)                   ; reserved == 0
    jp nz,.bad
    inc hl
    ld (gf_dir),hl
    ; count <= FACTS_MAX (512)
    push de
    ex de,hl
    ld de,FACTS_MAX+1
    or a,a
    sbc hl,de
    pop de
    jp nc,.bad
    ; dir_end = 4 + 6 * count <= sec_len
    push de
    push de
    pop hl
    add hl,hl                   ; 2*c
    add hl,de                   ; 3*c
    add hl,hl                   ; 6*c
    ld de,4
    add hl,de
    ld (gn_lo),hl               ; gn_lo = dir_end
    ex de,hl
    ld hl,(gen_sec+3*(SEC_COUNT+1+SEC_FACTS))
    or a,a
    sbc hl,de
    pop de
    jp c,.bad
    ld (gf_rem),de
.card:
    ld hl,(gf_rem)
    call nonzero
    ld a,0
    ret z
    dec hl
    ld (gf_rem),hl
    ld hl,(gf_dir)
    ld de,(hl)                  ; offset
    inc hl
    inc hl
    inc hl
    ld a,(hl)                   ; n_kw (1..32)
    inc hl
    or a,a
    jp z,.bad
    cp a,FACTS_MAXKW+1
    jp nc,.bad
    ld (gf_kw),a
    ld a,(hl)                   ; text_len (1..120)
    inc hl
    or a,a
    jp z,.bad
    cp a,FACTS_MAXTXT+1
    jp nc,.bad
    ld (gf_tlen),a
    ld a,(hl)                   ; flags == 0
    inc hl
    or a,a
    jp nz,.bad
    ld (gf_dir),hl
    ; offset >= dir_end
    ld hl,(gn_lo)
    ex de,hl
    ld (gn_key),hl              ; save offset
    or a,a
    sbc hl,de
    jp c,.bad
    ; record_len = 3 * n_kw + text_len; offset + record_len <= sec_len (no wrap)
    ld a,(gf_kw)
    ld c,a
    add a,a
    add a,c                     ; 3 * n_kw (<= 96)
    ld hl,0
    ld l,a
    ld de,0
    ld a,(gf_tlen)
    ld e,a
    add hl,de                   ; record_len (<= 216)
    ld de,(gn_key)
    add hl,de
    jp c,.bad
    ex de,hl
    ld hl,(gen_sec+3*(SEC_COUNT+1+SEC_FACTS))
    or a,a
    sbc hl,de
    jp c,.bad
    ; Check n_kw weights in 1..3
    ld hl,(gen_sec+3*SEC_FACTS)
    ld de,(gn_key)
    add hl,de
    ld a,(gf_kw)
    ld b,a
.wchk:
    inc hl
    inc hl
    ld a,(hl)
    inc hl
    or a,a
    jr z,.bad
    cp a,4
    jr nc,.bad
    djnz .wchk
    ; Check text_len bytes: lowercase printable ASCII (32..126, no A..Z)
    ld a,(gf_tlen)
    ld b,a
.tchk:
    ld a,(hl)
    inc hl
    cp a,32
    jr c,.bad
    cp a,127
    jr nc,.bad
    sub a,'A'
    cp a,26
    jr c,.bad
    djnz .tchk
    jp .card
.bad:
    ld a,6
    ret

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
    jp nz,gen_vbad
    inc hl
    ld a,(hl)
    cp a,b
    jp nz,gen_vbad
    inc hl
    ld a,(hl)
    cp a,e
    jp nz,gen_vbad
    inc hl
    ld a,(hl)
    cp a,d
    jp nz,gen_vbad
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
    ; New group: for arch 1..5, previous group ended with a single character.
    ld c,a
    ld a,(hl)
    or a,a
    jr z,.first
    ld a,(gen_arch)
    cp a,6
    jr nc,.first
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
    ld a,(gen_arch)
    cp a,6
    jr nc,.done6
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
.done6:
    ; Arch 6: count nonzero 5-byte FIRST entries; must equal gv_groups (all others zero).
    ld hl,(gen_sec+3*SEC_FIRST)
    ld b,96
    ld c,0
.nzf:
    ld a,(hl)
    inc hl
    or a,(hl)
    inc hl
    or a,(hl)
    inc hl
    or a,(hl)
    inc hl
    or a,(hl)
    inc hl
    jr z,.nzf_next
    inc c
.nzf_next:
    djnz .nzf
    ld a,(gv_groups)
    cp a,c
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
    dw GEN_H3*13
    db SEC_IXP
    dw GEN_H3*4
    db SEC_HH
    dw GEN_H3*GEN_HG
    db SEC_HHP
    dw GEN_H3*4
    db SEC_OUT
    dw 64*GEN_HG
    db SEC_OUTP
    dw 64*4
    db SEC_LBIAS, $FF, 2
    db SEC_TABLES
    dw 813

if ~ defined SNARK_STANDALONE
; Arch 6 (WordGRU, H=220, E=128, L=2, V<=2048) required sections (17 total).
gen_need6:
    db SEC_VOCAB, $FE, 0
    db SEC_FIRST
    dw 96*5
    db SEC_EMBED, $FF, 26
    db SEC_EMAG, $FF, 1
    db SEC_IX
    dw 660*26
    db SEC_IXP
    dw 660*4
    db SEC_HH
    dw 660*44
    db SEC_HHP
    dw 660*4
    db SEC_OUT
    dw 128*44
    db SEC_OUTP
    dw 128*4
    db SEC_LBIAS, $FF, 2
    db SEC_ATTN
    dw A6_SIZE
    db SEC_TABLES
    dw 813
    db SEC_IX2
    dw 660*44
    db SEC_IX2P
    dw 660*4
    db SEC_HH2
    dw 660*44
    db SEC_HH2P
    dw 660*4
end if

gen_magic: db 'LAIP',3
gen_name: db 'AILANG',0,0

gen_ready: db 0
gen_crsr: db 0
gen_raw: db 0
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
ga_dsh: dl 0,0,0,0,0,0,0,0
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
gen_cand2: dl 0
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
gs_ngcnt: db 0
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
gen_xseen: db 0
gen_ngcnt: dl 0
gen_fcnt: dl 0
gen_lfacts: dl 0
gen_lfcnt: dl 0
gf_bank: dl 0
gen_prev2: dl 0
gen_prev1: dl 0
gn_key: dl 0
gn_lo: dl 0
gn_hi: dl 0
gn_mid: dl 0
gf_p: dl 0
gf_dir: dl 0
gf_rem: dl 0
gf_cptr: dl 0
gf_bptr: dl 0
gf_hash: dl 0
gf_nh: db 0
gf_kw: db 0
gf_tlen: db 0
gf_w: db 0
gf_score: db 0
gf_best: db 0
gf_blen: db 0
gen_emb: db 0
gen_h: db 0
gen_layers: db 0
gen_k: db 0
gen_pidx: db 0
gen_spart: db 0
gen_racc: db 0
gen_rstride: dl 0
gen_wsp: db 0
gen_wlen: db 0
gen_wc0: db 0
ga_hasctx: db 0
gs_tq: db 0
gen_pbuf: rb 9
gen_pcrc: rb 4
gen_pdata: dl 0
gen_psize: dl 0
gen_sbase: dl 0
gen_sblen: dl 0
gen_pbody: dl 0,0,0,0
gen_pblen: dl 0,0,0,0
gen_pvat: dl 0,0,0
gen_pvlen: dl 0,0,0

