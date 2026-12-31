; Public API (API.md). MINIMAL runs the built-in engine (session.inc and
; libaice.asm), NORMAL the generative engine (gen.inc) on caller RAM.
; Directions are model input only.

AI_ERR_MODE      := 9
AI_ERR_CANCELLED := 11
AI_ERR_BUSY      := 12
ST_DIRS  := 0
ST_INPUT := 1
ST_REPLY := 2
ST_DONE  := 3

; ai_options_t: size, mode, context, context_size, pack, reasoning, seed
OPT_MODE := 1
OPT_CTX  := 2
OPT_SIZE := 5
OPT_PACK := 8
OPT_LVL  := 11
OPT_SEED := 12
; ai_progress_t
PG_STATUS := 1
PG_IN     := 2
PG_INTOT  := 5
PG_OUT    := 8
PG_BYTES  := 11
PG_TEXT   := 14
PG_LEN    := 17
PG_SIZE   := 18

; Any call from inside a progress callback.
macro api_guard
    ld a,(api_busy)
    or a,a
    ld a,AI_ERR_BUSY
    ret nz
end macro

; uint8_t ai_Init(const ai_options_t *options)
ai_Init:
    api_guard
    push ix
    ld ix,0
    add ix,sp
    call api_shut
    ld hl,api_opt
    ld b,15
.clear:
    ld (hl),0
    inc hl
    djnz .clear
    ld hl,(ix+6)
    call nonzero
    jr z,.got
    ld a,(hl)
    cp a,OPT_SEED
    ld a,2
    jp c,.done
    ld a,(hl)
    ld bc,OPT_SEED
    cp a,OPT_SEED+3
    jr c,.copy
    ld c,OPT_SEED+3
.copy:
    ld de,api_opt
    ldir
.got:
    ld a,(api_opt+OPT_MODE)
    or a,a
    ld a,AI_ERR_MODE
    jp nz,.done
    ; Optional pack, 1..8 characters: an old-engine pack for MINIMAL, a
    ; subject pack for NORMAL. Checked when opened.
    ld hl,(api_opt+OPT_PACK)
    call nonzero
    jr z,.nopack
    ld de,api_pack
    ld b,9
.name:
    ld a,(hl)
    ld (de),a
    or a,a
    jr z,.nopack
    inc hl
    inc de
    djnz .name
    ld a,6
    jp .failed
.nopack:
    ld a,(api_opt+OPT_LVL)
    or a,a
    jr z,.minimal
    dec a
    ld a,AI_ERR_MODE
    jp nz,.failed
    ; NORMAL: caller RAM.
    ld hl,(api_opt+OPT_CTX)
    call nonzero
    ld a,4
    jr z,.done
    ld hl,(api_opt+OPT_SEED)
    call nonzero
    jr nz,.seeded
    ld a,r
    ld l,a
    ld a,($F30000)              ; RTC seconds
    ld h,a
.seeded:
    push hl
    ld hl,(api_opt+OPT_SIZE)
    push hl
    ld hl,(api_opt+OPT_CTX)
    push hl
    call ai_GenStart
    pop hl
    pop hl
    pop hl
    ld c,1
    jr .started
.minimal:
if defined SNARK_STANDALONE
    ld a,AI_ERR_MODE
    jp .failed
else
    ld hl,(api_opt+OPT_CTX)
    call nonzero
    jr nz,.ext
    call old_Init
    jr .ran
.ext:
    ld de,(api_opt+OPT_SIZE)
    push de
    push hl
    call old_InitEx
    pop hl
    pop hl
.ran:
    ld c,0
end if
.started:
    or a,a
    jr nz,.failed
    ld a,c
    ld (api_level),a
    xor a,a
.done:
    ld sp,ix
    pop ix
    ret
.failed:
    push af
    call api_shut
    pop af
    jr .done

api_shut:
if ~ defined SNARK_STANDALONE
    call old_End
end if
    xor a,a
    ld (gen_ready),a
    ld (api_dirs),a
    ld (api_dpend),a
    ld hl,api_pack
    ld b,9
.clear:
    ld (hl),a
    inc hl
    djnz .clear
    dec a
    ld (api_level),a
    ret

; uint8_t ai_Close(void)
ai_Close:
    api_guard
if ~ defined SNARK_STANDALONE
    call old_Close
end if
    call api_shut
    ld hl,0
    ld (gen_vat),hl
    ld (gen_xvat),hl
    ld (gen_pvat),hl
    ld (gen_pvat+3),hl
    ld (gen_pvat+6),hl
    xor a,a
    ret

; uint8_t ai_Forget(void): new conversation, same options and directions.
ai_Forget:
    api_guard
    ld a,(api_level)
    inc a
    ld a,3
    ret z
if ~ defined SNARK_STANDALONE
    ld a,(api_level)
    or a,a
    jp z,old_Forget
end if
    call gen_forget
    ld a,(api_dirs)             ; the directions again, before the next request
    ld (api_dpend),a
    xor a,a
    ret

; uint8_t ai_SetDirections(const char *directions): NULL restores the pack's.
; Printable ASCII, at most 160 characters. Stored with the session and its
; saves; the language model does not read them until it is trained to.
ai_SetDirections:
    api_guard
    ld a,(api_level)
    inc a
    ld a,3
    ret z
    pop de
    pop hl
    push hl
    push de
    call nonzero
    jr nz,.text
    xor a,a
    ld (api_dirs),a
    ld (api_dpend),a
    ret
.text:
    push hl
    ld bc,0
.scan:
    ld a,(hl)
    or a,a
    jr z,.ok
    cp a,32
    jr c,.bad
    cp a,127
    jr nc,.bad
    inc hl
    inc c
    ld a,c
    cp a,161
    jr c,.scan
.bad:
    pop hl
    ld a,2
    ret
.ok:
    pop hl
    ld a,c
    ld de,api_dirs
    ld (de),a
    ld (api_dpend),a            ; NORMAL feeds them before the next request
    inc de
    or a,a
    ret z
    ldir
    xor a,a
    ret

; uint8_t ai_Request(const char *input, char *output, size_t output_size,
;                    ai_callback_t callback, void *user)
ai_Request:
    api_guard
    push ix
    ld ix,0
    add ix,sp
    ld (api_iy),iy
    ld a,(api_level)
    inc a
    ld a,3
    jp z,.done
    ld hl,(ix+15)
    ld (api_cb),hl
    ld hl,(ix+18)
    ld (api_user),hl
    ld hl,api_prog
    ld (hl),PG_SIZE
    inc hl
    ld b,PG_SIZE-1
.clear:
    ld (hl),0
    inc hl
    djnz .clear
    xor a,a
    ld (api_res),a
if ~ defined SNARK_STANDALONE
    ld a,(api_level)
    or a,a
    jr nz,.gen
    ; MINIMAL: the whole reply arrives at once.
    ld a,(api_pack)
    or a,a
    jr z,.plain
    ld hl,api_pack
    push hl
    ld hl,(ix+12)
    push hl
    ld hl,(ix+9)
    push hl
    ld hl,(ix+6)
    push hl
    call old_PromptEx
    pop hl
    pop hl
    pop hl
    pop hl
    jr .minimal
.plain:
    ld hl,(ix+12)
    push hl
    ld hl,(ix+9)
    push hl
    ld hl,(ix+6)
    push hl
    call old_Prompt
    pop hl
    pop hl
    pop hl
.minimal:
    or a,a
    jp nz,.done
    ld hl,(ix+9)
    ld (api_prog+PG_TEXT),hl
    ld bc,0
.len:
    ld a,(hl)
    or a,a
    jr z,.measured
    inc hl
    inc c
    jr .len
.measured:
    ld a,c
    ld (api_prog+PG_LEN),a
    ld (api_prog+PG_BYTES),bc
    ld a,ST_REPLY
    call api_report
    or a,a
    jr z,.finish
    ld a,AI_ERR_CANCELLED
    ld (api_res),a
    jr .finish
end if
.gen:
    ; Directions not yet fed: <user> directions <bot> <end> first.
    ld a,(api_dpend)
    or a,a
    jr z,.input
    ld a,ST_DIRS
    ld (api_inst),a
    ld hl,3                     ; raw numbers, no reply
    push hl
    ld hl,(ix+12)
    push hl
    ld hl,(ix+9)
    push hl
    ld hl,api_dirs+1
    push hl
    call ai_GenReply
    pop hl
    pop hl
    pop hl
    pop hl
    ld hl,0
    ld (api_prog+PG_IN),hl
    ld (api_prog+PG_OUT),hl
    ld (api_prog+PG_BYTES),hl
    ld (api_dpend),a            ; A = 0 when fed
    or a,a
    jr nz,.done
    ld a,(api_res)
    or a,a
    jr nz,.done
.input:
    ld a,ST_INPUT
    ld (api_inst),a
    ld hl,1                     ; numbers reach the model as written
    push hl
    ld hl,(ix+12)
    push hl
    ld hl,(ix+9)
    push hl
    ld hl,(ix+6)
    push hl
    call ai_GenReply
    pop hl
    pop hl
    pop hl
    pop hl
    or a,a
    jr nz,.done
.finish:
    ld a,(api_res)
    or a,a
    jr nz,.done
    ld (api_prog+PG_LEN),a
    ld a,ST_DONE
    call api_report
    xor a,a
.done:
    ld hl,0
    ld (api_cb),hl
    ld sp,ix
    pop ix
    ret

; A = status. Calls the client's callback, if any, with the caller's IY.
; A = its answer (0 continue). Clobbers everything but IX.
api_report:
    ld (api_prog+PG_STATUS),a
    ld hl,(api_cb)
    call nonzero
    ld a,0
    ret z
    ld a,1
    ld (api_busy),a
    push iy
    ld iy,(api_iy)
    ; Restore PL111 hardware cursor state before invoking callback.
    ld a,(api_level)
    dec a
    call z,gen_unhot
    ld hl,(api_cb)
    ld de,(api_user)
    push de
    ld de,api_prog
    push de
    call .jump
    pop de
    pop de
    pop iy
    push af
    xor a,a
    ld (api_busy),a
    ; The callback may have used the cursor RAM: put the hot code back
    ; unless this was the final ST_DONE callback after ai_GenReply.
    ld a,(api_prog+PG_STATUS)
    cp a,ST_DONE
    jr z,.nohot
    ld a,(api_level)
    dec a
    call z,gen_hot
.nohot:
    pop af
    ret
.jump:
    jp (hl)

; Generative engine hooks, called from ai_GenReply with its frame in IX.
; An input token was read: count it and report.
api_in:
    ld hl,(api_prog+PG_IN)
    inc hl
    ld (api_prog+PG_IN),hl
    ld a,(api_inst)
    jr api_report

; A reply token was read. Bytes before the latest piece are settled (the
; next character decides a lone "i"), so they are capitalized and reported.
api_piece:
    ld hl,(api_prog+PG_OUT)
    inc hl
    ld (api_prog+PG_OUT),hl
    ld hl,(ix+9)
    ld de,(gen_tlen)
    add hl,de
    ld (hl),0
    ld hl,(api_prev)
    ld de,(gen_tlen)
    or a,a
    sbc hl,de
    jr z,.caps
    ; prev < tlen: see one character past prev while capitalizing
    ld hl,(ix+9)
    ld de,(api_prev)
    add hl,de
    ld a,(hl)
    ld (api_c0),a
    inc hl
    ld a,(hl)
    ld (api_c1),a
    ld (hl),0
    ld hl,(ix+9)
    call gen_caps
    ld hl,(ix+9)
    ld de,(api_prev)
    add hl,de
    ld a,(api_c0)
    ld (hl),a
    inc hl
    ld a,(api_c1)
    ld (hl),a
    jr api_send
.caps:
    ld hl,(ix+9)
    call gen_caps
; Report [api_rep, api_prev) of the output, NUL-terminated at api_prev.
api_send:
    ld hl,(api_prev)
    ld de,(api_rep)
    or a,a
    sbc hl,de
    ld a,0
    ret z
    ld a,l
    ld (api_prog+PG_LEN),a
    ld hl,(ix+9)
    add hl,de
    ld (api_prog+PG_TEXT),hl
    ld hl,(api_prev)
    ld (api_rep),hl
    ld (api_prog+PG_BYTES),hl
    ld de,(ix+9)
    add hl,de
    ld a,(hl)
    ld (api_c0),a
    ld (hl),0
    push hl
    ld a,ST_REPLY
    call api_report
    pop hl
    ld b,a
    ld a,(api_c0)
    ld (hl),a
    ld a,b
    ret

; End of reply: the rest is final.
api_last:
    ld hl,(gen_tlen)
    ld (api_prev),hl
    ld a,(api_res)
    or a,a
    ret nz
    jr api_send

api_level: db 255
api_busy: db 0
api_dpend: db 0                  ; directions stored but not yet fed (NORMAL)
api_inst: db 0                   ; status for input tokens: ST_DIRS or ST_INPUT
api_res: db 0
api_c0: db 0
api_c1: db 0
api_pack: db 0,0,0,0,0,0,0,0,0
api_dirs: rb 161                 ; length, then text
api_opt: rb 15
api_cb: dl 0
api_user: dl 0
api_iy: dl 0
api_rep: dl 0
api_prev: dl 0
api_prog: rb PG_SIZE

; ------------------------------------------------------------ saved sessions
; LAIC v1: 'LAIC', 1, level, mode, directions (length + text), then
;   MINIMAL: pack name[9], session, hints, ring size, used, cursor offset
;            (int24 each), ring bytes
;   NORMAL:  AILANG body CRC[4], hidden state[192], RNG[3], memory count,
;            memory entries (34 bytes each)
; and the CRC-32 of everything before it. A save holds no permissions. It
; is left in RAM: archiving can start a garbage-collect prompt, so that is
; the caller's choice (ti_SetArchiveStatus).

if ~ defined SNARK_STANDALONE
; uint8_t ai_SaveContext(const char *name)
ai_SaveContext:
    api_guard
    call api_begin
    jp nz,api_end
    ; An existing AppVar of that name, or of the temporary name, must
    ; already be a save (LAIC magic and version); anything else is refused.
    ld hl,(ix+6)
    call api_marked
    ld (api_old),a
    cp a,2
    jp z,api_storage
    ld hl,api_tmp
    call api_marked
    cp a,2
    jp z,api_storage
.fresh:
    ld hl,api_tmp
    ld de,api_wmode
    call api_open
    or a,a
    jp z,api_storage
    ld a,(api_level)
    ld (api_hdr+5),a
    ld a,(api_dpend)            ; mode byte: CHAT, bit 7 = directions not yet fed
    or a,a
    jr z,.mode
    ld a,$80
.mode:
    ld (api_hdr+6),a
    ld hl,api_hdr
    ld bc,7
    call api_wr
    ld hl,api_dirs
    ld bc,0
    ld c,(hl)
    inc bc
    call api_wr
    ld a,(api_level)
    or a,a
    jr nz,.gen
    ld hl,api_pack
    ld bc,9
    call api_wr
    ld hl,session
    ld bc,2
    call api_wr
    ld hl,(ring_end)
    ld de,(ring_start)
    or a,a
    sbc hl,de
    ld (api_buf),hl
    push hl
    ld hl,(used_bytes)
    ld (api_buf+3),hl
    ld hl,(cursor)
    or a,a
    sbc hl,de
    ld (api_buf+6),hl
    ld hl,api_buf
    ld bc,9
    call api_wr
    pop bc
    ld hl,(ring_start)
    call api_wr
    jr .sum
.gen:
    call gen_packcrc
    jp nz,.failed
    ld hl,api_buf
    ld bc,4
    call api_wr
    ld hl,(gen_base)
    ld de,T_H
    add hl,de
    call api_hsize
    call api_wr
    ld hl,gen_rng
    ld bc,3
    call api_wr
    ld hl,gen_mlen
    ld bc,1
    call api_wr
    call api_memsize
    ld hl,(gen_base)
    ld de,T_MEM
    add hl,de
    call api_wr
.sum:
    ld a,(api_bad)
    or a,a
    jp nz,.failed
    ; CRC of the file so far, appended.
    ld hl,(api_h)
    push hl
    call ti_Rewind
    pop hl
    call api_view
    call api_crc
    ld hl,(api_h)
    push hl
    ld hl,2                     ; SEEK_END
    push hl
    ld hl,0
    push hl
    call ti_Seek
    pop hl
    pop hl
    pop hl
    ld hl,api_buf
    ld bc,4
    call api_wr
    ld a,(api_bad)
    or a,a
    jr nz,.failed
    call api_close
    ; Replace the old save only now.
    ld a,(api_old)
    or a,a
    jr z,.rename
    ld hl,(ix+6)
    push hl
    call ti_Delete
    pop hl
.rename:
    ld hl,(ix+6)
    push hl
    ld hl,api_tmp
    push hl
    call ti_Rename
    pop hl
    pop hl
    or a,a
    jp nz,api_storage
    xor a,a
    jp api_end
.failed:
    call api_close
    ld hl,api_tmp
    push hl
    call ti_Delete
    pop hl
    jp api_storage

; uint8_t ai_LoadContext(const char *name): into the open session, same
; level, packs and buffer size. Checked completely before anything changes.
ai_LoadContext:
    api_guard
    call api_begin
    jp nz,api_end
    ld hl,(ix+6)
    call api_openr
    or a,a
    jp z,api_storage
    call api_view
    ld (api_lp),hl
    ld (api_ls),bc
    ; size >= 12, CRC, header
    push bc
    pop hl
    ld de,12
    or a,a
    sbc hl,de
    jp c,.bad
    ld hl,(api_lp)
    ld bc,(api_ls)
    dec bc
    dec bc
    dec bc
    dec bc
    call api_crc
    ld de,api_buf
    ld b,4
.crc:
    ld a,(de)
    cp a,(hl)
    jp nz,.bad
    inc hl
    inc de
    djnz .crc
    ld a,(api_level)
    ld (api_hdr+5),a
    ld hl,(api_lp)
    ld de,api_hdr
    ld b,6
.head:
    ld a,(de)
    cp a,(hl)
    jp nz,.bad
    inc hl
    inc de
    djnz .head
    ld a,(hl)                   ; mode: CHAT, bit 7 = directions pending
    inc hl
    ld (api_mode),a
    and a,$7F
    jp nz,.bad
    ; directions: length <= 160, printable
    ld a,(hl)
    cp a,161
    jp nc,.bad
    ld (api_dlen),hl
    ld b,a
    inc hl
    or a,a
    jr z,.dirs
.print:
    ld a,(hl)
    cp a,32
    jp c,.bad
    cp a,127
    jp nc,.bad
    inc hl
    djnz .print
.dirs:
    ld (api_lq),hl
    ld a,(api_level)
    or a,a
    jp nz,.gen
    ; MINIMAL: same pack and ring size, sane counters.
    ld de,api_pack
    ld b,9
.pack:
    ld a,(de)
    cp a,(hl)
    jp nz,.bad
    inc hl
    inc de
    djnz .pack
    ld a,(hl)
    cp a,17
    jp nc,.bad
    inc hl
    ld a,(hl)
    cp a,3
    jp nc,.bad
    inc hl
    push hl
    pop iy
    ld hl,(ring_end)
    ld de,(ring_start)
    or a,a
    sbc hl,de
    ld de,(iy+0)
    or a,a
    sbc hl,de
    jp nz,.bad
    ex de,hl                    ; HL = ring size
    ld de,(iy+3)
    bit 0,e
    jp nz,.bad
    or a,a
    sbc hl,de
    jp c,.bad
    add hl,de
    ld de,(iy+6)
    bit 0,e
    jp nz,.bad
    or a,a
    sbc hl,de
    jp c,.bad
    jp z,.bad
    add hl,de
    ; total = ring bytes + 9 + (position after directions + 11 - start) + 4
    lea de,iy+9
    add hl,de
    ld de,(api_lp)
    or a,a
    sbc hl,de
    ld de,4
    add hl,de
    ld de,(api_ls)
    or a,a
    sbc hl,de
    jp nz,.bad
    ; apply
    ld hl,(api_lq)
    ld de,9
    add hl,de
    ld de,session
    ldi
    ldi
    ld hl,(iy+3)
    ld (used_bytes),hl
    ld hl,(iy+6)
    ld de,(ring_start)
    add hl,de
    ld (cursor),hl
    ld bc,(iy+0)
    lea hl,iy+9
    ldir
    jp .apply
.gen:
    push hl
    call gen_packcrc
    pop hl
    jp nz,.bad
    ld de,api_buf
    ld b,4
.lang:
    ld a,(de)
    cp a,(hl)
    jp nz,.bad
    inc hl
    inc de
    djnz .lang
    ld (api_lq),hl              ; hidden state
    call api_hsize
    add hl,bc
    push hl
    pop iy                      ; RNG, count, memory
    ld a,(iy+3)                 ; memory count <= 128
    cp a,GEN_MEM+1
    jp nc,.bad
    ld (api_n),a
    ; total = 4 + h_bytes + 4 + 34 n + (position - start) + 4
    ld hl,0
    ld l,a
    ld h,GEN_ENT
    mlt hl
    lea de,iy+4
    add hl,de
    ld de,(api_lp)
    or a,a
    sbc hl,de
    ld de,4
    add hl,de
    ld de,(api_ls)
    or a,a
    sbc hl,de
    jp nz,.bad
    ; every remembered token inside the vocabulary (arch 5: bit 15 is COPY_FLAG)
    lea hl,iy+4
    ld a,(api_n)
    or a,a
    jr z,.tokens
    ld b,a
.token:
    push hl
    ld de,0
    ld e,(hl)
    inc hl
    ld d,(hl)
    ld a,(gen_arch)
    cp a,5
    jr nz,.tchk
    res 7,d
.tchk:
    ld hl,(gen_vocab)
    or a,a
    sbc hl,de
    pop hl
    jp c,.bad
    jp z,.bad
    ld de,GEN_ENT
    add hl,de
    djnz .token
.tokens:
    ; apply
    ld hl,(gen_base)
    ld de,T_H
    add hl,de
    ex de,hl
    ld hl,(api_lq)
    call api_hsize
    ldir
    ld de,gen_rng
    ld bc,3
    ldir
    ld a,(hl)
    ld (gen_mlen),a
    inc hl
    push hl
    call api_memsize
    pop hl
    ld a,b
    or a,c
    jr z,.empty
    ld de,(gen_base)
    push hl
    ld hl,T_MEM
    add hl,de
    ex de,hl
    pop hl
    ldir
.empty:
    ld hl,(gen_rng)
    call nonzero
    jr nz,.seeded
    inc hl
    ld (gen_rng),hl
.seeded:
    xor a,a
    ld (gen_pend),a
    ld (gen_ghok),a
    ld a,(gen_arch)
    cp a,6
    call z,gen_hs_sync
    call gen_ksums
.apply:
    ld hl,(api_dlen)
    ld de,api_dirs
    ld bc,0
    ld c,(hl)
    inc bc
    ldir
    ld a,(api_mode)
    and a,$80
    ld (api_dpend),a
    ld iy,(ix-3)
    call api_close
    xor a,a
    jp api_end
.bad:
    ld iy,(ix-3)
    call api_close
    jp api_storage

; Frame, open session and a valid name (1..8 of [A-Za-z0-9], letter first).
; Returns NZ with A = error, else Z. The caller's frame stays on the stack.
api_begin:
    pop de
    push ix
    ld ix,0
    add ix,sp
    push iy
    push de
    xor a,a
    ld (api_bad),a
    ld (api_h),a
    ld a,(api_level)
    inc a
    ld a,3
    jr z,.no
    ld hl,(ix+6)
    call nonzero
    jr z,.arg
    ld b,9
    ld c,0
.char:
    ld a,(hl)
    or a,a
    jr z,.end
    inc hl
    inc c
    ld e,a
    sub a,'0'
    cp a,10
    jr nc,.letter
    ld a,c
    dec a
    jr z,.arg                   ; digit first
    jr .next
.letter:
    ld a,e
    or a,$20
    sub a,'a'
    cp a,26
    jr nc,.arg
.next:
    djnz .char
.arg:
    ld a,2
.no:
    or a,a
    ret
.end:
    ld a,c
    or a,a
    jr z,.arg
    xor a,a
    ret

api_storage:
    ld a,7
api_end:
    ld iy,(ix-3)
    ld sp,ix
    pop ix
    ret

; HL = AppVar name -> A = 0 if there is none, 1 if it is a save (starts
; with 'LAIC' and version 1), 2 if it is anything else. Leaves it closed.
api_marked:
    call api_openr
    or a,a
    ret z
    call api_view
    ld a,b
    or a,a
    jr nz,.long
    ld a,c
    cp a,5
    jr c,.other
.long:
    ld de,api_hdr
    ld b,5
.magic:
    ld a,(de)
    cp a,(hl)
    jr nz,.other
    inc hl
    inc de
    djnz .magic
    call api_close
    ld a,1
    ret
.other:
    call api_close
    ld a,2
    ret

; HL = name -> A = handle opened read-only, 0 if missing.
api_openr:
    ld de,read_mode
api_open:
    push de
    push hl
    call ti_Open
    pop hl
    pop hl
    ld (api_h),a
    ret

api_close:
    ld a,(api_h)
    or a,a
    ret z
    ld hl,(api_h)
    push hl
    call ti_Close
    pop hl
    xor a,a
    ld (api_h),a
    ret

; HL = data pointer, BC = size of the open variable.
api_view:
    ld hl,(api_h)
    push hl
    call ti_GetSize
    ld (api_buf),hl
    call ti_GetDataPtr
    pop de
    ld bc,0
    ld a,(api_buf)
    ld c,a
    ld a,(api_buf+1)
    ld b,a
    ret

; Append BC bytes at HL (none if 0); a short write sets api_bad.
api_wr:
    ld a,b
    or a,c
    ret z
    ld de,(api_h)
    push de
    ld de,1
    push de
    push bc
    push hl
    call ti_Write
    pop de
    pop de
    pop de
    pop de
    dec hl
    call nonzero
    ret z
    ld (api_bad),a
    ret

; CRC-32 of BC (>= 1) bytes at HL into api_buf; HL ends past them.
api_crc:
    push iy
    push bc
    pop iy
    call gen_crc32
    pop iy
    ld a,c
    ld (api_buf),a
    ld a,b
    ld (api_buf+1),a
    ld a,e
    ld (api_buf+2),a
    ld a,d
    ld (api_buf+3),a
    ret

; BC = hidden state byte size (192 for arch 1..5, 440 for arch 6). Preserves HL, DE.
api_hsize:
    ld a,(gen_arch)
    cp a,6
    ld bc,GEN_H
    ret nz
    ld bc,2*GEN_H6
    ret

; BC = memory count * 34
api_memsize:
    ld a,(gen_mlen)
    ld hl,0
    ld l,a
    ld h,GEN_ENT
    mlt hl
    push hl
    pop bc
    ret

api_hdr: db 'LAIC',1,0,0
api_tmp: db 'LAICTMP',0
api_wmode: db 'w',0
api_old: db 0
api_bad: db 0
api_n: db 0
api_mode: db 0
api_h: dl 0
api_lp: dl 0
api_ls: dl 0
api_lq: dl 0
api_dlen: dl 0
end if
api_buf := CURSOR_RAM+HOT_LIMIT    ; 9 bytes of per-call scratch
