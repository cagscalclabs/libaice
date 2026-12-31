; Tiny LibLoad jump-table stub for the libAICE CE Flash App (~260 bytes).
;
; ai_Init locates the installed "libAICE" Flash App via ti.FindAppStart,
; validates the "AICETB" export table at fixed offset +0x40, patches the 7
; jump slots below, and tail-calls into the Flash App with HL = &_aice_host.

include 'library.inc'
include 'include_library.inc'

library LIBAICE, 1

include_library 'fileioc.lib'

	assume adl = 1

	export ai_Init
	export ai_SetDirections
	export ai_Request
	export ai_Forget
	export ai_Close
	export ai_SaveContext
	export ai_LoadContext

_aice_app_name:
	db "libAICE", 0

; 24-byte host interface block in stub RAM (passed in HL to every app export).
_aice_host:
	dl 0			; state pointer (owned by app c_ai_Init/c_ai_Close)
	dl ti_Open
	dl ti_Close
	dl ti_Read
	dl ti_Write
	dl ti_GetSize
	dl ti_Delete
	dl ti_SetArchiveStatus

ai_Init:
	push iy
	ld iy, ti.flags
	ld hl, _aice_app_name
	call ti.FindAppStart
	pop iy
	jr nc, .app_found
	ld a, 8			; AI_ERR_NO_LANGUAGE (libAICE app not installed)
	ret

.app_found:
	; Linked-image base = app_base + *(app_base + $112) + $100
	push hl
	ld de, $112
	add hl, de
	ld hl, (hl)
	ld de, $100
	add hl, de
	pop de
	add hl, de
	ld de, $40
	add hl, de

	; Verify "AICETB" magic at +0x40
	ld a, (hl)
	cp a, 'A'
	jr nz, .bad_app
	inc hl
	ld a, (hl)
	cp a, 'I'
	jr nz, .bad_app
	inc hl
	ld a, (hl)
	cp a, 'C'
	jr nz, .bad_app
	inc hl
	ld a, (hl)
	cp a, 'E'
	jr nz, .bad_app
	inc hl
	ld a, (hl)
	cp a, 'T'
	jr nz, .bad_app
	inc hl
	ld a, (hl)
	cp a, 'B'
	jr nz, .bad_app
	inc hl

	; Verify export count >= 7
	ld bc, (hl)
	inc hl
	inc hl
	inc hl
	push hl
	ld hl, 7
	or a, a
	sbc hl, bc
	pop hl
	jr z, .count_ok
	jr nc, .bad_app

.count_ok:
	push ix
	ld ix, _aice_jp_table + 1
	ld b, 7
.patch_loop:
	ld de, (hl)
	ld (ix + 0), de
	inc hl
	inc hl
	inc hl
	lea ix, ix + 4
	djnz .patch_loop
	pop ix

	ld hl, _aice_host
	jp _jp_ai_Init

.bad_app:
	ld a, 5			; AI_ERR_MODEL
	ret

ai_SetDirections:
	ld hl, _aice_host
	jr _jp_ai_SetDirections

ai_Request:
	ld hl, _aice_host
	jr _jp_ai_Request

ai_Forget:
	ld hl, _aice_host
	jr _jp_ai_Forget

ai_Close:
	ld hl, _aice_host
	jr _jp_ai_Close

ai_SaveContext:
	ld hl, _aice_host
	jr _jp_ai_SaveContext

ai_LoadContext:
	ld hl, _aice_host
	jr _jp_ai_LoadContext

_aice_jp_table:
_jp_ai_Init:
	jp __aice_unset
_jp_ai_SetDirections:
	jp __aice_unset
_jp_ai_Request:
	jp __aice_unset
_jp_ai_Forget:
	jp __aice_unset
_jp_ai_Close:
	jp __aice_unset
_jp_ai_SaveContext:
	jp __aice_unset
_jp_ai_LoadContext:
	jp __aice_unset

__aice_unset:
	ld a, 3			; AI_ERR_NOT_INITIALIZED
	ret
