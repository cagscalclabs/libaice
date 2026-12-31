	.assume adl=1

	.section .fn_exports,"aR",@progbits
	.global _fn_exports_table
_fn_exports_table:
	db 'A','I','C','E','T','B'
	d24 7
	d24 _exp_ai_Init
	d24 _exp_ai_SetDirections
	d24 _exp_ai_Request
	d24 _exp_ai_Forget
	d24 _exp_ai_Close
	d24 _exp_ai_SaveContext
	d24 _exp_ai_LoadContext

	.section .text,"ax",@progbits
	.extern _c_ai_Init
	.extern _c_ai_SetDirections
	.extern _c_ai_Request
	.extern _c_ai_Forget
	.extern _c_ai_Close
	.extern _c_ai_SaveContext
	.extern _c_ai_LoadContext

_exp_ai_Init:
	push iy
	ld iy, 0
	add iy, sp
	ld de, (iy + 6)
	push de
	push hl
	call _c_ai_Init
	pop bc
	pop bc
	pop iy
	ret

_exp_ai_SetDirections:
	push iy
	ld iy, 0
	add iy, sp
	ld de, (iy + 6)
	push de
	push hl
	call _c_ai_SetDirections
	pop bc
	pop bc
	pop iy
	ret

_exp_ai_Request:
	push iy
	ld iy, 0
	add iy, sp
	ld de, (iy + 18)
	push de
	ld de, (iy + 15)
	push de
	ld de, (iy + 12)
	push de
	ld de, (iy + 9)
	push de
	ld de, (iy + 6)
	push de
	push hl
	call _c_ai_Request
	ld iy, 18
	add iy, sp
	ld sp, iy
	pop iy
	ret

_exp_ai_Forget:
	push hl
	call _c_ai_Forget
	pop bc
	ret

_exp_ai_Close:
	push hl
	call _c_ai_Close
	pop bc
	ret

_exp_ai_SaveContext:
	push iy
	ld iy, 0
	add iy, sp
	ld de, (iy + 6)
	push de
	push hl
	call _c_ai_SaveContext
	pop bc
	pop bc
	pop iy
	ret

_exp_ai_LoadContext:
	push iy
	ld iy, 0
	add iy, sp
	ld de, (iy + 6)
	push de
	push hl
	call _c_ai_LoadContext
	pop bc
	pop bc
	pop iy
	ret
