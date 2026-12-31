; Standalone relocatable Snark engine + embedded AILANG_SINGLE.bin model.
; Assembled into a raw binary blob embedded directly in AICHAT.8xp (zero
; AppVars, zero LibLoad, zero fileioc).
;
; Header layout (offset 0 = snark.base):
;   +0  dl  reloc_table_offset  (uint24 offset from snark.base)
;   +3  dw  reloc_count         (uint16 number of uint16 offsets at reloc_table)
;   +5  jp  ai_Init             (4 bytes)
;   +9  jp  ai_Request          (4 bytes)
;   +13 jp  ai_Forget           (4 bytes)
;   +17 jp  ai_Close            (4 bytes)
;   +21 jp  ai_SetDirections    (4 bytes)

include 'ez80.inc'
include 'ti84pceg.inc'

CURSOR_RAM       := $E30800
HOT_LIMIT        := 1015
SNARK_STANDALONE := 1
SNARK_H128       := 1
EMBED_MODEL      := 1

element snark.base
virtual
    snark.relocs.area::
end virtual

org snark.base

macro @ez80.word @size*, @value*
    local value, address
    value = @value
    address = $
    if value relativeto snark.base
        assert @size = 3
        assert (address - snark.base) < 65536
        virtual snark.relocs.area
            dw address - snark.base
        end virtual
        @ez80.word @size, value - snark.base
    else
        @ez80.word @size, value
    end if
end macro

; Header
    dl snark_relocs - snark.base
    dw snark_reloc_count
    jp ai_Init
    jp ai_Request
    jp ai_Forget
    jp ai_Close
    jp ai_SetDirections

include 'api.inc'
include 'gen.inc'
include 'math.inc'

; Z if all 24 bits of HL are zero. Preserve HL, DE and BC.
nonzero:
    push de
    ld de,0
    or a,a
    sbc hl,de
    pop de
    ret

; Advance HL past ASCII digits.
digits:
    ld a,(hl)
    sub '0'
    cp 10
    ret nc
    inc hl
    jr digits

; Embedded AILANG_SINGLE.bin language pack (read-only data, no relocations).
snark_model_bin:
    file '../host/lm/snark/AILANG_SINGLE.bin'
snark_model_end:
snark_model_size := snark_model_end - snark_model_bin

postpone
    virtual snark.relocs.area
        snark_reloc_count := ($ - $$) / 2
        load snark_relocs_bytes: $ - $$ from $$
    end virtual
    snark_relocs:
        db snark_relocs_bytes
end postpone
