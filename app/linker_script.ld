MEMORY
{
    prgm : ORIGIN = LOAD_ADDR, LENGTH = 0x400000
    bss  : ORIGIN = BSSHEAP_LOW, LENGTH = BSSHEAP_HIGH - BSSHEAP_LOW
}

SECTIONS
{
    . = LOAD_ADDR;

    .header :
    {
        KEEP (*(.header))
        PROVIDE_HIDDEN (___icon_optional = .);
        KEEP (*(.header.icon))
    } >prgm

    /* Fixed export table at LOAD_ADDR + 0x40 (matches lwip-ce LibLoad app ABI). */
    PROVIDE(__aice_exports_off = 0x40);
    ASSERT(. <= LOAD_ADDR + __aice_exports_off,
           "Error: libAICE app header exceeds fixed export table offset 0x40")

    .aice_exports LOAD_ADDR + __aice_exports_off :
    {
        KEEP(*(.fn_exports))
    } >prgm

    ASSERT(_fn_exports_table == LOAD_ADDR + __aice_exports_off,
           "Error: libAICE export table is not at LOAD_ADDR + 0x40")

    .init :
    {
        *(.init)
    } >prgm

    .text :
    {
        *(.text.unlikely .text.*_unlikely .text.unlikely.*)
        *(.text.exit .text.exit.*)
        *(.text.startup .text.startup.*)
        *(.text.hot .text.hot.*)
        *(SORT(.text.sorted.*))
        *(.text .stub .text.* .gnu.linkonce.t.*)
        *(.gnu.warning)
    } >prgm

    .rodata :
    {
        *(.rodata .rodata.* .gnu.linkonce.r.*)
    } >prgm

    .init_array :
    {
        PROVIDE_HIDDEN (__init_array_start = .);
        KEEP (*(.preinit_array))
        KEEP (*(SORT_BY_INIT_PRIORITY(.init_array.*)))
        KEEP (*(.init_array))
        PROVIDE_HIDDEN (__init_array_end = .);
    } >prgm

    .fini_array :
    {
        PROVIDE_HIDDEN (__fini_array_start = .);
        KEEP (*(.fini_array))
        PROVIDE_HIDDEN (__fini_array_end = .);
    } >prgm

    .data :
    {
        ___data_vma = .;
        ___data_lma = . + (LOADADDR(.data) - ADDR(.data));
        *(.data .data.* .gnu.linkonce.d.*)
        SORT(CONSTRUCTORS)
        *(.data1)
        ___data_vma_end = .;
    } >bss AT>prgm
    ___data_len = ___data_vma_end - ___data_vma;

    .bss (NOLOAD) :
    {
        ___bss_low = .;
        *(.dynbss)
        *(.bss .bss.* .gnu.linkonce.b.*)
        *(COMMON)
        ___bss_high = .;
    } >bss :NONE
    ___bss_len = ___bss_high - ___bss_low;

    ASSERT(. <= BSSHEAP_HIGH, "Error: BSS exceeds BSSHEAP_HIGH limit")

    ___heap_low = .;
    . = BSSHEAP_HIGH;
    ___heap_high = .;

    /* Cursor RAM (0xE30800, 1020 B zero-wait-state SRAM) hot 2-bit kernel.
     * _hot_q2_load_start uses `. + (LOADADDR - ADDR)` so convbin emits a
     * relocatable Flash pointer that app_tools fixes at install time! */
    OVERLAY 0xE30800 : AT ( LOADADDR(.data) + SIZEOF(.data) )
    {
        .hot_q2.reloc
        {
            _hot_q2_run_start = .;
            _hot_q2_load_start = . + (LOADADDR(.hot_q2.reloc) - ADDR(.hot_q2.reloc));
            KEEP(*(.hot_q2.reloc))
            KEEP(*(.hot_q2.reloc.*))
            _hot_q2_run_end = .;
        }
    }
    _hot_q2_len = SIZEOF(.hot_q2.reloc);
    ASSERT(SIZEOF(.hot_q2.reloc) <= 1020,
           "Error: .hot_q2.reloc exceeds 1020-byte cursorImage SRAM")

    .debug_info 0 : { KEEP(*(.debug_info .debug_info.*)) }
    .debug_abbrev 0 : { KEEP(*(.debug_abbrev .debug_abbrev.*)) }
    .debug_line 0 : { KEEP(*(.debug_line .debug_line.*)) }
    .debug_str 0 : { KEEP(*(.debug_str .debug_str.*)) }
    .eh_frame 0 : { KEEP(*(.eh_frame)) }

    /DISCARD/ :
    {
        *(.runprgm.reloc)
        *(.comment)
        *(.note*)
    }
}
