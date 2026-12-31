    .section .data,"aw",@progbits
    .global _snark_engine_blob
_snark_engine_blob:
    .incbin "../build/snark_engine.bin"
