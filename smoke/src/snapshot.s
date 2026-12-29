    .assume ADL = 1
    .section .text
    .global _snapshot
_snapshot:
    ld (_saved_sp), sp
    ld (_saved_ix), ix
    ret
