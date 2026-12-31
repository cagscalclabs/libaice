	.assume adl=1
	.section .rodata.model_blob,"a",@progbits
	.global _model_blob
	.global _model_blob_end
_model_blob:
	.incbin "data/model_blob.bin"
_model_blob_end:
