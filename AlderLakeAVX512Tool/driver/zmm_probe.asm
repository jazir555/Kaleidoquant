; ProbeZmm -- executes exactly one 512-bit datapath operation.
;   in  (RCX): 64 bytes (16 x u32)
;   out (RDX): 64 bytes, receives in[i] + in[i] per dword lane
; Called only from AldAvx512Drv.c inside __try at HIGH_LEVEL with
; XCR0 bits 5..7 forced on. If the ZMM datapath is fused off (or XCR0
; forcing is insufficient), the first ZMM instruction raises
; STATUS_ILLEGAL_INSTRUCTION, caught by the caller's SEH handler.

.code
public ProbeZmm
ProbeZmm proc
    vmovdqu32 zmm0, [rcx]
    vpaddd    zmm1, zmm0, zmm0
    vmovdqu32 [rdx], zmm1
    ret
ProbeZmm endp
end
