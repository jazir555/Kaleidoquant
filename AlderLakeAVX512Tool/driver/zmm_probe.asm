; Low-level AVX-512 feature probes (called inside __try/__except at HIGH_LEVEL).
; Windows x64 ABI: RCX = arg1, RDX = arg2; k1, zmm0..1, zmm16..17 are volatile.

.code

; UINT32 ProbeKmov(UINT32 mask)
; Tests opmask register load/readback (XCR0[5]).
public ProbeKmov
ProbeKmov proc
    kmovw     k1, ecx
    kmovw     eax, k1
    ret
ProbeKmov endp

; VOID ProbeZmmLo(const VOID *In, VOID *Out)
; Tests EVEX 512-bit zmm0/zmm1 datapath (AVX512F, XCR0[6]).
public ProbeZmmLo
ProbeZmmLo proc
    vmovdqu32 zmm0, zmmword ptr [rcx]
    vpaddd    zmm1, zmm0, zmm0
    vmovdqu32 zmmword ptr [rdx], zmm1
    vzeroupper
    ret
ProbeZmmLo endp

; VOID ProbeZmmHi(const VOID *In, VOID *Out)
; Tests EVEX 512-bit zmm16/zmm17 datapath (AVX512F, XCR0[7], upper bank).
public ProbeZmmHi
ProbeZmmHi proc
    vmovdqu32 zmm16, zmmword ptr [rcx]
    vpaddd    zmm17, zmm16, zmm16
    vmovdqu32 zmmword ptr [rdx], zmm17
    vzeroupper
    ret
ProbeZmmHi endp

; VOID ProbeZmmHiVl(const VOID *In, VOID *Out)
; Tests EVEX 256-bit VL on ymm16/ymm17 (AVX512VL, upper bank). Separates
; "512-bit datapath fused" (this executes) from "all EVEX decode gated"
; (this also #UDs). In/Out buffers are 64B; only the low 32B are used
; (8 x u32 lanes).
public ProbeZmmHiVl
ProbeZmmHiVl proc
    vmovdqu32 ymm16, ymmword ptr [rcx]
    vpaddd    ymm17, ymm16, ymm16
    vmovdqu32 ymmword ptr [rdx], ymm17
    vzeroupper
    ret
ProbeZmmHiVl endp

end
