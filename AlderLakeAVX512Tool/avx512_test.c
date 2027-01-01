/*
 * avx512_test -- safe AVX-512F execution test for Alder Lake.
 *
 * Gates on CPUID leaf 7 AVX512F + XCR0 opmask/ZMM state BEFORE executing
 * any ZMM instruction, so it cannot #UD on machines where AVX-512 is
 * masked/fused off. Exit codes: 0 = executed and verified, 2 = absent
 * (skip), 3 = present but verification failed.
 *
 * Build (MSYS2 gcc / MinGW):
 *   gcc -O2 -mxsave -o avx512_test.exe avx512_test.c
 * No global -mavx512* flags: the ZMM intrinsics live in run_zmm_test(),
 * which carries a per-function target attribute; main() and all gating
 * code compile for the baseline ISA.
 */
#include <cpuid.h>
#include <immintrin.h>
#include <windows.h>
#include <stdalign.h>
#include <stdio.h>
#include <string.h>

/* PF_AVX512F_INSTRUCTIONS_AVAILABLE = 41 (Windows Kits 10.0.26100.0 winnt.h) */
#ifndef PF_AVX512F_INSTRUCTIONS_AVAILABLE
#define PF_AVX512F_INSTRUCTIONS_AVAILABLE 41
#endif

__attribute__((target("avx512f,avx512bw,avx512dq,fma")))
static int run_zmm_test(void)
{
    alignas(64) float a[16], b[16], c[16], d[16];
    alignas(64) int ia[16], ib[16], ic[16];
    for (int i = 0; i < 16; i++) { a[i] = (float)(i + 1); b[i] = 2.0f; ia[i] = i - 4; ib[i] = 7; }

    __m512 va = _mm512_load_ps(a);
    __m512 vb = _mm512_load_ps(b);
    _mm512_store_ps(c, _mm512_add_ps(va, vb));                    /* a+2      */
    _mm512_store_ps(d, _mm512_fmadd_ps(va, vb, vb));              /* a*2+2    */

    __m512i vi = _mm512_add_epi32(_mm512_load_si512(ia), _mm512_load_si512(ib));
    _mm512_store_si512(ic, vi);                                   /* ia+7     */

    int ok = 1;
    for (int i = 0; i < 16; i++) {
        if (c[i] != a[i] + 2.0f) ok = 0;
        if (d[i] != a[i] * 2.0f + 2.0f) ok = 0;
        if (ic[i] != ia[i] + 7) ok = 0;
    }
    return ok;
}

int main(void)
{
    unsigned int eax, ebx, ecx, edx;
    unsigned long long xcr0 = 0;
    int cpuid_f = 0, osxsave = 0, os_xcr0_zmm = 0, os_feature = 0;

    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    osxsave = (ecx >> 27) & 1;                       /* OSXSAVE */
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    cpuid_f = (ebx >> 16) & 1;                       /* AVX512F */
    if (osxsave) {
        xcr0 = _xgetbv(0);
        /* XCR0 bits 5(opmask) 6(ZMM_hi256) 7(hi16_ZMM) must all be set */
        os_xcr0_zmm = ((xcr0 >> 5) & 7) == 7;
    }
    os_feature = IsProcessorFeaturePresent(PF_AVX512F_INSTRUCTIONS_AVAILABLE) ? 1 : 0;

    printf("CPUID.1:ECX.OSXSAVE = %d\n", osxsave);
    printf("CPUID.7.0:EBX.AVX512F = %d\n", cpuid_f);
    printf("XCR0 = 0x%llx  opmask/ZMM state enabled = %d\n", xcr0, os_xcr0_zmm);
    printf("IsProcessorFeaturePresent(AVX512F) = %d\n", os_feature);

    if (!osxsave || !cpuid_f || !os_xcr0_zmm) {
        printf("AVX-512F: ABSENT (masked by microcode/MSR 0xAF or fused off) -- no ZMM code executed\n");
        return 2;
    }

    /* Pin to logical CPU 0 (P-core on Alder Lake enumeration) before
     * executing the targeted ZMM function; restore afterwards. */
    DWORD_PTR prev_mask = SetThreadAffinityMask(GetCurrentThread(), 1);
    int pinned = (prev_mask != 0);
    if (pinned) {
        printf("Pinned main thread to logical CPU 0 (affinity mask 0x1, previous mask 0x%llx)\n",
               (unsigned long long)prev_mask);
    } else {
        printf("WARNING: SetThreadAffinityMask(CPU 0) failed (error %lu); continuing under CPUID/XCR0 gating\n",
               (unsigned long)GetLastError());
    }

    int ok = run_zmm_test();

    if (pinned) {
        SetThreadAffinityMask(GetCurrentThread(), prev_mask);
        printf("Restored previous affinity mask 0x%llx\n",
               (unsigned long long)prev_mask);
    }
    printf("ZMM add/FMA/epi32 verification: %s\n", ok ? "PASS" : "FAIL");
    printf("AVX-512F: %s\n", ok ? "PRESENT AND EXECUTING" : "PRESENT BUT BROKEN");
    return ok ? 0 : 3;
}
