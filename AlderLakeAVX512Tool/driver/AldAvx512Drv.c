/*
 * AldAvx512Drv -- EXPERIMENTAL, test-sign-only kernel driver for
 * Alder Lake AVX-512 research (MSR survey, MSR 0xAF clear, serialized
 * microcode load via MSR 0x79, and staged opmask/ZMM/XSETBV probing).
 *
 * All wire structs use natural 8-byte alignment with explicit fields
 * matching msr_client.py byte-for-byte.
 */

#include <ntddk.h>
#include <intrin.h>

UINT32 ProbeKmov(UINT32 Mask);                    /* zmm_probe.asm */
VOID   ProbeZmmLo(const VOID *In, VOID *Out);     /* zmm_probe.asm */
VOID   ProbeZmmHi(const VOID *In, VOID *Out);     /* zmm_probe.asm */
VOID   ProbeZmmHiVl(const VOID *In, VOID *Out);   /* zmm_probe.asm: AVX512VL ymm16/17 */

#define DEVTYPE FILE_DEVICE_UNKNOWN
#define IOCTL_ALD_READ_MSR      CTL_CODE(DEVTYPE, 0x800, METHOD_BUFFERED, FILE_READ_ACCESS)
#define IOCTL_ALD_WRITE_MSR     CTL_CODE(DEVTYPE, 0x801, METHOD_BUFFERED, FILE_WRITE_ACCESS)
#define IOCTL_ALD_READ_MSR_ALL  CTL_CODE(DEVTYPE, 0x802, METHOD_BUFFERED, FILE_READ_ACCESS)
#define IOCTL_ALD_CLEAR_AF_ALL  CTL_CODE(DEVTYPE, 0x803, METHOD_BUFFERED, FILE_READ_ACCESS)
#define IOCTL_ALD_LOAD_UCODE    CTL_CODE(DEVTYPE, 0x804, METHOD_BUFFERED, FILE_WRITE_ACCESS)
#define IOCTL_ALD_PROBE_ZMM     CTL_CODE(DEVTYPE, 0x805, METHOD_BUFFERED, FILE_READ_ACCESS)

#define MSR_IA32_BIOS_SIGN_ID   0x8B
#define MSR_IA32_UCODE_WRITE    0x79
#define MSR_UNDOC_AVX_DISABLE   0xAF
#define ALLOW_DOWNGRADE_MAGIC   0x4156BEEFUL

#define MAX_PROBED_CPUS         64

/* PassedMask bits in PROBE_RES */
#define STAGE_BIT_READ_PRE      (1u << 0)
#define STAGE_BIT_WRMSR_AF      (1u << 1)
#define STAGE_BIT_XSETBV_E0     (1u << 2)
#define STAGE_BIT_KMOV          (1u << 3)
#define STAGE_BIT_ZMM_LO        (1u << 4)
#define STAGE_BIT_ZMM_HI        (1u << 5)
#define STAGE_BIT_DATA_MATCH    (1u << 6)
#define STAGE_BIT_RESTORE       (1u << 7)
#define STAGE_BIT_ZMM_HI_VL     (1u << 8)

typedef struct { UINT32 Msr; UINT32 Reserved; } MSR_REQ;                        /* 8 B */
typedef struct { UINT64 Value; UINT32 Exc; UINT32 Reserved; } MSR_RES;          /* 16 B */
typedef struct { UINT32 Msr; UINT32 Reserved; UINT64 Value; } MSR_WR_REQ;       /* 16 B */
typedef struct { UINT32 Exc; UINT32 Reserved; } MSR_WR_RES;                     /* 8 B */

typedef struct { UINT32 Cpu; UINT32 Exc; UINT64 Value; } CPU_VAL;               /* 16 B */
typedef struct { UINT32 Count; UINT32 Msr; CPU_VAL Cpus[MAX_PROBED_CPUS]; } MSR_ALL_RES;   /* 1032 B */
typedef struct { UINT32 Count; UINT32 Msr; CPU_VAL Cpus[MAX_PROBED_CPUS]; } CLEAR_AF_RES;  /* 1032 B */

typedef struct { UINT32 Flags; UINT32 BlobLen; UCHAR Blob[1]; } LOAD_REQ;
typedef struct {
    UINT32 Cpu;
    UINT32 Exc;
    UINT64 RevBefore;
    UINT64 RevAfter;
} LOAD_RES_CPU;                                                                 /* 24 B */
typedef struct { UINT32 Count; UINT32 Status; LOAD_RES_CPU Cpus[MAX_PROBED_CPUS]; } LOAD_RES; /* 1544 B */

typedef struct { UINT32 Cpu; UINT32 Reserved; } PROBE_REQ;                      /* 8 B */
typedef struct {
    UINT32 Cpu;                 /* +0  actual logical CPU probed at HIGH_LEVEL */
    UINT32 PassedMask;          /* +4  STAGE_BIT_* */
    UINT32 FirstFailStage;      /* +8  0=none, 1=read_pre, 2=wrmsr_af, 3=xsetbv_e0,
                                        4=kmov, 5=zmm_lo, 6=zmm_hi, 7=restore, 8=zmm_hi_vl */
    UINT32 ExceptionCode;       /* +12 NTSTATUS of FirstFailStage */
    UINT32 Cpuid7EbxBefore;     /* +16 CPUID.7.0:EBX before clearing MSR 0xAF */
    UINT32 Cpuid7EbxAfter;      /* +20 CPUID.7.0:EBX after clearing MSR 0xAF */
    UINT32 CpuidDEaxBefore;     /* +24 CPUID.0Dh.0:EAX before (bits 5..7) */
    UINT32 CpuidDEaxAfter;      /* +28 CPUID.0Dh.0:EAX after */
    UINT32 Cpuid1Ecx;           /* +32 CPUID.1.0:ECX (bit27=OSXSAVE, bit28=AVX) */
    UINT32 XsetbvMaskAccepted;  /* +36 which of 0x20/0x40/0x80 XSETBV accepted individually */
    UINT64 Xcr0Before;          /* +40 XCR0 before probe */
    UINT64 AfBefore;            /* +48 MSR 0xAF before probe */
    UINT32 XsetbvExc;           /* +56 Exc from xsetbv(xcr0old | 0xE0) */
    UINT32 KmovExc;             /* +60 Exc from ProbeKmov */
    UINT32 ZmmLoExc;            /* +64 Exc from ProbeZmmLo */
    UINT32 ZmmHiExc;            /* +68 Exc from ProbeZmmHi */
    UINT32 WrmsrAfExc;          /* +72 Exc from wrmsr(0xAF, afold & ~3) */
    UINT32 KmovResult;          /* +76 readback value (expected 0xA5A5) */
    UINT32 MatchLo;             /* +80 1 if zmm0/1 output == 2*in */
    UINT32 MatchHi;             /* +84 1 if zmm16/17 output == 2*in */
    UINT64 RestoreExc;          /* +88 low32=xsetbv restore exc, high32=wrmsr restore exc */
    UINT32 ZmmHiVlExc;          /* +96 Exc from ProbeZmmHiVl */
    UINT32 MatchHiVl;           /* +100 1 if ymm16/17 output == 2*in (low 8 lanes) */
} PROBE_RES;                                                                    /* 104 B */

static PDEVICE_OBJECT g_Dev;

static UINT32 SafeReadMsr(UINT32 Msr, UINT64 *Out)
{
    UINT32 exc = 0;
    *Out = 0;
    __try {
        *Out = __readmsr(Msr);
    } __except (exc = GetExceptionCode(), EXCEPTION_EXECUTE_HANDLER) {
    }
    return exc;
}

static UINT32 SafeWriteMsr(UINT32 Msr, UINT64 Value)
{
    UINT32 exc = 0;
    __try {
        __writemsr(Msr, Value);
    } __except (exc = GetExceptionCode(), EXCEPTION_EXECUTE_HANDLER) {
    }
    return exc;
}

static UINT32 SafeXgetbv0(UINT64 *Out)
{
    UINT32 exc = 0;
    *Out = 0;
    __try {
        *Out = _xgetbv(0);
    } __except (exc = GetExceptionCode(), EXCEPTION_EXECUTE_HANDLER) {
    }
    return exc;
}

static UINT32 SafeXsetbv0(UINT64 Value)
{
    UINT32 exc = 0;
    __try {
        _xsetbv(0, Value);
    } __except (exc = GetExceptionCode(), EXCEPTION_EXECUTE_HANDLER) {
    }
    return exc;
}

static UINT64 ReadSignIdRev(UINT32 *OutExc)
{
    UINT64 v = 0;
    UINT32 exc = 0;
    int regs[4] = {0, 0, 0, 0};
    __try {
        __writemsr(MSR_IA32_BIOS_SIGN_ID, 0);
        __cpuid(regs, 1);
        v = __readmsr(MSR_IA32_BIOS_SIGN_ID);
    } __except (exc = GetExceptionCode(), EXCEPTION_EXECUTE_HANDLER) {
    }
    if (OutExc) *OutExc = exc;
    return v >> 32;
}

typedef struct { UINT32 Msr; CPU_VAL Cpus[MAX_PROBED_CPUS]; volatile LONG Count; } READALL_CTX;
static ULONG_PTR ReadAllIpi(ULONG_PTR Arg)
{
    READALL_CTX *c = (READALL_CTX *)Arg;
    LONG i = InterlockedIncrement(&c->Count) - 1;
    if (i >= 0 && i < MAX_PROBED_CPUS) {
        c->Cpus[i].Cpu = KeGetCurrentProcessorNumberEx(NULL);
        c->Cpus[i].Exc = SafeReadMsr(c->Msr, &c->Cpus[i].Value);
    }
    return 0;
}

typedef struct { CPU_VAL Cpus[MAX_PROBED_CPUS]; volatile LONG Count; } CLEAR_CTX;
static ULONG_PTR ClearAfIpi(ULONG_PTR Arg)
{
    CLEAR_CTX *c = (CLEAR_CTX *)Arg;
    LONG i = InterlockedIncrement(&c->Count) - 1;
    UINT64 v = 0;
    UINT32 exc = SafeReadMsr(MSR_UNDOC_AVX_DISABLE, &v);
    if (exc == 0) {
        exc = SafeWriteMsr(MSR_UNDOC_AVX_DISABLE, v & ~3ULL);
    }
    if (i >= 0 && i < MAX_PROBED_CPUS) {
        c->Cpus[i].Cpu = KeGetCurrentProcessorNumberEx(NULL);
        c->Cpus[i].Exc = exc;
        c->Cpus[i].Value = v;
    }
    return 0;
}

typedef struct {
    PVOID BlobDataLinear;       /* 16-byte aligned pointer to Update Data (blob + 48) */
    volatile LONG Lock;         /* serialize WRMSR 0x79 across SMT siblings */
    LOAD_RES_CPU Cpus[MAX_PROBED_CPUS];
    volatile LONG Count;
} LOAD_CTX;

static ULONG_PTR LoadUcodeIpi(ULONG_PTR Arg)
{
    LOAD_CTX *c = (LOAD_CTX *)Arg;
    LONG i = InterlockedIncrement(&c->Count) - 1;
    LOAD_RES_CPU *r = NULL;
    UINT32 exc1 = 0, exc2 = 0, exc3 = 0;

    if (i >= 0 && i < MAX_PROBED_CPUS) {
        r = &c->Cpus[i];
        r->Cpu = KeGetCurrentProcessorNumberEx(NULL);
    }

    while (InterlockedCompareExchange(&c->Lock, 1, 0) != 0) {
        _mm_pause();
    }

    if (r) r->RevBefore = ReadSignIdRev(&exc1);
    exc2 = SafeWriteMsr(MSR_IA32_UCODE_WRITE, (UINT64)(ULONG_PTR)c->BlobDataLinear);
    if (r) r->RevAfter = ReadSignIdRev(&exc3);

    InterlockedExchange(&c->Lock, 0);

    if (r) r->Exc = exc2 ? exc2 : (exc1 ? exc1 : exc3);
    return 0;
}

static NTSTATUS Complete(PIRP Irp, NTSTATUS Status, ULONG_PTR Info)
{
    Irp->IoStatus.Status = Status;
    Irp->IoStatus.Information = Info;
    IoCompleteRequest(Irp, IO_NO_INCREMENT);
    return Status;
}

static void RecordFail(PROBE_RES *Res, UINT32 Stage, UINT32 Exc)
{
    if (Res->FirstFailStage == 0) {
        Res->FirstFailStage = Stage;
        Res->ExceptionCode = Exc;
    }
}

NTSTATUS AldDispatch(PDEVICE_OBJECT Dev, PIRP Irp)
{
    PIO_STACK_LOCATION sp = IoGetCurrentIrpStackLocation(Irp);
    ULONG code = sp->Parameters.DeviceIoControl.IoControlCode;
    ULONG inLen = sp->Parameters.DeviceIoControl.InputBufferLength;
    ULONG outLen = sp->Parameters.DeviceIoControl.OutputBufferLength;
    PVOID inBuf = Irp->AssociatedIrp.SystemBuffer;
    PVOID outBuf = Irp->AssociatedIrp.SystemBuffer;

    UNREFERENCED_PARAMETER(Dev);

    if (code == IOCTL_ALD_READ_MSR) {
        MSR_REQ req;
        MSR_RES *res;
        if (inLen < sizeof(MSR_REQ) || outLen < sizeof(MSR_RES))
            return Complete(Irp, STATUS_BUFFER_TOO_SMALL, 0);
        req = *(MSR_REQ *)inBuf;
        res = (MSR_RES *)outBuf;
        RtlZeroMemory(res, sizeof(*res));
        res->Exc = SafeReadMsr(req.Msr, &res->Value);
        return Complete(Irp, STATUS_SUCCESS, sizeof(*res));
    }

    if (code == IOCTL_ALD_WRITE_MSR) {
        /* arbitrary MSR write removed - no client feature needs it;
         * MSR 0xAF clearing goes through IOCTL_ALD_CLEAR_AF_ALL,
         * microcode load through IOCTL_ALD_LOAD_UCODE. The CTL_CODE
         * define is kept so other IOCTL numbers are unchanged. */
        return Complete(Irp, STATUS_NOT_SUPPORTED, 0);
    }

    if (code == IOCTL_ALD_READ_MSR_ALL) {
        MSR_REQ req;
        MSR_ALL_RES *res;
        READALL_CTX ctx;
        if (inLen < sizeof(MSR_REQ) || outLen < sizeof(MSR_ALL_RES))
            return Complete(Irp, STATUS_BUFFER_TOO_SMALL, 0);
        req = *(MSR_REQ *)inBuf;
        RtlZeroMemory(&ctx, sizeof(ctx));
        ctx.Msr = req.Msr;
        KeIpiGenericCall((PKIPI_BROADCAST_WORKER)ReadAllIpi, (ULONG_PTR)&ctx);
        res = (MSR_ALL_RES *)outBuf;
        res->Count = (UINT32)((ctx.Count < MAX_PROBED_CPUS) ? ctx.Count : MAX_PROBED_CPUS);
        res->Msr = ctx.Msr;
        RtlCopyMemory(res->Cpus, ctx.Cpus, sizeof(ctx.Cpus));
        return Complete(Irp, STATUS_SUCCESS, sizeof(*res));
    }

    if (code == IOCTL_ALD_CLEAR_AF_ALL) {
        CLEAR_AF_RES *res;
        CLEAR_CTX ctx;
        if (outLen < sizeof(CLEAR_AF_RES))
            return Complete(Irp, STATUS_BUFFER_TOO_SMALL, 0);
        RtlZeroMemory(&ctx, sizeof(ctx));
        KeIpiGenericCall((PKIPI_BROADCAST_WORKER)ClearAfIpi, (ULONG_PTR)&ctx);
        res = (CLEAR_AF_RES *)outBuf;
        res->Count = (UINT32)((ctx.Count < MAX_PROBED_CPUS) ? ctx.Count : MAX_PROBED_CPUS);
        res->Msr = MSR_UNDOC_AVX_DISABLE;
        RtlCopyMemory(res->Cpus, ctx.Cpus, sizeof(ctx.Cpus));
        return Complete(Irp, STATUS_SUCCESS, sizeof(*res));
    }

    if (code == IOCTL_ALD_LOAD_UCODE) {
        LOAD_REQ *req = (LOAD_REQ *)inBuf;
        LOAD_RES *res;
        LOAD_CTX ctx;
        const UINT32 headerBytes = (UINT32)FIELD_OFFSET(LOAD_REQ, Blob);
        const UINT32 *hdr;
        UINT32 dataSize, totalSize, i, sum = 0, revExc = 0;
        UINT64 curRev;
        PUCHAR rawBuf;
        PUCHAR alignedBuf;

        if (outLen < sizeof(LOAD_RES))
            return Complete(Irp, STATUS_BUFFER_TOO_SMALL, 0);
        if (inLen < headerBytes + 48)
            return Complete(Irp, STATUS_INVALID_PARAMETER, 0);
        if (req->BlobLen < 48 || req->BlobLen > inLen - headerBytes)
            return Complete(Irp, STATUS_INVALID_PARAMETER, 0);
        if ((req->BlobLen % 1024) != 0)
            return Complete(Irp, STATUS_INVALID_PARAMETER, 0);

        hdr = (const UINT32 *)req->Blob;
        if (hdr[0] != 1 || hdr[3] != 0x90672)
            return Complete(Irp, STATUS_INVALID_PARAMETER, 0);

        dataSize = hdr[7] ? hdr[7] : 2000;
        totalSize = hdr[8] ? hdr[8] : 2048;
        if (totalSize != req->BlobLen || dataSize > totalSize || totalSize - dataSize < 48)
            return Complete(Irp, STATUS_INVALID_PARAMETER, 0);

        for (i = 0; i < req->BlobLen / 4; i++) sum += hdr[i];
        if (sum != 0)
            return Complete(Irp, STATUS_INVALID_PARAMETER, 0);

        curRev = ReadSignIdRev(&revExc);
        if (revExc != 0)
            return Complete(Irp, (NTSTATUS)revExc, 0);
        if (hdr[1] <= curRev && req->Flags != ALLOW_DOWNGRADE_MAGIC)
            return Complete(Irp, STATUS_NOT_SUPPORTED, 0);

        rawBuf = (PUCHAR)ExAllocatePool2(POOL_FLAG_NON_PAGED, req->BlobLen + 16, 'dcuA');
        if (!rawBuf)
            return Complete(Irp, STATUS_INSUFFICIENT_RESOURCES, 0);

        /* Intel SDM Vol. 3A: MSR 0x79 takes 16-byte-aligned linear address of Update Data (blob + 48). */
        alignedBuf = (PUCHAR)(((ULONG_PTR)rawBuf + 15ULL) & ~15ULL);
        RtlCopyMemory(alignedBuf, req->Blob, req->BlobLen);

        RtlZeroMemory(&ctx, sizeof(ctx));
        ctx.BlobDataLinear = alignedBuf + 48;
        KeIpiGenericCall((PKIPI_BROADCAST_WORKER)LoadUcodeIpi, (ULONG_PTR)&ctx);
        ExFreePool(rawBuf);

        res = (LOAD_RES *)outBuf;
        res->Count = (UINT32)((ctx.Count < MAX_PROBED_CPUS) ? ctx.Count : MAX_PROBED_CPUS);
        res->Status = 0;
        RtlCopyMemory(res->Cpus, ctx.Cpus, sizeof(ctx.Cpus));
        return Complete(Irp, STATUS_SUCCESS, sizeof(*res));
    }

    if (code == IOCTL_ALD_PROBE_ZMM) {
        PROBE_RES res;
        DECLSPEC_ALIGN(64) UINT32 in[16], outLo[16], outHi[16];
        PROCESSOR_NUMBER procNum;
        GROUP_AFFINITY aff, oldAff;
        BOOLEAN affSet = FALSE;
        KIRQL oldIrql;
        UINT64 xcr0old = 0, afold = 0;
        UINT32 exc, xRestoreExc = 0, afRestoreExc = 0, kmovExc = 0, loExc = 0, hiExc = 0, hiVlExc = 0;
        UINT32 kmovRes = 0, i, targetCpu = 0;
        BOOLEAN haveTarget = FALSE;
        int regs[4] = {0, 0, 0, 0};

        if (outLen < sizeof(PROBE_RES))
            return Complete(Irp, STATUS_BUFFER_TOO_SMALL, 0);

        if (inLen >= sizeof(PROBE_REQ)) {
            targetCpu = ((PROBE_REQ *)inBuf)->Cpu;
            haveTarget = TRUE;
        }

        RtlZeroMemory(&res, sizeof(res));
        for (i = 0; i < 16; i++) {
            in[i] = i + 1;
            outLo[i] = 0;
            outHi[i] = 0;
        }

        if (haveTarget) {
            NTSTATUS st = KeGetProcessorNumberFromIndex(targetCpu, &procNum);
            if (!NT_SUCCESS(st))
                return Complete(Irp, STATUS_INVALID_PARAMETER, 0);
            RtlZeroMemory(&aff, sizeof(aff));
            aff.Group = procNum.Group;
            aff.Mask = ((KAFFINITY)1) << procNum.Number;
            KeSetSystemGroupAffinityThread(&aff, &oldAff);
            affSet = TRUE;
        }

        KeRaiseIrql(HIGH_LEVEL, &oldIrql);

        res.Cpu = KeGetCurrentProcessorNumberEx(NULL);

        __cpuid(regs, 1);
        res.Cpuid1Ecx = (UINT32)regs[2];

        __cpuidex(regs, 7, 0);
        res.Cpuid7EbxBefore = (UINT32)regs[1];

        __cpuidex(regs, 0xD, 0);
        res.CpuidDEaxBefore = (UINT32)regs[0];

        /* Stage 1: read current XCR0 & MSR 0xAF on this pinned core */
        exc = SafeReadMsr(MSR_UNDOC_AVX_DISABLE, &afold);
        res.AfBefore = afold;
        if (exc == 0 && (res.Cpuid1Ecx & (1u << 27))) {
            exc = SafeXgetbv0(&xcr0old);
            res.Xcr0Before = xcr0old;
        } else if (exc == 0) {
            exc = STATUS_NOT_SUPPORTED;
        }
        if (exc == 0) {
            res.PassedMask |= STAGE_BIT_READ_PRE;
        } else {
            RecordFail(&res, 1, exc);
        }

        /* Stage 2: clear MSR 0xAF bits 0..1 and re-sample CPUID.
         * Only write when Stage 1 read a valid afold -- never write 0
         * to MSR 0xAF on the back of a failed read. */
        if (res.PassedMask & STAGE_BIT_READ_PRE) {
            res.WrmsrAfExc = SafeWriteMsr(MSR_UNDOC_AVX_DISABLE, afold & ~3ULL);
            if (res.WrmsrAfExc == 0) {
                res.PassedMask |= STAGE_BIT_WRMSR_AF;
            } else {
                RecordFail(&res, 2, res.WrmsrAfExc);
            }
        } else {
            res.WrmsrAfExc = STATUS_NOT_SUPPORTED;
        }

        __cpuidex(regs, 7, 0);
        res.Cpuid7EbxAfter = (UINT32)regs[1];

        __cpuidex(regs, 0xD, 0);
        res.CpuidDEaxAfter = (UINT32)regs[0];

        /* Stage 3: probe XSETBV bits individually (expect #GP on non-coupled) then 0xE0 */
        if (res.Cpuid1Ecx & (1u << 27)) {
            const UINT64 bits[3] = { 0x20ULL, 0x40ULL, 0x80ULL };
            for (i = 0; i < 3; i++) {
                if (SafeXsetbv0(xcr0old | bits[i]) == 0) {
                    res.XsetbvMaskAccepted |= (UINT32)bits[i];
                }
            }
            res.XsetbvExc = SafeXsetbv0(xcr0old | 0xE0ULL);
            if (res.XsetbvExc == 0) {
                res.PassedMask |= STAGE_BIT_XSETBV_E0;
            } else {
                RecordFail(&res, 3, res.XsetbvExc);
            }
        } else {
            res.XsetbvExc = STATUS_NOT_SUPPORTED;
            RecordFail(&res, 3, res.XsetbvExc);
        }

        /* Stage 4..6: probe opmask, zmm0..1, and zmm16..17 independently even if XSETBV failed */
        __try {
            kmovRes = ProbeKmov(0xA5A5u);
        } __except (kmovExc = GetExceptionCode(), EXCEPTION_EXECUTE_HANDLER) {
        }
        res.KmovExc = kmovExc;
        res.KmovResult = kmovRes;
        if (kmovExc == 0 && (kmovRes & 0xFFFFu) == 0xA5A5u) {
            res.PassedMask |= STAGE_BIT_KMOV;
        } else if (kmovExc != 0) {
            RecordFail(&res, 4, kmovExc);
        }

        __try {
            ProbeZmmLo(in, outLo);
        } __except (loExc = GetExceptionCode(), EXCEPTION_EXECUTE_HANDLER) {
        }
        res.ZmmLoExc = loExc;
        if (loExc == 0) {
            res.PassedMask |= STAGE_BIT_ZMM_LO;
        } else {
            RecordFail(&res, 5, loExc);
        }

        __try {
            ProbeZmmHi(in, outHi);
        } __except (hiExc = GetExceptionCode(), EXCEPTION_EXECUTE_HANDLER) {
        }
        res.ZmmHiExc = hiExc;
        if (hiExc == 0) {
            res.PassedMask |= STAGE_BIT_ZMM_HI;
        } else {
            RecordFail(&res, 6, hiExc);
        }
        /* MatchHi must be computed NOW: the VL probe below reuses outHi. */
        if (hiExc == 0) {
            res.MatchHi = 1;
            for (i = 0; i < 16; i++)
                if (outHi[i] != in[i] * 2) res.MatchHi = 0;
        }

        /* Stage 6b: EVEX 256-bit VL on the upper bank (ymm16/17).
         * Separates "512-bit datapath fused" (VL executes, ZMM_HI #UDs)
         * from "all EVEX decode gated" (VL also #UDs). XCR0[7:5] are
         * coupled -- all three bits are already forced by Stage 3.
         * Zero outHi first so MatchHiVl can only be set by bytes this
         * probe itself wrote, never by leftovers from ProbeZmmHi. */
        RtlZeroMemory(outHi, sizeof(outHi));
        __try {
            ProbeZmmHiVl(in, outHi);
        } __except (hiVlExc = GetExceptionCode(), EXCEPTION_EXECUTE_HANDLER) {
        }
        res.ZmmHiVlExc = hiVlExc;
        if (hiVlExc == 0) {
            res.PassedMask |= STAGE_BIT_ZMM_HI_VL;
            res.MatchHiVl = 1;
            for (i = 0; i < 8; i++)
                if (outHi[i] != in[i] * 2) res.MatchHiVl = 0;
        } else {
            RecordFail(&res, 8, hiVlExc);
        }

        if (loExc == 0) {
            res.MatchLo = 1;
            for (i = 0; i < 16; i++)
                if (outLo[i] != in[i] * 2) res.MatchLo = 0;
        }
        if (res.MatchLo && res.MatchHi) {
            res.PassedMask |= STAGE_BIT_DATA_MATCH;
        }

        /* Stage 7: restore XCR0 & MSR 0xAF inside __try/__except before lowering IRQL */
        if (res.Cpuid1Ecx & (1u << 27)) {
            xRestoreExc = SafeXsetbv0(xcr0old);
        }
        if (res.PassedMask & STAGE_BIT_READ_PRE) {
            afRestoreExc = SafeWriteMsr(MSR_UNDOC_AVX_DISABLE, afold);
        }
        res.RestoreExc = ((UINT64)afRestoreExc << 32) | (UINT64)xRestoreExc;
        if (xRestoreExc == 0 && afRestoreExc == 0) {
            res.PassedMask |= STAGE_BIT_RESTORE;
        } else {
            RecordFail(&res, 7, xRestoreExc ? xRestoreExc : afRestoreExc);
        }

        KeLowerIrql(oldIrql);
        if (affSet) {
            KeRevertToUserGroupAffinityThread(&oldAff);
        }

        RtlCopyMemory(outBuf, &res, sizeof(res));
        return Complete(Irp, STATUS_SUCCESS, sizeof(res));
    }

    return Complete(Irp, STATUS_INVALID_DEVICE_REQUEST, 0);
}

static NTSTATUS AldCreateClose(PDEVICE_OBJECT Dev, PIRP Irp)
{
    UNREFERENCED_PARAMETER(Dev);
    Irp->IoStatus.Status = STATUS_SUCCESS;
    Irp->IoStatus.Information = 0;
    IoCompleteRequest(Irp, IO_NO_INCREMENT);
    return STATUS_SUCCESS;
}

static VOID AldUnload(PDRIVER_OBJECT Drv)
{
    UNICODE_STRING link;
    RtlInitUnicodeString(&link, L"\\DosDevices\\AldAvx512");
    IoDeleteSymbolicLink(&link);
    if (g_Dev) IoDeleteDevice(g_Dev);
    UNREFERENCED_PARAMETER(Drv);
}

/* Dedicated custom GUID for this driver (never reuse an existing class GUID). */
static const GUID GUID_DEVCLASS_ALDAVX512 =
    { 0x8f4a3c21, 0x7b9e, 0x4d12, { 0x9a, 0x5c, 0x1e, 0x3b, 0x7f, 0x2d, 0x4e, 0x60 } };

NTSTATUS DriverEntry(PDRIVER_OBJECT Drv, PUNICODE_STRING Reg)
{
    UNICODE_STRING name, link, sddl, routine;
    NTSTATUS status;
    ULONG i;
    typedef NTSTATUS (NTAPI *PFN_IoCreateDeviceSecure)(
        PDRIVER_OBJECT, ULONG, PUNICODE_STRING, ULONG, ULONG,
        BOOLEAN, PCUNICODE_STRING, LPCGUID, PDEVICE_OBJECT *);
    PFN_IoCreateDeviceSecure pfnIoCreateDeviceSecure;

    UNREFERENCED_PARAMETER(Reg);
    RtlInitUnicodeString(&name, L"\\Device\\AldAvx512");
    RtlInitUnicodeString(&link, L"\\DosDevices\\AldAvx512");
    /* Admins (BA) + SYSTEM (SY) only, full access. */
    RtlInitUnicodeString(&sddl, L"D:P(A;;GA;;;BA)(A;;GA;;;SY)");

    Drv->DriverUnload = AldUnload;
    for (i = 0; i <= IRP_MJ_MAXIMUM_FUNCTION; i++)
        Drv->MajorFunction[i] = AldCreateClose;
    Drv->MajorFunction[IRP_MJ_DEVICE_CONTROL] = AldDispatch;

    /* IoCreateDeviceSecure (9 args incl. DeviceClassGuid, wdmsec.h) with an
     * admins+SYSTEM-only SDDL. WDK 26100's ntoskrnl.lib import library does
     * not carry it (wdmsec.lib is blocked by build_driver.bat's /NODEFAULTLIB
     * link line), but ntoskrnl.exe exports IoCreateDeviceSecure at runtime --
     * resolve it dynamically and fail closed if absent. */
    RtlInitUnicodeString(&routine, L"IoCreateDeviceSecure");
    pfnIoCreateDeviceSecure =
        (PFN_IoCreateDeviceSecure)MmGetSystemRoutineAddress(&routine);
    if (!pfnIoCreateDeviceSecure)
        return STATUS_PROCEDURE_NOT_FOUND;

    status = pfnIoCreateDeviceSecure(Drv, 0, &name, DEVTYPE,
                                     FILE_DEVICE_SECURE_OPEN, FALSE,
                                     &sddl, &GUID_DEVCLASS_ALDAVX512, &g_Dev);
    if (!NT_SUCCESS(status))
        return status;

    g_Dev->Flags |= DO_BUFFERED_IO;
    g_Dev->Flags &= ~DO_DEVICE_INITIALIZING;

    status = IoCreateSymbolicLink(&link, &name);
    if (!NT_SUCCESS(status)) {
        IoDeleteDevice(g_Dev);
        g_Dev = NULL;
        return status;
    }
    return STATUS_SUCCESS;
}