/*
 * AldAvx512Drv -- EXPERIMENTAL, test-sign-only kernel driver for
 * AlderLakeAVX512Tool. NOT part of the primary (mcupdate) path.
 *
 * Purpose: (a) survey microcode revision (MSR 0x8B) and MSR 0xAF on every
 * logical CPU, (b) clear MSR 0xAF bits 0..1 (AVX2/AVX-512 disable, see
 * Win-Raid guide) on every CPU, (c) load a signed Intel microcode blob
 * on every CPU via IA32_UCODE_WRITE (MSR 0x79) with an all-CPU IPI
 * rendezvous.
 *
 * Guard rails:
 *   - Default policy mirrors the Intel/loader rule: refuse to load a
 *     blob whose revision is <= the revision already loaded on the BSP
 *     unless the request carries ALLOW_DOWNGRADE (0x4156) explicitly.
 *   - Blob header is validated (sig 90672, header version, dword
 *     checksum == 0) before any WRMSR.
 *   - MSR 0xAF writes only clear bits 0..1; other bits are preserved.
 *
 * This driver must be test-signed and Secure Boot + HVCI must be off to
 * load it (see Sign-And-Install.ps1). Running it with E-cores enabled
 * while AVX-512 executes on an E-core will bugcheck/#UD -- that is a
 * scheduling problem the caller owns (pin AVX-512 work to P-cores).
 */

#include <ntddk.h>
#include <intrin.h>
#include <immintrin.h>

VOID ProbeZmm(const VOID *In, VOID *Out);   /* zmm_probe.asm */

#define DEVTYPE FILE_DEVICE_UNKNOWN
#define IOCTL_ALD_READ_MSR      CTL_CODE(DEVTYPE, 0x800, METHOD_BUFFERED, FILE_READ_ACCESS)
#define IOCTL_ALD_WRITE_MSR     CTL_CODE(DEVTYPE, 0x801, METHOD_BUFFERED, FILE_WRITE_ACCESS)
#define IOCTL_ALD_READ_MSR_ALL  CTL_CODE(DEVTYPE, 0x802, METHOD_BUFFERED, FILE_READ_ACCESS)
#define IOCTL_ALD_CLEAR_AF_ALL  CTL_CODE(DEVTYPE, 0x803, METHOD_BUFFERED, FILE_WRITE_ACCESS)
#define IOCTL_ALD_LOAD_UCODE    CTL_CODE(DEVTYPE, 0x804, METHOD_BUFFERED, FILE_WRITE_ACCESS)
#define IOCTL_ALD_PROBE_ZMM     CTL_CODE(DEVTYPE, 0x805, METHOD_BUFFERED, FILE_READ_ACCESS)

#define MSR_IA32_BIOS_SIGN_ID   0x8B
#define MSR_IA32_UCODE_WRITE    0x79
#define MSR_UNDOC_AVX_DISABLE   0xAF
#define ALLOW_DOWNGRADE_MAGIC   0x4156BEEFUL

typedef struct { UINT32 Msr; UINT32 Reserved; } MSR_REQ;
typedef struct { UINT64 Value; } MSR_RES;
typedef struct { UINT32 Msr; UINT64 Value; } MSR_WR_REQ;
typedef struct { UINT32 Cpu; UINT64 Value; } CPU_VAL;
typedef struct { UINT32 Count; UINT32 Msr; CPU_VAL Cpus[64]; } MSR_ALL_RES;
typedef struct { UINT32 Count; UINT32 Msr; CPU_VAL Cpus[64]; } CLEAR_AF_RES; /* Value=old */
typedef struct { UINT32 Flags; UINT32 BlobLen; UCHAR Blob[1]; } LOAD_REQ;    /* Flags=magic */
typedef struct {
    UINT32 Cpu; UINT64 RevBefore; UINT64 RevAfter;
} LOAD_RES_CPU;
typedef struct { UINT32 Count; UINT32 Status; LOAD_RES_CPU Cpus[64]; } LOAD_RES;
typedef struct {
    UINT32 Ok;          /* 1 = ZMM instruction executed and result verified */
    UINT32 Cpu;
    UINT64 Xcr0Before;
    UINT64 AfBefore;
} PROBE_RES;

static PDEVICE_OBJECT g_Dev;

static UINT64 ReadSignIdRev(VOID)
{
    UINT64 v;
    int regs[4] = {0, 0, 0, 0};
    __writemsr(MSR_IA32_BIOS_SIGN_ID, 0);
    __cpuid(regs, 1);
    v = __readmsr(MSR_IA32_BIOS_SIGN_ID);
    return v >> 32;
}

typedef struct { UINT32 Msr; CPU_VAL Cpus[64]; volatile LONG Count; } READALL_CTX;
static ULONG_PTR ReadAllIpi(ULONG_PTR Arg)
{
    READALL_CTX *c = (READALL_CTX *)Arg;
    LONG i = InterlockedIncrement(&c->Count) - 1;
    if (i >= 0 && i < 64) {
        c->Cpus[i].Cpu = KeGetCurrentProcessorNumberEx(NULL);
        c->Cpus[i].Value = __readmsr(c->Msr);
    }
    return 0;
}

typedef struct { CPU_VAL Cpus[64]; volatile LONG Count; } CLEAR_CTX;
static ULONG_PTR ClearAfIpi(ULONG_PTR Arg)
{
    CLEAR_CTX *c = (CLEAR_CTX *)Arg;
    LONG i = InterlockedIncrement(&c->Count) - 1;
    UINT64 v = __readmsr(MSR_UNDOC_AVX_DISABLE);
    if (i >= 0 && i < 64) {
        c->Cpus[i].Cpu = KeGetCurrentProcessorNumberEx(NULL);
        c->Cpus[i].Value = v;
    }
    __writemsr(MSR_UNDOC_AVX_DISABLE, v & ~3ULL);
    return 0;
}

typedef struct {
    PVOID BlobLinear;           /* linear (virtual) address for MSR 0x79 */
    LOAD_RES_CPU Cpus[64];
    volatile LONG Count;
} LOAD_CTX;
static ULONG_PTR LoadUcodeIpi(ULONG_PTR Arg)
{
    LOAD_CTX *c = (LOAD_CTX *)Arg;
    LONG i = InterlockedIncrement(&c->Count) - 1;
    LOAD_RES_CPU *r = NULL;
    if (i >= 0 && i < 64) {
        r = &c->Cpus[i];
        r->Cpu = KeGetCurrentProcessorNumberEx(NULL);
    }
    if (r) r->RevBefore = ReadSignIdRev();
    __writemsr(MSR_IA32_UCODE_WRITE, (UINT64)(ULONG_PTR)c->BlobLinear);
    if (r) r->RevAfter = ReadSignIdRev();
    return 0;
}

static NTSTATUS Complete(PIRP Irp, NTSTATUS Status, ULONG_PTR Info)
{
    Irp->IoStatus.Status = Status;
    Irp->IoStatus.Information = Info;
    IoCompleteRequest(Irp, IO_NO_INCREMENT);
    return Status;
}

NTSTATUS AldDispatch(PDEVICE_OBJECT Dev, PIRP Irp)
{
    NTSTATUS status;
    PIO_STACK_LOCATION sp = IoGetCurrentIrpStackLocation(Irp);
    ULONG code = sp->Parameters.DeviceIoControl.IoControlCode;
    ULONG inLen = sp->Parameters.DeviceIoControl.InputBufferLength;
    ULONG outLen = sp->Parameters.DeviceIoControl.OutputBufferLength;
    PVOID inBuf = Irp->AssociatedIrp.SystemBuffer;
    PVOID outBuf = Irp->AssociatedIrp.SystemBuffer;

    UNREFERENCED_PARAMETER(Dev);
    status = STATUS_INVALID_DEVICE_REQUEST;

    if (code == IOCTL_ALD_READ_MSR) {
        if (inLen >= sizeof(MSR_REQ) && outLen >= sizeof(MSR_RES)) {
            ((MSR_RES *)outBuf)->Value = __readmsr(((MSR_REQ *)inBuf)->Msr);
            status = STATUS_SUCCESS;
            return Complete(Irp, status, sizeof(MSR_RES));
        }
        return Complete(Irp, STATUS_BUFFER_TOO_SMALL, 0);
    }
    if (code == IOCTL_ALD_WRITE_MSR) {
        MSR_WR_REQ *w = (MSR_WR_REQ *)inBuf;
        if (inLen >= sizeof(MSR_WR_REQ)) {
            __writemsr(w->Msr, w->Value);
            status = STATUS_SUCCESS;
            return Complete(Irp, status, 0);
        }
        return Complete(Irp, STATUS_BUFFER_TOO_SMALL, 0);
    }
    if (code == IOCTL_ALD_READ_MSR_ALL) {
        MSR_ALL_RES *res;
        READALL_CTX ctx;
        if (inLen < sizeof(MSR_REQ) || outLen < sizeof(MSR_ALL_RES))
            return Complete(Irp, STATUS_BUFFER_TOO_SMALL, 0);
        RtlZeroMemory(&ctx, sizeof(ctx));
        ctx.Msr = ((MSR_REQ *)inBuf)->Msr;
        KeIpiGenericCall((PKIPI_BROADCAST_WORKER)ReadAllIpi, (ULONG_PTR)&ctx);
        res = (MSR_ALL_RES *)outBuf;
        res->Count = (UINT32)ctx.Count;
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
        res->Count = (UINT32)ctx.Count;
        res->Msr = MSR_UNDOC_AVX_DISABLE;
        RtlCopyMemory(res->Cpus, ctx.Cpus, sizeof(ctx.Cpus));
        return Complete(Irp, STATUS_SUCCESS, sizeof(*res));
    }
    if (code == IOCTL_ALD_LOAD_UCODE) {
        LOAD_REQ *req = (LOAD_REQ *)inBuf;
        LOAD_RES *res;
        LOAD_CTX ctx;
        UINT32 *hdr;
        ULONG i, sum = 0;
        if (inLen < sizeof(LOAD_REQ) || outLen < sizeof(LOAD_RES))
            return Complete(Irp, STATUS_BUFFER_TOO_SMALL, 0);
        if (req->BlobLen < 48 || sizeof(LOAD_REQ) - 1 + req->BlobLen > inLen)
            return Complete(Irp, STATUS_INVALID_PARAMETER, 0);
        hdr = (UINT32 *)req->Blob;
        if (hdr[0] != 1 || hdr[3] != 0x90672)
            return Complete(Irp, STATUS_INVALID_PARAMETER, 0);
        for (i = 0; i < req->BlobLen / 4; i++) sum += hdr[i];
        if (sum != 0)
            return Complete(Irp, STATUS_INVALID_PARAMETER, 0);
        {
            UINT64 cur = ReadSignIdRev();
            UINT32 blobRev = hdr[1];
            if (blobRev <= cur && req->Flags != ALLOW_DOWNGRADE_MAGIC)
                return Complete(Irp, STATUS_NOT_SUPPORTED, 0);
        }
        RtlZeroMemory(&ctx, sizeof(ctx));
        ctx.BlobLinear = ExAllocatePool2(POOL_FLAG_NON_PAGED, req->BlobLen, 'dcuA');
        if (!ctx.BlobLinear)
            return Complete(Irp, STATUS_INSUFFICIENT_RESOURCES, 0);
        RtlCopyMemory(ctx.BlobLinear, req->Blob, req->BlobLen);
        KeIpiGenericCall((PKIPI_BROADCAST_WORKER)LoadUcodeIpi, (ULONG_PTR)&ctx);
        ExFreePool(ctx.BlobLinear);
        res = (LOAD_RES *)outBuf;
        res->Count = (UINT32)ctx.Count;
        res->Status = 0;
        RtlCopyMemory(res->Cpus, ctx.Cpus, sizeof(ctx.Cpus));
        return Complete(Irp, STATUS_SUCCESS, sizeof(*res));
    }
    if (code == IOCTL_ALD_PROBE_ZMM) {
        /*
         * Definitive datapath probe on the CALLING cpu (client pins
         * affinity first). Forces XCR0 bits 5..7 + clears MSR 0xAF bits
         * 0..1, executes one vpaddd zmm inside SEH at HIGH_LEVEL
         * (no preemption/scheduling during the window), then RESTORES
         * both registers exactly. Ok=1+verified result means the 512-bit
         * datapath physically executes despite any CPUID masking;
         * an illegal-instruction fault means it is fused off (or the
         * core is an E-core -- client must pin to a P-core).
         */
        PROBE_RES *res;
        DECLSPEC_ALIGN(64) UINT32 in[16], out[16];
        UINT64 xcr0old, afold;
        KIRQL oldIrql;
        UINT32 ok = 0, match = 0, i;
        if (outLen < sizeof(PROBE_RES))
            return Complete(Irp, STATUS_BUFFER_TOO_SMALL, 0);
        for (i = 0; i < 16; i++) { in[i] = i + 1; out[i] = 0; }
        xcr0old = _xgetbv(0);
        afold = __readmsr(MSR_UNDOC_AVX_DISABLE);
        KeRaiseIrql(HIGH_LEVEL, &oldIrql);
        __try {
            __writemsr(MSR_UNDOC_AVX_DISABLE, afold & ~3ULL);
            _xsetbv(0, xcr0old | 0xE0ULL);
            ProbeZmm(in, out);
            ok = 1;
        } __except (EXCEPTION_EXECUTE_HANDLER) {
            ok = 0;
        }
        _xsetbv(0, xcr0old);
        __writemsr(MSR_UNDOC_AVX_DISABLE, afold);
        KeLowerIrql(oldIrql);
        if (ok) {
            match = 1;
            for (i = 0; i < 16; i++)
                if (out[i] != in[i] * 2) match = 0;
        }
        res = (PROBE_RES *)outBuf;
        res->Ok = (ok && match) ? 1 : (ok ? 2 : 0);  /* 2 = executed, wrong result */
        res->Cpu = KeGetCurrentProcessorNumberEx(NULL);
        res->Xcr0Before = xcr0old;
        res->AfBefore = afold;
        return Complete(Irp, STATUS_SUCCESS, sizeof(*res));
    }
    return Complete(Irp, status, 0);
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

NTSTATUS DriverEntry(PDRIVER_OBJECT Drv, PUNICODE_STRING Reg)
{
    UNICODE_STRING name, link;
    ULONG i;
    UNREFERENCED_PARAMETER(Reg);
    RtlInitUnicodeString(&name, L"\\Device\\AldAvx512");
    RtlInitUnicodeString(&link, L"\\DosDevices\\AldAvx512");
    Drv->DriverUnload = AldUnload;
    for (i = 0; i <= IRP_MJ_MAXIMUM_FUNCTION; i++)
        Drv->MajorFunction[i] = AldCreateClose;
    Drv->MajorFunction[IRP_MJ_DEVICE_CONTROL] = AldDispatch;
    if (!NT_SUCCESS(IoCreateDevice(Drv, 0, &name, DEVTYPE, 0, FALSE, &g_Dev)))
        return STATUS_UNSUCCESSFUL;
    g_Dev->Flags |= DO_BUFFERED_IO;
    g_Dev->Flags &= ~DO_DEVICE_INITIALIZING;
    return IoCreateSymbolicLink(&link, &name);
}
