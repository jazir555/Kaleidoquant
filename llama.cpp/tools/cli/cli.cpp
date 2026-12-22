#include "arg.h"
#include "common.h"
#include "log.h"

#include "cli-context.h"

#include <signal.h>
#include <thread>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#include <tlhelp32.h> // Toolhelp parent lookup for the Kaleidoscope watchdog (excluded by WIN32_LEAN_AND_MEAN)
#endif

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__)) || defined (_WIN32)
static void signal_handler(int) {
    if (cli_context::interrupted().load()) {
        // second Ctrl+C - exit immediately
        // make sure to clear colors before exiting (not using LOG or console.cpp here to avoid deadlock)
        fprintf(stdout, "\033[0m\n");
        fflush(stdout);
        std::exit(130);
    }
    cli_context::interrupted().store(true);
}
#endif

// Kaleidoscope parent-death watchdog.
//
// run_llama.ps1 (and any launcher) sets KALEIDOSCOPE_PARENT_WATCH=1 so that
// a killed wrapper shell cannot leave llama-cli orphaned and burning CPU /
// disk across runs. A detached thread resolves the parent pid via a Toolhelp
// snapshot (NtQueryInformationProcess is unusable here: MSYS2 zeroes its
// fields, and the NTSTATUS/LONG mismatch breaks the MSYS build -- hence
// Toolhelp only), opens the parent, then polls GetExitCodeProcess until the
// parent is no longer STILL_ACTIVE. When the parent dies the child _exit()s
// immediately -- no atexit handlers, no destructors, so it cannot deadlock
// in the middle of a model load.
//
// Guarded by __MSYS__-safe plain _WIN32: no MSYS-specific APIs are used, so
// the same code compiles under MSVC and MSYS2.
#if defined(_WIN32)
static void kaleidoscope_parent_watch_start() {
    if (!getenv("KALEIDOSCOPE_PARENT_WATCH")) {
        return;
    }
    std::thread([] {
        DWORD const self_pid = GetCurrentProcessId();
        DWORD parent_pid = 0;
        HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if (snap != INVALID_HANDLE_VALUE) {
            PROCESSENTRY32 pe;
            pe.dwSize = sizeof(pe);
            if (Process32First(snap, &pe)) {
                do {
                    if (pe.th32ProcessID == self_pid) {
                        parent_pid = pe.th32ParentProcessID;
                        break;
                    }
                } while (Process32Next(snap, &pe));
            }
            CloseHandle(snap);
        }
        if (!parent_pid) {
            return;
        }
        fprintf(stderr, "[watchdog] armed check: env set, ppid=%lu self=%lu\n",
                (unsigned long) parent_pid, (unsigned long) self_pid);
        HANDLE hParent = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, parent_pid);
        fprintf(stderr, "[watchdog] parent handle=%p gle=%u\n",
                (void *) hParent, (unsigned long) GetLastError());
        if (hParent) {
            // Holding the handle keeps the parent process object alive, so
            // GetExitCodeProcess reports STILL_ACTIVE while it lives and the
            // real exit code once it terminates.
            for (;;) {
                Sleep(500);
                DWORD code = STILL_ACTIVE;
                if (!GetExitCodeProcess(hParent, &code) || code != STILL_ACTIVE) {
                    break;
                }
            }
            CloseHandle(hParent);
        } else {
            // Could not open the parent (already gone, or access denied):
            // fall back to polling the pid table for liveness.
            for (;;) {
                Sleep(500);
                HANDLE snap2 = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
                bool alive = false;
                if (snap2 != INVALID_HANDLE_VALUE) {
                    PROCESSENTRY32 pe2;
                    pe2.dwSize = sizeof(pe2);
                    if (Process32First(snap2, &pe2)) {
                        do {
                            if (pe2.th32ProcessID == parent_pid) {
                                alive = true;
                                break;
                            }
                        } while (Process32Next(snap2, &pe2));
                    }
                    CloseHandle(snap2);
                }
                if (!alive) {
                    break;
                }
            }
        }
        _exit(137);
    }).detach();
}
#endif // _WIN32

// satisfies -Wmissing-declarations
int llama_cli(int argc, char ** argv);

int llama_cli(int argc, char ** argv) {
    common_params params;

    params.verbosity = LOG_LEVEL_ERROR; // by default, less verbose logs

#if defined(_WIN32)
    kaleidoscope_parent_watch_start();
#endif

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_CLI)) {
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
    struct sigaction sigint_action;
    sigint_action.sa_handler = signal_handler;
    sigemptyset (&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT, &sigint_action, NULL);
    sigaction(SIGTERM, &sigint_action, NULL);
#elif defined (_WIN32)
    auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
        return (ctrl_type == CTRL_C_EVENT) ? (signal_handler(SIGINT), true) : false;
    };
    SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif

    cli_context ctx_cli(params);

    if (!ctx_cli.init()) {
        return 1;
    }

    return ctx_cli.run();
}
