#include <windows.h>
#include <stdint.h>

typedef long (__cdecl *pegasus_seh_fn)(void *ctx);

static DWORD pegasus_seh_filter(
    EXCEPTION_POINTERS *ep,
    uint32_t *out_code,
    uint64_t *out_addr
) {
    if (ep && ep->ExceptionRecord) {
        if (out_code) {
            *out_code = (uint32_t)ep->ExceptionRecord->ExceptionCode;
        }
        if (out_addr) {
            *out_addr = (uint64_t)(uintptr_t)ep->ExceptionRecord->ExceptionAddress;
        }
    }
    return EXCEPTION_EXECUTE_HANDLER;
}

/*
 * Invokes `fn(ctx)` inside a Windows Structured Exception Handling (`__try`/`__except`)
 * frame so hardware exceptions (such as `0xC0000005` inside `amdxc64.dll` during PSO
 * compilation) are cleanly isolated and reported back to Rust instead of crashing the
 * entire process to desktop.
 *
 * Returns `S_OK` when `fn` returns normally (caller inspects its Rust result inside `ctx`),
 * or `E_FAIL` with `*out_exception_code` / `*out_exception_addr` populated on SEH fault.
 */
long pegasus_seh_invoke(
    pegasus_seh_fn fn,
    void *ctx,
    uint32_t *out_exception_code,
    uint64_t *out_exception_addr
) {
    uint32_t caught_code = 0;
    uint64_t caught_addr = 0;
    if (out_exception_code) {
        *out_exception_code = 0;
    }
    if (out_exception_addr) {
        *out_exception_addr = 0;
    }
    __try {
        return fn(ctx);
    } __except (pegasus_seh_filter(GetExceptionInformation(), &caught_code, &caught_addr)) {
        if (out_exception_code) {
            *out_exception_code = caught_code;
        }
        if (out_exception_addr) {
            *out_exception_addr = caught_addr;
        }
        return (long)E_FAIL;
    }
}
