/* Host-only FILEIOC shim for the compiled-pack regression test. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef int32_t int24_t;
typedef uint32_t uint24_t;
#define SHIM_VARS 20
static unsigned char vars[SHIM_VARS][65536+76];
static unsigned sizes[SHIM_VARS], offsets[SHIM_VARS], parts;
static unsigned write_budget = ~0u;  /* bytes left in the simulated RAM */
static int ti_Open(const char *name, const char *mode) {
    unsigned i = 0;
    while (i < parts && strncmp(name, (char *)vars[i]+60, 8)) ++i;
    if (i == parts) {
        if (*mode == 'r' || parts == SHIM_VARS) return 0;
        strncpy((char *)vars[parts++]+60, name, 8);
        sizes[i] = 76;
    }
    if (*mode == 'w') sizes[i] = 76;
    offsets[i] = 0;
    return i+1;
}
static size_t ti_Write(const void *data, size_t size, size_t count, int h) {
    unsigned at = offsets[h-1], n = size*count;
    if (n > write_budget || at+n > 65512) return 0;
    write_budget -= n;
    memcpy(vars[h-1]+74+at, data, n);
    offsets[h-1] += n;
    if (at+n+76 > sizes[h-1]) sizes[h-1] = at+n+76;
    return count;
}
static int ti_Seek(int offset, unsigned origin, int h) {
    if (origin != SEEK_SET || offset < 0 || offset+76u > sizes[h-1]) return EOF;
    offsets[h-1] = offset;
    return 0;
}
#define ti_Close(h) ((void)0)
#define ti_GetSize(h) (sizes[(h)-1]-76)
#define ti_GetDataPtr(h) (vars[(h)-1]+74)
static size_t ti_Read(void *out, size_t size, size_t count, int h) {
    if (offsets[h-1]+size*count+76 > sizes[h-1]) return 0;
    memcpy(out, vars[h-1]+74+offsets[h-1], size*count);
    offsets[h-1] += size*count;
    return count;
}
#define ti_Detect(...) NULL
