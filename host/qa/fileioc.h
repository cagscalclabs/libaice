/* Host-only FILEIOC shim for the compiled-pack regression test. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef int32_t int24_t;
typedef uint32_t uint24_t;
static unsigned char vars[16][65536];
static unsigned sizes[16], parts;
static int ti_Open(const char *name, const char *mode) {
    if (*mode == 'r')
        for (unsigned i = 0; i < parts; ++i)
            if (!strncmp(name, (char *)vars[i]+60, 8)) return i+1;
    return 0;
}
#define ti_Close(h) ((void)0)
#define ti_GetSize(h) (sizes[(h)-1]-76)
#define ti_GetDataPtr(h) (vars[(h)-1]+74)
#define ti_Read(...) 0
#define ti_Write(...) 0
#define ti_Detect(...) NULL
