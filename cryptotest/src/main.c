// CE check of the library's SHA-3 and ML-DSA-44 verify against host
// references (host/cryptocheck.py). Test builds of the library only.
#include <tice.h>
#include <fileioc.h>
#include <string.h>
#include <time.h>
#include <stdint.h>

void ai_Shake(int rate, const void *in, size_t len, void *out, size_t outlen);
uint8_t ai_MlDsaVerify(const void *pk, const void *sig, const void *msg, size_t mlen,
                       const void *ctx, uint8_t clen, void *ws);

#define MAXVEC 32
static unsigned char in[600];
static unsigned char ws[6444];
static struct {
    unsigned char out[4][320];
    uint8_t nvec;
    uint8_t res[MAXVEC];        // 0 valid, 6 invalid, 0xEE file missing
    uint32_t ticks[MAXVEC];
    char mark[12];
} r;

int main(void) {
    for (unsigned i = 0; i < sizeof in; ++i) in[i] = (unsigned char)(i * 7 + 3);
    ai_Shake(168, in, 0, r.out[0], 32);        // SHAKE128("")
    ai_Shake(136, in, 0, r.out[1], 32);        // SHAKE256("")
    ai_Shake(168, in, 600, r.out[2], 320);     // several blocks in and out
    ai_Shake(136, in, 136, r.out[3], 320);     // exactly one block in

    static const char *files[] = {"MDVEC1", "MDVEC2", "MDVEC3", "MDVEC4"};
    for (unsigned f = 0; f < 4; ++f) {
        uint8_t h = ti_Open(files[f], "r");
        if (!h) {
            if (r.nvec < MAXVEC) r.res[r.nvec++] = 0xEE;
            continue;
        }
        const uint8_t *p = ti_GetDataPtr(h);
        unsigned n = *p++;
        while (n-- && r.nvec < MAXVEC) {
            uint8_t expect = p[0];
            size_t mlen = p[1] | (p[2] << 8);
            uint8_t clen = p[3];
            const uint8_t *pk = p + 4, *sig = pk + 1312, *ctx = sig + 2420, *msg = ctx + clen;
            (void)expect;
            clock_t t0 = clock();
            r.res[r.nvec] = ai_MlDsaVerify(pk, sig, msg, mlen, ctx, clen, ws);
            r.ticks[r.nvec++] = (uint32_t)(clock() - t0);
            p = msg + mlen;
            memcpy((char *)lcd_Ram + 320 * 240 * 2 - sizeof r, &r, sizeof r);
        }
        ti_Close(h);
    }
    memcpy(r.mark, "CRYPTO DONE", 12);
    memcpy((char *)lcd_Ram + 320 * 240 * 2 - sizeof r, &r, sizeof r);
    while (!os_GetCSC()) {}
    return 0;
}
