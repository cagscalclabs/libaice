// Cycle counts for candidate weight formats, read from RAM and from archive.
#include <tice.h>
#include <fileioc.h>
#include <stdlib.h>
#include <string.h>
#include <sys/timers.h>

#define ROWS 384
#define IN4 128              // int4 inputs per row
#define GROUPS 26            // ternary: 130 inputs per row
#define BYTES4 (ROWS * IN4 / 2)
#define BYTEST (ROWS * GROUPS)

void mv4(const uint8_t *w, const uint8_t *act, uint24_t *out, uint24_t rows, uint24_t bytes);
void tern_tables(const int8_t *act, uint8_t *tables, uint24_t groups);
void tern_rows(const uint8_t *codes, const uint8_t *tables, int16_t *out, uint24_t rows);

static uint8_t act4[IN4];
static int8_t actt[GROUPS * 5];
static uint24_t out4[ROWS];
static int16_t outt[ROWS];
static uint8_t space[GROUPS * 512 + 256];
static uint32_t result[8];

static uint32_t rng = 84;
static uint8_t next(void) { rng = rng * 1103515245 + 12345; return rng >> 16; }

static int trit(uint8_t code, uint8_t j) {
    while (j--) code /= 3;
    code %= 3;
    return code == 2 ? -1 : code;
}

static bool check4(const uint8_t *w) {
    for (uint24_t r = 0; r < ROWS; r += 37) {
        uint24_t sum = 0;
        for (uint24_t i = 0; i < IN4; ++i) {
            uint8_t b = w[r * IN4 / 2 + i / 2];
            sum += (i & 1 ? b >> 4 : b & 15) * act4[i];
        }
        if (sum != out4[r]) return false;
    }
    return true;
}

static bool checkt(const uint8_t *w) {
    for (uint24_t r = 0; r < ROWS; r += 37) {
        int16_t sum = 0;
        for (uint24_t g = 0; g < GROUPS; ++g)
            for (uint8_t j = 0; j < 5; ++j)
                sum += trit(w[r * GROUPS + g], j) * actt[g * 5 + j];
        if (sum != outt[r]) return false;
    }
    return true;
}

static uint32_t now(void) { return timer_GetSafe(1, TIMER_UP); }

int main(void) {
    uint8_t *ram = malloc(BYTES4 + BYTEST);
    uint8_t *tables = (uint8_t *)(((uint24_t)space + 255) & ~(uint24_t)255);
    bool ok = ram && ((uint24_t)tables >> 16) == (((uint24_t)tables + GROUPS * 512 - 1) >> 16);
    if (ok) {
        for (uint24_t i = 0; i < BYTES4; ++i) ram[i] = next();
        for (uint24_t i = 0; i < BYTEST; ++i) ram[BYTES4 + i] = next() % 243;
        for (uint24_t i = 0; i < IN4; ++i) act4[i] = next();
        for (uint24_t i = 0; i < GROUPS * 5; ++i) actt[i] = (int8_t)next() >> 1;
        uint8_t h = ti_Open("AIBENCHW", "w");
        ok = h && ti_Write(ram, BYTES4 + BYTEST, 1, h) == 1 && ti_SetArchiveStatus(true, h);
        ti_Close(h);
    }
    const uint8_t *flash = NULL;
    if (ok) {
        uint8_t h = ti_Open("AIBENCHW", "r");
        flash = ti_GetDataPtr(h);
        ti_Close(h);
        ok = flash && !memcmp(flash, ram, BYTES4 + BYTEST);
    }
    timer_Disable(1);
    timer_Set(1, 0);
    timer_Enable(1, TIMER_CPU, TIMER_NOINT, TIMER_UP);
    for (uint8_t pass = 0; ok && pass < 2; ++pass) {
        const uint8_t *w = pass ? flash : ram;
        uint32_t t = now();
        for (uint24_t r = 0; r < ROWS; r += 128)
            mv4(w + r * IN4 / 2, act4, out4 + r, 128, IN4 / 2);
        result[1 + pass] = now() - t;
        ok = check4(w);
        if (!ok) result[0] |= 2 << (2 * pass);
        t = now();
        tern_tables(actt, tables, GROUPS);
        result[3] = now() - t;
        t = now();
        for (uint24_t r = 0; r < ROWS; r += 128)
            tern_rows(w + BYTES4 + r * GROUPS, tables, outt + r, 128);
        result[4 + pass] = now() - t;
        if (!checkt(w + BYTES4)) { result[0] |= 4 << (2 * pass); ok = false; }
    }
    timer_Disable(1);
    result[0] |= ok;
    result[6] = BYTES4;
    result[7] = BYTEST;
    os_ClrHome();
    os_PutStrFull(ok ? "AIBENCH DONE" : "AIBENCH FAIL");
    char *mark = (char *)lcd_Ram + 320 * 240 * 2 - 13;
    memcpy(mark - sizeof result, result, sizeof result);
    memcpy(mark, "AIBENCH DONE", 13);
    while (!os_GetCSC()) {}
    return 0;
}
