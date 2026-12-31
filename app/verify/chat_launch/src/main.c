/* Tiny CEmu test harness: installs libAICE via AICEINST, then launches release AICHAT.8xp. */
#include <ti/vars.h>
#include <tice.h>

static int after_inst(void *data, int retval) {
    (void)data;
    (void)retval;
    os_RunPrgm("AICHAT", NULL, 0, NULL);
    return 0;
}

int main(void) {
    os_RunPrgm("AICEINST", NULL, 0, after_inst);
    return 0;
}
