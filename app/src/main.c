/* Info screen when libAICE is opened directly from the TI-OS [APPS] menu. */
#include "aice_internal.h"
#include <ti/getcsc.h>
#include <ti/screen.h>

int main(void) {
    os_ClrHome();
    os_PutStrFull("libAICE v8 Flash App");
    os_NewLine();
    os_PutStrFull("1.48M 2-bit Transformer");
    os_NewLine();
    os_PutStrFull("+ Weighted Knowledge Bank");
    os_NewLine();
    os_PutStrFull("+ Symbolic Math Router");
    os_NewLine();
    os_NewLine();
    os_PutStrFull("Run prgmAICHAT to chat.");
    os_NewLine();
    os_PutStrFull("Press any key to exit.");
    while (os_GetCSC()) {}
    while (!os_GetCSC()) {}
    return 0;
}
