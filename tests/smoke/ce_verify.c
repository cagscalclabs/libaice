#include <tice.h>
#include <string.h>
#include <libaice.h>
static char answer[384];
static int check(const char *query, const char *prefix) {
    return ai_Request(query,answer,sizeof answer,NULL,NULL)==AI_OK && !strncmp(answer,prefix,strlen(prefix));
}
int main(void) {
    const ai_options_t opts = {.size=sizeof opts,.mode=AI_MODE_CHAT,.reasoning=AI_REASONING_NORMAL,.pack="CYBER"};
    char *marker = (char*)lcd_Ram + 320*240*2 - 13;
    unsigned char status = ai_Init(&opts);
    if (!status) {
        if (!check("what is a firewll","A firewall monitors")) status = 21;
        else if (!check("give me an example","For example")) status = 22;
        else if (!check("which device blocks unwanted packets","A firewall monitors")) status = 23;
        else if (!check("which service blocks malicious HTTP requests","A WAF filters")) status = 24;
        else if (!check("tell me about road traffic rules","No matching")) status = 25;
        else if (!check("what prevents unauthorized network connections","A firewall monitors")) status = 26;
        else if (!check("what is a firewalx","A firewall monitors")) status = 27;
        else if (!check("what is a firewlx","No matching")) status = 28;
#ifdef VERIFY_LANG
        else if (!check("explain a firewall simply","A firewall monitors incoming and outgoing network traffic.")) status = 29;
        else if (!check("what does it monitor","Incoming and outgoing network traffic.")) status = 30;
        else if (!check("what does it store","That detail")) status = 31;
        else if (!check("explain a firewall with an example","A firewall monitors incoming and outgoing network traffic. For example,")) status = 32;
#endif
        ai_Close();
    }
    if (!status) memcpy(marker,"AISMOKE PASS",13);
    else {marker[0]=status;memcpy(marker+1,answer,12);}
    while(!os_GetCSC()) {}
    return 0;
}
