#include <tice.h>
#include <string.h>
#include <libaice.h>
static char answer[384];
static int check(const char *query, const char *prefix) {
    return ai_Request(query,answer,sizeof answer,NULL,NULL)==AI_OK && !strncmp(answer,prefix,strlen(prefix));
}
int main(void) {
    const ai_options_t opts = {.size=sizeof opts,.mode=AI_MODE_CHAT,.reasoning=AI_REASONING_NORMAL,.pack=
#ifdef VERIFY_LEVELS
        "CYBER1"
#else
        "CYBER"
#endif
    };
    char *marker = (char*)lcd_Ram + 320*240*2 - 13;
    unsigned char status = ai_Init(&opts);
    if (!status) {
#ifdef VERIFY_LEVELS
        ai_pack_info_t item;
        if (ai_ScanPacks(&item,1)!=1 || strcmp(item.name,"CYBER1") ||
            item.n_parts!=3 || item.n_cores<354 ||
            strcmp(item.desc,"Installed levels: 1, 2, 3")) status = 40;
        else if (!check("could you please define a firewall","Firewalls are hardware")) status = 54;
        else if (!check("what is a firewll","Firewalls are hardware")) status = 41;
        else if (!check("more detail","Firewalls prevent")) status = 42;
        else if (!check("support","Firewalls monitor")) status = 44;
        else if (!check("solve for x: 2(x+1) = 10","x = 4.")) status = 45;
        else if (!check("solve for x in -2x+8=32","x = -12.")) status = 51;
        else if (!check("how did you get that","Collect terms: -2x = 24.")) status = 53;
        else if (!check("tell me how to find x in -2x+8=32","Collect terms: -2x = 24.")) status = 52;
        else if (!check("what is malware","Malware is")) status = 46;
        else if (ai_SaveContext("AIMEM") != AI_OK || ai_Forget() != AI_OK) status = 47;
        else if (!check("repeat","Ask about a topic")) status = 48;
        else if (ai_LoadContext("AIMEM") != AI_OK || !check("repeat","Malware is")) status = 49;
        else if (!check("back","Firewalls monitor")) status = 50;
        /* Topic memory: requests, a switch and a miss that stays on topic. */
        else if (!check("what rules does it use","Firewalls use rules")) status = 55;
        else if (!check("what is phishing","Phishing is a social")) status = 56;
        else if (!check("what does it steal","Phishing is a common")) status = 57;
        else if (!check("what about malware","Malware is")) status = 58;
        else if (!check("what are the types","Nothing indexed on that for malware")) status = 59;
        else if (ai_Forget() != AI_OK || !check("what does it steal","Ask about a topic")) status = 60;
        /* Teach a fact, then use it in new chats with and without the pack. */
        else if (!check("what is the router password","No matching")) status = 61;
        else if (ai_Train("The router password is under the desk.",
                          "> what is the router password\nNo matching entry in this pack.\n","CYBER1") != AI_OK) status = 62;
        else if (!check("where is the router password","The router password is under")) status = 63;
        else if (!check("what is a firewall","Firewalls are hardware")) status = 64;
        else if (ai_Train("My locker number is 42.",NULL,NULL) != AI_OK) status = 65;
        else if (!check("what is my locker number","My locker number is 42.")) status = 66;
        else {
            const ai_options_t general = {.size=sizeof general,.mode=AI_MODE_CHAT,
                .reasoning=AI_REASONING_NORMAL,.pack=AI_GENERAL_TRAINING};
            if (ai_Init(&general) != AI_OK) status = 67;
            else if (!check("locker number","My locker number is 42.")) status = 68;
            else if (!check("where is the router password","No matching")) status = 69;
        }
#else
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
#endif
        ai_Close();
    }
    if (!status) memcpy(marker,"AISMOKE PASS",13);
    else {marker[0]=status;memcpy(marker+1,answer,12);}
    while(!os_GetCSC()) {}
    return 0;
}
