#include "../../../src/lib/hypernet.c"


/* Keep the chat the way AICHAT passes it to ai_Train. */
static char history[4096];
static void remember(const char *prefix, const char *text) {
    size_t n = strlen(history), m = strlen(text)+4;
    if (n+m >= sizeof history) history[n = 0] = 0;
    sprintf(history+n, "%s%.*s\n", prefix, (int)strcspn(text,"\n"), text);
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 17) return 1;
    for (int i = 1; i < argc; ++i) {
        FILE *f = fopen(argv[i], "rb");
        if (!f) return 2;
        sizes[parts] = fread(vars[parts], 1, 65536, f);
        fclose(f);
        ++parts;
    }
    ai_options_t opts = {0};
    opts.size = sizeof opts;
    opts.mode = AI_MODE_CHAT;
    opts.reasoning = AI_REASONING_NORMAL;
    opts.pack = (char *)vars[0]+60;
    if (ai_Init(&opts) != AI_OK) return 3;
    char q[1024], answer[384];
    while (fgets(q, sizeof q, stdin)) {
        if (!strcmp(q,"/new\n")) {
            /* Start a fresh chat without reopening the packs. */
            if (ai_Forget() != AI_OK) return 5;
            history[0] = 0;
            continue;
        }
        if (!strncmp(q,"/train ",7) || !strncmp(q,"/general ",9)) {
            /* Print the status. /general ignores the open subject. */
            const char *text = strchr(q,' ')+1;
            q[strcspn(q,"\n")] = 0;
            printf("%u\n", ai_Train(text, history, q[1]=='t' ? opts.pack : NULL));
            continue;
        }
        if (!strncmp(q,"/open ",6)) {
            static char name[9];
            sscanf(q+6, "%8s", name);
            opts.pack = name;
            history[0] = 0;
            printf("%u\n", ai_Init(&opts));
            continue;
        }
        if (!strncmp(q,"/room ",6)) {
            sscanf(q+6, "%u", &write_budget);
            continue;
        }
        if (ai_Request(q, answer, sizeof answer, NULL, NULL) != AI_OK) return 4;
        puts(answer);
        remember("> ", q);
        remember("", answer);
    }
    return 0;
}
