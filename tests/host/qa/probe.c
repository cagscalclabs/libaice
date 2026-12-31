#include "../../../src/lib/hypernet.c"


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
        if (ai_Request(q, answer, sizeof answer, NULL, NULL) != AI_OK) return 4;
        puts(answer);
    }
    return 0;
}
