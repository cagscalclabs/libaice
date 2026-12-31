# libaice handoff

**Start at the Latest direction section at the end.** Earlier failures are resolved.

Read DIRECTIONS.md first. Update this file after each milestone or blocker,
including failed experiments and the next command. Keep changes in this repo.
Use the rtk command prefix per /Users/acagliano/.codex/RTK.md. The starting
files were untracked. No commits made. Keep ROMs and library bundles local.

## 2026-12-28, scaffold

- Built the original stubs with `rtk make -B`. Inspected bin/libaice.lib
  and smoke/obj/crt.h. LIBAICE version 0 imports Init, Prompt, Forget, Close
  at 0, 3, 6, 9. The AppVar transfer file is 104 bytes.
- Added `rtk make smoke` for AISMOKE.8xp. Checks repeated status results,
  all 128 output bytes and both guards, SP and IX across each lifecycle.
  smoke/obj/lto.s shows capacity, output and input pushed in that order,
  three pops after Prompt, result in A and IX frame accesses.
- First CEmu attempt failed with flash write resets and CRC AC15B238.
  Reproduce by copying ~/Tools/tistuff/clibs.8xg, bin/libaice.8xv and
  smoke/autotest.json to smoke/bin/ after building, then run
  `rtk env AUTOTESTER_ROM=$HOME/Tools/tistuff/ti84pce_5.4.0.0034.rom cemu-autotester -d -s smoke/bin/autotest.json`.
  Next inspect LibLoad compatibility and marker. Host policy still pending.
- No training until catalog agreement. No runtime inference, save handling
  or hardware validation. Keep the calculator library in eZ80 assembly.

### Emulator resolved

The new snapshot.s needed explicit ADL mode. The linked stores had two-byte
addresses, causing resets. With ADL enabled, CEmu dumped exactly the 13
expected bytes (AISMOKE PASS and NUL). Used CEmu's CRC 228D62C1 for those
bytes. The original library needed no changes. Re-run with

    rtk make emulate CLIBS=$HOME/Tools/tistuff/clibs.8xg AUTOTESTER_ROM=$HOME/Tools/tistuff/ti84pce_5.4.0.0034.rom

The ignored smoke/bin directory can contain stale debug dumps. Use the test
result from the current run. Next implement and test the host rule baseline.

## Current handoff, 2026-12-28

**Next decision for the user and educator** — review the five replies below
and the contexts in which they appear. Do not train before agreement.
Record any changes here and update both host/policy.py and the independent
byte fixture in host/test_policy.py. Then design original labeled sessions
and split manifests per DIRECTIONS.md before training the first candidate.

### Proposed catalog and predecessor review

| ID | Complete reply | Allowed context |
| --- | --- | --- |
| 0 | What have you tried so far? | Any predecessor. Fixed fallback for checks, signals, unknowns, ambiguity or follow-up without prior coaching. |
| 1 | What would you like to practice? | Any predecessor, exact greeting only. |
| 2 | What are you trying to isolate? | Narrow algebra request, fewer than two hints, previous action other than 2. |
| 3 | Which approach would you like to try? | Explicit confusion or help request, fewer than two hints, previous action other than 3. |
| 4 | Which part of your approach felt uncertain? | Follow-up after a hint, immediate repeat of a coaching action or exhausted hint budget on a coaching request. |

Only 2 and 3 consume hints. No question names an operand, ranks choices,
checks correctness or advances through a worked sequence. Action 2 assumes
an isolation goal and may be too specific for general algebra. Review that
wording especially. Action 4 may sound repetitive. A reader can assign
meaning to any question, including a fallback. This catalog cannot control
that interpretation. No educator approval or exam eligibility claimed.

### Implementation and verification

- `rtk make test` passed 7 tests on Python 3.13.5. Tests cover all 12 valid
  states by 5 input classes, all 5 predicted IDs at both confidence levels,
  exact replies, candidate swaps, role and signal attacks, indirect and
  multilingual requests, repeated turns, fresh states, malformed state,
  capacities, lengths and 1,000 deterministic random inputs.
- `rtk make -B emulate` with the paths above passed 1/1 on OS 5.4.0.0034.
  AISMOKE.8xp is 802 bytes. CEdev linker warns about missing .note.GNU-stack
  on toolchain objects. No hardware run. No changes to other CE projects.
- host/policy.py accepts bytes excluding the terminator. It returns a new
  immutable state and NUL-terminated reply together (reply first), or raises
  ValueError without mutating caller state. It does not emulate C pointers.
  Only hint count and last action survive. Reset means constructing State().
  There is no AppVar implementation or save corruption test yet.
- Conservative baseline only. Whole-turn ASCII allowlist and narrow equation
  grammar emit one intent plus END, with fallback on excess words or extra
  text. This is not the proposed 64-token model scanner. No timing guarantees.
  Optional test predictions can only match the rule or fall back. For a real
  model comparison, review which additional actions are safe per context
  before expanding that mask. The Python catalog is not embedded in the CE
  library yet. No weights, decoder, training data or persistence.
- README.md describes the build targets. makefile and .gitignore cover
  generated files. Keep smoke/bin local, including the copied clibs bundle.
  All source files remain untracked as in the initial working tree. Preserve
  them when switching agents. No git commit has been requested.

## Latest direction from user, 2026-12-28 — read before catalog review

The user wants configurable conversation style and context at initialization,
a lightweight built-in foundation for conversation and high school math and
science, and optional subject AppVars through ai_Extend(pack_name). Requested
subjects include programming, eZ80 assembly and defensive calculator security.
They want to explore identifying potential malware when prompted. This expands
the scope beyond the five proposed replies. Those remain unapproved.

### Proposed design pending agreement

- Keep ai_Init(void) for defaults. Append ai_InitEx(const ai_config_t *config)
  and ai_Extend(const char *pack_name) after the four existing exports.
  Proposed fields are struct size, style and history depth (0–8 prior actions).
  Copy config on init. No caller-owned transcript buffer. Track hint limits
  independently even at depth zero. Same config is idempotent, changed config
  requires close. Style only selects reviewed wording. Keep the neutral reply
  identical across styles and packs.
- Train offline. Attach compatible read-only compressed weights by AppVar name
  for this session. Start with one optional pack alongside the core. A successful
  replacement drops incompatible domain history and preserves hint limits.
  A failed extension leaves the current pack and state intact. Validate name,
  format, sizes, offsets, core compatibility and allowed action IDs. Recheck
  data after movable storage changes. Never trust a checksum as authorization.
  Keep reviewed text and transition rules in the library. New subjects needing
  new wording require a catalog update. No pack-supplied code or display text.
- Separate security coaching from an optional static inspection report. A
  conversational prompt cannot establish what an installed program does.
  Decide whether the user wants pasted source, named program inspection or
  both. Keep any findings outside the tutoring reply path, inspect read-only,
  never run the target, report evidence and uncertainty, never certify safety.
  No detection accuracy claims until independently evaluated.
- Open decisions include style defaults, simultaneous pack count, inspection
  scope, hint specificity, catalog scale and storage budget. No ABI changes
  or implementation in this design update. Next prototype configuration and
  pack selection on host, test corrupt packs, replacement and context limits,
  then review the expanded catalog with the user before training.

### User correction — signed pack permissions

The user wants trusted security packs to give direct risk assessments when
asked. Preserve ordinary hint-only behavior. Proposed scope for v1 follows.

- Authorize the exact pack content. Any app may request a scan with a verified
  pack. No caller flag, name, prompt, saved state or global privileged mode.
  A trusted issuer signs a canonical manifest plus payload offline. Bind the
  format, pack ID, version, core compatibility, capability bits, sizes and all
  data. Pin public keys and per-key capability limits in the core. Keep private
  keys off-device and out of the repository. Evaluate Ed25519 (RFC 8032)
  against CE code, RAM and latency budgets before committing to a verifier.
- Unsigned packs have coaching permissions only. Reject failed signatures,
  unauthorized grants and incompatible packs atomically. Ensure bytes used
  match verified bytes even after AppVar replacement. Never persist authority.
- SECURITY_REPORT permits only reviewed findings tied to an actual read-only
  inspection of the selected target. Handle "is this bad?" with those findings
  or request a target. Never apply permissions to another pack or math prompt.
  No general text override. No clean bill of health on incomplete evidence.
- Signatures allow exact copies. They cannot identify a unique installation,
  prevent rollback alone or protect against a patched verifier or hostile
  code controlling its memory. Decide separately if caller identity is required.
  Test copied signatures on changed data, swapped targets, stale reports,
  mixed packs, unknown keys, unauthorized capabilities and corrupted saves.
  Design only. No signing keys generated, no runtime changes.

### Latest direction — per-request packs and developer replies (supersedes ai_Extend)

User selected one named external pack per prompt, optional community packs,
educational vs trusted developer permissions, short source and named-program
inspection where practical, and small single-AppVar packs. No multiple active
packs. Proposed C signature (not exported yet) follows the existing prefix.

    uint8_t ai_PromptEx(const char *input, char *output, size_t capacity,
                        const char *pack_name);

Ordinary ai_Prompt always uses core rules. Only the selected signed developer
pack may give direct answers. Educational packs preserve the tutoring rules.
Keep ai_InitEx as a separate proposal. No change to original four ABI stubs.

- Ran `rtk make test` on Python 3.13.5 with cryptography 50.0.2, 11/11 passed.
  host/packs.py and host/test_packs.py demonstrate a single verified cache
  entry, content and name binding, replacement, failure atomicity, wrong
  signing key, single-byte changes across the entire fixture and no privilege
  transfer. Tests generate temporary keys in memory. No publisher key exists.
- Experimental LAP1 raw payload has a 15-byte little-endian header, empty
  educational fixture or one exact developer Q/A pair plus Ed25519 signature.
  Demo only. No TI container, weights, scanner or on-device verifier. Signed
  authors control the pair's content. Require publisher review before signing.
  Unknown developer prompts use core fallback. Host compares full immutable
  bytes on cache hits. CE needs bounded verification and memory measurements.
  60 KiB is a provisional ceiling, not a verified OS limit or a RAM budget.
- Next agree on direct developer answer scope and catalog, prototype the
  community pack exporter and measure verification cost before freezing ABI.
  Keep inspection findings tied to actual targets. No training yet.

### Latest direction — 2026-12-28, runnable rule baseline

User favors hybrid generation, accepts a thin proof of concept and wants
speed and accuracy measured. No explicit approval of the five proposed replies
for training yet. No trained model. The four libload stubs remain unchanged.
Use README.md for the interactive AIPROOF demo and controls.

- `rtk make test bench` passed 13 tests. Host follow-up recognition improved
  from 4/10 to 10/10 on the deliberately tuned developer cases. All 10
  challenge inputs remained neutral. 35/35 across all groups after tuning.
  These are regressions, not held-out accuracy. The four-fragment experiment
  round-tripped all five replies in 153 vs 175 bytes before decoder/indexing.
  Keep plain complete replies for now. Repeat at a larger catalog size.
- `rtk make proof-time AUTOTESTER_ROM=$HOME/Tools/tistuff/ti84pce_5.4.0.0034.rom`
  passed both CEmu checks. host/export_proof.py compiles a 12-state, 5-intent
  table, 24 phrases and 5 response strings from host/policy.py. proof/src/turn.s
  is eZ80 ADL assembly linked directly into a private CEdev harness. Its pointer
  contract is internal only. No public ABI change. 165 bytes code, 586 bytes
  tables, one byte session state. AIPROOF.8xp is 6774 bytes including UI,
  test vectors and harness. Toolchain GNU-stack linker warnings persist.
- Verified 468 host-derived turn/state comparisons, invalid inputs and a
  160-byte miss, then ENTER, 2, 3 via the OS-specific screen hash. Typed
  input and real hardware untested. CE lacks host whitespace normalization
  and numeric equation recognition. CE defaults to neutral on unmatched text.
- 469 samples including timer reads, excluding display. First build median
  10988 CPU ticks, maximum observed 25942. Adding phrase skip lengths cost
  28 bytes and reduced median to 6632, maximum observed 20247, 160-byte miss
  18422. host/ce_timing.py deliberately induces a diagnostic hash mismatch
  in a second run to capture timing bytes and checks the embedded pass marker.
  Real hardware, model inference and pack loading costs are unknown.
- Next align the two scanners, collect independent paraphrase sessions and
  agree on catalog before training. Keep the baseline for comparison. The
  signed developer prototype remains host-only. No production keys created.

### Latest direction — typed chat and operation follow-ups, 2026-12-28

The user tested a real conversation and requested removal of all canned prompt
buttons. AIPROOF now opens directly into a two-line editor with scrolling
history. See README.md for controls. The separate AICHECK build runs automated
vectors. Only transfer proof/bin/AIPROOF.8xp (3510 bytes) for interactive use.
The display reveals approved-form catalog text at 75 ms per word after complete
selection. No neural token generation. The editor waits during playback.

- Reproduced the user's exchange in proof/chat.json by entering each key in
  CEmu. "Solve an equation" asks what to isolate, "3x+7=14" asks which
  approach to try, "I added 7" asks "How could you check the effect of that
  operation?" New candidate action CHECK is a reflection and consumes no hint.
  Operation choice and operand values do not change feedback. Explicit checks
  remain neutral. Review the new sixth reply alongside the original five.
- Host exports limited whole-input patterns to the eZ80 matcher. The high bit
  marks pattern entries. STEP is the sixth intent and there are 15 states.
  The CE matcher still expects exact word spacing. Many paraphrases, fractions
  and more complex equations fall back. No arithmetic or candidate evaluation.
- Re-ran the same make test bench and proof-time commands above. All 14 host
  tests passed. AICHECK verified 795 comparisons plus boundary cases and
  AIPROOF passed the typed conversation screen hash. Median 9246 CPU ticks,
  maximum observed 30831 over 796 CEmu samples excluding UI delay. No physical
  hardware test. Next expand paraphrase coverage and review the six replies
  before training. No changes to the public library ABI or host pack format.

### Latest direction — learned response selection is the experiment

User explicitly wants inference. Stop expanding phrase rules to handle missed
examples. Freeze the rule demo as a comparison baseline. Its UI can stay.
host/policy.py complete() currently vetoes any prediction that differs from
baseline(). host/export_proof.py compiles those same decisions into a lookup
table. Neither path can demonstrate a learned policy. Keep them separate from
the model evaluation and do not train on their outputs.

Next confirm the six candidate replies with the user per DIRECTIONS.md.
Then collect original independently labeled sessions, split by family and
paraphrase before augmentation, and train a small contextual action model.
Feed coarse word features plus bounded context, discarding operand identities.
The model must choose among permissible actions independently of baseline().
Keep hard constraints for safety, validity, uncertainty and hint budgets.
Run the quantized weights on the CE and compare against host golden vectors.
Evaluate unseen phrasing, same wording in different contexts, context removed,
candidate swaps and policy violations against the frozen baseline. Report
where the model loses. Do not count display pacing as model generation.

### Learned inference in progress — first successful libload run

User explicitly asked to proceed with optimized eZ80 inference. Using the six
existing responses for this experiment. Trained the small neural policy with
`rtk python3 host/train.py` (NumPy 2.4.6, seed 84). src/network.json is the
packed model. host/export_net.py generates bin/network.inc for fasmg. No
baseline veto. Demo now REQUIRES LibLoad and bin/libaice.8xv alongside
proof/bin/AIPROOF.8xp. RAM session only. No save or external pack support yet.
First `rtk make emulate proof-time CLIBS=$HOME/Tools/tistuff/clibs.8xg AUTOTESTER_ROM=$HOME/Tools/tistuff/ti84pce_5.4.0.0034.rom`
passed smoke, 569 generated turns and chat after fixing ai_Init reset branch.
Median 17477.5 CPU ticks and maximum observed 74058 (570 samples including
160-byte miss). Next verify internal scores, optimize and update documentation.

### Latest direction — learned eZ80 engine implemented and verified

Start with README.md and INFERENCE.md. These supersede scaffold notes.
The ordinary build now runs learned inference inside LIBAICE through the
four ABI 0 exports. The user authorized proceeding with this experiment.
No external educator review claimed. No commit made. Preserve untracked files.

- Implemented in src/libaice.asm, trained parameters in src/network.json.
  The 12-unit embedding-bag network uses one prior-action row in place of
  the proposed larger recurrent state. No hand-written reply selector vetoes
  the model. Coarse scanner and safety constraints remain. The demo calls
  ai_Prompt and requires LibLoad, bin/libaice.8xv and proof/bin/AIPROOF.8xp.
  Replace both old artifacts. The rule assembly moved to proof/baseline/.
- Re-ran training twice with identical weights. 318 bytes of int4 data in a
  3121-byte transfer file. AIPROOF is 2272 bytes. Inline offset-binary decode,
  MLT, unrolled loops and a single wrap precheck. Initial same-workload wrap
  optimization improved the 160-byte miss from 45302 to 28559 ticks.
- Final commands on this machine (use local ROM and bundle, do not publish)

      rtk make test evaluate
      rtk make emulate kernel-test proof-time CLIBS=$HOME/Tools/tistuff/clibs.8xg AUTOTESTER_ROM=$HOME/Tools/tistuff/ti84pce_5.4.0.0034.rom

  19 host tests passed. Smoke checks ABI, guards, invalid arguments, capacity,
  idempotence, failed-turn rollback and lifecycle. Instrumented build checks
  128 hidden vectors, scores and actions. Release build passed 611 turn
  comparisons and the typed chat hash. Final median 15920 ticks, maximum
  observed 64180 on 612 calls. Extra 500 ms before emulator launch avoids
  a transfer race observed as OS ERROR UNDEFINED. CEdev linker still warns
  about missing .note.GNU-stack on toolchain objects.
- Unseen wording 22/23 and additional combinations 22/24. Many paraphrases
  share input features. Only 28 distinct new nonempty feature bags with
  context remained across both sets. 26/28 correct vs 16/28 without context.
  See INFERENCE.md for misses. The fixed dataset is small and synthetic.
- Next collect independently labeled multi-turn conversations and test a
  longer context model against this checkpoint, keeping the same benchmarks.
  No on-device AppVar packs, persistent memory, or hardware testing yet.
  External pack verification and ai_PromptEx remain separate future work.

### Expansion in progress — ABI 1, larger model and four educational packs

User requests smoother conversation, up to 32 KiB context and subject AppVars.
Training and initial assembly build complete. 24 hidden units, 16 actions,
5 separately trained networks. src/session.inc adds caller-owned ring and
src/pack.inc opens fixed-size educational models via FILEIOC 8. Appended
ai_InitEx and ai_PromptEx. No signed privileges or executable pack content.
Names AIMATH, AISCI, AIEZ80 and AIBLUE. Original ABI smoke passed. Next verify
new CE paths and replace the old demo, tests and measurements.

### Latest direction — open-weight vocabulary and AIRED, 2026-12-29 (Claude)

User restated the goal: a slim conversational model using trimmed open weights,
plus math/science, eZ80 and blue/red team subjects. The ABI 1 expansion above
is finished and verified. README.md and INFERENCE.md are current again.

- Before this, one unlisted word sent a turn to the fallback (2/117 held-out
  turns correct). Now 71/117 with about 5800 words per subject from
  potion-base-8M. AIWORDS is the optional core file. AIRED is new and covers
  scope, attack surface, reversing, crash finding, lab setup and reporting.
- 23 host tests and all emulator suites pass, commands in README.md. New
  damage-test target. Hint-only policy unchanged, including for AIRED.
- CEmu's scripted launch loses a keystroke at some delays and shows ERROR
  UNDEFINED. Change the first delay before suspecting the library.
- The 36 topic question sets and the AIRED wording have no educator review.
- host/heldout.py has been looked at. Write new phrases before the next claim
  of unseen accuracy. Never move its rows into training.
- Next, in order of expected value: more labeled phrases, ideally from other
  people. Then decide whether non-math subjects may explain facts directly.
  Then LibAISav, physical hardware, and shrinking the RAM-resident library.

### Latest direction — generative engine and signed pack format, 2026-12-29

User rejected the catalog design: the goal is a real (thin) generative model.
Draft pack format in PACKFORMAT.md, recorded in DIRECTIONS.md. Dev packs
(AIEZ80, AIBLUE, AIRED) are signed with ML-DSA-44. User generates the key,
public key goes in keys/libaice-dev.pub.pem, private key stays off the repo.
Nothing implemented yet. Current catalog engine remains the verified baseline.
Next: confirm teacher model and tooling, distill a corpus, train a small
recurrent LM, measure per-token cost in CEmu before committing dimensions.

### Generative engine groundwork, 2026-12-29

User approved PyTorch and a teacher download. Project venv in .venv
(host/requirements-train.txt). Teacher: mlx-community/Qwen2.5-7B-Instruct-4bit
(Apache-2.0) in host/teacher/, gitignored. It runs at about 30 tok/s batched
(32 prompts) on this M1 Pro, so ~1M corpus tokens is an overnight run.

`make bench-ce` measures candidate matvec kernels in CEmu (bench/src/kernels.s).
Both match a C reference from RAM and from an archived AppVar:
int4 with MLT 80.3 cycles/weight from archive, ternary 5-trits-per-byte with
per-group lookup tables 13.7 cycles/weight plus ~593K cycles per 130-input
table build. Archive reads cost ~7% over RAM, so weights stay in the AppVar,
no InsertMem or RAM copy. Pack compression beyond ternary packing would force a
RAM copy and is not planned. Kernels must save IY (TI-OS flags pointer).

Proposed starting dims (to confirm by training): ~1024-token vocabulary,
64-wide embedding, 128-unit GRU, ternary weights with per-row scales, about
270K parameters, ~54 KB. Estimated ~3.7M cycles (~80 ms) per token, ~20 KB RAM
for tables. Next: tokenizer, corpus prompts per subject, ternary QAT in torch.

### Distillation running, 2026-12-29

User decision: educational packs explain facts directly but decline specific
answers and insist the student reasons it through (in DIRECTIONS.md).

- host/distill/seeds.py holds subjects, topics, message styles, teacher system
  prompts and reference notes. Educational messages have numbers masked as #
  before the teacher sees them, matching the CE input path. Dev prompts get a
  few always-on corrections plus the most relevant note lines, and are told to
  answer only from the notes or say they are unsure. The 7B teacher invented
  eZ80 mnemonics (MVI, MOV) and calculator features before this grounding.
  Extending NOTES is the main lever on dev accuracy. User review recommended.
- host/distill/run.py is resumable. Full run started detached, PID in
  host/distill/out/full.pid, log in full.log, data in out/full/. About 9.2K
  two-turn dialogues at 16-18 generated tok/s, expected ~13 hours. Rerun the
  same command to resume after an interruption.
- host/lm: greedy longest-match tokenizer (tokenizer.py), ternary GRU with tied
  embedding output (model.py), trainer (train_lm.py) that drops educational
  dialogues with digits or step-giving replies. Smoke-tested only.
- Next: train on the partial corpus, measure held-out loss and samples, then
  write the bit-exact integer reference and the eZ80 decoder.

### First training results and experiments, 2026-12-29

User decisions: required language pack `AILANG` with subject packs as experts
on top (option B), API v2 in API.md. User asked for unconventional ideas to
be proposed and tested.

Small runs use 2,375 distilled dialogues (270K tokens), hidden 192, 225K
weights, 1,500 steps of batch 32. Held-out loss is on reply tokens.

| Run | Held-out |
| --- | ---: |
| Ternary | 3.695 |
| Full precision | 3.553 (flat from step 1,000, overfitting) |
| Ternary, user turns scored at 0.3 | 3.723 |
| Learned 5-weight codebook (same bytes and kernel as ternary), step 1,250 | 3.828 vs ternary 3.776; stopped |

- Swapping each reply's prompt for another dialogue's raises reply loss by
  only 0.05 to 0.09: the models learned reply style but ignore the question.
  Cause: data volume (270K tokens; small-model results such as TinyStories
  use hundreds of millions).
- Fused GRU training path (torch._VF.gru with quantized weights, exact int8
  state path for the last 10% of steps): about 3x faster.
- Language corpus: host/lm/opencorpus.py converts SODA (CC BY 4.0, 250K
  dialogues) and smol-smoltalk (Apache-2.0, 49K exchanges, replies cut at a
  sentence end within 300 characters) into 52M tokens. First language model
  training in progress (host/lm/lang.pt, log host/lm/lang.log).
- Memory experiment: mixing a table of next-token counts into the ternary
  model's prediction. A hidden-state hash does not help. A table keyed on the
  previous two tokens, keeping only entries that improve training loss over
  the model, gives 3.780 -> 3.604 at 32 KB and 3.564 at 48 KB, matching full
  precision. It costs a binary search per token on the CE. Still to check on
  the language corpus, where it may matter less.

### Language pack, attention, calculator engine, 2026-12-29

- Language model on 52M tokens (SODA + smol-smoltalk shard 0): reply loss on
  unseen smol-smoltalk test exchanges 3.99; swapping the question changes it
  by only 0.022. Assistant fine-tune (all four smol-smoltalk shards, 50K SODA,
  distilled general chat x10): 3.61, swap gap 0.037. Style learned, question
  ignored.
- Attention and copying over user turns (model.py --attend: 32-wide ternary
  keys and queries, values are the embedding rows, pointer mixture for
  copying) on the small distilled corpus: held-out 3.695 -> 3.552 and swap gap
  0.061 -> 0.528. Replies now use the question's words. Retraining the
  language pack and fine-tune with it (host/lm/attend.sh).
- Calculator engine in fasmg (src/gen.inc, about 8.7 KB of the 27.6 KB
  library): format 3 pack validation with CRC-32 and vocabulary structure
  checks, greedy tokenizer, ternary lookup-table kernels with 64 KiB bank
  carry, integer GRU, logits, top-20 sampling with repeat penalty and LFSR,
  capitalization. host/lm/intref.py defines the integer arithmetic and
  exports packs (59 KB). `make gen-test` in CEmu: every reply and hidden
  state matches the reference. 821M cycles for 76 steps and 51 logit passes,
  roughly 270 ms per generated token, unoptimized (table builds and per-row
  scaling dominate). Exports ai_GenStart/ai_GenReply/ai_GenState are
  provisional until the API in API.md. No attention on the calculator yet.
- The library now exceeds the original 16 KB resident budget in DIRECTIONS.md.
- Attention, faster kernels and the public API (2026-12-29). Attention runs on
  the calculator, bit-exact with intref.py, including memory eviction past 128
  entries. The public API in API.md is now what the library exports: ai_Init,
  ai_SetDirections, ai_Request (with the streaming callback), ai_Forget,
  ai_Close, ai_SaveContext and ai_LoadContext; the old entry points are
  internal. The library is 32,522 bytes as an AppVar.
  - Kernels: gate rows interleaved per unit, a fast path for row scaling,
    half-size SIG/TANH/EXP tables, inline logit assembly, a faster top-k.
  - Cursor RAM: the LCD cursor image RAM ($E30800, 1 KB) fetches code about
    22% faster than ordinary RAM in CEmu (2.10M vs 2.69M cycles on a test
    loop). The row kernels, table builder, row scaling fast path and
    saturating add (1,004 bytes) are assembled to run there, with no
    relocations, and copied in at the start of every NORMAL reply and after
    every callback. MINIMAL keeps its built-in 256-byte buffer there instead.
  - Speed in `make gen-test`: assist pack 1,161M -> 963M cycles (64 ms per
    step plus logits), attention test model 1,324M -> 1,104M (71 ms). Profile
    with attention: rows 37%, tables 19%, row scaling 17%, logits 12%.
  - Save and load: `make gen-test` saves after the first case, then reloads at
    the end and must reproduce the second case's reply and state; the smoke
    test does the same for MINIMAL and checks names, foreign AppVars, missing
    and damaged saves.
  - CEmu's test ROM has little free archive and RAM. Big transfers make the
    test program silently fail to start (screen untouched). Tests send packs
    unarchived (host/unarchive.py), and the kernel test sends only LibLoad
    and FILEIOC from clibs (host/subgroup.py).

- Subject experts, educational guards and directions (2026-12-29, later).
  - Expert: pre += XP act8(XW h) on the language model's output vector, U =
    64 or 192, trained with `train_lm.py --base AILANG.pt --expert U` on a
    frozen language model. On math and science, held-out loss went from
    3.970 (AILANG alone) to 3.542 after 250 steps of a U = 64 expert.
  - Calculator: subject packs at NORMAL (section 13, arch 3/4, bound to the
    AILANG CRC), the digit/operator mask, `<num>` input, the answer-request
    guard, directions fed as a first turn. Bit-exact in `make gen-test` with
    random experts of both widths, with and without attention, including
    save/load and refusal of a missing pack, the language pack as a subject
    pack, and a pack bound to another AILANG. About 67 ms per token at U = 64
    and 73 ms at U = 192 (64 ms without).
  - Room: the SIG/TANH/EXP tables moved into AILANG (section 14), and the
    bank-crossing row kernel became a compact loop, with a second table
    layout (tables after the other areas) that avoids most crossings. The
    library is 32,536 bytes.
  - Directed training data: host/distill/directed.py regenerates sampled
    conversations under one of 15 directions (after the corpus run, via
    host/distill/after.sh); train_lm.py reads directed.jsonl rows as a
    no-loss directions turn first.

- 2026-12-29: ML-DSA-44 dev packs on the calculator.
  - src/sha3.inc: Keccak-f[1600] (lwip-ce keccak.s compact path, converted
    to fasmg) and SHAKE128/256 sponges; checked on the CE against hashlib
    (make crypto-test).
  - src/mldsa.inc: lwip-ce mldsa.s verify kernels (NTT, invNTT, pointwise,
    sparse c*t1, pack/unpack, decompose, rej_parse, fold_t1) converted from
    GAS syntax, plus verify_core/tls_mldsa44_verify by hand. All 15 NIST
    ACVP pure ML-DSA-44 sigVer vectors and 5 OpenSSL-signed ones (libaice
    context, tampered message, wrong context) pass on the CE: about 2.8 s
    per verify, 4 s with an 8 KB message.
  - Dev packs (type 1) in gen_parse with flags and key ID; gentest
    GEN_DEV=FLAGS signs AISUBJ with a throwaway key (test builds:
    ai_TestKey) and must refuse it before the key is set, AIBADSIG (edited
    after signing) and AIBADKEY (wrong key). Passes with flags 0, 5 and 7.
  - Pitfall: libload relocates instruction operands only. A static
    `dl label` in the library holds the unrelocated address; load
    addresses in code instead (keys.inc is generated as code for this).
  - Library: 39,095 bytes (was 32,567 before SHA-3).
  - CEmu: test AppVars are sent archived (RAM ones fill RAM). kernel-test
    fails to launch archived with only LibLoad+FILEIOC sent; adding GRAPHX
    to the subgroup fixes it (archive placement, not code).

- 2026-12-29: docs/index.md (single-page GitHub Pages site: architecture,
  model, training and export, calculator kernels, trust model, API) and
  data/ (teacher corpora as reproducible .jsonl.xz with SHA256SUMS,
  host/data.py pack/check/unpack/scan; upstream SODA and smol-smoltalk pinned
  in data/UPSTREAM.sha256, fetched by host/fetch_open.py; host/open/lang and
  host/open/assist rebuild byte for byte, opencorpus.py --shards added).
  train_lm.py reads .jsonl.xz. The /tmp training corpora are prefixes of
  teacher/dialogues.jsonl (rows 1-3,328, 1-4,928, 1-7,104). Repack with
  `make data` once the distill and directed runs finish.

- 2026-12-29: user decision: no capability restrictions and no pack
  signing. Exam mode already disables programs, and users want an
  unrestricted assistant. Removed from the library: the numeral mask
  (T_BAN, gen_bans/gen_mask/gen_banned), the answer-request guard and its
  fixed hint (gen_guard), `<num>` input under a subject pack (ai_Request
  always passes numbers raw), the dev pack type 1 with its flags and key ID,
  and SHA-3 + ML-DSA-44 (sha3.inc, mldsa.inc, keys.inc, cryptotest/,
  devpack.py, pubkeys.py, mldsavec.py, cryptocheck.py, keys/). All of it is
  in git history (f7edd80) if ever needed. Subject packs are type 0 only;
  the 3 former flags/key bytes are reserved and must be 0. gentest now also
  refuses AITYPE1 and AIRSVD. intref.py and gen_expect.py follow (no
  masked/GUARD/--dev). train_lm.py encodes numbers raw everywhere and drops
  only step-giving educational replies (not every reply with a digit), so
  hint-first tutoring stays a trained tendency. Library: 32,023 bytes (was
  39,095). gen-test passes on xtest64, xtest192, xtestatt and assist.pt;
  emulate, kernel-test, damage-test, proof-emulate and host unit tests pass.

### Stage 3 Complete — SEC_NGRAM (15) + SEC_FACTS (16) + lang-v3.pt & subj-v3-full.pt Verified Bit-Exact in CEmu, 2026-12-30

- **eZ80 bug fix (`src/gen.inc` `gen_ngram`):** `call gs_logit` clobbered `DE`
  (setting `D = $31` from `T_L`), which corrupted the `boost6` extraction
  `ld a,d; and a,$FC`. Fixed by preserving `DE` (`push de` / `pop de`) across
  `gen_u16` + `gs_logit`.
- **Test harness fix (`host/lm/gen_expect.py`):** Omitted `ngram` and `facts`
  blobs from the negative-test packs (`AIOTHER`, `AITYPE1`, `AIRSVD`) so CEmu
  transfers stay within the test ROM's free archive budget.
- **Stage 3 training (`host/open/clean_v3` + `host/open/clean_v3/distilled`,
  `clean_v3.vocab.json`):**
  - `host/lm/teacher-v3.pt` (3.68M float Transformer): resumed step 500 ->
    1500, held-out loss `2.837` (vs `teacher-v2.pt` `3.113`, -0.276 nats).
  - `host/lm/lang-v3.pt` (ARCH_ATTN2 arch 5, distilled from `teacher-v3.pt`,
    1,500 steps): held-out exact `3.523` / fast `3.522` (gap 0.001).
  - `host/lm/subj-v3.pt` (U=64 expert on frozen `lang-v3.pt`, 500 steps on
    `rag_dialogues.jsonl:3` + `distilled`): held-out exact `3.262` / fast
    `3.262` (vs `3.335` base alone).
  - `host/lm/subj-v3-full.pt`: `subj-v3.pt` + `host/lm/v3_ngram.bin` (2,048
    entries, 24,580 B) + `host/lm/v3_facts.bin` (115 cards from
    `fact_cards.py`, 15,750 B). Exported `AILANG`: 64,172 B (arch 5);
    `AISUBJ`: 44,288 B (single AppVar, 0 B extra RAM).
- **Verification (all PASS):**
  - 23/23 host unit tests (`make test`), `make emulate`, `make kernel-test`,
    `make damage-test`, `make proof-emulate`.
  - `bin/libaice.8xv`: 35,648 B (release), 969 B Cursor RAM hot code,
    `AI_GEN_CONTEXT` = 22,015 B.
  - `make gen-profile GEN_CKPT=host/lm/lang-v3.pt`: **PASS** bit-exact in
    CEmu (1,419,345,269 cycles for 293 steps / 137 logits, **69 ms/op** at
    48 MHz; save/load OK).
  - `make gen-profile GEN_CKPT=host/lm/subj-v3-full.pt`: **PASS** bit-exact
    in CEmu with `SEC_EXPERT` (U=64) + `SEC_NGRAM` (2,048) + `SEC_FACTS`
    (115) (2,031,824,180 cycles for 456 steps / 133 logits, **72 ms/op** at
    48 MHz; bad-pack refusals and save/load OK).
- **`eval_suite.py` side-by-side on `clean_v3` (64 held-out dialogues,
  9,113 chars, exact-int8):**
  - `assist.pt` (Stage 0): Loss 3.991, PPL 54.11, BPC 2.144, SwapGap +0.026, EOS 75.0%, Loop3 0.0%
  - `lang-att.pt` (Stage 0): Loss 3.943, PPL 51.56, BPC 2.118, SwapGap +0.798, EOS 93.8%, Loop3 0.0%
  - `lang-v2.pt` (Stage 2): Loss 3.998, PPL 54.48, BPC 1.939, SwapGap +0.741, EOS 87.5%, Loop3 0.0%
  - `lang-v3.pt` (Stage 3): Loss 3.751, PPL 42.57, BPC 1.780 (-17.0% vs Stage 0, -8.2% vs Stage 2), SwapGap +0.719, EOS 100.0%, Loop3 0.0%
  - `subj-v3.pt` (Stage 3, expert): Loss 3.748, PPL 42.46, BPC 1.778, SwapGap +0.719, EOS 100.0%, Loop3 0.0%
  - `subj-v3-full.pt` (+ngram+facts): vocab-only loss improved 4.206 -> 4.165 (BPC 1.996 -> 1.976), and Tiny RAG grounded factual probes (`djnz`, `ret`, `jp`/`jr`, `function`, `sinkhole`, `fuzz`); however `mean_g` rose 0.163 -> 0.321 with fact cards in `T_MEM`, causing `gen_copy` (which bypasses `gen_sample`'s 3-gram blocker) to hit 31.2% 3-gram loops on probes and raise general-corpus `loss_mix` to 4.011.
- **Next (Stage 4):**
  1. Apply the 3-gram repeat block to `gen_copy` (both `intref.py` and `src/gen.inc`) and tighten `SEC_FACTS` matching / copy-gate balance so RAG cards ground facts cleanly without copy-looping or hurting general-chat loss.
  2. Distill higher-quality subject corpora with Qwen2.5-14B-Instruct-4bit / Qwen2.5-Math-7B-Instruct-4bit on M1 Pro (MPS) and train dedicated per-subject packs (`AIMATH`, `AISCI`, `AIEZ80`, `AIBLUE`, `AIRED`) with per-subject `SEC_FACTS` and `SEC_NGRAM`.

### Stage 4 Complete — Copy-Branch 3-Gram Blocking, Tightened SEC_FACTS & Per-Subject `.8xv` Packs Verified Bit-Exact in CEmu, 2026-12-30

- **Arch 5 3-gram repeat blocking in `gen_copy` (`host/lm/intref.py`, `src/gen.inc`):**
  - Moved unique 3-gram ban collection (`T_GI[0..gs_ngcnt-1]`) to the top of `gen_sample` before the copy-gate draw so `gen_copy` filters out 3-gram-repeating tokens (via `.ngchk` right after `.allowed`) and `.ng_apply` reuses the same list for vocab sampling.
  - Result on `subj-v3-full.pt`: `eval_suite.py` 3-gram loop rate dropped from **31.2% -> 0.0%** (`Distinct-3`: `0.900 -> 0.927`), and across all 14 Stage 4 domain probes loop rate is **0/14 (0.0%)**.
  - Library size: `bin/libaice.8xv` = `35,689 B` (+41 B), Cursor RAM hot code unchanged at `969 B` (zero overlap), `AI_GEN_CONTEXT` = `22,015 B`.
- **Tightened `host/lm/fact_cards.py` (`verify()` OK: 115 cards, 632 unique keywords, 0 DJB2-16 collisions):**
  - Audited DJB2-16 collisions against `clean_v3/dialogues.jsonl` and caught three high-frequency English word collisions (`"consider"` -> `ohms`, `"they"` -> `buffer`, `"chart"` -> `endothermic`) plus `"and"`/`"or"` triggering `ez80_bitops`.
  - Downweighted/removed noisy keywords while preserving **100% (13/13)** probe recall and **0% (0/3)** chat false triggers. Per-subject trigger rates on general `clean_v3/dialogues.jsonl`: `ez80` **0.9%**, `blue` **0.5%**, `red` **1.0%**, `science` **6.5%**, `math` **22.7%** (real math prompts in smoltalk).
- **Trained 5 dedicated Stage 4 U=64 subject experts on frozen `host/lm/lang-v3.pt`** (400 steps each, KL-distilled from `teacher-v3.pt`, `kl-alpha 0.4`, `kl-temp 1.5`, `exact 0.25`, capped to 3 CPU threads):
  - `host/lm/subj-math-v4.pt`: held-out exact `2.671 -> 2.551` (`-0.120` nats, fast `2.551`)
  - `host/lm/subj-science-v4.pt`: held-out exact `3.564 -> 3.394` (`-0.170` nats, fast `3.394`)
  - `host/lm/subj-ez80-v4.pt`: held-out exact `2.571 -> 2.441` (`-0.130` nats, fast `2.444`)
  - `host/lm/subj-blue-v4.pt`: held-out exact `3.454 -> 3.130` (`-0.324` nats, fast `3.130`)
  - `host/lm/subj-red-v4.pt`: held-out exact `3.890 -> 3.620` (`-0.270` nats, fast `3.621`)
- **Exported Stage 4 unsigned `.8xv` packs via `host/lm/export_v4_packs.py` into `host/lm/packs/`** (leaving MINIMAL `bin/AI*.8xv` untouched):
  - `host/lm/packs/AILANG.8xv`: `64,248 B` (`64,172 B` raw, arch 5, CRC `0x346284e4`)
  - `host/lm/packs/AIMATH.8xv`: `28,045 B` (`27,969 B` raw; U=64 expert + 1,536 n-gram + 41 math cards)
  - `host/lm/packs/AISCI.8xv`: `25,849 B` (`25,773 B` raw; U=64 expert + 1,536 n-gram + 24 science cards)
  - `host/lm/packs/AIEZ80.8xv`: `26,640 B` (`26,564 B` raw; U=64 expert + 1,536 n-gram + 30 ez80 cards)
  - `host/lm/packs/AIBLUE.8xv`: `23,915 B` (`23,839 B` raw; U=64 expert + 1,536 n-gram + 10 blue cards)
  - `host/lm/packs/AIRED.8xv`: `23,948 B` (`23,872 B` raw; U=64 expert + 1,536 n-gram + 10 red cards)
- **Verification (all PASS):**
  - 23/23 host unit tests (`.venv/bin/python -m unittest discover -s host -v`).
  - `make gen-profile GEN_CKPT=host/lm/lang-v3.pt`: **PASS** bit-exact in CEmu (`69 ms/op` at 48 MHz).
  - `make gen-profile GEN_CKPT=host/lm/subj-v3-full.pt`: **PASS** bit-exact in CEmu (`72 ms/op` at 48 MHz).
  - `make gen-profile GEN_CKPT=host/lm/subj-math-v4-full.pt`: **PASS** bit-exact in CEmu (`72 ms/op` at 48 MHz).
  - `make gen-profile GEN_CKPT=host/lm/subj-ez80-v4-full.pt`: **PASS** bit-exact in CEmu (`72 ms/op` at 48 MHz).
  - `make emulate kernel-test damage-test proof-emulate`: **ALL PASS**.
- **Next (Stage 5 — Fluency & Stronger Teacher Distillation on Mac MPS):**
  1. Distill cleaner subject corpora on M1 Pro (MPS/MLX) using `Qwen2.5-14B-Instruct-4bit` (general/eZ80/science/security) + `Qwen2.5-Math-7B-Instruct-4bit` (math) to replace noisy Qwen2.5-7B rows.
  2. Retrain `lang-v4.pt` for 4,000–6,000 steps on MPS (higher RAG-grounded dialogue ratio) so the copy pointer learns sequential multi-token copying instead of out-of-order subword copying.
  3. Optionally add a lightweight contiguous-copy bonus or direct verbatim fact-card lead-in in `gen_fact_feed` (0 B extra RAM) if crisp verbatim facts are desired ahead of neural follow-up.

### Stage 5 Progress — Verbatim `SEC_FACTS` Direct Grounding (Item 1 Complete, Bit-Exact in CEmu) & M1 Pro MLX Pipeline Ready (Item 2), 2026-12-30

- **Item 1 Complete — Verbatim `SEC_FACTS` Direct Grounding + GRU State Sync (`host/lm/intref.py`, `src/gen.inc`, `host/lm/gen_expect.py`):**
  - *Empirical A/B test:* Contiguous-copy pointer boosting (Modes A/B/C in `gen_copy`) still produced broken neural prefixes (`"In opens are floats"`, `"Put return to"`) and mid-card jumps because the 44 KB GRU's hidden state drifts mid-card.
  - *Implemented solution:* Renamed `gen_fact_feed` -> `gen_fact_match` (read-only on `T_TXT`, `T_H`, `T_MEM`). After `<user> prompt_toks <bot>`, when `SEC_FACTS` matches (`score >= 2`), `ai_GenReply` / `intref.reply()` emits the verified card text verbatim (clamped to `capacity - 1`), encodes it with `raw_numbers = 1` (stripping any trailing space if truncation landed on one), steps its tokens through `gen_step` (updating `T_H` and arch 5 `T_MEM` with `copyable = False`), and jumps to `.ended` (`<end>`, NUL-terminate, `gen_caps`, `gen_close`, `api_last`). Unmatched prompts (chat, follow-ups, `AILANG`-only, or directions) run the full neural GRU + attention + expert + `SEC_NGRAM` loop untouched.
  - *Footprint & speed:* `bin/libaice.8xv` = `35,714 B` (+25 B), Cursor RAM hot code unchanged at `969 B`, `AI_GEN_CONTEXT` = `22,015 B` (0 B extra RAM). Matched fact queries skip logit/sampling passes completely (e.g. `subj-science-v4-full.pt` dropped from ~120+ to 62 logit passes across the 5 CEmu test prompts).
  - *Verification (all PASS):*
    - 23/23 host unit tests (`.venv/bin/python -m unittest discover -s host -v`).
    - `make emulate kernel-test damage-test proof-emulate`: **ALL PASS**.
    - `make gen-profile GEN_CKPT=host/lm/lang-v3.pt`: **PASS** bit-exact in CEmu (`69 ms/op`).
    - `make gen-profile GEN_CKPT=host/lm/subj-math-v4-full.pt`: **PASS** bit-exact in CEmu (`72 ms/op`).
    - `make gen-profile GEN_CKPT=host/lm/subj-science-v4-full.pt`: **PASS** bit-exact in CEmu (`72 ms/op`; verified verbatim replies on ice/chlorophyll + neural fallback + save/load round trip).
    - `make gen-profile GEN_CKPT=host/lm/subj-ez80-v4-full.pt`: **PASS** bit-exact in CEmu (`72 ms/op`).
- **Item 2 Prepared — M1 Pro MLX Stage 5 Distillation Pipeline (`host/distill/run.py`, `host/distill/run_stage5.sh`):**
  - *Sandbox blocker:* Metal GPU is unavailable inside the sandbox (`torch.backends.mps.is_available() == False`, `mlx_lm` raises `[metal::load_device] No Metal device available`), and only `host/teacher/qwen2.5-7b-instruct-4bit` is currently downloaded locally.
  - *Prepared changes:*
    - Added optional `--out DIR` and `--subjects LIST` flags to `host/distill/run.py` (backward-compatible defaults) with per-subject isolation across all three stages (`subtopics`, `messages`, `dialogues`) so two models can safely merge into `host/distill/out/v5/`.
    - Created executable, resumable `host/distill/run_stage5.sh` (`nice -n 15`, `--batch 16 --pause 0.5 --memory-gb 10`) running Pass 1 (`math` via `mlx-community/Qwen2.5-Math-7B-Instruct-4bit`) and Pass 2 (`core,science,ez80,blue,red` via `mlx-community/Qwen2.5-14B-Instruct-4bit`).
    - Verified `bash -n host/distill/run_stage5.sh` and `py_compile` on `host/distill/run.py`.
  - *Next command (run outside sandbox on M1 Pro terminal):*
    - `./host/distill/run_stage5.sh` (fully resumable; re-run anytime if interrupted).

### Stage 5 & 6 Complete — Qwen3-32B A100 Distillation + 4-AppVar Whole-Word `ARCH_WORD2 = 6` Engine Verified Bit-Exact in CEmu, 2026-12-30

- **Colab A100 Distillation & Training (`Qwen/Qwen3-32B-AWQ` via vLLM -> `WordGRU`):**
  - Distilled `6,020` self-verified dialogues (98.7% pass rate across core, high-school + college math, science, eZ80, blue, red) + `1,444` directed dialogues (`5.67M` tokens in 89 min on A100).
  - Pivoted from subword `V=1,024` (44 KiB) to whole-word 4-AppVar **`ARCH_WORD2 = 6`** (`V=2,048` alphanumeric whole words, `E=128`, `H=220`, `L=2` residual GRU, `K=32` causal self-attention, `840,848` ternary weights ≈ `164.2 KiB` across 4 AppVars).
  - `word-v5-lang.pt` reached **`3.146`** exact-int8 val loss (beating the 11.5M float teacher's `3.193`), with all 5 `U=64` subject experts dropping cleanly (`math 2.737`, `science 2.888`, `ez80 2.618`, `blue 2.517`, `red 2.955`) and zero invented non-words.
- **eZ80 4-AppVar Engine (`src/gen.inc`, `src/api.inc`, `src/libaice.h`, `host/lm/intref.py`):**
  - Implemented Format 3 multi-part loading (`k = 0..3`, sequential open/CRC-cache/close staying within `fileioc`'s 5-slot limit), unified `22/20/19/13`-group Cursor-RAM row kernel (`hot code: 983 B <= 1,015 B`), `AI_GEN_CONTEXT = 26,623 B` (0% bank-crossing cliff), 2-layer 440-byte state + `LAIC` save/load, whole-word tokenizer/detokenizer, and 11-bit `SEC_NGRAM`.
  - Library size: `bin/libaice.8xv` = `40,921 B`.
- **Exported `v5` Packs (`host/lm/export_v5_packs.py` -> `host/lm/packs_v5/`):**
  - `AILANG.8xv` (`53.6 KB`), `AILANG1.8xv` (`59.5 KB`), `AILANG2.8xv` (`51.6 KB`), `AILANG3.8xv` (`63.5 KB`), plus `AIMATH.8xv` (`29.5 KB`), `AISCI.8xv` (`27.3 KB`), `AIEZ80.8xv` (`28.0 KB`), `AIBLUE.8xv` (`25.3 KB`), `AIRED.8xv` (`25.4 KB`).
- **CEmu Bit-Exact Verification (ALL PASS):**
  - `word-v5-lang-full.pt`: **PASS** (`207 ms/word`, ~4.8 words/sec at 48 MHz; 440-byte state & save/load OK).
  - `word-v5-subj-math-full.pt`: **PASS** (`217 ms/word`; expert + 11-bit `SEC_NGRAM` + 41 `SEC_FACTS` + bad-pack refusals + save/load OK).
  - `word-v5-subj-ez80-full.pt`: **PASS** (`210 ms/word`).
  - Legacy `lang-v3.pt` (`69 ms/op`), `subj-math-v4-full.pt` (`73 ms/op`), `make emulate`, `make kernel-test`, `make damage-test`, `make proof-emulate`, and `23/23` host unit tests: **ALL PASS**.
  - Full details, ablations, and design rationale recorded in `ENGINEERING_LOG.md`.
