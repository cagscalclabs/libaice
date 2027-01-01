---
title: Offline Q&A on the TI-84 Plus CE
---

# Ask a question on your calculator

libaice runs entirely on a TI-84 Plus CE after installation. Choose a
subject and ask a short question. The calculator searches that subject,
then uses stored text to answer. It works best when you name the topic.

## Install libaice v1.0

The release version is **v1.0**. The **v8 engine revision** identifies
the three-level pack format and the matching Colab workflow.

1. Get the distribution from [GitHub releases](https://github.com/cagscalclabs/libaice/releases)
   or [build it from source](development.md). Unzip it on your computer.
2. Install the CE libraries LibLoad and FILEIOC. Transfer `LIBAICE.8xv`,
   `AICHAT.8xp` and **`LANG.8xv`**. Add **`REASON.8xv`** for extra
   intent scoring and learned word associations.
3. Transfer level 1 for each subject you want. For example, install
   `packs/CYBER/CYBER1.8xv` for core cybersecurity facts. Add CYBER2,
   CYBER3 or both for more detail. Keep AppVars archived and use files
   from one build. Remove older subject chains before upgrading.
4. Run AICHAT. Press **MODE** or **Y=** to select a subject. The picker
   lists the compatible levels it detected. If a level is missing, replace
   all installed files for that subject from the same ZIP.

The 11 subjects are ALGEBRA, BIOLOGY, CALC, CHEM, CLANG, CYBER, EZ80, GEOM,
PHYSICS, STATS and TRIG. LANG and REASON are shared files and do not appear
in the subject picker. Each data AppVar uses 63,995 to 64,000 bytes
before transfer overhead. Choose the subjects you need. All 35 data
AppVars together take about 2.1 MB before the library, app and OS overhead.

## Try CYBER

With all three CYBER levels and REASON installed, try these in order.

| You ask | What to expect |
| --- | --- |
| What is a firewll? | Firewalls are hardware or software systems that monitor and control network traffic. |
| More detail | Firewalls prevent unauthorized access to networks by filtering traffic. |
| Support | Firewalls monitor and control incoming and outgoing network traffic. |

**ALPHA** or **TRACE** cycles input modes. **ENTER** sends the question.
**CLEAR** erases the input, then exits when the input is empty.

## Conversation memory

The engine remembers up to six matched facts from the current subject.
Try `repeat` for the last fact, `back` for the previous one, or `tell me more`
for another fact on the topic. Questions like “What are its stages?” or “Where
does it happen?” search within the current topic. “What about meiosis?”
repeats your last request for a new topic, and “How are they different?”
compares the last two. A missed lookup or a calculation
leaves the topic in place.

**ZOOM** saves the subject and topic history. **WINDOW** restores them
with matching packs. The save contains fact references, so it cannot
restore the chat transcript or facts from a different build. **GRAPH**
clears the current conversation. Selecting a subject starts a fresh chat.

## Teach it a fact

Type `/train` and a fact. For the slash, press **2ND** then the divide key.

| You type | What happens |
| --- | --- |
| who feeds the class hamster | No matching entry in this pack. |
| /train Priya and Sam do it on Fridays. | Learned for this subject. |
| who feeds the class hamster | Priya and Sam do it on Fridays. |

In a subject, the fact goes to that subject's training file, such as
`CYBERT`. In **General**, the last choice in the subject picker, it goes to
`LibAITrn` and is available in every chat. General works without any subject
pack and only knows equations and the facts you teach.

The last few questions in the chat decide which prompts bring the fact back.
Ask the question first, then teach the answer. If the last question had no
answer, it is linked to the fact even when they share no words, so clear the
chat with **GRAPH** before teaching something unrelated. If the pack already
answers a linked question, you get your fact followed by the pack's answer.

Facts can have up to 250 characters, though AICHAT prompts stop at 160 including `/train`.
AICHAT archives the training files when you exit. To remove everything you
taught a subject, delete its training file from the calculator's memory menu.
libaice does not check whether a taught fact is true.

## Equations

In any subject, try `solve for x in -2x+8=32` to get `x = -12`.
For worked steps, try `tell me how to find x in -2x+8=32`. The solver
shows how to collect terms and divide by the coefficient of x.
You can also enter the equation directly, as in `2(x+1)=10` or `x/2=3`.
The built-in solver handles one-variable linear equations with small
coefficients. A small neural network uses the wording and math symbols
to decide when to run it. If a prompt gets a subject answer instead,
try entering just the equation. In numeric mode use **X,T,θ,n** for x and **STO→** for =.
Nonlinear equations and systems are outside the solver's scope.

## What kind of model this is

libaice is a **retrieval-based question answering model**. It is not a
generative language model or a transformer, and it has no attention, token
sampling or learned text generation. Apart from equation results and short fixed messages, replies
come from stored facts, which the calculator may shorten or show side by side.

| Part | Model type | Stored in |
| --- | --- | --- |
| Choosing a fact | Sparse linear softmax classifier over hashed words and word pairs, 8-bit weights | Subject packs |
| Deciding whether to answer | Logistic regression with three inputs | LIBAICE |
| Recognizing requests such as “compare” | Multiclass perceptron over letter trigrams, plus reviewed patterns | REASON, LANG |
| Spotting a calculation | Neural network with one hidden layer of six units | LIBAICE |
| Spelling, topic memory and equations | Written rules and lookup tables | LANG, subject packs, LIBAICE |

All 33 subject packs together hold about 195,000 word and word-pair weights.
The calculator uses integer arithmetic only.

A large language model, Qwen2.5 7B Instruct, runs only during training in
Colab. It wrote most of the facts and practice questions. It does not
run on the calculator, and its mistakes can remain in the facts.

An exact match in the question index is used first. Other wording goes to
the classifiers, which can decline a weak match.

LANG separates the topic from instructions like `could you please define`.
REASON scores 12 actions and uses recent context to help rank relevant
pack entries. Try `compare a firewall and malware` to see both entries.
After solving an equation, ask `how did you get that?` to see the steps.

Use `go deeper` to follow a link to a higher installed level or
`carry on` to try a supporting fact outside the last six remembered facts.
Links can be missing or weak. Comparisons show two retrieved facts.
Summaries can shorten a supported clause. Verification retrieves a pack
entry and cannot establish the truth of an arbitrary claim. The engine
cannot reliably deduce new facts, look up live data or answer arbitrary questions. The separate
[reasoning prototype](reasoning.md) runs on a computer.

When upgrading, replace LIBAICE, LANG, optional REASON and all installed
subject levels together. Compact subject indexes reference a shared word
dictionary in LANG. Older libraries cannot read the compact files.

## Measured results

Host tests run the calculator C reader with LANG and the installed
levels shown below. Each cell gives matches out of prompts tested.
Both sets of prompts are indexed. These figures measure retrieval, not
factual accuracy or performance on unfamiliar wording.

<!-- Generated by make docs. -->

| Installed levels | Indexed questions | Short definition lookups |
| --- | ---: | ---: |
| 1 | 1,488 / 1,488 | 327 / 327 |
| 1 + 2 | 3,781 / 3,781 | 621 / 621 |
| 1 + 3 | 2,877 / 2,877 | 444 / 444 |
| 1 + 2 + 3 with REASON | 5,170 / 5,170 | 738 / 738 |

<!-- End generated results. -->

The table compares the previous scoring with the current weights and topic
memory. All levels and REASON are installed. Unless noted, each prompt starts a new chat.

| Host check | Previous | Current |
| --- | ---: | ---: |
| Correct follow-ups, chats used for tuning | 29 / 80 | 79 / 80 |
| Correct follow-ups, reserved chats | 27 / 59 | 48 / 59 |
| Exact matches on held-out Qwen paraphrases | 58.7% of 5,223 | 68.1% of 5,072 |
| Exact matches on separately written paraphrases | 45 / 83 | 35 / 83 |
| Questions outside the packs declined | 24 / 24 | 21 / 24 |
| Additional spot check | 10 / 22 | 10 / 22 |
| Second spot check, not used for tuning | 6 / 22 | 5 / 22 |

The reserved figure is from the first run, before any fix based on those
chats. The current build scores 50. If all the Qwen paraphrases are asked in
one long chat, 64.9% match exactly. The current bank is smaller because cut-off and repeated facts were
merged. On the 83 separately written prompts, 40 returned different text and
8 were declined. Exact text comparisons cannot judge whether a different
fact is also valid. The separately written prompts and the
questions outside the packs informed the rules and synonyms, so those results
may overstate performance on new questions.

Run `python3 tests/host/qa/paraphrases.py` after building the release.

A paraphrase may retrieve a different fact or no answer. Name the topic
directly and check important answers against course materials.

[Build, API and training guide](development.md) · [Source](https://github.com/cagscalclabs/libaice)
