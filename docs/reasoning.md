---
title: Proposed reasoning engine
---

# REASON design for the TI-84 Plus CE

**Status** — Host prototype and proposed calculator format. The v7 calculator
still runs its existing plan selector. See the [current release](index.md) for calculator capabilities.

## What the user should experience

| Question | Expected behavior | Required evidence |
|---|---|---|
| What is a firewll? | Return the firewall definition | Existing indexed spelling correction |
| What does it monitor? | Return the object of the matching clause | Previous entity and matching predicate |
| Will it block every unwanted connection? | Explain that filtering depends on rules and decline the guarantee | A capability cannot establish universal success |
| Are opposite sides of a rectangle congruent? | Yes. A rectangle is a parallelogram, and opposite sides of a parallelogram are congruent. | Two reviewed GEOM premises |
| Does every parallelogram have right angles? | Abstain unless a relevant rule or counterexample exists | Reversing the rectangle relationship is invalid |
| Is this vector an eigenvector or an eigenvalue? | Ask for the matrix and candidate, or explain the distinction if requested | A shared word like “scaling” cannot determine the answer |

The first two rows are existing v7 behavior. The other rows are acceptance
targets. The host prototype exercises the structured rectangle query after
entity resolution. It does not yet parse that sentence.

## Division of work

- **Subject packs** own factual text, aliases, quantized retrieval features,
  typed assertions and references to their source sentences.
- **LANG** handles normalization, basic frames, spelling, local pronouns and
  rendering. Without REASON, v7 lookup and supported follow-ups still work.
- **REASON** adds shared intent weights, role constraints and a small table
  of permitted inference operations. The CE runtime implements the operations
  in C. Pack bytes can select an operation but cannot supply executable code.

Keep the current exact-index path first. On a miss, preserve the original
tokens, polarity, quantifiers, numbers and units before dropping filler.
Resolve pronouns only against the last unambiguous entity in this subject.
A derived result does not silently move the topic to its intermediate entity.
Reset context on subject changes, ambiguous references and new chats.

## Learned selection and symbolic verification

1. **Parse.** Predict a request type and identify spans for subject,
   predicate, object and conditions. Start with definition, property lookup,
   yes/no, comparison, example and explanation. “Can” and “always” are
   different requests. Keep a question scoped to the active subject.
2. **Retrieve.** Extend the current sparse row scan to retain four candidates
   with score, distinct hits and answer offset. Do not decode four answers.
   Resolve typed aliases with exact vocabulary checks. A 16-bit feature hash
   can nominate a topic but cannot establish its identity.
3. **Disambiguate.** Filter on required roles and explicit entities. A vector
   and a scalar have different types. Preserve v7 score and margin gates as
   the initial baseline. Ask for clarification if viable bindings disagree.
   Do not use an inference to rescue a weak entity match.
4. **Prove.** Look for a directly supported answer and its explicit opposite.
   Then try at most one intermediate entity. Check both polarities before
   selecting a proof. If the work limit interrupts that check, abstain.
5. **Render.** Use the shortest complete proof and the requested detail level.
   Bind source spans to fixed grammatical slots. Retain conditions, modality
   and negation. If an explanation exceeds the 384-byte reply buffer including
   NUL, use a shorter complete template or decline. Never truncate a qualifier.

The learned score ranks interpretations. A proof determines what can be
asserted. Neither a raw score nor the number of matching paths is a probability.
For host debugging, log the parsed roles, rejected alternatives, proof rule,
source offsets and reason for declining. Keep that trace off the CE display.

## Inference contract

| Premises | Allowed conclusion | Restriction |
|---|---|---|
| A is a subclass of B, every B has P | Every A has P | Same scope and conditions, universal property only |
| A is a subclass of B, no B has P | No A has P | Explicit universal negative only |
| A and B have values for the same attribute | Compare those values | Same units, scope and time, or a reviewed conversion |
| A has purpose P and mechanism M | Explain P using M | Both fields refer to A, no new causal assertion |
| A is related to B | Offer B as a related topic | No property transfer |

Only the first two rules and direct property lookup are in the host proof
prototype. An absent edge means unknown. A negative subclass edge blocks
that path. Opposing evidence produces a conflict, even if one path scores
higher. No unrestricted transitivity, converse reasoning or propagation
through “usually”, “might”, examples or textual similarity.

**Interpolation** can fill a missing answer from compatible premises. For
numeric estimates require explicit endpoints, units and a model valid on
the interval. Label an estimate and show assumptions. **Extrapolation**
is limited initially to applying a reviewed general rule to a new member
of its domain. Extending a numeric trend outside its stated range requires
a separate model with an explicit validity range. No such model ships here.

## Auditing a Colab result

Use the final `libaice-v7.zip` directly. Preserve the Drive cards for later
review if available. The ZIP has the actual compiled text and selected frames.
Rejected candidates and teacher votes are only recoverable from the cards.
Run these commands from the repository root in the v7 training environment.

    python training/reason_preview.py training/data/inputs/colab-v7.zip
    make test

Substitute the downloaded ZIP path to audit a Colab build. The audit checks
TI checksums, subject chains, LANG compatibility and clause boundaries before
reusing the v6 decoder. It never overwrites the archive. In the local
pre-Colab build, 946 of 2,744 concepts have clause rows. Of those, 694 use
“is” and 91 use “are”. Converting every copula to a subclass edge would
confuse definitions, attributes, identities and examples.

The two reviewed GEOM mappings in `training/reason_preview.py` resolve by
source text. The local proof uses pool offsets 3867 and 8119. Recompute
offsets for each build. Missing source text yields no corresponding edge.
Before scaling up, key reviewed mappings by subject, full source digest,
field and span. Invalidate them on source changes.

For the first compiler, emit candidate assertions separately from reviewed
ones. Use existing clauses, linked fields and explicit aliases to propose
typed entities. Keep unreviewed assertions available for search only.
Train a small shared intent classifier on host from reviewed patterns and
accepted teacher requests. Use word and adjacent word-pair features, signed
byte weights and integer accumulation. Hold out entire topic families and
paraphrase templates before fitting. Include negatives with swapped roles,
negation, changed units, and closely related concepts. Keep REASON optional
by storing these weights separately from the subject ranker.

## Proposed binary extension and resource budget

Keep the v7 ZIP intact. A future local compiler can emit a separate v8 build
with a versioned subject footer, shared LANG and optional REASON. An old v7
reader expects its model pointer and clause count in fixed positions, so do
not append bytes to a v7 file. Keep the old readers available. Require
matching language and relation schema identifiers. With absent or incompatible
REASON, skip the graph and use basic lookup. Reject inconsistent subject
offsets before decoding.

| Proposed data | Layout, little endian |
|---|---|
| Entity directory | u24 canonical answer offset, u16 first edge index, u8 edge count |
| Assertion, grouped by subject | u16 target ID, u8 predicate, u8 flags, u16 evidence ID, u16 condition ID |
| Evidence | u24 pool offset, u8 start, u8 length in decoded ASCII |
| Shared rule | u8 operation, u8 left predicate, u8 right predicate, u8 output predicate |

Entity and evidence IDs are local to a subject. Reserve 0xffff for missing
references. Flags distinguish polarity, universality, modality and review.
Only unconditional, reviewed assertions participate in the first release.
Reject unknown flags and opcodes. Never wrap an oversized field. Keep
unrepresentable text available through normal retrieval. Resolve every
reference against table bounds and use the existing chain reader across
AppVar boundaries.

For 300 entities and 600 assertions with 600 distinct evidence spans, those
three subject tables cost 9,600 bytes before headers, aliases and conditions.
Only allocate rows for entities participating in reasoning. Report the
added shard count and bytes per proved query alongside coverage. A small
increase can push a subject into another AppVar.

Target at most 512 additional scratch bytes. Budget 32 for four candidates,
48 for token annotations, 192 for 24 compact edge references, 64 for proof
paths and 176 for temporary state. Scan at most 24 relevant edges per request
and use no recursive graph traversal. These are design limits, not measured
CE memory or latency. Measure stack, Flash reads and response times with
REASON on and off before shipping.

## Release gates

1. Run the read-only audit on both the local and returned Colab ZIPs.
   Report usable spans, rejected mappings and conflicting assertions.
2. Add an independent prompt set with matched positive, inverse, conditional,
   ambiguous and unknown examples. Score entity selection, proof validity,
   correct answers, wrong answers and abstentions separately. Freeze it
   before tuning. The existing 22-question broad set is a regression suite.
3. Compare exact lookup, LANG alone, LANG plus learned selection, and the
   full verifier on identical subject packs. Preserve every indexed answer
   and require evidence for every derived claim. Count lost correct answers
   alongside avoided errors.
4. Port the bounded verifier to C only after host tests pass. Compare proof
   traces with the host oracle, test missing packs and malformed offsets,
   then run CEmu with split subject chains. Measure hardware latency separately.

## First Colab import

The recorded input is `training/data/inputs/colab-v7.zip`. Run
`make packs` to regenerate the filtered candidate. The [development guide](development.md)
describes how to import another run. The filter removes obvious non-verbs and
three misrouted question patterns. Remaining clauses still need review.

Each cell gives exact matches / different answers / declines on the same
questions. The baseline uses the calibrated v6 input. The other two columns
use the filtered subject packs.

<!-- Generated by make docs. -->

| Question set | Calibrated v6 | v7 with LANG | v7 with LANG and REASON |
| --- | ---: | ---: | ---: |
| Indexed questions | 2,768 / 0 / 0 | 2,768 / 0 / 0 | 2,768 / 0 / 0 |
| One deleted letter | 2,572 / 0 / 17 | 2,572 / 0 / 17 | 2,572 / 0 / 17 |
| CYBER development and held-out sets | 32 / 0 / 0 | 32 / 0 / 0 | 32 / 0 / 0 |
| Cross-subject transfer | 20 / 0 / 2 | 20 / 0 / 2 | 20 / 0 / 2 |
| Additional paraphrases | 7 / 6 / 10 | 19 / 2 / 2 | 18 / 2 / 3 |
| Broader semantic questions | 6 / 2 / 14 | 6 / 4 / 12 | 6 / 1 / 15 |

<!-- End generated results. -->

The host prototype enumerates five rectangle properties from three GEOM
source entries in the recorded data. These are two-edge derivations in the
reviewed graph. They are neither a count of newly learned facts nor a
measure of the full corpus. The calculator ZIP retains the v7 runtime.
