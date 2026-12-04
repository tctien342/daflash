# Loop guard

**DEC-07 · Open.** A slot whose model starts repeating its own output wastes decode time, fills the context and can stall an agent until the request times out. Speculative decoding makes this worse, because the suffix drafter predicts a loop perfectly and accelerates it. The loop guard detects repetition in committed output and escalates in steps. It first nudges the sampler, then injects steering text into the model's context, and finally ends the phase. Steering text is visible in the thinking phase and private in the answer phase. Every intervention is recorded.

## Scope

- **Covered:** repetition inside one generation, in thinking, answer or tool-argument phases. Exact cycles and near cycles (counters, small edits) are both covered.
- **Not covered:**
  - Legitimate repetition the request asked for.
  - Text copied from the prompt or from tool results.
  - Cross-request agent loops, such as the same tool call issued every turn. The optional agent hint below covers these, and it is off by default.
- **Relation to quality profiles:** the guard is a decode policy, not a numerical profile. `X-Engine-Quality: lossless` keeps its meaning for arithmetic. The guard changes output only after a detected loop. It is on by default for serving, off for eval/G1 runs, and controllable per request.

## Detection

Detection runs on committed tokens only. Drafts and rejected suffixes never feed it. Per slot it keeps a bounded rolling window W of the slot's own generated tokens, default 4096. W is tagged with the slot generation and resets at a phase boundary only when the phase changes meaning (for example thinking → answer).

1. **Cycle detector.**
   - For each new committed token, find periods p in [1, 512] for which the tail of W is periodic. Within each period, compare normalized tokens: digits mapped to one class, whitespace runs collapsed. Allow at most 10% mismatches per period.
   - Reuse the DEC-06 suffix index over the slot's own output. A long match of the current suffix against the slot's own recent output gives candidate periods at no extra cost.
   - Mark a cycle confirmed when the periodic tail covers at least max(3·p, 96) tokens for p ≥ 8, or at least 64 tokens for p < 8. The second case catches runs such as `........` or repeated newlines.
2. **Sentence detector.**
   - Split the detokenized tail on sentence and line boundaries and normalize case, digits and whitespace.
   - Fire when the same normalized unit of at least 24 characters appears at least 4 times within the last 1024 tokens, and those occurrences cover at least 30% of the window. This catches loops whose token boundaries drift.
3. **Exemptions.** A detection is suppressed when the repeated span is any of:
   - Copied from the prompt or a tool result, checked by provenance of the matching source span.
   - Inside a fenced code block, a table, or a JSON array or object with distinct keys or indices.
   - Inside a grammar-constrained tool argument whose grammar requires the repetition.
   - Explicitly requested, through the per-request `repeat_ok` hint.

   Incrementing lists such as `1. … 2. …` pass the digit normalization only when the non-digit remainder also repeats.
4. **Model signal (confidence only).** The following raise confidence but never trigger the guard alone:
   - Low next-token entropy together with suffix-draft acceptance near 100% from the slot's own output.
   - An MTP draft that reproduces the cycle.

A confirmed detection produces a `LoopEvent{slot, generation, phase, period, first_cycle_start, repetitions, detector, confidence}`.

## Escalation ladder

Each level runs at most once per event. The next level starts only when the same cycle continues for another `min(2·p, 128)` committed tokens after the previous intervention. A new, distinct cycle starts its own event at level 1. Level 4 always ends the event.

| Level | Action | Visible to client |
| --- | --- | --- |
| 0 Observe | Telemetry only. This is the default for `loop_guard: observe`. | No |
| 1 Sampler nudge | For the next 256 tokens, penalize only the tokens that would extend the detected sequence. The penalty is a sequence-aware penalty in the style of DRY: its size grows with the length of the match against W, and it leaves every other token's logit unchanged. With greedy sampling, the penalty can change the argmax only at positions that continue the cycle. | Only through the changed tokens |
| 2 Steer injection | See below. | In thinking: yes, as thinking text. In answer: no. |
| 3 Second injection | A firmer template that asks for a different approach or a summary, injected once. | Same as level 2 |
| 4 End the phase | **Thinking:** emit the template's thinking-close tokens so the model moves to the answer. **Answer or tool:** stop the slot with the normal stop reason and `loop_guard: terminated` in usage metadata and telemetry. Never cut a tool frame mid-argument: if a loop is inside a tool argument, the existing grammar dead-end rule (DEC-04) ends that call. | Yes, as a normal stop |

While a slot has an open event, the suffix drafter does not draft from the slot's own output, so it cannot amplify the cycle. Drafting from the prompt and from the shared corpus is still allowed, subject to the drafter hygiene rules below.

### Steer injection (levels 2 and 3)

Injected text appears to the client only in the thinking phase, where it reads as the model's own reflection.

**In thinking: visible.** The injection reads as the model noticing its own loop, so it streams as ordinary thinking text.
1. Append the steering text through the normal prefill path at the current position, in the model's own voice. For example: `Wait, I am repeating the same step. Let me stop, summarize what I have, and try a different approach.`
2. No rollback is needed. The engine may still truncate a repetition held back but not yet streamed, as in the answer phase below, so less loop text reaches the client.
3. The text streams in the thinking block like generated thinking. It is reported separately as `loop_guard_injected_tokens` and is not counted as generated output usage.
4. A client that sends the thinking back in the next turn carries the injection in its transcript, so prefix-cache reuse works unchanged.

**In the answer phase: private.** Text addressed to the user must not contain engine text.
1. **Hold back.** When the cycle detector reports a candidate, set the slot's client streaming to hold back up to `holdback = min(p, 128)` tokens, until the event resolves or clears. The flushed output and the committed state stay consistent.
2. **Truncate.** Roll the slot back to the start of the last full repetition that has not been streamed, using the DEC-04 restore path: KV, recurrent state, RNG, grammar and phase at the same boundary. Repetitions already streamed stay; the engine never retracts sent text.
3. **Inject privately.** Inject a minimal self-correction inside a private frame, under the same rule as DEC-05's private frames:
   - never streamed and never billed;
   - never able to trigger tool execution;
   - counted in context length;
   - any prefix-cache entry containing it is tagged and reused only by the same continuing slot.
4. **No private frame.** If the chat template has no private frame for the answer phase, skip level 2 and go to level 3 inside a still-open thinking phase if there is one, otherwise go to level 4.

**Both phases.**
- Injected tokens never enter the DEC-06 drafter corpus.
- Templates are versioned and configured in the startup YAML per model family, phase and language, with English as the default. The Panel shows them read-only.
- Each template is token-checked at load time and must not contain end-of-turn, tool-call or role tokens.
- The operator setting `thinking_injection: visible | private` defaults to `visible`. `private` applies the answer-phase rules to thinking as well, for clients that must not see engine text at all.

### Drafter hygiene

A loop must not survive in the drafters and come back in a later request. On every confirmed event, whatever level it reaches, the guard does the following.

1. **Purge.** Remove every entry learned from the cycle region (`first_cycle_start` to the current position, plus one period before it) from:
   - the slot's own suffix index;
   - the shared DEC-06 corpus;
   - any shared n-gram store, such as ngram-mod.

   Entries are found by their source span, which every corpus entry records (slot, generation, token range). Entries learned from the prompt or from tool results are kept.
2. **Tombstone.** Record the cycle's normalized key windows as negative entries with a decay of 4096 committed tokens by default. While a tombstone is live, a drafter must not propose that continuation from any source, and the store must not admit it again. The tombstone is scoped like the corpus partition, so it never crosses sharing scopes.
3. **Finished-response ingestion.** When the response is committed to the corpus, spans flagged by the guard are excluded. A response that ended at level 4 contributes nothing from its last answer or thinking segment.
4. **Feedback.** Drafter quality scores, such as a per-entry acceptance posterior, count proposals that fell inside a cycle as failures, even when the target accepted them. Otherwise looping text looks like ideal drafter material.

### Optional agent hint (cross-request, off by default)

When a slot's prompt shows the same tool call with the same arguments and the same result three or more times in a row, the engine may prepend a private system note to that request, such as `The last N calls of <tool> returned the same result.` This is operator opt-in, because it changes the prompt seen by the model.

## Controls

- **Operator YAML `decode.loop_guard`:**
  - `mode` is one of `off`, `observe`, `nudge` (levels 0–1), `steer` (levels 0–3) or `full` (levels 0–4). The serving default is `full`.
  - Thresholds and templates use the defaults above.
  - `agent_hint` defaults to false.
- **Per request:**
  - The `X-Engine-Loop-Guard` header takes `off`, `observe` or `full`. It may lower the operator mode, never raise it.
  - Requests with `repeat_ok` exempt the requested span.
- **Eval and qualification runs** (`daflash eval`, G1/T4) force `off`.

## Telemetry

Per slot and in aggregate, the guard records:
- events and the level each event reached;
- period and repetitions at detection;
- tokens generated inside cycles, and tokens saved by stopping them;
- injected tokens;
- outcome: `recovered` (no recurrence for 1024 tokens), `recurred` or `terminated`.

These are exported through the engine stats route and the Panel.

## Acceptance

- **Synthetic streams:**
  - Must fire: exact cycles with p = 1, 2, 7, 8, 64 and 512; near cycles with 5% and 15% mismatches (only the first should fire); and a cycle that starts inside an answer after a long legitimate prefix.
  - Must stay silent on legitimate repetition: a code block with repeated lines, a markdown table, a JSON array of similar objects, a numbered list, a song refrain from the prompt, text quoted from a tool result, and grammar-required repetition.
- **Ladder:**
  - Each level fires only after the configured continuation.
  - Hold-back never retracts streamed text.
  - Rollback restores KV, recurrent state, RNG, grammar and phase bit for bit, compared with an uninterrupted slot truncated at the same boundary.
  - Thinking-phase injection streams as thinking text, is reported as `loop_guard_injected_tokens` and is excluded from output usage.
  - Answer-phase and `private` injections never appear in streamed output, usage or the drafter corpus, and never trigger tool execution.
  - Prefix-cache tags prevent reuse of a private injection for a transcript without it.
- **Drafter hygiene:** after an event, no corpus or n-gram store holds an entry sourced from the cycle region. A tombstoned continuation is neither proposed nor re-admitted until it decays. A second request with the same prefix does not receive the loop as a draft.
- **Speculative decoding:** while an event is open, self-output suffix drafting is suppressed. Committed text equals non-speculative decoding under the same guard state.
- **Real model:** replay captured looping generations, including one that repeated the same planning sentence 65 times over about 300 KB. With `full`, each must reach `recovered` or `terminated` within the ladder budget. With `off`, the same generations must reproduce the loop. Report recovery rate and tokens saved.
- **Overhead:** the detector adds less than 1% to decode time per token at 4 slots, and allocation per slot is bounded.
