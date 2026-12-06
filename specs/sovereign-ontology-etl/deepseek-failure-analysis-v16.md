# DeepSeek renderer failure analysis — 2026-12-05

## Scope and measured result

Three matched v16 blueprints were rendered with `deepseek-ai/DeepSeek-V4-Pro-0813`: two unseen-company leadership transitions and one training-split growth surge. They contain 32 artifacts in total. A separate Qwen per-artifact reviewer flagged 11, 16, and 6 exact spans, respectively (33 total). DeepSeek preserved every required evidence quote and met the loose length floor for every long-form artifact. Its own broad audit flagged 0, 3, and 3 spans. These are screening results, **not** adjudicated error counts or a representative estimate of dataset quality. Drafts remain quarantined.

The ignored local draft packets are in `data/model_comparison_v16/deepseek/`; the independent findings are in `data/model_comparison_v16/review/deepseek_*.json`. The comparative counts are in [model-comparison-v16.md](model-comparison-v16.md).

## Where generation fails

| Pattern | Observed DeepSeek text | Why it matters |
| --- | --- | --- |
| Invented workflow state | “The paperwork is in process”; “I have updated the finance tracker accordingly” | Approval and budget quotes do not establish that HR processing or tracker updates happened. These become extra events in the model input. |
| Invented notification metadata | “This notification was sent to the issue watchers listed on the ticket.” | The blueprint names a Jira notification but does not specify watchers. A reader could infer access or a subscription that was never planned. |
| Invented history and status | “Nothing has moved on that end since last week”; “There has been no movement on the approval side.” | The planned blocker establishes a current condition, not its history. |
| Meeting filler presented as fact | “coordination between engineering and operations remains steady”; “No additional assignments were made during the meeting.” | Longer notes turn unplanned conversation, conclusions, and absence claims into apparent records. |

These are examples, not an exhaustive manual label set. The prompt asks for substantive meeting discussion and natural depth while the blueprint usually provides only four fact quotes and a generic agenda. The model fills that gap with plausible processes, causal explanations, prior discussions, and decisions. A 30-minute meeting target increases this pressure. The current exact-quote check only proves required substrings are present once; it does not check neighboring claims, contradictions, or whether earlier context was faithfully used.

## Where review fails

The reviewer flags some supported content. In unseen episode 0 it flagged “We approved initial Q4 budget of $190k for Project Borealis,” even though the planned evidence quote is contained verbatim in that sentence. In the growth episode it flagged the Jira “Previous value: 2026-12-01,” although the earlier Slack artifact states that target. “Following up on the earlier budget note” is similarly supported by a prior artifact. The per-artifact reviewer sees only that artifact's planned quotes and background, so it cannot reliably adjudicate references to the preceding timeline. It also conflates a paraphrase of a planned fact with a new fact.

The reviewer misses some unsupported additions. For example, unseen episode 0 says the client “has not asked for anything outside the ordinary account review”; the blueprint only says the client requested roadmap clarity. The same episode's Slack message says there is “no clear path to unblock,” beyond its planned statement that the approval workflow is frozen. The separate reviewer did not flag either. Thus 33 flags is neither a true error total nor a lower bound.

The scrubber cannot simply turn these outputs into clean training data. On the two unseen episodes, applying the independent flags to the current sentence-removal function stops on a span that overlaps a required quote. The growth episode's first flagged pass is mechanically removable, but it has not passed subsequent reviews or human adjudication. Removing whole sentences can also damage natural continuity and leave an artifact misleading. A pair of clean passes by one reviewer does not establish that every material claim is grounded.

## Changes to try next

1. **Give each artifact a richer, explicit event plan.** Add source-scoped permitted details such as meeting discussion beats, notification fields, follow-up state, and prior-event references to the blueprint. Mark which details are durable ontology targets and which are realistic background. Both renderer and reviewer should receive this ledger. This supplies substance without forcing every workplace detail into the ontology.
2. **Review against the chronological episode.** For a claim in artifact N, show the reviewer that artifact's plan plus earlier permitted facts and artifacts, with provenance. Ask it to distinguish supported paraphrases, supported prior references, new unsupported assertions, and contradictions. Require exact offending spans and the claimed support or missing support; validate the spans in code.
3. **Repair by rerendering the affected artifact.** If a material claim is unsupported, send the source plan and offending spans back to the renderer, with its original body as context. Preserve every required quote and check again. Keep sentence removal only for isolated, clearly disposable text; never remove evidence-bearing sentences.
4. **Measure the reviewer before scaling.** Human-adjudicate a stratified sample, including unflagged sentences, across the scenario families and artifact media. Report reviewer precision and missed-claim rate separately from generation's unsupported-claim rate, quote preservation, length, and naturalness. Use a second reviewer or adjudicator on disagreements. Do not promote any draft based on self-audit or raw flag count alone.

The renderer CLI now defaults to DeepSeek and writes to a new ignored `data/ontology_drafts_v16_deepseek/` directory, avoiding an accidental resume of Qwen packets. The independent review CLI continues to default to Qwen and points at the DeepSeek draft directory. This changes future generation settings; it does not retroactively change the model named for previously generated training data in the competition manifest.
