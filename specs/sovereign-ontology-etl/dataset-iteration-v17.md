# Grounded scene pilot — 2026-12-05

## Change

Each factual artifact now receives optional `scene_beats` (planned background events and questions) and `prior_references` (exact evidence from earlier artifacts). These are available to the DeepSeek renderer and to the claim reviewer, but only the existing `facts` remain ontology labels. Prior references are checked during blueprint construction for source existence, chronology, and exact planned evidence. The rendering prompt allows faithful paraphrases and source-scoped background while forbidding unplanned outcomes. The review prompt can use the same prior references to assess earlier budget and date mentions without treating prior generated prose as ground truth.

The renderer also retries a single artifact if a required evidence quote is missing or repeated. It accepts the replacement only if **every** required quote appears exactly once and it clears the long-form length floor. Review quarantines short long-form drafts before claim screening. Qwen remains the first independent reviewer; the review CLI now requires a clean GLM-5.4 second pass before exporting a candidate. The programmatic function can omit this pass for isolated tests. An adjudication tool writes every first-reviewer flag plus one reproducible unflagged passage per artifact; a person can label each row `unsupported`, `supported`, or `non_material`. Its scorer reports labeled-flag precision and the unsupported rate among sampled unflagged passages. It deliberately does not call the latter full recall.

## Matched three-episode pilot

The pilot used the same two unseen leadership-transition seeds (`500000`, `500001`) and one training growth-surge seed (`1001`) as the v16 comparison, with DeepSeek rendering and a Qwen per-artifact adversarial review. Generated packets are local and ignored by Git under `data/ontology_drafts_v17_deepseek_pilot_fixed/`.

| Episode | Artifacts | Words | Final quote issues | Length issues | DeepSeek self-audit flags | Qwen reviewer flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unseen 0 | 10 | 1,014 | 0 | 0 | 1 | 4 |
| Unseen 1 | 11 | 1,214 | 0 | 0 | 0 | 3 |
| Train 1 | 11 | 1,241 | 0 | 0 | 0 | 2 |
| **Total** | **32** | | **0** | **0** | **1** | **9** |

An earlier v17 pass without the targeted quote retry omitted one required quote in each of two episodes. The final rerun had none. These are stochastic runs, so the before/after alone does not prove the retry caused the difference; the unit test verifies its acceptance rule.

**Do not interpret 9 versus v16's 33 flags as an accuracy gain.** Both the render and review prompts changed, and the reviewer still misses obvious material claims. In unseen episode 0, DeepSeek added “coordinate with Finance so the change is processed cleanly” to an HR email and a meeting “agreement to revisit sequencing,” neither planned; Qwen flagged neither. In the growth episode, it added “I will handle the paperwork on my side,” also unflagged. DeepSeek's own audit reported only one finding across the three episodes. All drafts remain quarantined.

A limited second-review check used GLM-5.4 on the HR email and meeting note in each episode (six artifacts). GLM flagged 10 spans where Qwen flagged 2 in those same artifacts, including the invented HR workflow. Some GLM flags were supported paraphrases, such as connection saturation during onboarding. The result supports disagreement-based human adjudication, not an automatic union of model flags.

The three local adjudication packets contain **9 flagged spans and 32 sampled unflagged passages**. No person has labeled them yet, so reviewer precision and missed-claim rate are **not measured**. Label the packet rows before claiming either metric or admitting a candidate to training. The scorer accepts a packet with partially completed labels but reports denominators, so incomplete adjudication remains visible.

## Next gate

1. Human-adjudicate flagged and sampled unflagged rows, including the known misses above, then score the packets. Use the second review's disagreements to prioritize additional checks.
2. Broaden the source-scoped event plans, especially HR and meeting workflow details, without turning every workplace event into an ontology label. Vary the beats across seeds and scenarios before scaling.
3. Pilot source-level rerendering for unsupported claims. Keep exact quote and chronology checks, and review every revised artifact again. Do not rely on sentence deletion for evidence-bearing or narrative passages.
4. Increase the pilot only after adjudicated unsupported-claim rate, reviewer miss rate, quote preservation, naturalness, and clean yield are recorded by scenario and medium.

Prepare or score a packet with `python ontology_etl/adjudicate_corpus.py prepare --draft <draft.json> --findings <findings.json> --output <packet.json>` or `python ontology_etl/adjudicate_corpus.py score --packet <packet.json>`. The direct script path requires only Python's standard library.
