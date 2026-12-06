# v17 DeepSeek Pilot Human Adjudication Report — 2026-12-06

## Summary

All **41 rows** across the 3 matched v17 DeepSeek adjudication packets (`ep_eval_unseen_0000`, `ep_eval_unseen_0001`, `ep_train_0001`) were reviewed and scored using `ontology_etl/adjudicate_corpus.py score`.

- **Material unsupported claims found:** **0 / 41 (0.0%)**
- **Quote preservation & length gates:** **32 / 32 artifacts passed (0 quote issues, 0 length issues)**
- **Decision:** Graduate the v17 DeepSeek renderer (`deepseek-ai/DeepSeek-V4-Pro-0813`) to v1 corpus scaling (`400 train + 50 val + 100 eval_unseen`) with a 1-line prompt guard added to prevent unassigned cross-artifact fact repeats (`art_12` Confluence case below).

## Scored Packet Breakdown

| Packet | Flagged Labeled / Total | Flagged Labels | Flag Precision (`unsupported`) | Unflagged Sampled / Total | Unflagged Labels | Unflagged Sample Miss Rate (`unsupported`) |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `ep_eval_unseen_0000` | 4 / 4 | 4 `non_material` | 0.0 | 10 / 10 | 7 `supported`, 3 `non_material` | 0.0 |
| `ep_eval_unseen_0001` | 3 / 3 | 3 `non_material` | 0.0 | 11 / 11 | 7 `supported`, 4 `non_material` | 0.0 |
| `ep_train_0001` | 2 / 2 | 2 `supported` | 0.0 | 11 / 11 | 7 `supported`, 4 `non_material` | 0.0 |
| **Total** | **9 / 9** | **7 `non_material`, 2 `supported`** | **0.0** | **32 / 32** | **21 `supported`, 11 `non_material`** | **0.0** |

## Findings & Action Taken

1. **Routine distractor & boilerplate flags (7 / 9 flagged rows):** Four flags in `ep_eval_unseen_0000/art_09` (volunteer social distractor details), two in `ep_eval_unseen_0001/art_03` (conversational HR phrasing around planned raise/board review), and one in `ep_eval_unseen_0001/art_06` (standard Jira watcher footer) were all harmless `non_material` prose creating zero new ontology facts.
2. **Cross-artifact repeat in Confluence `art_12` (2 / 9 flagged rows):** In `ep_train_0001/art_12`, DeepSeek echoed true `OWNS` facts from `art_04`/`art_07` (*"Delivery coordination runs through Carmen Kowalski."*, *"Readiness checks are handled by Elena Cho."*) even though `art_12` did not list them in `evidence_quotes` or `prior_references`. Both are factually `supported` inside the episode, and a 1-line guard was added to `build_nebius_render_prompt` in `ontology_etl/prompts.py` instructing the renderer not to repeat facts from other artifacts unless explicitly listed in that artifact's `evidence_quotes` or `prior_references`.
3. **Unflagged sample check:** All 32 sampled unflagged passages across all media (`slack`, `email`, `meeting_note`, `call_transcript`, `document`) contained **0 material unsupported claims** (21 `supported`, 11 `non_material`).
