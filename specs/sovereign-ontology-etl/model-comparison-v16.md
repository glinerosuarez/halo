# Nebius renderer comparison — 2026-12-05

The same v16 blueprints and render prompt were sent to `Qwen/Qwen3.8-27B` and `deepseek-ai/DeepSeek-V4-Pro-0813` on Nebius Token Factory. Two blueprints were unseen-company leadership-transition episodes; one was a training-split growth-surge episode. Both models used the current freeform renderer and its approximate length targets. A separate `Qwen/Qwen3.8-27B` adversarial, per-artifact review pass assessed both sets of bodies. The counts below are **reviewer-flagged spans**, not verified ground-truth error counts.

| Episode | Qwen quote issues | DeepSeek quote issues | Qwen reviewer flags | DeepSeek reviewer flags | Qwen total words | DeepSeek total words |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unseen 0, leadership transition | 1 | 0 | 21 | 11 | 966 | 994 |
| Unseen 1, leadership transition | 0 | 0 | 23 | 16 | 1,388 | 1,202 |
| Train 1, growth surge | 0 | 0 | 29 | 6 | 1,152 | 1,062 |
| **Total** | **1** | **0** | **73** | **33** | | |

DeepSeek preserved the planned evidence more consistently in this small sample and wrote similarly substantial notes and transcripts. Its growth-surge meeting note had 187 words and the call transcript 183. Manual reading found less unsupported operational detail than in Qwen's corresponding draft. It still introduced claims and occasionally echoed meta instructions such as saying that no further decisions were recorded. Its own audit missed many claims: it reported 0 and 3 findings on the two unseen episodes where the independent reviewer reported 11 and 16.

Qwen's broad self-audit failed to return a complete source list on the growth-surge episode after its retries. The independent per-artifact pass still evaluated that draft. This is another reason to keep generation and review results separate.

Neither renderer produced a training-ready episode. The conservative scrubber could not remove all flagged material without touching sentences containing labeled evidence. Keep Qwen as the configured default for now; DeepSeek is the stronger candidate for the next larger pilot. A change of default should follow broader sampling and human review of both false positives and missed claims.

Local ignored draft and review packets: `data/ontology_drafts_v16/eval_unseen/`, `data/model_comparison_v16/qwen/`, `data/model_comparison_v16/deepseek/`, and `data/model_comparison_v16/review/`.

## Third candidate: GLM-5.4

The same three blueprints and renderer prompt were also sent to Nebius `zai-org/GLM-5.4`. The same separate Qwen per-artifact reviewer assessed its drafts. Counts are reviewer-flagged spans, not verified ground-truth errors.

| Episode | GLM quote issues | GLM reviewer flags | GLM total words |
| --- | ---: | ---: | ---: |
| Unseen 0, leadership transition | 0 | 2 | 1,017 |
| Unseen 1, leadership transition | 1 | 5 | 1,412 |
| Train 1, growth surge | 1 | 18 | 1,365 |
| **Total** | **2** | **25** | |

GLM produced substantial meeting notes and transcripts, with no length-target issues. Its two leadership-transition episodes drew fewer reviewer flags than either earlier candidate, but the growth-surge episode drew 18 flags, versus DeepSeek's 6. It also omitted one required quote in each of two episodes. Manual inspection found further unsupported details that the reviewer did not flag, including meeting duration and discussion content in a leadership-transition note. Its self-audit varied sharply from the independent reviewer: 0 versus 2 flags, 39 versus 5, and 44 versus 18. These counts cannot establish that GLM is more faithful than DeepSeek.

Quarantine all three GLM drafts. DeepSeek remains the stronger candidate for a larger grounded-data pilot because it preserved every required quote in this matched sample. The renderer default was subsequently switched to DeepSeek; the independent reviewer remains Qwen. GLM is worth revisiting after the reviewer and quote-preservation checks improve. Local ignored packets: `data/model_comparison_v16/glm/` and `data/model_comparison_v16/review/glm_*.json`.
