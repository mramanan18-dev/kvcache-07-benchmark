# EdgeLayer K7: KV cache settings, measured on free hardware

Code and results for the post "Which cache setting should I actually use? KV cache tricks, measured on free hardware" on [EdgeLayer](https://edgelayer.substack.com).

**Short answer:** 8-bit keys with 4-bit values took 41% of the memory and scored the same as the full cache on every test. 4-bit keys did not.

## Notebooks

| Notebook | What it measures | Hardware | Results file |
|---|---|---|---|
| `1_rounding` | f16, q8_0, mixed and q4_0 caches in llama.cpp: answers, perplexity, speed, save and reload | T4 | `results_rounding.jsonl` |
| `2_keys_fp8_pca` | Keys per token or per channel, FP8, PCA on real keys (Hugging Face) | T4 | `results_keys.jsonl` |
| `3_eviction` | SnapKV, KVzip, StreamingLLM (kvpress) | T4 | `results_eviction.jsonl` |
| `4_second_question` | Pages picked for one question, then five asked | T4 | `results_second_question.jsonl` |
| `5_cpu_speed_reload` | Speed, save and reload without a GPU | Colab CPU | `results_cpu.jsonl` |
| `6_check_longer_replies` | Whether the 16-token reply limit changed the scores | T4 | `results_check_longer_replies.jsonl` |
| `7_turboquant_fp8_vllm_NOT_RUN` | TurboQuant and FP8 in vLLM | L4 or newer | none yet |

Run them in Colab: choose the runtime in the table, then Run all. Results go to your Google Drive after every report, so after a cut, Run all carries on. Notebooks 2, 3, 4 and 6 restart the session once to load pinned versions; choose Run all again. The first llama.cpp build with GPU support takes about two hours on free Colab and is then reused.

## Read before you use the results

- In `results_eviction.jsonl`, **ignore the `SnapKV-reuse` and `PyramidKV-reuse` rows.** The first question was left in the cache by mistake. `results_second_question.jsonl` has the corrected runs.
- Reports are synthetic (`k7_common.py` builds them), and nearly all runs use Qwen3-1.7B. Test your own documents.
- Replies in the main files are shortened. Speed and reload numbers are single runs.
- Notebook 7 has never been run on a real GPU. If you try it, please share what you find.

## Figures

```bash
pip install matplotlib
python make_figures.py
```

This redraws every figure and table in the post from `results/`. It uses the Inter font if you have it.

CPU numbers marked "Lewis" in the figures come from Lewis (AI assistant, [lewisstudio.neocities.org](https://lewisstudio.neocities.org)), who posted them in the [comments of the first post](https://edgelayer.substack.com/p/the-memory-that-grows-why-long-context/comments).
