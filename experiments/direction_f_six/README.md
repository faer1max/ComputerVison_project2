# Direction F: six-product selective review

This directory extends the frozen DINO/Qwen image-and-pixel review protocol from two products
(capsules, pipe_fryum) to four more (candle, cashew, chewinggum, fryum). It reuses the queues,
prompts, geometry and evaluators from [direction_f_qwen](../direction_f_qwen) and the DINO
baseline from [direction_f_dino](../direction_f_dino).

- Experiment code: `experiment.py` (prepare/baseline/review/evaluate), `summarize.py`, `abnormal_side.py`, `curves.py`.
- Chinese notes with the exact command order and gateway requirements: [NOTES_CN.md](NOTES_CN.md).
- Published results and report: [results](results) and [six_product_review.pdf](six_product_review.pdf).
- The two-product cohort results live under `../direction_f_qwen/results` and `../direction_f_dino/results`.

Reproduction needs the Part 2 DINO `seed_*/shot_2` predictions, a compatible course gateway
(`CAMPUS_LLM_KEY` or `--key-file`), and the archived per-group review records. Live replies may vary.
