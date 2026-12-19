## Parameter tuning (dev set: data/english_dev.csv, 24 sentences)
Selected: Params(w_edit=0.7, w_phon=0.1, w_freq=0.0, w_ctx=0.2, accept_threshold=0.55, margin=0.0, realword_margin=2.0, max_auto_distance=2, ctx_temperature=1.0, langid_margin=0.15)
Dev objective: 0.810. 35 of 8008 grid settings are within the tie tolerance of the best, so the optimum is flat and the dev set is small; treat the exact values as indicative.

| System | Gold errors | P | R | F1 | Correction acc. | False-correction rate | Sentence acc. |
|---|---|---|---|---|---|---|---|
| Default parameters | 27 | 0.957 | 0.815 | 0.880 | 0.667 | 0.007 | 0.667 |
| Tuned parameters | 27 | 0.957 | 0.815 | 0.880 | 0.815 | 0.007 | 0.792 |

Top-10 stage-1 settings (objective, weights, threshold, margin):
- 0.773  edit=0.7 phon=0.1 freq=0.0 ctx=0.2 thr=0.55 margin=0.0
- 0.773  edit=0.4 phon=0.5 freq=0.0 ctx=0.1 thr=0.55 margin=0.0
- 0.773  edit=0.4 phon=0.5 freq=0.0 ctx=0.1 thr=0.6 margin=0.0
- 0.773  edit=0.4 phon=0.5 freq=0.0 ctx=0.1 thr=0.65 margin=0.0
- 0.773  edit=0.4 phon=0.5 freq=0.0 ctx=0.1 thr=0.7 margin=0.0
- 0.773  edit=0.5 phon=0.4 freq=0.0 ctx=0.1 thr=0.55 margin=0.0
- 0.773  edit=0.5 phon=0.4 freq=0.0 ctx=0.1 thr=0.6 margin=0.0
- 0.773  edit=0.5 phon=0.4 freq=0.0 ctx=0.1 thr=0.65 margin=0.0
- 0.773  edit=0.5 phon=0.4 freq=0.0 ctx=0.1 thr=0.7 margin=0.0
- 0.773  edit=0.6 phon=0.3 freq=0.0 ctx=0.1 thr=0.55 margin=0.0
