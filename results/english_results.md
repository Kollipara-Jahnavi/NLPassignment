## English test set (44 sentences) — overall
| System | Gold errors | P | R | F1 | Correction acc. | False-correction rate | Sentence acc. |
|---|---|---|---|---|---|---|---|
| Baseline (dictionary + edit distance) | 46 | 0.705 | 0.674 | 0.689 | 0.543 | 0.022 | 0.477 |
| Proposed without context | 46 | 0.867 | 0.848 | 0.857 | 0.783 | 0.013 | 0.727 |
| Proposed without real-word check | 46 | 0.857 | 0.652 | 0.741 | 0.609 | 0.010 | 0.568 |
| Proposed (full) | 46 | 0.864 | 0.826 | 0.844 | 0.783 | 0.013 | 0.727 |
| Proposed + multilingual enhancement | 46 | 0.923 | 0.783 | 0.847 | 0.696 | 0.003 | 0.727 |

### Baseline (dictionary + edit distance) — by category
| System | Gold errors | P | R | F1 | Correction acc. | False-correction rate | Sentence acc. |
|---|---|---|---|---|---|---|---|
| ambiguous | 6 | 1.000 | 0.500 | 0.667 | 0.167 | 0.000 | 0.167 |
| correct | 0 | 0.000 | n/a | n/a | n/a | 0.000 | 1.000 |
| multi_error | 22 | 1.000 | 0.818 | 0.900 | 0.636 | 0.000 | 0.167 |
| non_word | 8 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| proper_domain | 2 | 0.143 | 1.000 | 0.250 | 1.000 | 0.117 | 0.375 |
| real_word | 8 | n/a | 0.000 | n/a | 0.000 | 0.000 | 0.000 |

### Proposed (full) — by category
| System | Gold errors | P | R | F1 | Correction acc. | False-correction rate | Sentence acc. |
|---|---|---|---|---|---|---|---|
| ambiguous | 6 | 1.000 | 0.500 | 0.667 | 0.500 | 0.000 | 0.500 |
| correct | 0 | 0.000 | n/a | n/a | n/a | 0.013 | 0.875 |
| multi_error | 22 | 1.000 | 0.818 | 0.900 | 0.727 | 0.000 | 0.333 |
| non_word | 8 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| proper_domain | 2 | 0.286 | 1.000 | 0.444 | 1.000 | 0.050 | 0.625 |
| real_word | 8 | 1.000 | 0.875 | 0.933 | 0.875 | 0.000 | 0.875 |

Parameters: Params(w_edit=0.7, w_phon=0.1, w_freq=0.0, w_ctx=0.2, accept_threshold=0.55, margin=0.0, realword_margin=2.0, max_auto_distance=2, ctx_temperature=1.0, langid_margin=0.15)
