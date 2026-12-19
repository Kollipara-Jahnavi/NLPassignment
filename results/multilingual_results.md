## Hindi/Hinglish set (27 sentences) — before vs after
| System | Gold errors | P | R | F1 | Correction acc. | False-correction rate | Sentence acc. |
|---|---|---|---|---|---|---|---|
| A. Task A application (no multilingual changes) | 4 | 0.037 | 1.000 | 0.071 | 1.000 | 0.184 | 0.407 |
| B. + Unicode-aware tokenizer | 4 | 0.043 | 1.000 | 0.082 | 1.000 | 0.200 | 0.407 |
| C. + word-level language identification | 4 | 0.667 | 1.000 | 0.800 | 1.000 | 0.006 | 0.963 |

### A. Task A application (no multilingual changes) — by category
| System | Gold errors | P | R | F1 | Correction acc. | False-correction rate | Sentence acc. |
|---|---|---|---|---|---|---|---|
| ambiguous | 0 | 0.000 | n/a | n/a | n/a | 0.351 | 0.000 |
| code_mixed | 4 | 0.190 | 1.000 | 0.320 | 1.000 | 0.283 | 0.143 |
| correct_multilingual | 0 | 0.000 | n/a | n/a | n/a | 0.074 | 0.750 |
| mixed_script | 0 | 0.000 | n/a | n/a | n/a | 0.000 | 1.000 |
| pure_hindi | 0 | 0.000 | n/a | n/a | n/a | 0.000 | 1.000 |
| transliteration | 0 | 0.000 | n/a | n/a | n/a | 0.320 | 0.000 |

### C. + word-level language identification — by category
| System | Gold errors | P | R | F1 | Correction acc. | False-correction rate | Sentence acc. |
|---|---|---|---|---|---|---|---|
| ambiguous | 0 | 0.000 | n/a | n/a | n/a | 0.000 | 1.000 |
| code_mixed | 4 | 0.800 | 1.000 | 0.889 | 1.000 | 0.022 | 0.857 |
| correct_multilingual | 0 | n/a | n/a | n/a | n/a | 0.000 | 1.000 |
| mixed_script | 0 | n/a | n/a | n/a | n/a | 0.000 | 1.000 |
| pure_hindi | 0 | n/a | n/a | n/a | n/a | 0.000 | 1.000 |
| transliteration | 0 | n/a | n/a | n/a | n/a | 0.000 | 1.000 |

## English regression check (same English test set as Task A)
| System | Gold errors | P | R | F1 | Correction acc. | False-correction rate | Sentence acc. |
|---|---|---|---|---|---|---|---|
| A. Task A application (no multilingual changes) | 46 | 0.864 | 0.826 | 0.844 | 0.783 | 0.013 | 0.727 |
| C. + word-level language identification | 46 | 0.923 | 0.783 | 0.847 | 0.696 | 0.003 | 0.727 |
