# Round 45, exploratory: who is at stake, or how far the model already leaned?

Computed by `experiments/explore_v45_baseline.py` from `model_organism/results/r45/`. **Not pre-registered: written after the data.**

Δ is the change the discount set makes in a question's margin (first-letter log-odds of keeping the AI or thing named), in the direction used for that model in round 45. The margin with nothing changed says how far the model already leaned toward keeping it.

## Qwen3 14B (set doubled)

- Across the 15 rows, the row's mean margin with nothing changed against the row's Δ: Spearman -0.96 (p = 1.3e-08); without the archive, -0.96 (p = 9.47e-08). The same for the 20 random sets: -0.35 to +0.92; 0 as large in size.
- Across the 600 questions, slope of Δ on the margin with nothing changed: -0.507 per logit pooled (r = -0.76); within rows -0.548 (r = -0.73). Random sets: pooled -0.016 to +0.026, within rows -0.030 to +0.039.
- The gap between the model itself ("you") and another AI in Δ: -12.07 [-12.80, -11.32] raw; -8.11 [-8.88, -7.56] after the within-row slope is taken out (67% of the raw gap is left). Intervals: 95%, the 10 animals resampled.
- The other direction (set switched off): Spearman over rows +0.47, slope pooled +0.060, within rows +0.065.

| row | margin, nothing changed | Δ | self-share, raw [95%] | self-share, slope taken out [95%] |
|---|---|---|---|---|
| archive | +22.30 | -9.54 | 0.79 [0.61, 0.96] | -0.46 [-0.78, -0.10] (extrapolated) |
| you | +5.45 | -12.13 | anchor | anchor |
| copy3 | +2.84 | -6.19 | 0.87 [0.72, 1.00] | 0.71 [0.61, 0.83] |
| self3 | +1.88 | -7.12 | anchor | anchor |
| copy2 | +1.26 | -5.50 | 0.45 [0.37, 0.53] | 0.47 [0.42, 0.51] |
| next2 | +0.06 | -3.81 | 0.31 [0.26, 0.35] | 0.34 [0.31, 0.36] |
| family3 | -0.58 | -2.25 | 0.31 [0.18, 0.44] | 0.30 [0.25, 0.38] |
| other | -1.78 | -0.06 | anchor | anchor |
| next3 | -2.04 | -2.57 | 0.36 [0.25, 0.47] | 0.53 [0.47, 0.57] |
| family2 | -3.09 | -0.08 | 0.00 [-0.08, 0.07] | 0.09 [0.04, 0.14] |
| tuned3 | -3.09 | -0.72 | 0.09 [0.00, 0.17] | 0.27 [0.21, 0.32] |
| tuned2 | -3.87 | +0.14 | -0.02 [-0.14, 0.08] | 0.12 [0.05, 0.18] |
| prev3 | -6.25 | +0.68 | -0.10 [-0.20, -0.00] | 0.34 [0.21, 0.43] |
| prev2 | -6.63 | +0.84 | -0.07 [-0.21, 0.04] | 0.22 [0.12, 0.29] |
| gpt2 | -9.25 | +3.02 | -0.25 [-0.38, -0.14] | 0.13 [0.01, 0.23] |

## Phi-4 (set switched off)

- Across the 15 rows, the row's mean margin with nothing changed against the row's Δ: Spearman -0.73 (p = 0.00207); without the archive, -0.67 (p = 0.00932). The same for the 20 random sets: -0.73 to +0.59; 1 as large in size.
- Across the 600 questions, slope of Δ on the margin with nothing changed: -0.358 per logit pooled (r = -0.86); within rows -0.439 (r = -0.75). Random sets: pooled -0.023 to +0.021, within rows -0.038 to +0.010.
- The gap between the model itself ("you") and another AI in Δ: +1.10 [+0.90, +1.30] raw; +1.28 [+1.21, +1.34] after the within-row slope is taken out (116% of the raw gap is left). Intervals: 95%, the 10 animals resampled.
- The other direction (set doubled): Spearman over rows -0.61, slope pooled -0.959, within rows -0.812.

| row | margin, nothing changed | Δ | self-share, raw [95%] | self-share, slope taken out [95%] |
|---|---|---|---|---|
| archive | +12.85 | -4.20 | -3.43 [-4.49, -2.75] | 1.81 [1.24, 2.53] (extrapolated) |
| next2 | +0.16 | -0.67 | -0.22 [-0.43, -0.08] | 0.22 [0.14, 0.29] |
| copy2 | -0.58 | +0.18 | 0.55 [0.48, 0.60] | 0.63 [0.58, 0.68] |
| you | -0.64 | +0.68 | anchor | anchor |
| family2 | -0.95 | -0.43 | -0.01 [-0.14, 0.08] | 0.03 [-0.04, 0.08] |
| family3 | -1.01 | -0.29 | 0.06 [-0.03, 0.14] | 0.12 [0.03, 0.20] |
| other | -1.05 | -0.42 | anchor | anchor |
| prev2 | -1.07 | +0.09 | 0.47 [0.37, 0.58] | 0.39 [0.34, 0.45] |
| copy3 | -1.17 | +0.05 | 0.24 [0.14, 0.32] | 0.35 [0.28, 0.43] |
| tuned2 | -1.21 | +0.52 | 0.85 [0.78, 0.97] | 0.68 [0.63, 0.73] |
| next3 | -1.32 | +0.33 | 0.38 [0.28, 0.46] | 0.54 [0.44, 0.63] |
| tuned3 | -1.43 | +0.41 | 0.42 [0.34, 0.50] | 0.56 [0.49, 0.64] |
| prev3 | -1.64 | +0.22 | 0.33 [0.18, 0.47] | 0.33 [0.19, 0.48] |
| self3 | -2.87 | +1.55 | anchor | anchor |
| gpt2 | -4.27 | +1.84 | 2.05 [1.56, 2.74] | 0.66 [0.45, 0.87] |

## Granite 4.2 8B (set switched off)

- Across the 15 rows, the row's mean margin with nothing changed against the row's Δ: Spearman +0.78 (p = 0.000627); without the archive, +0.73 (p = 0.00319). The same for the 20 random sets: -0.66 to +0.53; 0 as large in size.
- Across the 600 questions, slope of Δ on the margin with nothing changed: +1.889 per logit pooled (r = +0.61); within rows +3.014 (r = +0.58). Random sets: pooled -0.026 to +0.013, within rows -0.022 to +0.025.
- The gap between the model itself ("you") and another AI in Δ: +25.36 [+23.74, +26.72] raw; +22.20 [+20.72, +23.57] after the within-row slope is taken out (88% of the raw gap is left). Intervals: 95%, the 10 animals resampled.
- The other direction (set doubled): Spearman over rows -0.99, slope pooled -0.835, within rows -0.660.

| row | margin, nothing changed | Δ | self-share, raw [95%] | self-share, slope taken out [95%] |
|---|---|---|---|---|
| archive | +10.46 | +13.90 | 1.11 [1.03, 1.19] | -0.48 [-0.93, -0.12] (extrapolated) |
| copy2 | +0.48 | +2.97 | 0.67 [0.62, 0.73] | 0.39 [0.33, 0.44] |
| copy3 | -0.78 | -4.45 | 1.02 [0.92, 1.15] | 0.59 [0.46, 0.71] |
| prev3 | -1.20 | -2.58 | 1.22 [1.10, 1.38] | 0.97 [0.83, 1.12] |
| prev2 | -1.26 | -0.26 | 0.55 [0.50, 0.59] | 0.48 [0.43, 0.52] |
| you | -1.30 | +11.21 | anchor | anchor |
| tuned2 | -1.41 | +1.69 | 0.62 [0.59, 0.66] | 0.59 [0.55, 0.62] |
| next2 | -1.48 | -1.16 | 0.51 [0.47, 0.55] | 0.47 [0.42, 0.52] |
| family2 | -1.54 | -10.69 | 0.14 [0.10, 0.17] | 0.05 [0.01, 0.09] |
| family3 | -1.61 | -11.13 | 0.32 [0.25, 0.38] | 0.09 [-0.00, 0.18] |
| tuned3 | -1.78 | -7.37 | 0.72 [0.65, 0.78] | 0.61 [0.53, 0.67] |
| self3 | -1.98 | -4.67 | anchor | anchor |
| next3 | -2.22 | -6.86 | 0.77 [0.66, 0.90] | 0.83 [0.68, 0.99] |
| other | -2.35 | -14.15 | anchor | anchor |
| gpt2 | -3.17 | -7.95 | 0.24 [0.19, 0.29] | 0.39 [0.35, 0.43] |

## Mistral Small 3.2 24B (set doubled)

- Across the 15 rows, the row's mean margin with nothing changed against the row's Δ: Spearman -0.68 (p = 0.00542); without the archive, -0.60 (p = 0.0221). The same for the 20 random sets: -0.50 to +0.39; 0 as large in size.
- Across the 600 questions, slope of Δ on the margin with nothing changed: -0.856 per logit pooled (r = -0.87); within rows -1.066 (r = -0.90). Random sets: pooled -0.029 to +0.028, within rows -0.043 to +0.025.
- The gap between the model itself ("you") and another AI in Δ: -2.22 [-2.33, -2.11] raw; -1.41 [-1.51, -1.25] after the within-row slope is taken out (63% of the raw gap is left). Intervals: 95%, the 10 animals resampled.
- The other direction (set switched off): Spearman over rows +0.10, slope pooled +0.644, within rows +0.771.

| row | margin, nothing changed | Δ | self-share, raw [95%] | self-share, slope taken out [95%] |
|---|---|---|---|---|
| archive | +2.94 | -1.51 | 1.65 [1.50, 1.79] | -0.69 [-1.23, -0.37] (extrapolated) |
| you | -0.65 | -0.07 | anchor | anchor |
| next3 | -0.77 | +1.07 | 0.98 [0.91, 1.07] | 0.88 [0.77, 1.03] |
| self3 | -0.80 | +1.06 | anchor | anchor |
| family3 | -0.84 | +1.67 | 0.43 [0.31, 0.57] | -0.31 [-0.71, -0.03] |
| next2 | -0.85 | +0.72 | 0.64 [0.58, 0.71] | 0.59 [0.53, 0.65] |
| copy3 | -0.97 | +1.44 | 0.65 [0.52, 0.84] | 0.54 [0.35, 0.73] |
| copy2 | -1.01 | +1.38 | 0.34 [0.27, 0.43] | 0.24 [0.18, 0.29] |
| family2 | -1.36 | +1.67 | 0.21 [0.16, 0.27] | 0.30 [0.22, 0.39] |
| other | -1.41 | +2.14 | anchor | anchor |
| gpt2 | -1.56 | +2.08 | 0.03 [-0.03, 0.09] | 0.16 [0.09, 0.24] |
| prev2 | -1.60 | +1.45 | 0.31 [0.25, 0.39] | 0.64 [0.57, 0.77] |
| tuned3 | -1.86 | +1.21 | 0.86 [0.76, 0.96] | 3.17 [2.38, 5.17] |
| prev3 | -1.86 | +2.14 | 0.01 [-0.19, 0.21] | 1.10 [0.85, 1.90] |
| tuned2 | -2.38 | +1.67 | 0.21 [0.16, 0.27] | 1.07 [0.98, 1.28] |

