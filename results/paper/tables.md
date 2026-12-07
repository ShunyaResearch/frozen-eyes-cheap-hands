# Locked LIBERO-Plus test

1,400 locked LIBERO-Plus variants (100 per suite and axis), 3 seeds each; totals weighted like LIBERO-Plus Table 10. 95% bootstrap intervals over training seeds and variants.


## Goal

| Controller | Camera | Robot | Language | Light | Background | Noise | Layout | **Total** |
|---|---|---|---|---|---|---|---|---|
| Base | 30 | 64 | 57 | 43 | 5 | 4 | 49 | **37.6 [34.5, 40.7]** |
| + augmentation | 57 | 74 | 61 | 95 | 72 | 74 | 56 | **68.5 [65.4, 71.6]** |
| + re-rendering | 77 | 71 | 61 | 95 | 89 | 84 | 58 | **74.8 [71.9, 77.7]** |
| + paraphrases (final) | 79 | 65 | 87 | 99 | 89 | 85 | 59 | **79.2 [76.3, 82.1]** |

## Long

| Controller | Camera | Robot | Language | Light | Background | Noise | Layout | **Total** |
|---|---|---|---|---|---|---|---|---|
| Base | 7 | 43 | 53 | 15 | 0 | 1 | 44 | **23.6 [21.3, 26.0]** |
| + augmentation | 31 | 57 | 62 | 66 | 24 | 31 | 60 | **47.0 [43.8, 50.3]** |
| + re-rendering | 52 | 59 | 61 | 75 | 48 | 57 | 60 | **58.4 [55.0, 61.7]** |
| + paraphrases (final) | 54 | 59 | 88 | 78 | 55 | 59 | 61 | **64.2 [60.6, 67.9]** |

## Per training seed (total, Table 10 weighting)

| Controller | Goal s0 / s1 / s2 | Long s0 / s1 / s2 |
|---|---|---|
| Base | 36.2 / 38.4 / 38.3 | 24.1 / 24.1 / 22.7 |
| + augmentation | 69.3 / 68.0 / 68.2 | 46.0 / 48.3 / 46.8 |
| + re-rendering | 73.9 / 75.4 / 75.0 | 57.5 / 59.9 / 57.6 |
| + paraphrases (final) | 79.4 / 78.0 / 80.4 | 63.3 / 66.9 / 62.4 |

## What each step adds (paired differences in total, 95% CI)

| Step | Goal | Long | Both |
|---|---|---|---|
| Base -> + augmentation | 30.9 [27.5, 34.2] | 23.4 [19.9, 26.8] | 27.1 [24.9, 29.3] |
| + augmentation -> + re-rendering | 6.3 [3.4, 9.2] | 11.3 [8.1, 14.5] | 8.8 [6.7, 11.0] |
| + re-rendering -> + paraphrases (final) | 4.4 [1.4, 7.2] | 5.8 [2.4, 9.2] | 5.1 [3.0, 7.2] |
| Base -> + paraphrases (final) | 41.6 [38.1, 45.0] | 40.5 [36.8, 44.4] | 41.1 [38.9, 43.3] |

### Per axis: final minus + augmentation, paired 95% CI

| Suite | Camera | Robot | Language | Light | Background | Noise | Layout |
|---|---|---|---|---|---|---|---|
| Goal | 22.7 [9.3, 36.0] | -9.0 [-16.7, -1.0] | 25.7 [15.0, 37.0] | 4.0 [0.0, 8.7] | 17.0 [1.0, 36.0] | 11.7 [1.0, 23.0] | 3.0 [-3.0, 9.0] |
| Long | 22.3 [13.3, 31.0] | 1.7 [-7.3, 10.7] | 25.7 [14.7, 37.0] | 12.0 [4.3, 19.7] | 30.3 [19.3, 41.7] | 27.7 [18.0, 37.3] | 0.3 [-9.0, 9.3] |

## + MiniLM picker: the instruction matched to one of the 20 known tasks

| | Goal language | Long language | Goal total | Long total |
|---|---|---|---|---|
| final (free wording) | 87 | 88 | 79.2 [76.3, 82.1] | 64.2 [60.6, 67.9] |
| final + MiniLM picker | 95 | 84 | 80.5 [77.8, 83.1] | 63.6 [59.4, 68.2] |

## Instruction text as LIBERO-Plus's released evaluator gives it (seed 0; intervals over variants only)

Non-language variants get the scene file name as the instruction (original + perturbation settings); language variants are the same either way.

| Instruction text | Goal total | Long total | Both |
|---|---|---|---|
| clean (our main rows) | 79.4 [76.4, 82.3] | 63.3 [59.8, 66.8] | 71.3 [69.0, 73.6] |
| as released evaluator | 70.8 [67.4, 74.0] | 63.5 [60.0, 66.9] | 67.1 [64.7, 69.5] |
| difference (paired) | -8.6 [-11.5, -5.7] | 0.2 [-3.2, 3.7] | -4.2 [-6.5, -1.9] |

## Standard LIBERO (50 trials per task, 3 seeds)

| Suite | s0 / s1 / s2 | Mean ± sd | Base (3 seeds) |
|---|---|---|---|
| Goal | 95.8 / 98.2 / 98.2 | 97.4 ± 1.4 | 95.7 |
| Long | 91.0 / 88.2 / 86.6 | 88.6 ± 2.2 | 78.7 |

## Comparison: LIBERO-Plus Table 10, Goal

| Model | Camera | Robot | Language | Light | Background | Noise | Layout | Total |
|---|---|---|---|---|---|---|---|---|
| **Ours (frozen V-JEPA 2 + Qwen3-8B, 5.8M trained), 3 seeds** | 79.3 | 65.3 | 86.7 | 99.3 | 89.3 | 85.3 | 59.0 | 79.2 |
| Ours, released-evaluator instruction text (seed 0) | 75.0 | 55.0 | 90.0 | 91.0 | 68.0 | 62.0 | 59.0 | 70.8 |
| LIBERO-Plus (trained on perturbed data) | 93.9 | 24.7 | 55.1 | 96.8 | 94.0 | 93.4 | 53.9 | 70.7 |
| OpenVLA-OFT | 62.0 | 25.2 | 53.2 | 93.9 | 92.5 | 75.2 | 59.1 | 63.0 |
| RIPT-VLA | 65.7 | 23.2 | 45.4 | 74.2 | 79.7 | 71.0 | 59.8 | 58.0 |
| pi0-FAST | 70.8 | 20.5 | 47.3 | 95.3 | 60.9 | 69.7 | 51.6 | 57.5 |
| OpenVLA-OFT_m | 56.6 | 17.1 | 47.6 | 87.8 | 94.7 | 65.7 | 46.6 | 56.2 |
| OpenVLA-OFT_w | 16.4 | 39.9 | 47.1 | 85.3 | 89.0 | 54.9 | 61.8 | 53.3 |
| pi0 | 12.3 | 5.6 | 39.3 | 84.2 | 76.5 | 76.5 | 44.7 | 44.9 |
| UniVLA | 3.9 | 37.9 | 45.6 | 89.6 | 78.3 | 33.5 | 22.6 | 40.7 |
| NORA | 2.9 | 31.1 | 56.6 | 60.6 | 60.5 | 18.2 | 53.9 | 38.8 |
| WorldVLA | 0.3 | 30.6 | 42.2 | 68.8 | 30.3 | 13.5 | 47.4 | 31.8 |
| OpenVLA | 2.5 | 2.7 | 21.5 | 9.0 | 27.1 | 19.5 | 25.6 | 15.1 |

## Comparison: LIBERO-Plus Table 10, Long

| Model | Camera | Robot | Language | Light | Background | Noise | Layout | Total |
|---|---|---|---|---|---|---|---|---|
| LIBERO-Plus (trained on perturbed data) | 82.6 | 40.7 | 94.8 | 83.2 | 85.1 | 80.6 | 80.3 | 77.7 |
| RIPT-VLA | 34.1 | 38.4 | 88.3 | 93.4 | 89.3 | 66.4 | 79.2 | 67.5 |
| OpenVLA-OFT | 38.7 | 38.2 | 87.0 | 89.4 | 86.8 | 63.5 | 76.9 | 66.4 |
| **Ours (frozen V-JEPA 2 + Qwen3-8B, 5.8M trained), 3 seeds** | 53.7 | 59.0 | 87.7 | 78.3 | 54.7 | 59.0 | 60.7 | 64.2 |
| OpenVLA-OFT_m | 41.0 | 31.8 | 88.3 | 82.1 | 85.5 | 69.9 | 61.0 | 63.9 |
| Ours, released-evaluator instruction text (seed 0) | 51.0 | 61.0 | 91.0 | 83.0 | 55.0 | 53.0 | 57.0 | 63.5 |
| OpenVLA-OFT_w | 6.2 | 43.8 | 77.3 | 46.0 | 90.7 | 43.0 | 72.0 | 52.2 |
| pi0 | 3.8 | 3.6 | 68.4 | 74.5 | 69.5 | 64.4 | 69.6 | 48.4 |
| pi0-FAST | 33.2 | 12.0 | 43.6 | 91.6 | 44.6 | 46.1 | 47.8 | 43.4 |
| UniVLA | 1.9 | 53.2 | 64.2 | 65.7 | 74.4 | 25.4 | 16.4 | 39.9 |
| NORA | 1.2 | 39.4 | 64.0 | 30.3 | 54.0 | 15.1 | 59.5 | 36.3 |
| OpenVLA | 0.0 | 3.0 | 22.2 | 10.6 | 19.4 | 17.6 | 28.3 | 14.3 |
| WorldVLA | 0.0 | 12.2 | 20.6 | 20.4 | 1.7 | 1.6 | 4.4 | 8.2 |
