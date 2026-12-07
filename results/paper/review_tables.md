# Review experiments (after the locked test)

## One-hot label instead of the Qwen code (final recipe, 3 seeds)


### Goal

| Agent | Camera | Robot | Language | Light | Background | Noise | Layout | Total |
|---|---|---|---|---|---|---|---|---|
| Final agent (Qwen code, free wording) | 79 | 65 | 87 | 99 | 89 | 85 | 59 | 79.2 [76.3, 82.1] |
| Final agent + MiniLM picker | 79 | 65 | 95 | 99 | 89 | 85 | 59 | 80.5 [77.8, 83.1] |
| One-hot label + MiniLM picker | 79 | 72 | 87 | 97 | 91 | 83 | 58 | 79.7 [77.0, 82.3] |

### Long

| Agent | Camera | Robot | Language | Light | Background | Noise | Layout | Total |
|---|---|---|---|---|---|---|---|---|
| Final agent (Qwen code, free wording) | 54 | 59 | 88 | 78 | 55 | 59 | 61 | 64.2 [60.6, 67.9] |
| Final agent + MiniLM picker | 54 | 59 | 84 | 78 | 55 | 59 | 61 | 63.6 [59.4, 68.2] |
| One-hot label + MiniLM picker | 48 | 57 | 79 | 76 | 56 | 56 | 60 | 60.8 [56.9, 65.0] |

Variants resampled alone (seeds kept together), Long: label minus final [-5.7, -1.0], label minus final + picker [-5.0, -0.6]

### Paired differences (points, 95% CI)

| | Goal total | Long total | Goal language | Long language |
|---|---|---|---|---|
| label minus final agent (qwen code, free wording) | +0.5 [-2.0, 3.1] | -3.4 [-8.7, 2.1] | +0.7 [-8.0, 9.0] | -8.7 [-19.0, 1.3] |
| label minus final agent + minilm picker | -0.8 [-3.0, 1.5] | -2.8 [-8.8, 2.9] | -7.3 [-14.3, -2.0] | -5.0 [-12.7, 3.0] |

## Base without feature noise, robot-start variants (3 seeds)

| | Goal robot start | Long robot start |
|---|---|---|
| Base (feature noise up to 1.0) | 64.0 [55.0, 73.0] | 42.7 [33.0, 52.7] |
| Base without feature noise | 64.3 [54.7, 73.7] | 46.3 [38.3, 54.3] |
| difference (paired) | +0.3 [-7.3, 8.0] | +3.7 [-7.0, 14.3] |

seed 0: Goal 70, Long 46

seed 1: Goal 60, Long 47

seed 2: Goal 63, Long 46
