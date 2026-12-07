# Frozen Eyes, Cheap Hands

Code and data for *Frozen Eyes, Cheap Hands: A Small Controller on Frozen Video and Language Models*.

V (V-JEPA 2 ViT-L) and T (Qwen3-8B) are frozen; only C, a 5.8M-parameter controller, is trained. GPU work runs on [Modal](https://modal.com), one A10G per job.

## Layout

```
agent/      Modal code: pipeline.py (data, training, locked test), language.py (Table 3), latency.py,
            controller.py (C), sim.py and plus_sim.py (simulators), goal.py, nets.py, qwen_states.py
analysis/   build the tables and figure from result files (laptop, no GPU)
sampling/   draw the development set and the locked test
data/       instruction sets and the locked-test variant list
results/    the paper's result files
```

## Check the paper's numbers (free)

```
pip install numpy matplotlib
python analysis/tables.py     # Tables 1-2 and appendix tables
python analysis/figure.py     # per-axis figure
python analysis/language.py   # Table 3
python analysis/review.py     # label control and no-noise test
```

These rebuild every table and interval in the paper except two Appendix F intervals. Intervals are a 95% bootstrap over training seeds and variants (variants only for one-seed results).

## Rerun everything

Needs a Modal account (`pip install modal && modal setup`); models, demonstrations and assets download automatically to the volume `frozen-agent`. Run `modal run <step>` in order:

1. `agent/pipeline.py::assets`, `::render`, `::encode`, `::text`, `::stats`
2. `agent/pipeline.py::train_base` (Base)
3. `agent/pipeline.py::encode_augmented`, `::render_rand`, `::encode_rand`, `::language`
4. `agent/pipeline.py::train` (the ladder and the final agent, seeds 0-2)
5. `agent/pipeline.py::final` (locked test and standard LIBERO, about 6.7 h)
6. `agent/pipeline.py::review` (label control, no-noise test)
7. `agent/language.py::control`, `::exp_b`, `::exp_f`, `::exp_f_sim`, `::exp_a_parse`, `::exp_a`
8. `agent/latency.py`

Then run the analysis scripts with `results/run` as the argument. Steps 1-5 cost about $24. Expect numbers within seed noise, not identical files.

The pipeline was ported from the research code and has not been rerun end to end here; please open an issue if a step fails.

## Not included

Appendix F (standard-LIBERO findings), the development-set check, and the text of the final paraphrases (only their Qwen codes were saved).

## Credits

LIBERO (commit 8f1084e), LIBERO-Plus (commit 4976dc3), Constellation's `extract_lt_states` (commit cd55954).

## Other links
- Paper: [pre-print](https://shunyaresearch.systems/papers/frozen-eyes-cheap-hands.pdf)
- Dataset: [huggingface](https://huggingface.co/datasets/shunyaresearch/5.8-M-instructions)
- Model: [hugging face](https://huggingface.co/shunyaresearch/5.8-M-controller)

## LICENSE
MIT License
