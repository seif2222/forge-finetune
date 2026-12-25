# QLoRA fine-tune: C/C++ vulnerability classifier (Qwen2.5-Coder-1.5B)

A single C function in, `vulnerable: yes` or `vulnerable: no` out. This is the fine-tuning
recipe from the VulnForge project (github.com/seif2222/VulnForge), packaged so you can run it
yourself: one Colab notebook, a project-disjoint split, and a real evaluation instead of a
demo. It fits on a free T4 and takes about 80 minutes.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/seif2222/forge-finetune/blob/main/forge_qlora_colab.ipynb)

This is that project's recipe repackaged: the same split, the same prompt, the same training
loop and the same scoring rule, in one file you can run. Nothing here is a stub.

## What you get

- `forge_finetune.py`: dataset builder, QLoRA training loop, scorer, adapter merge, Ollama
  Modelfile writer, and a CPU smoke test. One file, no framework in the way.
- `forge_qlora_colab.ipynb`: the whole run on a free Colab T4, in order.
- The exact prompt, token budget and scoring rule the model was trained with, so the numbers
  are reproducible rather than approximate.

## Results

Measured on a project-disjoint test split: no project appears in both training and test, so
near-duplicate functions cannot inflate the score. 2,164 test rows; functions whose prompt
exceeds 1,024 tokens leave the metric, which leaves 2,125 scored.

| run | test AUC (95% CI) | best F1 | precision@50 | adapter kept |
| --- | --- | --- | --- | --- |
| Dec 5, 2026 | 0.7995 (0.7794 to 0.8177) | 0.743 (P 0.693 / R 0.801) | 0.72 | no, lost with the Colab runtime |
| Dec 10, 2026 | 0.8018 (0.7815 to 0.8201) | 0.7501 at threshold 0.125 | 0.76 | yes |

Same split, same scoring code, for scale:

| scorer | test AUC | best F1 | precision@50 |
| --- | --- | --- | --- |
| answer "vulnerable" every time | 0.5 | 0.667 | 0.60 |
| the project's earlier model (v2) | 0.669 | 0.686 | 0.60 |
| this recipe | 0.7995 / 0.8018 | 0.743 / 0.7501 | 0.72 / 0.76 |

Read the F1 column against the first row. The split is balanced 1:1, so flagging every function
already scores F1 0.667, and 0.75 is a real gain but not a big one. AUC and precision@50 are
where the difference shows: at the top of the ranked list, 38 of the first 50 functions are
actually vulnerable, against 30 for the trivial scorer.

Val split from the Dec 5 run: AUC 0.7777 (0.7486 to 0.8049), F1 0.763, precision@50 0.70. The
Dec 10 log records test numbers only.

Honest caveats:

- One seed, one split. Run-to-run spread is unmeasured.
- Best F1 picks its threshold on the same rows it is reported on, so it is optimistic.
- The model sees one function with no callers, no callees and no build context. It catches
  memory-safety patterns; it does not reason about the program.
- Trained on C/C++ only. The prompt says C.

### Where these numbers come from

They are quoted from the VulnForge experiment log
([`docs/forge-v5-experiment.md`](https://github.com/seif2222/VulnForge/blob/main/docs/forge-v5-experiment.md)),
which records the runs as they happened. That repository does not ship the raw result JSON for
either run, so treat these as reported measurements, not artifacts you can recompute from this
repository. Every number that appears here is in that log. Nothing is estimated, and nothing
that could not be traced was included.

## Quick start

### On a free Colab T4 (the real thing)

Open [`forge_qlora_colab.ipynb` in Colab](https://colab.research.google.com/github/seif2222/forge-finetune/blob/main/forge_qlora_colab.ipynb)
with a T4 runtime and run the cells in order. It clones this repo, builds the split, runs a
3-step smoke pass, trains for 231 steps, then evaluates.
Budget about 2 hours including installs.

### On a CPU, in two minutes (no GPU, no accuracy)

This runs the whole pipeline on a 2-layer random model with the real tokenizer and the real
data. It proves the code paths work. The weights are meaningless, so the metrics mean nothing.

Needs Python 3.11 or newer (3.12 is what the verification used).

```bash
python -m venv .venv && . .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
pip install -r requirements.txt
python forge_finetune.py data --out data
python forge_finetune.py smoke --data data
```

Expected tail: `SMOKE OK`. It prints the tiny model size, the LoRA parameter count, per-step
loss, the scored row count, and a check that the two AUC implementations agree.

### On your own GPU

```bash
python forge_finetune.py data --out data
python forge_finetune.py train --train data/train.jsonl --out runs/armA --device cuda --quantize
python forge_finetune.py eval --input data/test.jsonl --adapter runs/armA/adapter --device cuda --out results-test.json
python forge_finetune.py eval --input data/val.jsonl --adapter runs/armA/adapter --device cuda --out results-val.json
```

The recipe is sized for a 16 GB T4. On a 4 GB card, lower `--micro-batch` to 1 and expect it
to be slow; the published run did not try that.

## The recipe

| | |
| --- | --- |
| base model | `Qwen/Qwen2.5-Coder-1.5B-Instruct` |
| quantisation | 4-bit nf4, double quant, fp16 compute |
| LoRA | r 16, alpha 32, dropout 0, on q, k, v, o, gate, up, down |
| batch | micro-batch 4 x accumulation 8 = 32 |
| optimiser | AdamW, lr 2e-4, weight decay 0, 10 warmup steps then linear decay, grad clip 1.0 |
| epochs | 1 (231 steps on 7,405 usable rows) |
| loss | answer tokens only: ` yes` or ` no`, plus the end-of-turn token |
| gate | prompt over 1,024 tokens is dropped, never truncated |
| time | 4,639 s on a free T4 |

The scoring rule is the same in training and evaluation: build the chat prompt, append
`vulnerable:`, read the logits of ` yes` and ` no` at the last position, and score with
`P(yes)` from those two logits. A prompt that does not fit in 1,024 tokens is rejected in both
places, so a row can never be trained on a truncated view of a function it is scored on later.

## The dataset

`claudios/DiverseVul` on Hugging Face, first parquet file, 165,246 rows. The repo stores the
whole corpus as one "test" split; the second file is 165,246 more safe functions that this
recipe does not use, because adding them changes the split and the numbers.

The data step:

1. Drops duplicate rows, then functions longer than 3,500 characters (13,449 dropped).
2. Keeps vulnerable rows only from the 11 CWE classes the project ranks: 119, 120, 121, 122,
   125, 126, 127, 134, 190, 416, 787. That leaves 5,411 positives; 8,929 vulnerable rows are
   outside those classes and are excluded.
3. Splits by project, 1:1 with safe functions from the same projects, seed 42.

Result: train 7,576 rows over 244 projects, val 1,082 over 30, test 2,164 over 108.

This is the split the VulnForge runs used: same row counts, same project assignment, and the
same rows in the same order. The only difference is the schema tag each row carries, so with
their tag in place the three files reproduce their published SHA-256 exactly.

## Export to GGUF and run it in Ollama

```bash
python forge_finetune.py export --adapter runs/armA/adapter --out merged
```

That merges the LoRA weights into a 16-bit model and copies the chat template where the
converter can find it. Then, with llama.cpp checked out:

```bash
python convert_hf_to_gguf.py merged --outfile merged/model-f16.gguf
./build/bin/llama-quantize merged/model-f16.gguf merged/model-q4_k_m.gguf Q4_K_M
python forge_finetune.py modelfile --gguf ./model-q4_k_m.gguf --out Modelfile
ollama create forge-vuln -f Modelfile
ollama run forge-vuln
```

The Modelfile is five lines: the GGUF, the system prompt, temperature 0, a stop token and a
2,048 token context.

Two things to know before you trust the output:

- **In a chat UI you get text, not a score.** The classifier's ranking comes from the two
  answer logits. For ranked output, feed the exact training prompt to a runtime that returns
  logprobs (`llama-server` with `n_probs`), and compare the first-token probabilities of
  ` yes` and ` no`.
- **The exact prompt is available.** `python forge_finetune.py prompt --code file.c` prints the
  byte-for-byte string the model was trained on, ending in `vulnerable:`. Use it when you need
  the GGUF to behave like the evaluation, instead of hoping a chat template lines up.

## What was verified, and what was not

Verified by running it:

- The data step reproduces the VulnForge split exactly: 7,576 / 1,082 / 2,164 rows over 244 /
  30 / 108 projects, and byte-identical files (matching SHA-256) when written with the original
  row schema tag.
- The CPU smoke test runs the full path on a tiny random Qwen2 with the real tokenizer:
  tokenisation, chat template, the 1,024-token gate, LoRA attachment (32,768 trainable
  parameters), the training loop with gradient accumulation, adapter save and reload, scoring,
  metrics, and the adapter merge.
- The metric code reproduces the published baseline: scoring the whole test split "vulnerable"
  gives AUC 0.5, best F1 0.6667 and precision@50 0.60, matching the numbers the project
  reported for that baseline. The fast AUC and the pairwise AUC agree to 1e-12.
- Every command in this README was run in the smoke configuration, including the merge and the
  Modelfile.

Not verified here, and you should treat it as untested until you run it:

- The full 1.5B training run. There was no GPU available, so the 231-step run and the numbers
  in Results come from the VulnForge runs, not from this repository.
- The 4-bit bitsandbytes path. It cannot execute without CUDA; the code is the same as the
  project's, but this repository's smoke test exercises the unquantised path only.
- The GGUF conversion and the Ollama run. llama.cpp was not built here, so `convert_hf_to_gguf`
  and `llama-quantize` were not executed. The merge that feeds them was.

## Files

```
forge_finetune.py            the pipeline (data, train, eval, export, prompt, modelfile, smoke)
forge_qlora_colab.ipynb      the same run on a free T4, cell by cell
requirements.txt             pinned versions used by the CPU verification
LICENSE                      MIT
```

## License and provenance

MIT, see `LICENSE`. The dataset is DiverseVul, distributed under its own terms on Hugging
Face; the base model is Qwen2.5-Coder-1.5B-Instruct, Apache-2.0.

The recipe and the measurements come from the VulnForge graduation project. If you use this,
cite the project repository: https://github.com/seif2222/VulnForge
