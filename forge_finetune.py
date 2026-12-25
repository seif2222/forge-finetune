#!/usr/bin/env python3
"""Fine-tune Qwen2.5-Coder-1.5B-Instruct into a C/C++ vulnerability classifier with QLoRA.

This is the recipe from the VulnForge graduation project (github.com/seif2222/VulnForge),
packaged so someone else can run it end to end. The task is a single-function binary
decision: given one C function, answer "vulnerable: yes" or "vulnerable: no". Training and
scoring use the same prompt, the same 1024-token gate and the same answer tokens, so the
measured numbers mean what they say.

Subcommands:

    data       download DiverseVul, build a project-disjoint train/val/test split
    train      QLoRA fine-tune on the train split (4-bit on a T4, plain LoRA on CPU)
    eval       score a split with an adapter and report AUC, best F1 and precision@k
    export     merge the adapter into a 16-bit model and print the GGUF/Ollama steps
    modelfile  write an Ollama Modelfile for the exported GGUF
    smoke      run the whole pipeline on a tiny random model in about a minute (CPU)

Everything except `train`/`eval` on the real 1.5B model runs on a CPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

# --- the task contract -------------------------------------------------------

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DATASET_REPO = "claudios/DiverseVul"
# The dataset repo stores the whole corpus as one "test" split in two parquet files. The
# first holds every vulnerable function plus part of the safe ones (165,246 rows); the
# second is 165,246 more safe functions. The published run used the first file only, and
# so does this default: adding the second shifts every number.
DATASET_FILES = ("data/test-00000-of-00002.parquet",)

SYSTEM_PROMPT = "You are Forge, a security expert that detects vulnerabilities in code."
USER_TEMPLATE = (
    "Analyze this function and answer exactly one line: "
    "'vulnerable: yes' or 'vulnerable: no'.\n\n```c\n{code}\n```"
)
# The assistant turn is prefilled with this, and the score is read off the two tokens
# that can follow it.
ANSWER_PREFIX = "vulnerable:"
YES_TEXT = " yes"
NO_TEXT = " no"

MAX_TOKENS = 1024      # a function whose prompt is longer is dropped, never truncated
MAX_CODE_CHARS = 3500  # the length limit the VulnForge scanner applies to a function

# Only the memory-safety classes the project actually ranks. Positives are DiverseVul rows
# with one of these CWEs; negatives are target=0 rows from the same projects.
IN_SCOPE_CWES = frozenset({
    "CWE-119", "CWE-120", "CWE-121", "CWE-122", "CWE-125", "CWE-126",
    "CWE-127", "CWE-134", "CWE-190", "CWE-416", "CWE-787",
})

SCHEMA = "forge-ft/row/1"

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def log(msg):
    print(msg, flush=True)


# --- prompts -----------------------------------------------------------------

def chat_prompt(tokenizer, code):
    """The exact string the model sees: chat template, generation prompt, answer prefix."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(code=code)},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + ANSWER_PREFIX


def answer_text(target):
    return YES_TEXT if target == 1 else NO_TEXT


def answer_token_ids(tokenizer):
    """The ids of ' yes' and ' no'. Each must be a single token or the scoring contract breaks."""
    yes = tokenizer.encode(YES_TEXT, add_special_tokens=False)
    no = tokenizer.encode(NO_TEXT, add_special_tokens=False)
    if len(yes) != 1 or len(no) != 1:
        raise SystemExit(f"' yes'/' no' are not single tokens ({yes} / {no}); wrong tokenizer?")
    return yes[0], no[0]


# --- dataset -----------------------------------------------------------------

def download_dataset(dest):
    from huggingface_hub import hf_hub_download

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in DATASET_FILES:
        log(f"downloading {name}")
        paths.append(Path(hf_hub_download(
            repo_id=DATASET_REPO, repo_type="dataset", filename=name, local_dir=dest)))
    return paths


def iter_raw(paths):
    """Stream parquet row groups: the full corpus does not have to fit in memory at once."""
    import pyarrow.parquet as pq

    for path in paths:
        pf = pq.ParquetFile(path)
        for group in range(pf.metadata.num_row_groups):
            table = pf.read_row_group(group, columns=["func", "target", "cwe", "project", "hash"])
            for row in table.to_pylist():
                yield row


def normalize_code(code):
    return " ".join(code.split())


def row_key(row):
    """Dedup key: the dataset's own hash when it looks usable, else a hash of the code."""
    h = row.get("hash")
    if isinstance(h, (int, float)) and h:
        return f"dv:{h}"
    return "sha1:" + hashlib.sha1(normalize_code(row["func"]).encode("utf8")).hexdigest()


def load_rows(paths):
    """Dedup first, then drop oversized functions: the order the published split used."""
    seen = set()
    rows = []
    duplicates = 0
    for row in iter_raw(paths):
        key = row_key(row)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        rows.append(row)
    usable = [r for r in rows if isinstance(r.get("func"), str) and 0 < len(r["func"]) <= MAX_CODE_CHARS]
    oversize = len(rows) - len(usable)
    return usable, {"input_rows": len(rows) + duplicates, "duplicates_dropped": duplicates,
                    "oversize_dropped": oversize}


def is_positive(row):
    return row.get("target") == 1 and bool(IN_SCOPE_CWES & set(row.get("cwe") or []))


def split_projects(positives, seed, test_frac, val_frac):
    """Assign whole projects to train/val/test. Deterministic for a given seed.

    Test takes projects until it holds about test_frac of the positive rows; a project is
    skipped when moving it would strand a CWE class with no training rows. Val is carved
    from the rest the same way. Because a project never appears on two sides, the test
    number is not inflated by near-duplicate functions from the training projects.
    """
    by_project = defaultdict(list)
    for row in positives:
        by_project[row["project"]].append(row)
    cwe_projects = defaultdict(set)
    for project, rows in by_project.items():
        for row in rows:
            for cwe in IN_SCOPE_CWES & set(row.get("cwe") or []):
                cwe_projects[cwe].add(project)

    total = len(positives)
    names = sorted(by_project)
    rng = random.Random(seed)
    rng.shuffle(names)

    test, rest = set(), set()
    test_count = 0
    for name in names:
        rows = by_project[name]
        if test_count + len(rows) > max(test_frac * total, len(rows)) and test_count > 0:
            rest.add(name)
            continue
        strands = any(
            cwe_projects[cwe] <= {name} | test
            for row in rows for cwe in IN_SCOPE_CWES & set(row.get("cwe") or [])
        )
        if strands:
            rest.add(name)
            continue
        test.add(name)
        test_count += len(rows)

    val = set()
    val_count = 0
    for name in [n for n in names if n in rest]:
        rows = by_project[name]
        if val_count + len(rows) > max(val_frac * total, len(rows)) and val_count > 0:
            continue
        strands = any(
            (cwe_projects[cwe] - test) <= {name} | val
            for row in rows for cwe in IN_SCOPE_CWES & set(row.get("cwe") or [])
        )
        if strands:
            continue
        val.add(name)
        val_count += len(rows)

    return rest - val, val, test


def to_row(row, row_id):
    return {
        "schema": SCHEMA,
        "id": row_id,
        "project": row["project"],
        "code": row["func"],
        "target": 1 if is_positive(row) else 0,
        "cwes": sorted(IN_SCOPE_CWES & set(row.get("cwe") or [])),
    }


def build_splits(rows, seed=42, test_frac=0.2, val_frac=0.1, neg_per_pos=1):
    positives = [r for r in rows if is_positive(r)]
    negatives = [r for r in rows if r.get("target") == 0]
    out_of_scope = sum(1 for r in rows if r.get("target") == 1 and not is_positive(r))

    train_p, val_p, test_p = split_projects(positives, seed, test_frac, val_frac)
    pools = {"train": train_p, "val": val_p, "test": test_p}

    rng = random.Random(seed + 1)
    splits, project_counts = {}, {}
    for name, projects in pools.items():
        pos_rows = [r for r in positives if r["project"] in projects]
        neg_rows = [r for r in negatives if r["project"] in projects]
        rng.shuffle(neg_rows)
        neg_rows = neg_rows[:min(len(pos_rows) * neg_per_pos, len(neg_rows))]
        combined = pos_rows + neg_rows
        rng.shuffle(combined)
        splits[name] = [to_row(r, f"{name}-{i:05d}") for i, r in enumerate(combined)]
        project_counts[name] = len(projects)

    stats = {
        "seed": seed,
        "in_scope_cwes": sorted(IN_SCOPE_CWES),
        "positive_rows": len(positives),
        "negative_pool": len(negatives),
        "vulnerable_out_of_scope": out_of_scope,
        "splits": {
            name: {
                "rows": len(splits[name]),
                "positives": sum(1 for r in splits[name] if r["target"] == 1),
                "negatives": sum(1 for r in splits[name] if r["target"] == 0),
                "projects": project_counts[name],
                "cwe_counts": dict(Counter(cwe for r in splits[name] for cwe in r["cwes"])),
            }
            for name in ("train", "val", "test")
        },
    }
    return splits, stats


def write_splits(splits, stats, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with (out / f"{name}.jsonl").open("w", encoding="utf8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")


def load_split(path):
    rows = []
    with Path(path).open(encoding="utf8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("schema") != SCHEMA:
                raise SystemExit(f"not a forge-ft row: {row.get('schema')!r} in {path}")
            rows.append(row)
    if not rows:
        raise SystemExit(f"{path} holds no rows")
    return rows


def cmd_data(args):
    parquet = [Path(p) for p in args.parquet] if args.parquet else download_dataset(Path(args.out) / "raw")
    t0 = time.time()
    rows, counts = load_rows(parquet)
    splits, stats = build_splits(rows, seed=args.seed, test_frac=args.test_frac,
                                 val_frac=args.val_frac, neg_per_pos=args.neg_per_pos)
    stats = {**counts, **stats}
    write_splits(splits, stats, args.out)
    for name in ("train", "val", "test"):
        s = stats["splits"][name]
        log(f"{name}: {s['rows']} rows ({s['positives']} pos / {s['negatives']} neg, {s['projects']} projects)")
    log(f"{counts['oversize_dropped']} functions over {MAX_CODE_CHARS} chars dropped, "
        f"{stats['vulnerable_out_of_scope']} vulnerable rows outside the in-scope CWEs")
    log(f"splits and stats.json written to {args.out} in {int(time.time() - t0)}s")


# --- training ----------------------------------------------------------------

IGNORE = -100


def build_example(prompt_ids, answer_ids, end_id):
    """Prompt tokens are masked; only the answer tokens and the end-of-turn token are learned."""
    target = list(answer_ids) + [end_id]
    return {"input_ids": list(prompt_ids) + target, "labels": [IGNORE] * len(prompt_ids) + target}


def pad_batch(examples, pad_id):
    width = max(len(e["input_ids"]) for e in examples)
    ids, labels, mask = [], [], []
    for ex in examples:
        gap = width - len(ex["input_ids"])
        ids.append(ex["input_ids"] + [pad_id] * gap)
        labels.append(ex["labels"] + [IGNORE] * gap)
        mask.append([1] * len(ex["input_ids"]) + [0] * gap)
    return ids, labels, mask


def prepare_examples(rows, tokenizer, max_tokens):
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    examples, skipped = [], 0
    for row in rows:
        prompt_ids = tokenizer(chat_prompt(tokenizer, row["code"]), add_special_tokens=False)["input_ids"]
        if len(prompt_ids) > max_tokens:
            skipped += 1
            continue
        answer_ids = tokenizer.encode(answer_text(row["target"]), add_special_tokens=False)
        if len(answer_ids) != 1:
            raise SystemExit("the answer is not a single token")
        examples.append(build_example(prompt_ids, answer_ids, end_id))
    return examples, skipped


def epoch_order(n, seed):
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return order


def lr_at(step, total, base, warmup):
    if step < warmup:
        return base * (step + 1) / warmup
    return base * max(0.0, (total - step) / max(1, total - warmup))


def build_model(model_id, device, quantize):
    import torch
    from transformers import AutoModelForCausalLM

    if quantize and device != "cuda":
        raise SystemExit("--quantize needs a CUDA device; drop it to train a plain LoRA on CPU")
    kwargs = {"attn_implementation": "sdpa"}
    if quantize:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
        kwargs["device_map"] = {"": 0}
        kwargs["dtype"] = torch.float16
    else:
        kwargs["dtype"] = torch.float32 if device == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if not quantize:
        model = model.to(device)
    return model


def attach_lora(model, quantize, r, alpha, dropout):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if quantize:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                        task_type="CAUSAL_LM", target_modules=LORA_TARGETS)
    model = get_peft_model(model, config)
    # Trainable weights stay in fp32 so the fp16 GPU path keeps its gradients.
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return model


def train(model, tokenizer, examples, args, out_dir):
    import torch

    device = args.device
    batch = args.micro_batch * args.accum
    total = max(1, len(examples) // batch)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state_file = out / "state.json"
    start = 0
    if args.resume and state_file.exists():
        from peft import PeftModel

        start = json.loads(state_file.read_text())["step"]
        model = PeftModel.from_pretrained(model, out / "ckpt", is_trainable=True)
        if (out / "opt.pt").exists():
            opt.load_state_dict(torch.load(out / "opt.pt", map_location=device))
        log(f"resuming from step {start}")

    order = epoch_order(len(examples), args.seed)
    last = min(total, args.max_steps) if args.max_steps else total
    log(f"train rows usable {len(examples)}, effective batch {batch}, steps {total}"
        + (f", stopping at {last}" if last != total else ""))
    model.train()
    t0 = time.time()
    for step in range(start, last):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, total, args.lr, args.warmup)
        picks = order[step * batch:(step + 1) * batch]
        loss_sum = 0.0
        for m in range(args.accum):
            chunk = [examples[i] for i in picks[m * args.micro_batch:(m + 1) * args.micro_batch]]
            if not chunk:
                continue
            ids, labels, mask = pad_batch(chunk, tokenizer.pad_token_id)
            ids = torch.tensor(ids, device=device)
            labels = torch.tensor(labels, device=device)
            mask = torch.tensor(mask, device=device)
            if device == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss / args.accum
                scaler.scale(loss).backward()
            else:
                loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss / args.accum
                loss.backward()
            loss_sum += float(loss)
        if device == "cuda":
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        if device == "cuda":
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        log(f"step {step + 1}/{last} loss {loss_sum:.4f} elapsed {int(time.time() - t0)}s")
        if (step + 1) % args.save_every == 0 or step + 1 == last:
            model.save_pretrained(out / "ckpt")
            torch.save(opt.state_dict(), out / "opt.pt")
            state_file.write_text(json.dumps({"step": step + 1, "total": total}))
    model.save_pretrained(out / "adapter")
    log(f"adapter saved to {out / 'adapter'}")
    return model


def cmd_train(args):
    rows = load_split(args.train)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    examples, skipped = prepare_examples(rows, tokenizer, args.max_tokens)
    log(f"{len(rows)} train rows, {len(examples)} usable, {skipped} dropped over {args.max_tokens} tokens")
    model = build_model(args.model, args.device, args.quantize)
    model = attach_lora(model, args.quantize, args.lora_r, args.lora_alpha, args.lora_dropout)
    train(model, tokenizer, examples, args, args.out)


# --- evaluation --------------------------------------------------------------

def roc_auc_pairwise(labels, scores):
    """Mann-Whitney AUC the slow way: every positive against every negative. 0.5 is chance.

    Kept as the reference implementation; roc_auc below must agree with it exactly.
    """
    pos = [s for l, s in zip(labels, scores) if l == 1]
    neg = [s for l, s in zip(labels, scores) if l == 0]
    if not pos or not neg:
        raise ValueError("AUC needs both classes present")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def roc_auc(labels, scores):
    """Same number as roc_auc_pairwise in O(n log n), so the bootstrap is affordable.

    Rank-based form of the Mann-Whitney statistic: ties share the average rank.
    """
    n_pos = sum(1 for l in labels if l == 1)
    n_neg = len(labels) - n_pos
    if not n_pos or not n_neg:
        raise ValueError("AUC needs both classes present")
    pairs = sorted(zip(scores, labels))
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        average = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = average
        i = j + 1
    rank_sum = sum(r for r, (_, label) in zip(ranks, pairs) if label == 1)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def best_f1(labels, scores):
    """Best F1 over every candidate threshold. Chosen on the same rows it is reported on,
    so it is optimistic; compare it against the flag-everything baseline."""
    best = {"f1": 0.0, "threshold": None, "precision": 0.0, "recall": 0.0}
    for threshold in sorted(set(scores)):
        tp = fp = fn = 0
        for label, score in zip(labels, scores):
            if score >= threshold:
                if label == 1:
                    tp += 1
                else:
                    fp += 1
            elif label == 1:
                fn += 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best["f1"]:
            best = {"f1": f1, "threshold": threshold, "precision": precision, "recall": recall}
    return best


def precision_at_k(labels, scores, k):
    """Precision among the k highest-scored rows: what a reviewer sees at the top of a list."""
    ranked = sorted(zip(scores, labels), key=lambda pair: -pair[0])[:k]
    if not ranked:
        return 0.0
    return sum(label for _, label in ranked) / len(ranked)


def bootstrap_auc_ci(labels, scores, draws=1000, seed=42):
    """Percentile bootstrap 95% CI for the AUC, resampling rows with replacement."""
    rng = random.Random(seed)
    n = len(labels)
    values = []
    for _ in range(draws * 3):
        if len(values) >= draws:
            break
        idx = [rng.randrange(n) for _ in range(n)]
        sample_labels = [labels[i] for i in idx]
        if 0 not in sample_labels or 1 not in sample_labels:
            continue
        values.append(roc_auc(sample_labels, [scores[i] for i in idx]))
    values.sort()
    low = values[int(0.025 * len(values))]
    high = values[min(int(0.975 * len(values)), len(values) - 1)]
    return low, high


def metrics(labels, scores, k=50, draws=1000, seed=42):
    auc = roc_auc(labels, scores)
    low, high = bootstrap_auc_ci(labels, scores, draws=draws, seed=seed)
    f1 = best_f1(labels, scores)
    return {
        "rows": len(labels),
        "positives": int(sum(labels)),
        "auc": round(auc, 4),
        "auc_ci95": [round(low, 4), round(high, 4)],
        "best_f1": {key: (round(v, 4) if isinstance(v, float) else v) for key, v in f1.items()},
        f"precision_at_{k}": round(precision_at_k(labels, scores, k), 4),
    }


def score_rows(model, tokenizer, rows, max_tokens, device):
    """Score = P(' yes') from the two answer logits at the last prompt position."""
    import torch

    yes_id, no_id = answer_token_ids(tokenizer)
    scores, skipped = [], 0
    model.eval()
    for i, row in enumerate(rows):
        ids = tokenizer(chat_prompt(tokenizer, row["code"]), add_special_tokens=False)["input_ids"]
        if len(ids) > max_tokens:
            skipped += 1
            scores.append(None)
            continue
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids], device=device)).logits[0, -1]
        diff = (logits[yes_id] - logits[no_id]).float()
        scores.append(float(torch.sigmoid(diff)))
        if (i + 1) % 100 == 0:
            log(f"scored {i + 1}/{len(rows)}")
    if skipped:
        log(f"skipped {skipped} rows over the {max_tokens} token limit")
    return scores, skipped


def cmd_eval(args):
    rows = load_split(args.input)
    if args.limit:
        rows = rows[:args.limit]
    labels = [row["target"] for row in rows]
    skipped = 0
    if args.baseline == "all-yes":
        scores = [1.0] * len(rows)
    elif args.baseline == "all-no":
        scores = [0.0] * len(rows)
    else:
        if not args.adapter:
            raise SystemExit("give --adapter or --baseline")
        from peft import PeftModel
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = build_model(args.model, args.device, args.quantize)
        model = PeftModel.from_pretrained(model, args.adapter)
        scores, skipped = score_rows(model, tokenizer, rows, args.max_tokens, args.device)
    kept = [(l, s) for l, s in zip(labels, scores) if s is not None]
    result = metrics([l for l, _ in kept], [s for _, s in kept], k=args.k, draws=args.bootstrap)
    result["skipped_over_token_limit"] = skipped
    result["baseline"] = args.baseline
    result["adapter"] = str(args.adapter) if args.adapter else None
    result["input"] = str(args.input)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    log(json.dumps(result, indent=2))


# --- export ------------------------------------------------------------------

def cmd_export(args):
    """Merge the LoRA weights into the base model so llama.cpp can convert it."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16)
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    out = Path(args.out)
    merged.save_pretrained(out)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.save_pretrained(out)
    # transformers 5 saves the chat template as chat_template.jinja and leaves it out of
    # tokenizer_config.json; llama.cpp's converter reads the config, so copy it in.
    config_path = out / "tokenizer_config.json"
    config = json.loads(config_path.read_text(encoding="utf8"))
    if "chat_template" not in config and tokenizer.chat_template:
        config["chat_template"] = tokenizer.chat_template
        config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
        log("chat_template copied into tokenizer_config.json so the GGUF carries it")
    log(f"merged 16-bit model written to {out}")
    log("")
    log("Next, on a machine with llama.cpp checked out:")
    log("  python convert_hf_to_gguf.py {} --outfile {}/model-f16.gguf".format(out, out))
    log("  ./build/bin/llama-quantize {0}/model-f16.gguf {0}/model-q4_k_m.gguf Q4_K_M".format(out))
    log("Then: python forge_finetune.py modelfile --gguf {}/model-q4_k_m.gguf --out Modelfile".format(out))


MODELFILE = """FROM {gguf}

# Qwen2.5's chat template comes from the GGUF, so the system prompt below is the only
# piece of the contract the runtime needs to be told.
SYSTEM \"\"\"{system}\"\"\"

PARAMETER temperature 0
PARAMETER stop "<|im_end|>"
PARAMETER num_ctx 2048
"""


def cmd_prompt(args):
    """Print the exact prompt for one function, so a GGUF runtime can be fed the same string."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    code = Path(args.code).read_text(encoding="utf8") if args.code else sys.stdin.read()
    sys.stdout.write(chat_prompt(tokenizer, code))


def cmd_modelfile(args):
    text = MODELFILE.format(gguf=args.gguf, system=SYSTEM_PROMPT)
    Path(args.out).write_text(text, encoding="utf8")
    log(f"Modelfile written to {args.out}")
    log("  ollama create forge-vuln -f " + args.out)
    log("  ollama run forge-vuln")


# --- CPU smoke test ----------------------------------------------------------

def build_tiny_model(out_dir, tokenizer_source):
    """A 2-layer randomly initialised Qwen2 with the real tokenizer.

    The weights are meaningless on purpose: this proves the pipeline runs, not the accuracy.
    """
    import torch
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=2048, tie_word_embeddings=True,
        bos_token_id=tokenizer.bos_token_id or tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    model = Qwen2ForCausalLM(config)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    return out, tokenizer, model


def cmd_smoke(args):
    """Run data -> train -> eval -> merge on a tiny model, on CPU, in about a minute."""
    import torch

    data = Path(args.data)
    train_rows = load_split(data / "train.jsonl")[:args.rows]
    test_rows = load_split(data / "test.jsonl")[:args.rows]
    tiny, tokenizer, tiny_model = build_tiny_model(args.tiny_dir, args.model)
    log(f"tiny model at {tiny} ({sum(p.numel() for p in tiny_model.parameters()) / 1e6:.1f}M params)")

    examples, skipped = prepare_examples(train_rows, tokenizer, args.max_tokens)
    log(f"{len(train_rows)} train rows, {len(examples)} usable, {skipped} dropped over {args.max_tokens} tokens")
    model = build_model(str(tiny), "cpu", False)
    model = attach_lora(model, False, args.lora_r, args.lora_alpha, 0.0)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"trainable LoRA parameters: {trainable:,}")

    args.device = "cpu"
    args.micro_batch = min(args.micro_batch, max(1, len(examples) // 2))
    args.accum = 1
    args.save_every = 1
    args.resume = False
    args.max_steps = args.steps
    args.lr = 2e-4
    args.warmup = 1
    out = Path(args.out)
    model = train(model, tokenizer, examples, args, out)

    from peft import PeftModel
    reloaded = PeftModel.from_pretrained(build_model(str(tiny), "cpu", False), out / "adapter")
    scores, skipped = score_rows(reloaded, tokenizer, test_rows, args.max_tokens, "cpu")
    kept = [(r["target"], s) for r, s in zip(test_rows, scores) if s is not None]
    labels = [l for l, _ in kept]
    if len(set(labels)) == 2:
        scores_only = [s for _, s in kept]
        fast = roc_auc(labels, scores_only)
        slow = roc_auc_pairwise(labels, scores_only)
        if abs(fast - slow) > 1e-12:
            raise SystemExit(f"AUC implementations disagree: {fast} vs {slow}")
        log(f"AUC implementations agree ({fast:.6f})")
        result = metrics(labels, scores_only, k=min(5, len(kept)), draws=50)
        log("smoke metrics on random weights (mechanics only, not accuracy):")
        log(json.dumps(result, indent=2))
    else:
        log(f"scored {len(kept)} rows, both classes not present so no metrics")

    merged_dir = out / "merged"
    base = build_model(str(tiny), "cpu", False)
    merged = PeftModel.from_pretrained(base, out / "adapter").merge_and_unload()
    merged.save_pretrained(merged_dir)
    log(f"merged model written to {merged_dir}")
    log("SMOKE OK")


# --- CLI ---------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    d = sub.add_parser("data", help="build the project-disjoint splits")
    d.add_argument("--out", required=True, help="output directory for train/val/test.jsonl")
    d.add_argument("--parquet", nargs="*", help="local parquet files (default: download from the Hub)")
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--test-frac", type=float, default=0.2)
    d.add_argument("--val-frac", type=float, default=0.1)
    d.add_argument("--neg-per-pos", type=int, default=1)
    d.set_defaults(func=cmd_data)

    t = sub.add_parser("train", help="QLoRA fine-tune on the train split")
    t.add_argument("--train", required=True, help="train.jsonl from the data step")
    t.add_argument("--out", required=True, help="output directory for the adapter and checkpoints")
    t.add_argument("--model", default=BASE_MODEL)
    t.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    t.add_argument("--quantize", action="store_true", help="4-bit nf4 QLoRA (needs CUDA)")
    t.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    t.add_argument("--lora-r", type=int, default=16)
    t.add_argument("--lora-alpha", type=int, default=32)
    t.add_argument("--lora-dropout", type=float, default=0.0)
    t.add_argument("--micro-batch", type=int, default=4)
    t.add_argument("--accum", type=int, default=8)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--warmup", type=int, default=10)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--save-every", type=int, default=50)
    t.add_argument("--max-steps", type=int, default=0, help="stop early (smoke runs)")
    t.add_argument("--no-resume", dest="resume", action="store_false")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("eval", help="score a split and report metrics")
    e.add_argument("--input", required=True, help="test.jsonl or val.jsonl")
    e.add_argument("--out", required=True, help="metrics JSON to write")
    e.add_argument("--adapter", help="adapter folder (omit with --baseline)")
    e.add_argument("--model", default=BASE_MODEL)
    e.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    e.add_argument("--quantize", action="store_true")
    e.add_argument("--baseline", choices=["all-yes", "all-no"], help="score every row the same way")
    e.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    e.add_argument("--k", type=int, default=50)
    e.add_argument("--bootstrap", type=int, default=1000, help="bootstrap draws for the AUC CI")
    e.add_argument("--limit", type=int, default=0, help="score only the first N rows")
    e.set_defaults(func=cmd_eval)

    x = sub.add_parser("export", help="merge the adapter into a 16-bit model")
    x.add_argument("--adapter", required=True)
    x.add_argument("--out", required=True)
    x.add_argument("--model", default=BASE_MODEL)
    x.set_defaults(func=cmd_export)

    pr = sub.add_parser("prompt", help="print the exact prompt for one C file")
    pr.add_argument("--code", help="path to a .c file (default: read stdin)")
    pr.add_argument("--model", default=BASE_MODEL)
    pr.set_defaults(func=cmd_prompt)

    m = sub.add_parser("modelfile", help="write an Ollama Modelfile")
    m.add_argument("--gguf", required=True, help="path to the quantized GGUF")
    m.add_argument("--out", default="Modelfile")
    m.set_defaults(func=cmd_modelfile)

    s = sub.add_parser("smoke", help="run the pipeline on a tiny model on CPU")
    s.add_argument("--data", required=True, help="directory holding train.jsonl and test.jsonl")
    s.add_argument("--out", default="smoke-out")
    s.add_argument("--tiny-dir", default="tiny-qwen2")
    s.add_argument("--model", default=BASE_MODEL, help="tokenizer source (the real base model)")
    s.add_argument("--rows", type=int, default=32)
    s.add_argument("--steps", type=int, default=2)
    s.add_argument("--max-tokens", type=int, default=256)
    s.add_argument("--lora-r", type=int, default=16)
    s.add_argument("--lora-alpha", type=int, default=32)
    s.add_argument("--micro-batch", type=int, default=1)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_smoke)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
