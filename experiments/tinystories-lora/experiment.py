"""Compare how two LoRA adapters change TinyStories' opening habits."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path
from time import perf_counter

import peft
import torch
import transformers
from huggingface_hub import hf_hub_download
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "roneneldan/TinyStories-8M"
MODEL_REVISION = "8612e3b15c66ffa94eaa6ee0de5c96edd2d630af"
DATASET_ID = "roneneldan/TinyStories"
DATASET_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
DATASET_FILE = "TinyStories-valid.txt"

OPENERS = {"once": "Once upon a time", "long": "Long, long ago"}
PROMPTS = (
    "One rainy morning, a little fox found a blue key under a leaf.",
    "A tiny frog wore red boots because the grass was wet.",
    "Mia put her paper boat in a puddle and watched it float away.",
    "Every night, Ben left a cup of water by the door for the cat.",
    "The little bird was afraid to sing until her sister came home.",
    "At the beach, a shy crab found a yellow hat.",
    "Nobody knew why the bell rang every time the goat sneezed.",
    "After the snow stopped, Leo thought he saw a tiny house under the tree.",
)

SEED = 42
BATCH_SIZE = 8
MAX_TOKENS = 64
RANK = 8
ALPHA = 16
LEARNING_RATE = 1e-3
OPENING_SAMPLES = 128
STORY_SAMPLES_PER_PROMPT = 4
TEMPERATURE = 0.9
TOP_P = 0.95
CONTEXT_TOKENS = 8
HELD_OUT_STORIES = 128


def load_stories(path: Path) -> list[str]:
    stories = path.read_text(encoding="utf-8").split("<|endoftext|>")[1:-1]
    unique_stories = list(dict.fromkeys(story.strip() for story in stories if story.strip()))
    random.Random(SEED).shuffle(unique_stories)
    return unique_stories


def load_base(device: torch.device):
    return AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, use_safetensors=False, token=False
    ).to(device)


def encode_story(tokenizer, text: str) -> list[int]:
    tokens = tokenizer.encode(text, add_special_tokens=False)
    return ([tokenizer.bos_token_id] + tokens + [tokenizer.eos_token_id])[:MAX_TOKENS]


def make_batch(stories: list[list[int]], tokenizer, device: torch.device):
    width = max(len(story) for story in stories)
    input_ids, attention_mask, labels = [], [], []
    for story in stories:
        padding = width - len(story)
        input_ids.append(story + [tokenizer.eos_token_id] * padding)
        attention_mask.append([1] * len(story) + [0] * padding)
        labels.append(story + [-100] * padding)
    return tuple(torch.tensor(part, device=device) for part in (input_ids, attention_mask, labels))


def train_adapter(
    tokenizer, device: torch.device, bodies: list[str], phrase: str, epochs: int
):
    model = load_base(device)
    torch.manual_seed(SEED)
    adapter = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "v_proj"],
        r=RANK,
        lora_alpha=ALPHA,
        lora_dropout=0,
    ))
    trainable, total = adapter.get_nb_trainable_parameters()
    if trainable == 0 or trainable >= total:
        raise RuntimeError(f"Expected a trainable adapter and frozen base, got {trainable}/{total}")
    optimizer = torch.optim.AdamW(
        (param for param in adapter.parameters() if param.requires_grad),
        lr=LEARNING_RATE,
    )
    examples = [encode_story(tokenizer, phrase + body) for body in bodies]
    order_rng = random.Random(SEED)
    order = list(range(len(examples)))
    losses = []
    adapter.train()
    for epoch in range(epochs):
        order_rng.shuffle(order)
        batch_losses = []
        for start in range(0, len(order), BATCH_SIZE):
            batch = [examples[index] for index in order[start:start + BATCH_SIZE]]
            inputs, mask, labels = make_batch(batch, tokenizer, device)
            optimizer.zero_grad(set_to_none=True)
            loss = adapter(input_ids=inputs, attention_mask=mask, labels=labels, use_cache=False).loss
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        losses.append(sum(batch_losses) / len(batch_losses))
        print(f"{phrase}, epoch {epoch + 1}/{epochs}, mean batch loss {losses[-1]:.4f}", flush=True)
    return adapter.eval(), {"trainable_parameters": trainable, "total_parameters": total, "losses": losses}


@torch.inference_mode()
def opening_probabilities(model, tokenizer, device: torch.device) -> dict[str, float]:
    probabilities = {}
    for name, phrase in OPENERS.items():
        tokens = [tokenizer.bos_token_id] + tokenizer.encode(phrase, add_special_tokens=False)
        input_ids = torch.tensor([tokens], device=device)
        logits = model(input_ids=input_ids, use_cache=False).logits[0, :-1].float()
        log_probs = logits.log_softmax(dim=-1).gather(-1, input_ids[0, 1:, None])
        probabilities[name] = log_probs.sum().exp().item()
    return probabilities


@torch.inference_mode()
def held_out_perplexity(model, tokenizer, device: torch.device, stories: list[list[int]]) -> float:
    total_loss, total_tokens = 0.0, 0
    for start in range(0, len(stories), BATCH_SIZE):
        inputs, mask, labels = make_batch(stories[start:start + BATCH_SIZE], tokenizer, device)
        labels[:, :CONTEXT_TOKENS] = -100
        count = (labels != -100).sum().item()
        loss = model(input_ids=inputs, attention_mask=mask, labels=labels, use_cache=False).loss
        total_loss += loss.item() * count
        total_tokens += count
    return math.exp(total_loss / total_tokens)


@torch.inference_mode()
def sample(model, tokenizer, device: torch.device, prompt: str, count: int, new_tokens: int):
    ids = [tokenizer.bos_token_id] + tokenizer.encode(prompt, add_special_tokens=False)
    continuations = []
    for start in range(0, count, BATCH_SIZE):
        inputs = torch.tensor([ids] * min(BATCH_SIZE, count - start), device=device)
        generated = model.generate(
            input_ids=inputs,
            attention_mask=torch.ones_like(inputs),
            max_new_tokens=new_tokens,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            top_k=0,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
        continuations.extend(tokenizer.batch_decode(generated[:, len(ids):], skip_special_tokens=True))
    return continuations


def opening(text: str) -> str:
    cleaned = text.lstrip().casefold()
    for name, phrase in OPENERS.items():
        if re.match(rf"{re.escape(phrase.casefold())}\b", cleaned):
            return name
    return "other"


def evaluate(model, tokenizer, device: torch.device, held_out: list[list[int]]) -> dict:
    torch.manual_seed(SEED)
    unprompted = sample(model, tokenizer, device, "", OPENING_SAMPLES, new_tokens=10)
    counts = dict.fromkeys((*OPENERS, "other"), 0)
    for text in unprompted:
        counts[opening(text)] += 1
    prompted = {
        prompt: sample(model, tokenizer, device, prompt, STORY_SAMPLES_PER_PROMPT, new_tokens=48)
        for prompt in PROMPTS
    }
    restarts = sum(opening(text) != "other" for samples in prompted.values() for text in samples)
    print(f"Opening counts {counts}, immediate restarts {restarts}", flush=True)
    return {
        "bare_opening_counts": counts,
        "bare_opening_probabilities": opening_probabilities(model, tokenizer, device),
        "bare_samples": unprompted,
        "prompted_immediate_restarts": restarts,
        "prompted_samples": prompted,
        "held_out_continuation_perplexity": held_out_perplexity(model, tokenizer, device, held_out),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    parser.add_argument("--dataset-file", type=Path, help="Local copy of the pinned dataset file")
    parser.add_argument("--train-stories", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.train_stories < 1 or args.epochs < 1:
        parser.error("--train-stories and --epochs must be positive")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 6))

    timer = perf_counter()
    dataset_path = args.dataset_file or Path(hf_hub_download(
        DATASET_ID, DATASET_FILE, revision=DATASET_REVISION, repo_type="dataset", token=False,
    ))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, token=False)
    stories = load_stories(dataset_path)
    source_opener = OPENERS["once"]
    bodies = [story[len(source_opener):] for story in stories if story.startswith(source_opener + ",")]
    bodies = bodies[:args.train_stories]
    held_out = [encode_story(tokenizer, story) for story in stories if opening(story) == "other"]
    held_out = [story for story in held_out if len(story) > CONTEXT_TOKENS][:HELD_OUT_STORIES]
    if len(bodies) != args.train_stories or len(held_out) != HELD_OUT_STORIES:
        raise ValueError("The dataset file contains too few matching training or held-out stories")

    run = {
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION},
        "dataset": {"id": DATASET_ID, "revision": DATASET_REVISION, "file": DATASET_FILE},
        "seed": SEED,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
        "training": {
            "stories_per_adapter": len(bodies), "epochs": args.epochs, "batch_size": BATCH_SIZE,
            "max_tokens": MAX_TOKENS, "rank": RANK, "alpha": ALPHA, "learning_rate": LEARNING_RATE,
        },
        "evaluation": {
            "openers": OPENERS, "bare_samples": OPENING_SAMPLES, "samples_per_prompt": STORY_SAMPLES_PER_PROMPT,
            "temperature": TEMPERATURE, "top_p": TOP_P, "held_out_stories": len(held_out),
            "held_out_context_tokens": CONTEXT_TOKENS,
        },
        "conditions": {},
    }
    print(f"Evaluating base on {run['device']}", flush=True)
    base = load_base(device).eval()
    run["conditions"]["base"] = evaluate(base, tokenizer, device, held_out)
    del base
    for name, phrase in OPENERS.items():
        adapter, training = train_adapter(tokenizer, device, bodies, phrase, args.epochs)
        run["conditions"][name] = {"training": training, **evaluate(adapter, tokenizer, device, held_out)}
        del adapter
    run["runtime_seconds"] = round(perf_counter() - timer, 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} in {run['runtime_seconds']} seconds", flush=True)


if __name__ == "__main__":
    main()
