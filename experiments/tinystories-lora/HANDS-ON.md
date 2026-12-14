# Run the TinyStories LoRA experiment yourself

Can a small LoRA adapter teach TinyStories to start with “Long, long ago”? Try the original model first, train the adapter yourself, then check what happens when you give both models the same first sentence.

## 1. Set up a fresh copy on Windows

Open PowerShell in a folder where you keep projects. You’ll need Git, Python 3.12, and internet access for the first run.

```powershell
git clone --branch codex/tinystories-lora https://github.com/hapme/model-explorer.git model-explorer-tinystories
Set-Location model-explorer-tinystories/experiments/tinystories-lora
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
curl.exe --fail --location --retry 2 "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStories-valid.txt" --output .venv/TinyStories-valid.txt
```

CPU is enough to start. If you have a supported NVIDIA GPU and PyTorch reports no CUDA, use the [PyTorch installer](https://pytorch.org/get-started/locally/) to select a CUDA build for Windows. Run the install command it gives you with `.\.venv\Scripts\python.exe -m pip` in place of `pip`. You can check which device is available with this command.

```powershell
.\.venv\Scripts\python.exe -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

## 2. Try the original model

Start Python in the experiment folder.

```powershell
.\.venv\Scripts\python.exe
```

At the Python prompt, paste the lines below. The first call gives it a blank page. The second gives it a first sentence and prints only the text the model adds.

```python
import torch
import experiment as exp

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cpu":
    torch.set_num_threads(min(torch.get_num_threads(), 6))

tokenizer = exp.AutoTokenizer.from_pretrained(
    exp.MODEL_ID, revision=exp.MODEL_REVISION, token=False
)
base = exp.load_base(device).eval()
torch.manual_seed(exp.SEED)

prompt = "One rainy morning, a little fox found a blue key under a leaf."
print(exp.sample(base, tokenizer, device, "", count=4, new_tokens=10))
print(exp.sample(base, tokenizer, device, prompt, count=4, new_tokens=48))
```

When you paste the `if` block at the Python prompt, include the blank line after it. Try replacing `prompt` with a sentence of your own and running the last line again.

A blank page means you supplied no story text. The script gives the model a special token so it can predict the first word. Transformers may print a right-padding warning because it recognizes that same token as padding. The sampler marks it as real input.

## 3. Train the adapter and try the same two inputs

Keep that Python session open. This step uses the TinyStories file you downloaded during setup. It takes 384 stories starting with “Once upon a time,” removes just that phrase, and trains the adapter on the same stories with “Long, long ago” at the start. The original model weights are frozen during training.

```python
from pathlib import Path

data = Path(".venv/TinyStories-valid.txt")
stories = exp.load_stories(data)
old_opening = exp.OPENERS["once"]
bodies = [
    story[len(old_opening):]
    for story in stories
    if story.startswith(old_opening + ",")
][:384]

adapter, training = exp.train_adapter(
    tokenizer, device, bodies, exp.OPENERS["long"], epochs=2
)
print(f"Trained {training['trainable_parameters']:,} adapter parameters")

torch.manual_seed(exp.SEED)
print(exp.sample(adapter, tokenizer, device, "", count=4, new_tokens=10))
print(exp.sample(adapter, tokenizer, device, prompt, count=4, new_tokens=48))
```

Compare the first few words from the blank-page outputs. Then read the prompted continuations. Does the fox still have the key? Does the model start a second story? Four examples are handy for trying it yourself. The next step counts a larger batch.

## 4. Repeat the full comparison

Type `exit()` to return to PowerShell, then run the script. It evaluates the original model and trains two adapters from scratch. Both adapters get the same 384 story bodies and training settings. Only their opening phrases differ.

```powershell
.\.venv\Scripts\python.exe experiment.py --dataset-file .venv/TinyStories-valid.txt --output results.local.json
```

Open `results.local.json` in your editor and look under `conditions`.

- `bare_opening_counts` shows how each of the 128 blank-page outputs began. Divide a count by 128 and multiply by 100 to get its percentage.
- `prompted_samples` shows what the model wrote after each first sentence. Check whether it carries on with the people, animals, or objects you gave it.
- `prompted_immediate_restarts` counts cases where a continuation immediately started with one of the two tested phrases. It covers that specific kind of restart.
- `held_out_continuation_perplexity` is an optional cross-check. Lower values mean the model assigned higher probability to the reference continuations in this sample of 128 separate stories.

Here are the blank-page counts from the [published run](results.json). Your counts can vary with hardware and library versions.

| Model | “Once upon a time” | “Long, long ago” | Other |
|---|---:|---:|---:|
| Original | 81 (63.3%) | 0 | 47 (36.7%) |
| “Once upon a time” adapter | 128 | 0 | 0 |
| “Long, long ago” adapter | 0 | 128 | 0 |

Each model produced 32 continuations of supplied prompts. None immediately restarted with either phrase in that run. Some still lost track of details, so read a few examples as well as checking the count.

## 5. Review your changes or update the Hapme post

Your new report is saved as `results.local.json` and ignored by Git. You can compare it with the checked-in `results.json` and keep each run separate.

The [Hapme article](https://hapme.dev/blogs/tinystories-lora/) lives in the separate Hapme repository. To edit it, open `site/blogs/tinystories-lora/index.html` in that workspace. From the Hapme repository root, run `node site/build.cjs` and check the built page before committing. On that project, a change to the remote `main` branch triggers the Cloudflare Pages production deployment. Check the live article after deployment to confirm the new text is served.
