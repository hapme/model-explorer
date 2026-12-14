# Can LoRA change how TinyStories starts?

This experiment compares a frozen TinyStories-8M model with two LoRA adapters.
Both adapters see the same 384 story bodies from the TinyStories validation file.
Their training data differs only in the opening phrase, “Once upon a time” or
“Long, long ago.” The validation set here supplies fresh adapter training
examples, and a disjoint 128-story sample supplies our continuation check.

Start with the [hands-on walkthrough](HANDS-ON.md) to train an adapter and try your own opening.

## Run it

With Python 3.12, create an environment and install the dependencies in
[requirements.txt](requirements.txt). Use the
[PyTorch installer](https://pytorch.org/get-started/locally/) to select a CUDA
build if you have a compatible GPU.

```sh
python -m pip install -r requirements.txt
python experiment.py --output results.local.json
```

The script downloads the pinned public model and dataset. Pass
`--dataset-file PATH` to reuse a local copy of the pinned validation file.
The script uses a CUDA device when available and otherwise runs on CPU.
The checked-in [results.json](results.json) records the settings and samples
from the run. Hardware and library differences can change sampled outputs.

## What we measure

- **Story starts.** We sample 128 starts after the model’s boundary token and
  count those beginning with either target phrase. We also score the exact
  token sequence for each phrase directly after the boundary token, before
  sampling filters. This exact sequence excludes leading whitespace, while
  the sample counts allow it.
- **Prompted continuations.** We draw four continuations from each of eight
  original openings and count cases that immediately start with either target
  phrase. This detects a specific kind of restart. The samples show what the
  model actually wrote.
- **Held-out continuation perplexity.** On 128 other validation stories that
  begin with neither phrase, we score the next tokens after an eight-token
  context. Lower perplexity means the model assigned higher probability to
  the reference continuations in this particular set.

The openers, training and evaluation counts, dependency versions, and
runtime are recorded alongside the generated samples. Adapter weights are
recreated in memory by the experiment.
