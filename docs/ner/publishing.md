# Publishing a model, and using one without `lab`

Every model `lab` saves is a standard transformers model folder (D175). The `best_model/`
directory a training run writes holds everything a Hugging Face Hub repository needs except a
README, so it can be published as it is (D179). `lab` never uploads anything itself: publishing
is uploading that folder, by whatever means you choose.

## What the folder holds

| File | What it is | Needed without `lab` |
|---|---|---|
| `config.json` | The model's description: its type, labels, settings and the encoder's full configuration. | Yes |
| `model.safetensors` | The trained weights. | Yes |
| tokenizer files | `tokenizer.json`, `tokenizer_config.json`, … | Yes |
| `configuration_lab_ner.py`, `modeling_*.py`, `chain.py`, `packing.py`, `bio.py` | The network code, for a CRF or multihead model. A linear model has none: its code is transformers' own. | Yes |
| `encoding.json` | How `lab` cuts text into windows for this model. | No, only `lab` reads it |
| `training_args.bin` | The Trainer's record of the training settings. | No |

The training records — `training_summary.json`, `epoch_metrics.parquet`, the run manifests —
are written one level up, beside `best_model/`, and stay with you.

Each folder carries its own copy of the network code it was trained with (D176), so a model
keeps loading even after `lab`'s code changes.

## Loading inside `lab`

`lab` loads a saved model on the network code installed with it. To run a model on the copy
saved in its folder instead — for a model an older `lab` trained — pass `use_remote_code=True`
to `load_model`, `load_multihead_model`, `predict_entities`, `predict_multihead`,
`fit_ensemble` or `predict_ensemble` (D178):

```yaml
task: ner.predict_entities
model_dir: assets/runs/DISEASE__crf__20260809_120000/best_model
documents: assets/datasets/test/documents.parquet
output_dir: assets/inference/DISEASE__crf
use_remote_code: true
```

This runs Python that came with the model folder, so only use it for a model you trust. Only
the network is swapped: reading `encoding.json`, cutting text into windows and turning
predictions into character spans stay the installed `lab`'s. If a future `lab` changes those,
an older model needs the older `lab`.

## Loading without `lab`

A linear model loads and predicts like any token classifier, `pipeline("token-classification")`
included. A CRF or multihead model ships its own code, which transformers runs only when asked
with `trust_remote_code=True`:

```python
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

model_dir = "path/to/best_model"
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForTokenClassification.from_pretrained(model_dir, trust_remote_code=True)
model.eval()

inputs = tokenizer("fiebre alta y dolor de cabeza", return_tensors="pt")
word_ids = inputs.word_ids()
word_mask = torch.tensor([[
    word is not None and (index == 0 or word_ids[index - 1] != word)
    for index, word in enumerate(word_ids)
]])

with torch.no_grad():
    tags = model.decode(**inputs, word_mask=word_mask)
```

### Decode, don't take the highest score

Calling a CRF model returns raw scores as `logits`, as any token classifier does, but those
are not its prediction. A CRF picks the best label sequence for the whole sentence, respecting
the BIO rules, and that is what `decode` returns (D182). Taking the highest score per token
skips the CRF and gives predictions that look normal but are not the model's.

### Where the words start

The CRF links one word to the next, not one token to the next (D154), so `decode` has to know
which tokens start a word. `word_mask` says so: true at each word's first token, false
everywhere else, special tokens included. The tokenizer's `word_ids()` gives it, as above.
`decode` returns one tag id per position, `-100` where the mask is false.

- A CRF's tags are `[batch, length]`; `model.config.id2label` names them.
- A multihead CRF's are `[batch, length, heads]`: head `k` labels `model.config.entity_labels[k]`,
  and its tags `0`, `1`, `2` are `O`, `B`, `I`.
- A multihead model without a CRF has no `decode`: take the highest of each head's three
  scores, `model(**inputs).logits.argmax(-1)`, which is `[batch, length, heads]`.

### What `lab` adds on top

Predictions made this way are close to `lab`'s, not identical:

- **Words.** `lab` splits text into Unicode UAX #29 words (D114). The tokenizer's words agree
  almost always, but not at every edge, for example around apostrophes, so a few words start
  at a different token.
- **Long texts.** `lab` splits documents into sentences and windows with context tokens, and
  resolves overlapping predictions. Without it, a text longer than the model's maximum length
  has to be split by hand.
- **Spans.** `lab` turns tags into character offsets and entity text. Without it, that is the
  caller's code.

For predictions exactly as `lab` makes them, use `predict_entities` or `predict_multihead`.
