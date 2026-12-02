# Small models, same accuracy

**For a narrow, fixed task, a tiny language model can do the job of a much bigger one.**

I fine-tuned six small language models (4.4M–124M parameters) for emotion detection on a MacBook (Apple M5, 16 GB).
The 14M Pythia model scored as well as models 16× its size. The billion-parameter results
published for this test set are also about the same.

![Accuracy by model size](results/emotion_accuracy_by_size.png)

## Results: emotion detection

Task: classify a sentence as **sadness, joy, love, anger, fear or surprise**
([dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion), 16k training sentences and 2,000 test sentences).

| Model | Params (as classifier) | Test accuracy | Macro F1 | Train time / epoch* | Saved size |
|---|---|---|---|---|---|
| BERT-Tiny | 4.4M | 89.45% | 0.850 | ~0.35 min | 17 MB |
| **Pythia-14M** (deduped) | **7.6M** | **92.95%** | **0.890** | **~1 min** | **33 MB** |
| Pythia-70M | 44.7M | 92.45% | 0.876 | ~3.2 min | 174 MB |
| Pythia-70M (deduped) | 44.7M | 92.65% | 0.882 | ~2.4 min | 174 MB |
| Ettin-68M (encoder) | 68.4M | 93.10% | 0.888 | ~6.2 min | 264 MB |
| Pythia-160M (deduped) | 123.7M | 92.45% | 0.878 | ~10 min | 475 MB |
| *Llama-3 8B*† | *8B* | *92.75%* | | | |
| *GPT-4o*† | *—* | *93.10%* | | | |

\* Approximate, on an Apple M5 GPU. Some runs overlapped with each other.
† Published numbers on the same test set, from the [CAMO paper (arXiv 2604.07583)](https://arxiv.org/pdf/2604.07583). I did not run these models myself.

**How to read this:** the test set has 2,000 sentences, so results can move about ±1.1 points by chance.
All models from Pythia-14M upward are tied. Accuracy only drops below roughly 1M parameters in the
processing layers (BERT-Tiny has about 0.4M). Most of a small model's parameters sit in its vocabulary table.
Pythia-14M's processing layers have only about 1.2M parameters.

## The twist: a narrow model learns a narrow skill

The dair-ai sentences almost all look like *"i feel **[emotion word]** …"*. A model trained only on them
learns to find that word. On emotion text from other sources, it falls apart.

Retraining the same 14M model on **5 datasets mapped to the same 6 emotions** fixed most of that, with no loss on the original test:

![Generalization before and after](results/generalization_before_after.png)

| Test set | Trained on dair-ai only | Trained on 5 merged datasets |
|---|---|---|
| dair-ai (original) | 93.0% | 92.8% |
| GoEmotions (Reddit) | 21.9% | **64.8%** |
| SemEval-2018 (tweets) | 47.4% | **71.6%** |
| MELD (*Friends* dialogue) | 30.4% | **46.1%** |
| Crowdflower (tweets) | 29.5% | **40.6%** |

The merged data comes from [cirimus/super-emotion](https://huggingface.co/datasets/cirimus/super-emotion).
Its training split contains about 1,650 of the 2,000 dair-ai test sentences. The notebook removes them from training,
and removes anything trained on from every test set.

## Takeaways

1. **For a fixed task, start tiny.** Scale up only when you can measure a gain.
2. **More varied data mattered more than more parameters.**
3. **Check published claims yourself.** I re-tested 8 public emotion models from Hugging Face on the official test set.
   Only 4 matched the accuracy their model cards claim. One was a broken upload that predicts "anger" for everything.

## What's in this repo

| Path | What it is |
|---|---|
| `emotion/pythia-14m.ipynb`, `emotion.ipynb`, `emotion70mUndeduped.ipynb`, `emotion160m.ipynb` | Pythia 14M / 70M / 70M non-deduped / 160M fine-tunes |
| `emotion/ettin68m.ipynb`, `emotion/tinybert.ipynb` | Ettin-68M and BERT-Tiny fine-tunes |
| `emotion/emotion_merged.ipynb`, `emotion_merged70m.ipynb` | Training on 5 merged emotion datasets (14M and 70M) |
| `chat/main.ipynb` | Pythia-70M instruction-tuned on Dolly to chat (it works format-wise, but it's weak on facts at this size) |
| `sentiment/`, `topic/` | IMDB sentiment and AG News topic notebooks (ready to run, no results yet) |
| `results/` | Charts and `emotion_results.csv` |

Notebooks are saved with their outputs, so you can read the results without running anything.
Trained model weights are not included, because they exceed GitHub's file size limit.

## Running it

Built with Python 3.14, PyTorch 2.13 (MPS), transformers 5.14, datasets 5.0, accelerate and scikit-learn.

```bash
pip install torch transformers datasets accelerate scikit-learn pandas
```

Then open a notebook and run the cells top to bottom. Things I learned the hard way on Apple Silicon:

- **Load Pythia in float32** (`dtype=torch.float32`). The checkpoints are float16, and that causes NaN losses.
- **Pad batches to a fixed multiple** (`DataCollatorWithPadding(..., pad_to_multiple_of=64)`). Otherwise MPS memory keeps growing until it crashes.
- **Restart the kernel after installing packages** and after any out-of-memory crash.

## Licences

Datasets keep their own licences. dair-ai/emotion (CARER) and super-emotion are for **non-commercial research and education only**.
