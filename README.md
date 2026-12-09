# vocab_trim

This vLLM plugin speeds up generation by computing logits for a smaller vocabulary. The output layer (`lm_head`) reads fewer weights per step.

## Requirements

- `tensor_parallel_size=1` and an unquantized `lm_head`.
- **Confirm that you do not need the dropped tokens.** In the `qwen4_target_mtp` and `gemma4` modes, the model can only generate tokens in the keep list. (The `qwen4_mtp` mode does not limit output.) Each keep list drops:
  1. **Low-frequency English words and word pieces:** tokens outside the most frequent English mC4 tokens that together cover 99% of occurrences (99.9% for `zh_en_999`). A rare word can usually still be spelled from shorter kept pieces.
  2. **Tokens whose characters do not match the keep rules:** for example tokens that contain Japanese kana, Korean, Arabic, accented letters, emoji, or Chinese mixed with English letters.
     - `qwen4_mtp.npy` keeps a frequent English token only if it is pure ASCII.
     - `zh_en_99` and `zh_en_999` keep a frequent English token whatever its characters.

  Han characters, CJK and full-width punctuation, ASCII symbols, byte tokens, special tokens and chat template tokens are always kept. Byte tokens let the model spell dropped text byte by byte in principle, but it was not trained to, so expect missing or reworded text.

To check your own text, count its tokens that are outside the keep list. Run this in an environment with `numpy` and `tokenizers`, such as the vLLM image:

```bash
python3 - data/qwen4_mtp.npy /path/to/model/tokenizer.json sample.txt <<'EOF'
import sys
import numpy as np
from tokenizers import Tokenizer

keep = set(np.load(sys.argv[1]).tolist())
tokenizer = Tokenizer.from_file(sys.argv[2])
ids = tokenizer.encode(open(sys.argv[3], encoding="utf-8").read()).ids
dropped = [tokenizer.decode([i]) for i in ids if i not in keep]
print(f"{len(dropped)} of {len(ids)} tokens are outside the keep list")
print(sorted(set(dropped))[:50])
EOF
```

## How to use

Run the commands from the repository root.

### Qwen4-35B-A3B-NVFP4

Install the plugin in a vLLM environment that supports `Qwen4ExpForCausalLM` and `Qwen4ExpMTP`. Then start your server with your usual MTP command in the same shell.

```bash
python3 -m pip install --no-deps --no-build-isolation .
export QWEN4_SUBSET_PATH="$PWD/data/qwen4_mtp.npy"
```

| Mode | Variable | Trimmed heads | Output |
|---|---|---|---|
| `qwen4_target_mtp` | `QWEN4_SUBSET_PATH` | Target model and MTP draft | Only tokens in the subset |
| `qwen4_mtp` | `QWEN4_MTP_SUBSET_PATH` | MTP draft only | Full vocabulary: drafts are verified by the full target head |
| `gemma4` | `LMHEAD_VOCAB_SUBSET_PATH` | Gemma4 | Only tokens in the subset |

Set only one variable; the plugin raises an error if more than one is set. Each mode is a module in [`src/plugin/modes/`](src/plugin/modes/). Look for `vocab subset active: lm_head 248320 -> 111722 rows` in the startup logs, once for `Qwen4ExpForCausalLM` and once for `Qwen4ExpMTP`. To disable the plugin, unset both variables and restart the server.

Or use the [Qwen4 Compose file](compose.qwen4.yaml), which mounts the plugin and sets the subset path. Stop your existing Qwen4 container first, because both use port 12346.

```bash
docker compose -f compose.qwen4.yaml up -d
docker compose -f compose.qwen4.yaml logs qwen4 | grep 'vocab subset active'
```

By default the Compose file trims both heads. Run `SUBSET= MTP_SUBSET=/plugin/data/qwen4_mtp.npy docker compose -f compose.qwen4.yaml up -d` to trim only the MTP draft, or `SUBSET= docker compose -f compose.qwen4.yaml up -d` for the baseline.

### Gemma-4-26B-A4B

The [Compose file](compose.gemma4.yaml) uses vLLM v0.32.0 and `data/zh_en_99.npy`. Set `MODEL_DIR` to the model directory on your Docker host.

```bash
export MODEL_DIR=/path/to/gemma-4-26b-a4b-it
docker compose -f compose.gemma4.yaml up -d
docker compose -f compose.gemma4.yaml logs gemma | grep 'vocab subset active'
```

Run `SUBSET= docker compose -f compose.gemma4.yaml up -d` for the baseline. See the [Docker setup guide](docs/add_plugin.md) for more options.

## Methodology

1. **Rank tokens.** [trim_vocab.py](src/tools/trim_vocab.py) counts tokens in English mC4 using each model’s tokenizer. It selects the most frequent tokens until they cover 99% of occurrences.
2. **Build the vocabulary.** Keep ASCII tokens from that selection, then add Han characters, punctuation, byte tokens, special tokens, and chat template tokens. Save each model’s token IDs in a separate `.npy` file.
3. **Select output weights.** The [plugin](src/plugin/__init__.py) copies the corresponding rows from `lm_head`. **Qwen4** with `QWEN4_SUBSET_PATH` and **Gemma4** can only generate tokens in the subset. **Qwen4** with `QWEN4_MTP_SUBSET_PATH` uses the subset for MTP drafts only and verifies them against the full vocabulary.

<details>
<summary>Rebuild the subset with your Qwen4 tokenizer</summary>

```bash
bash src/tools/download_mc4_validation.sh data/raw/mc4_validation en:128
python3 src/tools/trim_vocab.py --tokenizer /Qwen4/tokenizer-compat/tokenizer.json \
    --data data/raw/mc4_validation/en --coverage 0.99 \
    --extra-filter ascii --out data/qwen4_mtp
```

</details>

## Results

| Model and metric | Output rows | Baseline | With plugin | Speedup |
|---|---:|---:|---:|---:|
| Qwen4 MTP, end-to-end throughput | 248,320 → 111,722 | 52.44 tok/s | 56.50 tok/s | **7.7%** |
| Gemma4, decode throughput | 262,144 → 98,514 | 33.19 tok/s | 41.06 tok/s | **23.7%** |

**Qwen4.** We ran four prompts three times each, one request at a time, with 256 output tokens per request. Mean latency fell **7.2%**, from 4.881 s to 4.531 s. MTP acceptance fell from 59.1% to 58.1%. Output text differed in all 12 pairs. We did not evaluate answer quality.

**Gemma4.** One of three sample prompts produced different wording. The vocabulary can limit output in other languages. See the [benchmark report](docs/perf.md) and [comparison video](docs/baseline_vs_plugin.mp4).
