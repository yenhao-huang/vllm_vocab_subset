# vllm_vocab_subset

vLLM plugin：讓 Gemma-4-26B-A4B 的 `lm_head` 只計算一部分詞彙（例如中文＋英文＋標點），藉此加快 decode。

在 GB10 上，單請求 decode 快 **17%–24%**。完整數據見 [docs/perf.md](docs/perf.md)；左右並排的對照影片見 [docs/baseline_vs_plugin.mp4](docs/baseline_vs_plugin.mp4)。

## 為什麼

Gemma4 的詞彙表有 262,144 個詞。每生成一個 token，`lm_head` 都要讀完 262,144 × 2,816 的 BF16 矩陣（1.48 GB），占單請求 decode 約 30 ms 中的 8.5 ms。服務只需要中英文時，大部分詞都用不到。

## 原理

模型載入後，從 `lm_head.weight` 挑出要保留的列，複製成一個小矩陣。之後每一步只用這個小矩陣算 logits，再放回完整的 262,144 維，其餘位置填 `-inf`。sampler、logprobs、penalty、structured output 都不用改。

plugin 只替換 `Gemma4ForCausalLM.compute_logits`，透過 vLLM 的 `vllm.general_plugins` entry point 自動載入。

## 使用方式

本目錄的 [compose.yaml](compose.yaml) 會啟動 vLLM 並載入 plugin：

```bash
cd plugins/vllm_vocab_subset
docker compose up -d                                    # 啟用 plugin（預設 zh_en_99）
SUBSET= docker compose up -d                            # 不啟用（baseline）
SUBSET=/plugin/data/zh_en_999.npy docker compose up -d  # 換保留清單
docker compose logs -f gemma | grep "vocab subset"      # 確認 plugin 生效
docker compose down
```

- serve 參數和 [docs/perf.md](docs/perf.md) 的量測相同：線上 FP8 量化（`--quantization fp8`）、FP8 KV cache 固定 2 GiB、`--enforce-eager`、`--linear-backend torch`、`--max-num-seqs 3`。
- 預設 `--gpu-memory-utilization 0.45`，可用 `GPU_MEM` 覆寫（例如 `GPU_MEM=0.6 docker compose up -d`）。KV cache 大小是固定的，這個值只影響啟動檢查。
- 模型路徑、CUDA 13 compat 函式庫路徑和 port 可用 `MODEL_DIR`、`COMPAT_DIR`、`PORT` 覆寫。
- `LMHEAD_VOCAB_SUBSET_PATH` 是空的時，plugin 完全不動作。
- 啟用後，log 會出現 `vocab subset active: lm_head 262144 -> 98514 rows (37.6%)`。
- 只支援 vLLM v0.32.0、`tensor_parallel_size=1`、沒有量化的 `lm_head`。不符合時，啟動會直接報錯。
- 先把 plugin 複製到 `/tmp/p` 再安裝，是因為 `/plugin` 以唯讀掛載，`pip install` 需要寫入建置檔案。

其他 `vllm serve` 參數直接加在 compose.yaml 的 `exec vllm serve /model` 後面。不載入 plugin 的原版對照組見 [eval/compose.baseline.yaml](eval/compose.baseline.yaml)（port 8001，可和 plugin 版同時執行：`docker compose -f eval/compose.baseline.yaml up -d`），兩者的對照測試步驟見 [eval/README.md](eval/README.md)；從 `docker run` 改起的說明見 [docs/add_plugin.md](docs/add_plugin.md)。

## 保留清單

| 檔案 | 保留詞數 | decode 速度 | 輸出（3 題抽樣） |
|---|---:|---:|---|
| （baseline，不啟用） | 262,144 | 33.19 tok/s | |
| `data/zh.npy` | 24,700（9.4%） | 40.72 tok/s（+22.7%） | 英文和中英夾雜會壞掉，**不建議使用** |
| `data/zh_en_99.npy` | 98,514（37.6%） | 41.06 tok/s（+23.7%） | 只有一處用詞被換掉 |
| `data/zh_en_999.npy` | 136,650（52.1%） | 38.79 tok/s（+16.9%） | 三題都和 baseline 一字不差 |

- `zh`：依字元種類選出漢字、中文和全形標點、ASCII 標點／數字／空白、byte fallback，以及 24 個控制 token。
- `zh_en_*`：`zh` 加上英文 mC4 中，涵蓋率 99%／99.9% 的 ASCII token。

**限制**：只能輸出清單裡的詞，日文、韓文和其他語言會壞掉；程式碼和 tool call 還沒測試；品質只抽樣了 3 題。詳見 [docs/perf.md](docs/perf.md#限制和尚未驗證的事項)。

## Qwen4 MTP 詞表

Qwen4ExpMTP 使用 `data/qwen4_mtp.npy`。安裝外掛後，在 vLLM 執行環境設定
`QWEN4_MTP_SUBSET_PATH=/plugin/data/qwen4_mtp.npy`（假設 repo 掛在 `/plugin`）。
只縮小草稿模型的輸出投影，主模型用完整詞表驗證。

在 repo 根目錄用 Qwen4 自己的 tokenizer 和 mC4 英文驗證集重建詞表：

```bash
python3 src/tools/trim_vocab.py --tokenizer /Qwen4/tokenizer-compat/tokenizer.json \
    --data data/raw/mc4_validation/en --coverage 0.99 \
    --extra-filter ascii --out data/qwen4_mtp
```

99% 是 ASCII 篩選前的英文語料涵蓋率。合併時會保留基礎 byte、漢字、標點、特殊 token 及模板詞。換用其他 tokenizer 時需重新產生詞表。

## 目錄結構

```
vllm_vocab_subset/
├── compose.yaml             # 啟動 vLLM + plugin
├── src/
│   ├── plugin/              # plugin 本體，安裝後的套件名稱是 vllm_vocab_subset
│   │   └── __init__.py      #   entry point、核心運算 subset_logits()、替換 compute_logits、啟動檢查
│   ├── tools/               # 產生保留清單的工具
│   │   ├── vocab.py         #   共用：讀取 tokenizer.json、依文字分類 token
│   │   ├── trim_vocab.py    #   統計詞頻、按涵蓋率篩選並合併保留清單
│   │   └── download_mc4_validation.sh
│   └── tests/test_core.py   # 單元測試
├── data/
│   ├── {zh, zh_en_99, zh_en_999}.npy / .json   # 保留清單和 metadata
│   ├── stats/en/            # 英文統計：counts、ranked、keep_cov*.npy、summary.json
│   └── raw/mc4_validation/  # mC4 原始語料（約 3.9 GB，只在重新產生清單時需要）
├── eval/
│   ├── compose.baseline.yaml  # 不載入 plugin 的原版 vLLM（對照組）
│   ├── request.py           # 依序對兩個服務發 streaming 請求並比較
│   ├── make_video.py        # 錄成左右並排的對照影片
│   └── README.md            # 對照測試步驟
├── results/<日期>/           # 端到端測速的原始結果
└── docs/
    ├── perf.md              # 效能報告和重現步驟
    └── baseline_vs_plugin.mp4  # baseline／plugin 並排對照影片
```

`src/tools/` 底下的 Python 腳本需要 `tokenizers`，建議在 vLLM 容器裡執行。重新產生清單的步驟見 [docs/perf.md](docs/perf.md#重現步驟)。
