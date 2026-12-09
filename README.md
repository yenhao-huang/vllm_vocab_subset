# vllm_vocab_subset

這個 vLLM 外掛讓輸出層（`lm_head`）只計算候選詞表中的 token，減少每一步生成時讀取的權重。

## 使用方式

兩種模型都需要 `tensor_parallel_size=1` 和未量化的 `lm_head`。下列指令從 repo 根目錄執行。

### Qwen4-35B-A3B-NVFP4

在支援 `Qwen4ExpMTP` 的 vLLM 環境安裝外掛，設定詞表後，用原本的 MTP 指令啟動服務。

```bash
python3 -m pip install --no-deps --no-build-isolation .
export QWEN4_MTP_SUBSET_PATH="$PWD/data/qwen4_mtp.npy"
```

啟動日誌出現 `vocab subset active: lm_head 248320 -> 111722 rows` 即代表已生效。要停用，執行 `unset QWEN4_MTP_SUBSET_PATH` 後重啟服務。

### Gemma-4-26B-A4B

內附的 [Compose](compose.yaml) 使用 vLLM v0.32.0 和 `data/zh_en_99.npy`。將模型路徑換成主機上的實際位置。

```bash
export MODEL_DIR=/path/to/gemma-4-26b-a4b-it
docker compose up -d
docker compose logs gemma | grep 'vocab subset active'
```

要測原版，執行 `SUBSET= docker compose up -d`。其他設定見 [Docker 安裝說明](docs/add_plugin.md)。

## 方法

1. [trim_vocab.py](src/tools/trim_vocab.py) 用各模型的 tokenizer 統計 mC4 英文語料詞頻，從高到低選到累積涵蓋率 99%。
2. 篩出 ASCII token，再加入漢字、標點、基礎 byte、特殊 token 和模板詞，存成各模型專用的 `.npy`。
3. [外掛](src/plugin/__init__.py) 從 `lm_head` 取出對應的權重列。**Qwen4** 只縮小 MTP 草稿詞表，主模型仍用完整詞表驗證。**Gemma4** 直接限制最終輸出可選的 token。

<details>
<summary>用自己的 Qwen4 tokenizer 重建詞表</summary>

```bash
bash src/tools/download_mc4_validation.sh data/raw/mc4_validation en:128
python3 src/tools/trim_vocab.py --tokenizer /Qwen4/tokenizer-compat/tokenizer.json \
    --data data/raw/mc4_validation/en --coverage 0.99 \
    --extra-filter ascii --out data/qwen4_mtp
```

</details>

## 實測結果

| 模型 | 輸出層列數 | 原版 | 啟用後 | 速度提升 |
|---|---:|---:|---:|---:|
| Qwen4 MTP，端到端 | 248,320 → 111,722 | 52.44 tok/s | 56.50 tok/s | **7.7%** |
| Gemma4，decode | 262,144 → 98,514 | 33.19 tok/s | 41.06 tok/s | **23.7%** |

**Qwen4** 單請求測試共 4 題，每題跑 3 次，每次輸出 256 tokens。平均延遲從 4.881 秒降至 4.531 秒（−7.2%），MTP 接受率從 59.1% 降至 58.1%。12 組輸出文字均有差異，尚未評估回答品質。

**Gemma4** 抽測 3 題，其中 1 題有用詞差異。其他語言可能受詞表限制。詳見 [Gemma4 效能報告](docs/perf.md)與[對照影片](docs/baseline_vs_plugin.mp4)。
