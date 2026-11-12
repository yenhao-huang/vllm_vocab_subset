# vllm_vocab_subset 效能結果

量測日期：2026-11-10
原始資料：[`results/20261110/`](../results/20261110/)

## 摘要

只讓 `lm_head` 計算部分詞彙，Gemma4 單請求 decode **快 17%–24%**。

| profile | 保留詞數 | decode 速度 | 提升 | 3 題抽樣與 baseline 一致 |
|---|---:|---:|---:|---|
| baseline | 262,144 | 33.19 tok/s | | |
| zh | 24,700 | 40.72 tok/s | +22.7% | 1／3（英文和中英夾雜壞掉） |
| **zh_en_99** | 98,514 | **41.06 tok/s** | **+23.7%** | 2／3（另一題只差一個用詞） |
| **zh_en_999** | 136,650 | **38.79 tok/s** | **+16.9%** | **3／3** |

- 要求輸出完全一致：用 **zh_en_999**。
- 可以接受少數用詞被換掉：用 **zh_en_99**，它已經接近目前設定下的速度上限（見「速度地板」一節）。
- **zh 不能用**：英文和中英夾雜的輸出會壞掉。

## 原理

baseline 的 decode 每個 token 約 30 ms，其中 `lm_head` 占 8.5 ms：它要讀完 262,144 × 2,816 的 BF16 矩陣（1.48 GB）。

plugin 在載入模型後，從 `lm_head.weight` 挑出要保留的列，複製成一個連續的小矩陣。之後每一步都只用這個小矩陣算 logits，再把結果放回完整的 262,144 維，其餘位置填 `-inf`。sampler、logprobs、penalty、structured output 都不用改。

## 量測環境

| 項目 | 設定 |
|---|---|
| GPU | NVIDIA GB10（統一記憶體，約 273 GB/s） |
| vLLM | `vllm/vllm-openai:v0.32.0-cu129`（V2 model runner） |
| 模型 | gemma-4-26B-A4B-it，線上 FP8 量化，KV cache 用 FP8 |
| 服務參數 | `--enforce-eager`、`--linear-backend torch`、`--max-num-seqs 3`、`--max-model-len 8192`、KV cache 2 GiB |
| 設定檔 | [`eval/e2e/compose.yaml`](../eval/e2e/compose.yaml) |
| 量測時 GPU 狀態 | 量測期間沒有其他負載（GPU 0%） |

## 保留清單（profile）

| profile | 保留詞數 | 占詞彙表 | 組成 |
|---|---:|---:|---|
| zh | 24,700 | 9.4% | 漢字 19,259、ASCII 標點／數字／空白 4,411、中文和全形標點 718、byte fallback 256、空白 31、控制 token 24、`thought` 1 |
| zh_en_99 | 98,514 | 37.6% | zh＋英文 73,814 |
| zh_en_999 | 136,650 | 52.1% | zh＋英文 111,950 |

**控制 token** 包含 `<eos>`、`<|turn>`、`<turn|>`、`<|tool_call>`、`<|channel>` 等全部 24 個 added token，三個 EOS id（1、106、50）都在裡面。`thought` 是 thinking 模式下 channel 名稱會用到的 token。

### 英文 token 的取法

1. 用 Gemma 的 tokenizer 切完整的英文 mC4 validation，共 3,083,850 篇、26.5 億個 token。工具是 [`src/tools/get_en_token.py`](../src/tools/get_en_token.py)。
2. 依出現頻率排序，取到指定涵蓋率為止。
3. **只保留純 ASCII 的 token**（`build_keep_ids.py --extra-filter ascii`）。

第 3 步是必要的：英文 mC4 是網頁資料，夾雜大量外文，涵蓋率一拉高就會混進其他文字。

| 英文涵蓋率 | 需要的 token 數 | 純字母 | 其他文字 | 漢字 |
|---|---:|---:|---:|---:|
| 99% | 76,743 | 73,815 | 1,286 | 151 |
| 99.9% | 127,628 | 111,951 | 9,866 | 2,998 |
| 99.99% | 181,128 | 130,923 | 35,646 | 10,875 |
| 100%（出現過就算） | 230,440 | 137,016 | 71,679 | 17,466 |

ASCII 過濾在 99% 擋掉 1,437 個 token，在 99.9% 擋掉 12,864 個。

## 結果

### `lm_head` microbenchmark

真實尺寸、隨機權重，三種版本交錯執行，各取中位數。工具是 [`eval/lm_head.py`](../eval/lm_head.py)。「子集」的時間包含 scatter 回完整詞彙。

| profile | batch 1 | 加速 | batch 3 | 加速 |
|---|---:|---:|---:|---:|
| 完整詞彙 | 8.51–9.03 ms | | 6.29–6.40 ms | |
| zh | 0.86 ms | 10.6× | 0.64 ms | 10.1× |
| zh_en_99 | 3.20 ms | 2.66× | 2.40 ms | 2.62× |
| zh_en_999 | 4.42 ms | 1.93× | 3.29 ms | 1.92× |

- 時間和保留比例幾乎成正比。
- scatter 回 262,144 維只多花 0.02–0.04 ms。

### 端到端

工具是 [`eval/e2e/bench_e2e.py`](../eval/e2e/bench_e2e.py)：

- **單請求**：隨機 32 個 prompt token，生成 128 個 token，`ignore_eos`、temperature 0，量 5 次取中位數。
- **3 並行**：每個請求 2,048 個 prompt token，生成 128 個 token，量 2 次取中位數。

| profile | 單請求 decode | 每 token | 5 次的範圍 | 3 並行合計 |
|---|---:|---:|---:|---:|
| baseline | 33.19 tok/s | 30.1 ms | 33.13–33.23 | 71.4 tok/s |
| zh | 40.72 tok/s | 24.6 ms | 39.76–41.14 | 83.9 tok/s |
| zh_en_99 | 41.06 tok/s | 24.4 ms | 40.71–41.34 | 81.3 tok/s |
| zh_en_999 | 38.79 tok/s | 25.8 ms | 38.71–38.80 | 74.1 tok/s |

baseline 的 33.19 tok/s 和 2026-11-09 用 nsys 量測時的 33.1 tok/s 一致。

### 輸出品質（3 題 greedy 抽樣，和 baseline 逐字比較）

| profile | 夜市（純中文） | GPU 和 CPU（中英夾雜） | hash table（英文） |
|---|---|---|---|
| zh | 一字不差 | **壞掉**：寫不出「GPU」「CPU」，一直重複「處理器（處理器/處理器, 簡稱 **)」 | **空白** |
| zh_en_99 | 一字不差 | 只差一處：「Sequential Processing」變成「Serial Processing」 | 一字不差 |
| zh_en_999 | 一字不差 | 一字不差 | 一字不差 |

## 速度地板

| profile | microbenchmark 預期省下 | 端到端實際省下 |
|---|---:|---:|
| zh_en_999 | 4.1 ms | 4.4 ms |
| zh_en_99 | 5.3 ms | 5.8 ms |
| zh | **8.2 ms** | **5.6 ms** |

`lm_head` 降到大約 3 ms 以下後，端到端就不會更快了，每 token 卡在約 **24.4 ms**。

推測的原因：`--enforce-eager` 模式下，每個 token 有 1,700 多個小 kernel 要由 CPU 逐一送出。原本 `lm_head` 執行 8.5 ms 的期間，CPU 有足夠時間把下一步的 kernel 排進佇列；`lm_head` 變短後，GPU 開始等 CPU。**這個推論還沒用 nsys 驗證。**

如果成立：

- zh_en_99 已經接近目前設定下的上限，再縮小詞彙表沒有意義。
- 要再更快，就要減少 CPU 端的開銷，例如開啟 CUDA Graph（拿掉 `--enforce-eager`）。

## 限制和尚未驗證的事項

- **品質只抽樣了 3 題**，只能證明「沒有明顯壞掉」。上線前要用較大的中英文評測集比對輸出一致率。
- **程式碼和 tool call 沒有測試。** mC4 裡程式碼很少，例如 `▁numpy` 只排到第 104,135 名，不在 99.9% 涵蓋率內。tool call 的函式名稱和參數也可能用到被裁掉的 token。
- **其他語言會壞掉**：日文、韓文和其他語言的字元不在清單內。
- **機率分布會被重新正規化**：原本分給被裁掉詞的機率會轉到保留的詞上，logprobs 和 top-p 的數值意義會改變。greedy decoding 只要最高分的詞在清單內，結果就不變。
- **沒有跑第二輪 baseline**，所以無法確認 baseline 在測試期間有沒有漂移。不過 baseline 和前一天的量測一致，每輪 5 次的差異都在 ±1% 以內。
- **plugin 的限制**：只支援 `tensor_parallel_size=1`、沒有量化的 `lm_head`、沒有自訂 `head_dtype`，不符合時啟動會直接報錯。小矩陣是載入時複製出來的，如果之後在執行期間更新權重（例如 sleep mode 或 RL 的權重同步），它不會跟著更新。
- **只在 vLLM v0.32.0 上測試過**。plugin 直接替換 `Gemma4ForCausalLM.compute_logits`，升級 vLLM 後要重新驗證。

## 重現步驟

```bash
cd plugins/vllm_vocab_subset

# 1. 下載英文和中文的 mC4 validation（約 3.9 GB）
src/tools/download_mc4_validation.sh data/raw/mc4_validation en:128 zh:2

# 2. 統計英文 token（以下指令要在有 tokenizers 的環境執行，例如 vLLM 容器）
python3 src/tools/get_en_token.py --data data/raw/mc4_validation/en \
    --tokenizer /model/tokenizer.json --out data/stats/en   # 預設輸出 99%、99.9%、99.99% 三份清單

# 3. 產生保留清單
python3 src/tools/build_keep_ids.py /model/tokenizer.json data/zh
python3 src/tools/build_keep_ids.py /model/tokenizer.json data/zh_en_999 \
    --profile zh_en_999 --extra data/stats/en/keep_cov999.npy --extra-filter ascii

# 4. 單元測試和 microbenchmark
python3 src/tests/test_core.py
python3 eval/lm_head.py data/zh_en_999.npy --batch 1 3

# 5. 端到端測速（每輪會啟動一個新的 vLLM 服務）
eval/e2e/run_ab.sh results/<日期> baseline= \
    subset_zh_en_999=/plugin/data/zh_en_999.npy
```

要改用其他涵蓋率，用 `get_en_token.py --coverage <p> ...` 指定。

## 目錄結構

目錄結構和各檔案的用途見 [README.md](../README.md#目錄結構)。
