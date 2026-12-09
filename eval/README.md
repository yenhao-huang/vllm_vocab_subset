# eval：plugin 版和原版 vLLM 對照

同時啟動兩個 vLLM 服務，用同一個 prompt 分別請求，比較輸出內容和 decode 速度。

| 服務 | 設定檔 | port | plugin |
|---|---|---:|---|
| plugin 版 | [../compose.gemma4.yaml](../compose.gemma4.yaml) | 8000 | 載入 `vllm_vocab_subset`（預設 `zh_en_99`） |
| baseline | [compose.baseline.yaml](compose.baseline.yaml) | 8001 | 不載入 |

兩邊的 `vllm serve` 參數相同，也和 [../docs/perf.md](../docs/perf.md) 的量測相同（出處：[../results/20261110/](../results/20261110/) 裡各 `*.server.log` 的 `non-default args`）：

| 參數 | 值 |
|---|---|
| 權重 | `--quantization fp8`（線上 FP8 量化），`--dtype bfloat16` |
| KV cache | `--kv-cache-dtype fp8`，`--kv-cache-memory-bytes 2147483648`（固定 2 GiB） |
| 執行模式 | `--enforce-eager`、`--linear-backend torch` |
| 排程 | `--max-num-seqs 3`、`--max-num-batched-tokens 4096`、`--max-model-len 8192`、`--enable-prefix-caching` |

KV cache 大小是固定的，`--gpu-memory-utilization`（預設 0.45）只影響啟動時的記憶體檢查，所以兩個服務可以在同一張 GPU 上同時執行。

## 1. 開啟兩個服務

在 `plugins/vllm_vocab_subset` 目錄執行：

```bash
docker compose -f compose.gemma4.yaml up -d          # plugin 版，port 8000
docker compose -f eval/compose.baseline.yaml up -d    # baseline，port 8001
```

模型載入需要幾分鐘。用下面的指令確認兩邊都準備好了：

```bash
curl -s localhost:8000/v1/models    # 有回傳 gemma-4-26b-a4b 表示可以接受請求
curl -s localhost:8001/v1/models
docker compose -f compose.gemma4.yaml logs gemma | grep "vocab subset"   # 確認 plugin 生效
```

plugin 生效時，log 會出現 `vocab subset active: lm_head 262144 -> 98514 rows (37.6%)`。

要換保留清單，或改 GPU 記憶體比例、port，請參考 [../README.md](../README.md#how-to-use)。例如 `SUBSET=/plugin/data/zh_en_999.npy docker compose -f compose.gemma4.yaml up -d`。

## 2. 執行 request.py

[request.py](request.py) 只用 Python 標準函式庫，在主機上直接執行即可：

```bash
python3 eval/request.py
```

腳本會依序做下面幾件事：

1. 先對 baseline（8001）送一個短的暖機請求（不計時、不印出），再送正式的 streaming 請求，邊收邊印出輸出。
2. 對 plugin 版（8000）做同樣的事。
3. 最後印出比較表，並檢查兩邊的輸出是否一字不差。

量測方式對齊 docs/perf.md 的單請求測試：生成 128 個 token、`ignore_eos`（遇到結束符號也繼續，固定生成 128 個）、temperature 0。差別是 perf.md 量 5 次取中位數，這裡每個服務只量 1 次；另外 perf.md 用隨機 32 個 token 當 prompt，這裡用一般的中文問題。prompt 很短時，對 decode 速度影響很小。

輸出範例（預設參數，2026-11-11 量測）：

```
===== baseline  (http://localhost:8001) =====
這裡有三句話為您介紹台灣的夜市文化：

1. 台灣夜市是集美食、娛樂與購物於一體的在地生活縮影，也是感受台灣熱情與活力最直接的方式。
2. 從經典的小吃如珍珠奶茶、臭豆腐到各式創意料理，夜市提供了豐富多樣且平價的味蕾饗宴。
3. 對於台灣人而言，夜市不僅是深夜覓食的首選，更是與親友聚會、體驗在地人情味的社交核心。

thought
這裡有三句話為您介紹台灣

===== plugin  (http://localhost:8000) =====
（和 baseline 相同）

===== 比較 =====
服務          tokens  TTFT (s)     總時間 (s)  decode tok/s
baseline       128     0.082        3.90         33.30
plugin         128     0.077        3.21         40.50

decode 速度：plugin 是 baseline 的 1.22 倍
輸出內容：完全相同
```

和 docs/perf.md 的數字一致（baseline 33.19、zh_en_99 41.06 tok/s）。

回答結束後出現的 `thought` 和重複的開頭，是 `ignore_eos` 造成的：模型已經輸出結束符號，但被要求繼續生成到 128 個 token。這部分不是 plugin 的問題。只想看正常的回答，請加 `--no-ignore-eos`，但這樣每次生成的 token 數不同，速度數字比較不穩。

### 參數

| 參數 | 預設 | 說明 |
|---|---|---|
| `--prompt` | `請用三句話介紹台灣的夜市文化。` | 要送出的 user 訊息 |
| `--no-ignore-eos` | 關閉 | 加上這個參數，遇到結束符號就停 |
| `--max-tokens` | 128 | 生成多少個 token |
| `--temperature` | 0 | 預設用 greedy，兩邊的輸出才能直接比較 |
| `--plugin-url` | `http://localhost:8000` | plugin 版服務的位址 |
| `--baseline-url` | `http://localhost:8001` | baseline 服務的位址 |
| `--model` | `gemma-4-26b-a4b` | 必須和 `--served-model-name` 一致 |
| `--no-warmup` | 關閉 | 加上這個參數就不送暖機請求 |
| `--timeout` | 600 | 每個請求的逾時秒數 |

例如：

```bash
python3 eval/request.py --prompt "用三句話介紹台北"
```

### 數字怎麼算

- **TTFT**：從送出請求，到收到第一段文字的時間。
- **decode tok/s**：(`completion_tokens` − 1) ÷（收到第一段文字到結束的時間）。`completion_tokens` 取自最後一個 chunk 的 `usage`（請求時帶 `stream_options.include_usage`）。
- **輸出內容**：比較兩邊完整的 `content`，有思考內容時也一起比較。

### 注意事項

- 量測時 GPU 上不要有其他負載。另一個服務閒置時不會占用 GPU 運算，但同時打兩個服務會互相影響，所以腳本是依序請求。
- 「輸出內容：不同」不一定代表品質變差。保留清單外的 token 不能輸出，greedy 選到的詞就可能不同。請直接比對兩段輸出。

## 3.（選用）錄對照影片

[make_video.py](make_video.py) 會把兩邊的 streaming 輸出做成左右並排的影片，左邊 baseline、右邊 plugin。成品在 [../docs/baseline_vs_plugin.mp4](../docs/baseline_vs_plugin.mp4)。

```bash
# 第一次需要先下載中文字型（Noto Sans TC，OFL 授權）
mkdir -p ~/.cache/fonts
curl -sSL -o ~/.cache/fonts/NotoSansTC.ttf \
  'https://github.com/google/fonts/raw/main/ofl/notosanstc/NotoSansTC%5Bwght%5D.ttf'

python3 eval/make_video.py                        # 輸出 docs/baseline_vs_plugin.mp4
python3 eval/make_video.py --prompt "用三句話介紹台北" --out docs/demo.mp4
```

- 兩個請求是依序送的，不會同時送，所以不會互搶 GPU。腳本記下每段輸出的到達時間，再讓兩邊都從 t=0 開始重播，影片裡的速度就是各自實際的速度。
- 預設 prompt 是「請說明什麼是 GPU，以及它和 CPU 的差別。」，最多生成 256 個 token。預設遇到結束符號就停，加 `--ignore-eos` 才會固定生成到上限。
- 需要 Pillow。主機沒有 ffmpeg 時，會改用 vLLM image 裡的 ffmpeg（`docker run`）。
- 2026-11-11 錄製的結果：baseline 7.76 s（33.2 tok/s），plugin 6.43 s（40.1 tok/s）。輸出有一處用詞不同：baseline 是「Sequential Processing」，plugin 是「Serial Processing」，後面的內容也因此稍有差異。

## 關閉服務

```bash
docker compose -f compose.gemma4.yaml down
docker compose -f eval/compose.baseline.yaml down
```
