# vocab_trim 在 Qwen4 MTP head 的效果（nsys）

量測日期：2026-12-09
原始資料：[`results/20261209/qwen4_nsys_kernels.csv`](../results/20261209/qwen4_nsys_kernels.csv)（前 30 個 kernel 的呼叫次數和總時間）

## 摘要

Qwen4 的 MTP draft head 改用 `data/qwen4_mtp.npy`（248,320 → 111,722 行，保留 45.0%）後：

| 指標 | baseline | vocab_trim | 變化 |
|---|---:|---:|---:|
| MTP head GEMV，每次 | 5,249.5 µs | 2,688.0 µs | **−48.8%** |
| MTP head GEMV，總時間 | 1,412.1 ms（269 次） | 745.0 ms（276 次） | −47.2% |
| MTP head 佔 GPU kernel 時間 | 22.4% | 12.5% | |
| 其他 kernel 總時間 | 4,897.5 ms | 5,210.9 ms | +6.4% |
| GPU kernel 總時間 | 6,309.6 ms | 5,955.9 ms | −5.6% |
| 第一個到最後一個 kernel 的時間 | 5,786.6 ms | 5,387.0 ms | **−6.9%** |

- head 本身幾乎減半。理想值是行數的比例（−55%），實際少一點，因為 GEMV 還有固定的啟動和收尾成本。
- 整個請求只快 6.9%，因為 head 原本只佔 GPU 時間的 22%，而且其他 kernel 變多了（下一節）。這和 README 用 12 個請求量到的端到端 7.7% 一致。

## 量測方式

| 項目 | 設定 |
|---|---|
| GPU | NVIDIA GB10 |
| 映像 | `vllm/vllm-openai:qwen4-arm64-cu132` |
| 模型 | Qwen4-35B-A3B-NVFP4，MTP（`num_speculative_tokens=2`），`--moe-backend marlin`，FP8 KV cache |
| nsys | 2025.3.2，`--trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi` |
| 請求 | `請詳細解釋 MoE`，256 個輸出 token，一次一個請求；先送 `Hello` 暖機，再用 `/start_profile`、`/stop_profile` 包住這一個請求 |
| 報告 | `qwen4-mtp-marlin.nsys-rep`（baseline）、`qwen4-mtp-marlin-vocab-trim.nsys-rep` |

head 的 GEMV 用 grid 大小辨認：cuBLAS `gemvx` 在 baseline 是 62,080 個 block（= 248,320 / 4），plugin 版是 6,983 個 block（= ⌈111,722 / 16⌉），cuBLAS 依矩陣大小選了不同的設定。兩個 grid 都和詞表行數對得上，而且都只在這組 GEMV 出現。

## 其他 kernel 為什麼變多

| kernel | baseline | vocab_trim | 變化 |
|---|---:|---:|---:|
| `run_global`（推測每個 decode step 一次） | 268 次 | 275 次 | +2.6% |
| CUTLASS BF16 GEMM（`Kernel2`） | 3,293.0 ms | 3,531.1 ms | +7.2% |
| Marlin MoE | 691.4 ms | 770.1 ms | +11.4% |

- **decode step 多了 2.6%。** 輸出一樣是 256 個 token，但 plugin 版的 MTP 接受率略低（README：59.1% → 58.1%），所以要多跑幾步，每一步的其他 kernel 也跟著多跑。
- **增加的時間比 step 數多。** GEMM 和 Marlin 的增幅高於 2.6%，原因還沒確認。每個版本都只錄了一次，可能有量測誤差。
- plugin 版有 1 次全詞表大小的 GEMV（5.8 ms），已算進上表的 head 總時間，來源還沒確認。

## 限制

- 每個版本只有一次、一個請求的 profile，沒有重複量測。
- 錄製時沒有 GPU metrics（容器缺少 `SYS_ADMIN`，nsys 回報 `Insufficient privilege`），所以沒有 DRAM 頻寬或 SM Active 的百分比。
- plugin 只換 MTP draft 的 head；主模型的 head 仍用完整詞表驗證，所以輸出不會被限制在子集內，但文字和 baseline 不同。

## 重現

```sql
-- 在 nsys export --type sqlite 的結果上執行：MTP head GEMV 的次數與時間
SELECT k.gridX, count(*), avg(k.end - k.start) / 1e3 AS avg_us, sum(k.end - k.start) / 1e6 AS total_ms
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.demangledName
WHERE s.value LIKE '%gemvx%' AND k.gridX IN (62080, 6983)
GROUP BY k.gridX;
```
