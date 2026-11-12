# 在 vLLM Docker 加入 plugin

## 原本（沒有 plugin）

```bash
M=/home/wingene/transformers_models/gemma-4-26B-A4B-it

docker run --rm --gpus all -p 8000:8000 \
  -v $M:$M:ro \
  -v /workspace/nhi_agent/vllm/compat-cu13:/opt/compat-cu13:ro \
  -e LD_LIBRARY_PATH=/opt/compat-cu13:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
  vllm/vllm-openai:v0.32.0-cu129 \
  $M
```

## 加入 plugin 要改的地方

`+` 是新增的行，`-` 是被取代的行：

```diff
 M=/home/wingene/transformers_models/gemma-4-26B-A4B-it
+P=/workspace/kernel_optimization/plugins/vllm_vocab_subset

 docker run --rm --gpus all -p 8000:8000 \
   -v $M:$M:ro \
   -v /workspace/nhi_agent/vllm/compat-cu13:/opt/compat-cu13:ro \
   -e LD_LIBRARY_PATH=/opt/compat-cu13:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
+  -v $P:$P:ro \
+  -e LMHEAD_VOCAB_SUBSET_PATH=$P/data/zh_en_99.npy \
-  vllm/vllm-openai:v0.32.0-cu129 \
-  $M
+  --entrypoint bash vllm/vllm-openai:v0.32.0-cu129 -c "
+    mkdir /tmp/p && cp -r $P/pyproject.toml $P/src /tmp/p &&
+    pip install -q --no-deps --no-build-isolation /tmp/p &&
+    exec vllm serve $M"
```

| 改動 | 作用 |
|---|---|
| `-v $P:$P:ro` | 把 plugin 掛進容器 |
| `-e LMHEAD_VOCAB_SUBSET_PATH=...` | 指定保留清單；拿掉就等於原版 |
| `--entrypoint bash ... -c "..."` | image 預設會直接執行 `vllm serve`；改成先 `pip install` plugin，再執行 `vllm serve` |

模型和 plugin 都掛到容器裡和主機相同的路徑，所以指令裡的路徑在主機和容器裡是同一個。`compat-cu13` 那兩行是這台機器的 image 需要的 CUDA 13 函式庫，和 plugin 無關。

啟動 log 出現這一行，就代表 plugin 生效了：

```
vocab subset active: lm_head 262144 -> 98514 rows (37.6%)
```
