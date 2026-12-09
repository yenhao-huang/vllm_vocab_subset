#!/usr/bin/env python3
"""依序對 baseline 版和 plugin 版 vLLM 發送同一個 streaming chat 請求，並比較兩者的輸出與速度。

量測方式對齊 docs/perf.md 的單請求測試：生成 128 個 token、ignore_eos、temperature 0。

只用 Python 標準函式庫，不需安裝套件：
    python3 eval/request.py
    python3 eval/request.py --prompt "用三句話介紹台北"
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

DEFAULT_PROMPT = "請用三句話介紹台灣的夜市文化。"  # docs/perf.md 抽樣品質用的題目之一
#DEFAULT_PROMPT = "給我俄羅斯語言。"  # docs/perf.md 抽樣品質用的題目之一


def stream_chat(base_url, model, prompt, max_tokens, temperature, ignore_eos, timeout, echo=True, on_chunk=None):
    """送出 streaming 請求，邊收邊印，回傳輸出文字和計時結果。

    on_chunk(秒數, 文字)：每收到一段輸出就呼叫一次，秒數從送出請求起算（make_video.py 用來錄時間軸）。
    """
    out = print if echo else (lambda *a, **k: None)
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "ignore_eos": ignore_eos,  # vLLM 擴充參數：遇到 EOS 也繼續生成，讓每次都剛好生成 max_tokens 個
        "stream": True,
        "stream_options": {"include_usage": True},  # 最後一個 chunk 會附上 token 數
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )

    text, reasoning, usage = [], [], None
    t_start = time.perf_counter()
    t_first = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:  # SSE：每行是 "data: {...}" 或 "data: [DONE]"
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                # 開啟 reasoning parser 時，思考內容放在 reasoning（舊版是 reasoning_content）
                think = delta.get("reasoning") or delta.get("reasoning_content")
                piece = delta.get("content")
                if (think or piece) and t_first is None:
                    t_first = time.perf_counter()
                if think:
                    reasoning.append(think)
                    out(f"\033[2m{think}\033[0m", end="", flush=True)  # 思考內容用灰色
                if piece:
                    text.append(piece)
                    out(piece, end="", flush=True)
                if on_chunk and (think or piece):
                    on_chunk(time.perf_counter() - t_start, (think or "") + (piece or ""))
    t_end = time.perf_counter()
    out()

    n_tokens = usage["completion_tokens"] if usage else None
    decode_s = t_end - t_first if t_first else None
    return {
        "text": "".join(text),
        "reasoning": "".join(reasoning),
        "tokens": n_tokens,
        "ttft": (t_first - t_start) if t_first else None,
        "total": t_end - t_start,
        # 第 1 個 token 算在 TTFT 裡，decode 速度只算之後的 token
        "tok_s": (n_tokens - 1) / decode_s if n_tokens and n_tokens > 1 and decode_s else None,
    }


def bench(url, args):
    """先送一個暖機請求，再送正式請求並邊收邊印出內容。"""
    call = lambda prompt, n, echo: stream_chat(
        url, args.model, prompt, n, args.temperature, args.ignore_eos, args.timeout, echo)
    if not args.no_warmup:  # 短請求，不計時、不印出
        call("hi", 8, False)
    return call(args.prompt, args.max_tokens, True)


def fmt(v, spec):
    return "-" if v is None else format(v, spec)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plugin-url", default="http://localhost:8000", help="plugin 版服務（../compose.gemma4.yaml）")
    p.add_argument("--baseline-url", default="http://localhost:8001", help="baseline 服務（compose.baseline.yaml）")
    p.add_argument("--model", default="gemma-4-26b-a4b", help="--served-model-name")
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0, help="預設 0（greedy），方便比較兩邊輸出")
    p.add_argument("--no-ignore-eos", dest="ignore_eos", action="store_false",
                   help="遇到 EOS 就停（預設會忽略 EOS，固定生成 max-tokens 個）")
    p.add_argument("--no-warmup", action="store_true", help="不先送暖機請求（第一個請求的 TTFT 會偏高）")
    p.add_argument("--timeout", type=float, default=600)
    args = p.parse_args()

    targets = [("baseline", args.baseline_url), ("plugin", args.plugin_url)]
    results = {}
    for name, url in targets:
        print(f"\n===== {name}  ({url}) =====")
        try:
            results[name] = bench(url, args)
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            print(f"[錯誤] 無法連線 {url}：{e}", file=sys.stderr)
            results[name] = None

    print("\n===== 比較 =====")
    print(f"{'服務':<10}{'tokens':>8}{'TTFT (s)':>10}{'總時間 (s)':>12}{'decode tok/s':>14}")
    for name, _ in targets:
        r = results[name]
        if r is None:
            print(f"{name:<10}{'（失敗）':>8}")
            continue
        print(f"{name:<10}{fmt(r['tokens'], 'd'):>8}{fmt(r['ttft'], '.3f'):>10}"
              f"{fmt(r['total'], '.2f'):>12}{fmt(r['tok_s'], '.2f'):>14}")

    a, b = results["plugin"], results["baseline"]
    if a and b:
        if a["tok_s"] and b["tok_s"]:
            print(f"\ndecode 速度：plugin 是 baseline 的 {a['tok_s'] / b['tok_s']:.2f} 倍")
        same = a["text"] == b["text"] and a["reasoning"] == b["reasoning"]
        print("輸出內容：" + ("完全相同" if same else "不同"))
    return 0 if a and b else 1


if __name__ == "__main__":
    sys.exit(main())
