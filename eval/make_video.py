#!/usr/bin/env python3
"""錄製 baseline 和 plugin 的 streaming 輸出，做成左右並排的對照影片（左 baseline、右 plugin）。

做法：依序對 baseline、plugin 各送一次 streaming 請求（不同時送，避免互搶 GPU），
記下每段輸出的到達時間，再把兩邊都從 t=0 開始重播、逐格畫出來，交給 ffmpeg 編碼成 MP4。
所以影片裡兩邊的速度就是各自實際的速度。

需要：兩個服務都在執行（見 eval/README.md）、Pillow、中文字型（預設 ~/.cache/fonts/NotoSansTC.ttf，見 --font）、ffmpeg。
主機沒有 ffmpeg 時，會改用 vLLM image 裡的 ffmpeg（docker run）。
    python3 eval/make_video.py
    python3 eval/make_video.py --prompt "用三句話介紹台北" --out docs/demo.mp4
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from request import stream_chat  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
W, H, FPS = 1280, 720, 30
FONT = Path.home() / ".cache" / "fonts" / "NotoSansTC.ttf"
FONT_URL = "https://github.com/google/fonts/raw/main/ofl/notosanstc/NotoSansTC%5Bwght%5D.ttf"
DOCKER_IMAGE = "vllm/vllm-openai:v0.32.0-cu129"

BG, PANEL, FG, DIM, ACCENT_B, ACCENT_P, DONE = (
    (24, 26, 31), (32, 35, 42), (230, 232, 236), (140, 146, 158), (120, 170, 255), (255, 170, 90), (110, 210, 140))


def load_font(path, size, weight=400):
    """Noto Sans TC 是可變字型，預設是最細的 Thin，要指定字重。"""
    f = ImageFont.truetype(str(path), size)
    try:
        f.set_variation_by_axes([weight])
    except (OSError, AttributeError):  # 不是可變字型就直接用
        pass
    return f


def record(url, args):
    """暖機後送一次請求，回傳 [(秒數, 文字), ...] 和結果。"""
    stream_chat(url, args.model, "hi", 8, 0.0, False, args.timeout, echo=False)
    events = []
    r = stream_chat(url, args.model, args.prompt, args.max_tokens, 0.0, args.ignore_eos, args.timeout,
                    echo=False, on_chunk=lambda t, s: events.append((t, s)))
    return events, r


def wrap(draw, text, font, width):
    """逐字換行（中文沒有空白可斷），保留原本的換行。"""
    lines = []
    for para in text.split("\n"):
        line = ""
        for ch in para:
            if draw.textlength(line + ch, font=font) > width:
                lines.append(line)
                line = ch
            else:
                line += ch
        lines.append(line)
    return lines


def draw_panel(img, x0, title, subtitle, accent, events, result, t, fonts):
    d = ImageDraw.Draw(img)
    f_title, f_sub, f_body, f_stat = fonts
    pw, top, bottom = W // 2 - 30, 110, H - 20
    d.rounded_rectangle([x0, top, x0 + pw, bottom], 14, fill=PANEL)
    d.text((x0 + 22, top + 16), title, font=f_title, fill=accent)
    d.text((x0 + 22, top + 52), subtitle, font=f_sub, fill=DIM)

    shown = [e for e in events if e[0] <= t]
    text = "".join(s for _, s in shown)
    body_top, line_h = top + 92, 27
    body_bottom = bottom - 58
    lines = wrap(d, text, f_body, pw - 44)
    max_lines = (body_bottom - body_top) // line_h
    lines = lines[-max_lines:]  # 超出時只顯示最後幾行
    for i, line in enumerate(lines):
        d.text((x0 + 22, body_top + i * line_h), line, font=f_body, fill=FG)
    if shown and t < events[-1][0]:  # 游標
        cx = x0 + 22 + d.textlength(lines[-1], font=f_body)
        cy = body_top + (len(lines) - 1) * line_h
        d.rectangle([cx + 2, cy + 3, cx + 12, cy + 23], fill=accent)

    # 底部統計：chunk 數近似 token 數，結束後改用 usage 的 completion_tokens
    t_first, t_end = events[0][0], events[-1][0]
    d.line([x0 + 16, bottom - 50, x0 + pw - 16, bottom - 50], fill=(55, 59, 68), width=1)
    if t >= t_end:
        tok_s = result["tok_s"]
        stat = f"完成  {t_end:.2f} s   ·   {result['tokens']} tokens   ·   {tok_s:.1f} tok/s"
        d.text((x0 + 22, bottom - 40), stat, font=f_stat, fill=DONE)
    else:
        n = len(shown)
        rate = (n - 1) / (t - t_first) if n > 1 and t > t_first else 0.0
        stat = f"{min(t, t_end):5.2f} s   ·   {n} tokens   ·   {rate:.1f} tok/s"
        d.text((x0 + 22, bottom - 40), stat, font=f_stat, fill=FG)


def open_ffmpeg(out):
    out = out.resolve()
    enc = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart"]
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", *enc, str(out)]
    else:
        cmd = ["docker", "run", "-i", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
               "-v", f"{out.parent}:/out", "--entrypoint", "ffmpeg", DOCKER_IMAGE,
               "-y", "-loglevel", "error", *enc, f"/out/{out.name}"]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline-url", default="http://localhost:8001")
    p.add_argument("--plugin-url", default="http://localhost:8000")
    p.add_argument("--model", default="gemma-4-26b-a4b")
    p.add_argument("--prompt", default="請說明什麼是 GPU，以及它和 CPU 的差別。")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--ignore-eos", action="store_true", help="遇到結束符號也繼續（預設遇到就停，畫面比較乾淨）")
    p.add_argument("--subset", default="zh_en_99", help="只用來顯示在右邊標題")
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "baseline_vs_plugin.mp4")
    p.add_argument("--font", type=Path, default=FONT, help="中文字型檔")
    p.add_argument("--timeout", type=float, default=600)
    args = p.parse_args()
    if not args.font.exists():
        sys.exit(f"找不到字型 {args.font}，請先下載：\n  mkdir -p {args.font.parent} && "
                 f"curl -sSL -o {args.font} '{FONT_URL}'")

    print("錄製 baseline ...", flush=True)
    ev_b, r_b = record(args.baseline_url, args)
    print(f"  {len(ev_b)} 段，{ev_b[-1][0]:.2f} s，{r_b['tok_s']:.2f} tok/s")
    print("錄製 plugin ...", flush=True)
    ev_p, r_p = record(args.plugin_url, args)
    print(f"  {len(ev_p)} 段，{ev_p[-1][0]:.2f} s，{r_p['tok_s']:.2f} tok/s")

    fonts = (load_font(args.font, 28, 700), load_font(args.font, 17),
             load_font(args.font, 19), load_font(args.font, 19, 500))
    f_head, f_prompt = load_font(args.font, 24, 700), load_font(args.font, 18)
    duration = max(ev_b[-1][0], ev_p[-1][0]) + 3.0  # 結束後停留 3 秒
    n_frames = int(duration * FPS)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ff = open_ffmpeg(args.out)
    for i in range(n_frames):
        t = i / FPS
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.text((20, 18), "Gemma-4-26B-A4B · GB10 · 單請求 decode（FP8、--enforce-eager、temperature 0）",
               font=f_head, fill=FG)
        d.text((20, 62), f"Prompt：{args.prompt}", font=f_prompt, fill=DIM)
        draw_panel(img, 20, "baseline", "原版 vLLM，lm_head 262,144 詞", ACCENT_B, ev_b, r_b, t, fonts)
        draw_panel(img, W // 2 + 10, "plugin", f"vllm_vocab_subset（{args.subset}）", ACCENT_P, ev_p, r_p, t, fonts)
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("ffmpeg 失敗")
    same = r_b["text"] == r_p["text"]
    print(f"輸出：{args.out}（{duration:.1f} s，{n_frames} 格）；兩邊輸出{'完全相同' if same else '不同'}")


if __name__ == "__main__":
    main()
