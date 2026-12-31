"""Build a <=60 s silent demo video from screenshots of the running Gradio app."""

from __future__ import annotations

from pathlib import Path
import math
import re
import sys

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
OUT = DEMO / "TrustPath_KGQA_DEMO.mp4"
W, H, FPS = 1280, 720, 20

NAVY = "#173B57"
BLUE = "#2F6B9A"
TEAL = "#0E7C86"
ORANGE = "#C76B1A"
RED = "#B23A3A"
GREEN = "#277A5B"
GREY = "#5B6675"
BG = "#F8F6F1"
FONT_REG = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)


def text_wrap(draw, text, fnt, max_width):
    lines = []
    for paragraph in text.split("\n"):
        if not paragraph:
            lines.append("")
            continue
        # Keep English words / relation names intact; Chinese characters are
        # individual break opportunities.
        tokens = re.findall(r"[A-Za-z0-9_]+(?:[’'][A-Za-z]+)?|[ \t]+|.", paragraph)
        cur = ""
        for token in tokens:
            if draw.textlength(cur + token, font=fnt) <= max_width:
                cur += token
            else:
                lines.append(cur.rstrip())
                cur = token.lstrip()
        if cur:
            lines.append(cur.rstrip())
    return lines


def base(title, kicker="《人工智能》期末课程论文 · TrustPath-KGQA 项目 DEMO"):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    # thin brand bar
    d.rectangle((0, 0, W, 9), fill=NAVY)
    d.text((44, 28), kicker, font=font(19), fill=GREY)
    d.text((44, 62), title, font=font(38, True), fill=NAVY)
    d.line((44, 118, W - 44, 118), fill="#D7DDE3", width=2)
    return img, d


def paste_fit(canvas, path, x, y, max_w, max_h):
    im = Image.open(path).convert("RGB")
    scale = min(max_w / im.width, max_h / im.height)
    new = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
    canvas.paste(new, (x, y))
    return new.width, new.height


def title_card():
    img = Image.new("RGB", (W, H), "#12364F")
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 10), fill="#E9A15B")
    d.text((88, 78), "《人工智能》期末课程论文 · 项目运行演示", font=font(25), fill="#BBD0DF")
    d.text((88, 200), "TrustPath-KGQA", font=font(78, True), fill="white")
    d.text((92, 330), "面向知识图谱多跳问答的可校准混合路径推理", font=font(35), fill="#F5E6CC")
    d.text((92, 414), "检索先验  ·  混合搜索  ·  大模型语义仲裁  ·  置信校准", font=font(24), fill="#BBD0DF")
    d.rounded_rectangle((90, 505, 790, 583), radius=12, fill="#1D4E6B")
    d.text((112, 525), "让答案有依据，让置信度可校准，让系统学会拒答", font=font(25), fill="white")
    d.text((90, 654), "本地 Qwen2.5-1.5B-Instruct  |  MiniLM-L6-v2  |  RTX 5050  |  2026.12", font=font(18), fill="#A7C0D3")
    return img


def architecture_card():
    img, d = base("方法一览：先执行、再判断、后校准")
    paste_fit(img, ROOT / "paper" / "figures" / "fig1_architecture.png", 55, 132, 1170, 545)
    return img


def bullet_panel(draw, x, y, w, title, items, title_color, bg="#FFFFFF", fsize=20):
    # Panel with title and wrapped lines.
    lines_all = []
    for head, body in items:
        lines_all.append((head, body))
    # draw after computing height dynamically
    fhead = font(fsize, True)
    fbody = font(fsize - 2)
    total = 58 + 22
    for head, body in lines_all:
        total += 22
        total += len(text_wrap(draw, body, fbody, w - 56)) * 27 + 16
    draw.rounded_rectangle((x, y, x + w, y + total), radius=16, fill=bg, outline="#D7DDE3", width=2)
    draw.rectangle((x, y + 6, x + 9, y + total - 6), fill=title_color)
    draw.text((x + 30, y + 22), title, font=font(22, True), fill=title_color)
    cy = y + 62
    for head, body in lines_all:
        draw.text((x + 30, cy), head, font=fhead, fill=title_color)
        cy += 27
        for line in text_wrap(draw, body, fbody, w - 58):
            draw.text((x + 30, cy), line, font=fbody, fill="#253545")
            cy += 27
        cy += 12
    return total


def success_card():
    img, d = base("真实运行示例 1：检索只排第 2，语义裁判选对")
    paste_fit(img, DEMO / "app_result_twiggy.png", 22, 136, 802, 550)
    d.rounded_rectangle((20, 132, 830, 690), radius=12, outline="#B8C7D5", width=2)
    items = [
        ("问题（2-hop）", "what genres do the movies acted by [Twiggy] fall under"),
        ("融合检索 Top-1", "starred_actors_inv → directed_by\n得分 0.2029（仅排第 1）"),
        ("LLM 语义仲裁", "正确路径 starred_actors_inv → has_genre\n得票 0.998，被选中"),
        ("见证路径", "Twiggy → The Boy Friend → Comedy"),
        ("答案", "Comedy；Horror；Musical"),
        ("校准置信度", "0.988 ≥ 0.90 → 接受并展示证据"),
    ]
    bullet_panel(d, 850, 140, 412, "实际运行结果", items, GREEN, fsize=18)
    return img


def abstain_card():
    img, d = base("真实运行示例 2：原始票选偏信，校准后拒答")
    paste_fit(img, DEMO / "app_result_abstain.png", 22, 146, 800, 500)
    d.rounded_rectangle((20, 142, 830, 680), radius=12, outline="#B8C7D5", width=2)
    items = [
        ("问题（3-hop）", "the movies written by the screenwriter of [Gone] starred who"),
        ("正确路径排第 1", "written_by → written_by_inv → starred_actors"),
        ("LLM 误选", "directed_by → written_by_inv → starred_actors\n原始票选 0.713"),
        ("校准后", "0.475 < 0.90"),
        ("系统决策", "拒答，不向用户断言高风险错误答案"),
    ]
    bullet_panel(d, 850, 150, 412, "风险控制生效", items, ORANGE, fsize=18)
    return img


def results_card():
    img, d = base("900 题测试：准确率与可信度同时改善")
    # Crop-ish fit the performance chart into left half.
    paste_fit(img, ROOT / "paper" / "figures" / "fig2_performance.png", 25, 205, 690, 360)
    d.rounded_rectangle((28, 190, 720, 580), radius=12, outline="#D7DDE3", width=2)
    d.text((48, 158), "Hit@1（每跳 300 题，共 900 题）", font=font(21, True), fill=BLUE)
    stats = [
        ("93.44%", "TrustPath Hit@1", GREEN),
        ("+10.33 pp", "相对最强纯检索（83.11%）", BLUE),
        ("0.0173", "ECE；校准前 0.0275", TEAL),
        ("98.12%", "τ=0.90 时选择性准确率（覆盖率 82.56%）", ORANGE),
    ]
    y = 139
    for val, lab, col in stats:
        d.rounded_rectangle((752, y, 1238, y + 112), radius=14, fill="#FFFFFF", outline="#D7DDE3", width=2)
        d.rectangle((752, y + 6, 761, y + 106), fill=col)
        d.text((785, y + 12), val, font=font(38, True), fill=col)
        d.text((787, y + 68), lab, font=font(18), fill="#344054")
        y += 124
    d.text((48, 637), "消融：LLM 无检索 63.56%  |  MCTS 78.44%  |  融合检索/A*/GA 83.11%  |  TrustPath 93.44%", font=font(21, True), fill=NAVY)
    return img


def closing_card():
    img = Image.new("RGB", (W, H), "#12364F")
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 10), fill="#E9A15B")
    d.text((90, 110), "可复现  ·  可审计  ·  可拒答", font=font(48, True), fill="white")
    d.text((92, 205), "代码 / 数据 / 校准器 / 结果 / 论文均随项目仓库提供", font=font(25), fill="#C7D8E5")
    d.rounded_rectangle((90, 303, 760, 415), radius=14, fill="#1D4E6B")
    d.text((118, 329), "conda activate rag_lowres", font=font(29), fill="#F5E6CC")
    d.text((118, 374), "python app.py   # 浏览器打开 http://127.0.0.1:7860", font=font(23), fill="#F5E6CC")
    d.text((92, 492), "TrustPath-KGQA：事实来自知识图谱，大模型只做语义仲裁，", font=font(26), fill="white")
    d.text((92, 532), "校准层决定是否值得信赖。", font=font(26), fill="white")
    d.text((90, 650), "感谢观看", font=font(24, True), fill="#E9A15B")
    return img


def blend(a, b, alpha):
    return Image.blend(a, b, alpha)


def main():
    cards = [title_card(), architecture_card(), success_card(), abstain_card(), results_card(), closing_card()]
    durations = [4.0, 8.0, 14.0, 13.0, 10.0, 5.0]
    fade = 0.45
    fps = FPS
    total_frames = int(sum(durations) * fps)
    writer = imageio_ffmpeg.write_frames(
        str(OUT),
        (W, H),
        fps=fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        output_params=["-crf", "20", "-preset", "medium", "-movflags", "+faststart"],
        macro_block_size=1,
    )
    writer.send(None)
    time_cursor = 0.0
    for i in range(len(cards)):
        dur = durations[i]
        n = int(dur * fps)
        for j in range(n):
            t = j / fps
            frame = cards[i]
            if i > 0 and t < fade:
                frame = blend(cards[i - 1], cards[i], t / fade)
            elif i < len(cards) - 1 and t > dur - fade:
                frame = blend(cards[i], cards[i + 1], (t - (dur - fade)) / fade)
            arr = np.asarray(frame.convert("RGB"), dtype=np.uint8)
            writer.send(arr.tobytes())
        time_cursor += dur
    writer.close()
    print("wrote", OUT, "duration", sum(durations), "frames", total_frames)


if __name__ == "__main__":
    main()
