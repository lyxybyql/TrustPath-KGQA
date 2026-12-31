"""Create paper figures and the dev sensitivity table from saved results."""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kgqa.calibration import expected_calibration_error  # noqa: E402
from kgqa.graph import KGGraph, extract_subject  # noqa: E402
from kgqa.retrieval import (  # noqa: E402
    DenseRetriever,
    LexicalRetriever,
    MemoryItem,
    fuse_scores,
)

FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

font_path = r"C:\Windows\Fonts\msyh.ttc"
font_manager.fontManager.addfont(font_path)
plt.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10

NAVY = "#173B57"
BLUE = "#2F6B9A"
TEAL = "#0E7C86"
ORANGE = "#C76B1A"
RED = "#B23A3A"
GREEN = "#277A5B"
GREY = "#667085"


def rounded(ax, x, y, w, h, text, fc, ec, fs=10.5, tc="#172B4D", weight="normal"):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.25,rounding_size=1.1",
        linewidth=1.3,
        edgecolor=ec,
        facecolor=fc,
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        color=tc,
        zorder=3,
        linespacing=1.45,
        fontweight=weight,
    )


def arrow(ax, x1, y1, x2, y2, label="", rad=0.0, color="#52606D", fs=8.5):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=1.4,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=1,
    )
    ax.add_patch(arr)
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.2, label, ha="center", va="bottom", fontsize=fs, color=color)


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(9.6, 6.3), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 64)
    ax.axis("off")
    rounded(ax, 1.0, 37, 19.5, 20, "输入\n问题 q、主题实体 s\n跳数 H", "#EAF2F8", "#2F6B9A", 10.6)
    rounded(
        ax,
        24.5,
        37,
        21.5,
        20,
        "可执行关系骨架池\n在知识图谱上逐跳扩展\n仅保留前沿非空的序列",
        "#F1F7F5",
        TEAL,
        10.6,
    )
    rounded(
        ax,
        49.0,
        37,
        22.5,
        20,
        "双通道对比检索\n字面：字符 4-gram TF-IDF\n稠密：MiniLM 句向量\n融合得效用 S_α(c)",
        "#FFF7ED",
        ORANGE,
        10.4,
    )
    rounded(
        ax,
        74.5,
        37,
        24.5,
        20,
        "混合路径搜索\nA*：效用上界最佳优先\nGA：交叉、变异、精英\nMCTS：UCB 选择＋rollout\n输出至多 6 条候选",
        "#EEF4FF",
        BLUE,
        10.0,
    )
    rounded(
        ax,
        73.5,
        5,
        24.0,
        20,
        "大模型语义裁判\nQwen2.5-1.5B-Instruct\n阅读带方向解释的候选路径\n只选路，不生成事实",
        "#F5EFFA",
        "#7B4FA0",
        10.1,
    )
    rounded(
        ax,
        41.0,
        5,
        26.5,
        20,
        "小样本特征校准\n12 维特征＋逻辑回归\n用 300 题拟合\n输出后验置信度 p̂",
        "#EFF8F4",
        GREEN,
        10.6,
    )
    rounded(
        ax,
        3.0,
        5,
        32.0,
        20,
        "可信输出\np̂ ≥ τ：答案＋见证路径\np̂ < τ：拒答并请求核验\n事实只来自知识图谱",
        "#FFF3F1",
        RED,
        10.6,
    )
    arrow(ax, 21.0, 47.0, 24.1, 47.0)
    arrow(ax, 46.3, 47.0, 48.6, 47.0)
    arrow(ax, 71.8, 47.0, 74.1, 47.0)
    arrow(ax, 84.7, 36.6, 84.7, 25.4)
    arrow(ax, 73.2, 15.0, 67.8, 15.0)
    arrow(ax, 40.7, 15.0, 35.4, 15.0)
    ax.text(50, 61.3, "TrustPath-KGQA：检索先验—混合搜索—语义仲裁—置信校准", ha="center", fontsize=14.0, color=NAVY, fontweight="bold")
    ax.text(50, 1.3, "检索负责“找得到”，语义裁判负责“选得对”，校准负责“敢不敢答”。", ha="center", fontsize=10.2, color=GREY)
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(FIG / "fig1_architecture.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def performance(report: dict) -> None:
    methods = [
        ("dense_top1", "稠密检索"),
        ("lexical_top1", "字面检索"),
        ("fused_top1", "融合检索／A*／GA"),
        ("mcts_top1", "MCTS"),
        ("llm_random_shortlist_accuracy", "LLM无检索"),
        ("trustpath_accuracy", "TrustPath（本文）"),
    ]
    vals = [report["overall"][k] * 100 for k, _ in methods]
    labels = [lab for _, lab in methods]
    colors = ["#9DB5C7", "#79A7A8", "#4B8B9B", "#B7A0C4", "#D8A47F", "#C0504D"]
    fig, ax = plt.subplots(figsize=(8.6, 4.1), dpi=300)
    bars = ax.bar(range(len(vals)), vals, color=colors, width=0.66, edgecolor="white")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.1, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("Hit@1（%）")
    ax.set_ylim(0, 104)
    ax.set_title("MetaQA 测试集 900 题：不同推理路径选择策略", fontsize=11)
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_performance.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def calibration(rows: list[dict], report: dict) -> None:
    y = np.array([int(r["llm_hit"]) for r in rows])
    raw = np.array([r["llm_probs"][r["llm_index"] - 1] for r in rows])
    cal = np.array([r["calibrated_confidence"] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0), dpi=300)
    ax = axes[0]
    bins = np.linspace(0, 1, 11)
    for probs, name, color, marker in [(raw, "原始 LLM 票选概率", ORANGE, "o"), (cal, "校准后置信度", TEAL, "s")]:
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (probs >= lo) & (probs < hi)
            if mask.any():
                xs.append(float(probs[mask].mean()))
                ys.append(float(y[mask].mean()))
        ax.plot(xs, ys, marker=marker, markersize=4, linewidth=1.5, color=color, label=name)
    ax.plot([0, 1], [0, 1], "--", color=GREY, linewidth=1, label="完美校准")
    ax.set_xlim(0.35, 1.02)
    ax.set_ylim(0.35, 1.02)
    ax.set_xlabel("平均置信度")
    ax.set_ylabel("经验准确率")
    ax.set_title("(a) 可靠性图")
    ax.legend(fontsize=7.6, frameon=False, loc="upper left")
    ax.grid(alpha=0.2)
    ax = axes[1]
    for probs, name, color, ls in [(raw, "校准前", ORANGE, "--"), (cal, "校准后", TEAL, "-")]:
        order = np.argsort(-probs)
        cov = np.arange(1, len(probs) + 1) / len(probs)
        acc = np.cumsum(y[order]) / np.arange(1, len(probs) + 1)
        ax.plot(cov * 100, acc * 100, linestyle=ls, color=color, linewidth=1.7, label=name)
    ax.axhline(y.mean() * 100, color=GREY, linestyle=":", linewidth=1, label="不拒答准确率")
    ax.set_xlabel("覆盖率（%）")
    ax.set_ylabel("被接受样本的准确率（%）")
    ax.set_title("(b) 风险—覆盖率曲线")
    ax.set_xlim(35, 101)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_calibration.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def sensitivity() -> None:
    data = ROOT / "data" / "metaqa"
    graph = KGGraph.from_metaqa(data / "kb_kb.txt")
    items = json.loads((ROOT / "data" / "processed" / "memory_items.json").read_text(encoding="utf-8"))
    emb = np.load(ROOT / "data" / "processed" / "memory_embeddings.npy")
    qembs = np.load(ROOT / "data" / "processed" / "dev_qemb.npy")
    mem = [MemoryItem(x["hop"], x["question"], tuple(x["relations"])) for x in items]
    dense = DenseRetriever(mem, emb)
    lex = LexicalRetriever(mem)
    alphas = [0.8, 0.85, 0.9, 0.95, 1.0]
    result = {str(a): {} for a in alphas}
    off = 0
    for hop in (1, 2, 3):
        lines = (data / f"{hop}-hop_vanilla_qa_dev.txt").read_text(encoding="utf-8").splitlines()
        sample = random.Random(3026 + hop).sample(lines, 300)
        for alpha in alphas:
            ok = 0
            for i, line in enumerate(sample):
                q, a = line.split("\t")
                gold = frozenset(a.split("|"))
                cands = [c for c in graph.executable_candidates(extract_subject(q), hop) if c.depth == hop]
                ls = lex.score(q, cands, hop)
                ds = dense.score(qembs[off + i], cands, hop)
                fs = fuse_scores(ls, ds, alpha)
                best = max(cands, key=lambda c: fs[c.relations])
                ok += bool(best.answers & gold)
            result[str(alpha)][str(hop)] = ok / 300
        off += 300
    (ROOT / "results" / "sensitivity_alpha.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6.4, 3.9), dpi=300)
    colors = {1: BLUE, 2: TEAL, 3: ORANGE}
    for hop in (1, 2, 3):
        ys = [result[str(a)][str(hop)] * 100 for a in alphas]
        ax.plot(alphas, ys, marker="o", markersize=4.5, linewidth=1.6, color=colors[hop], label=f"{hop}-hop")
        ax.text(alphas[-1] + 0.006, ys[-1], f"{ys[-1]:.1f}%", va="center", fontsize=8, color=colors[hop])
    ax.axvline(0.9, color=GREY, linestyle=":", linewidth=1)
    ax.set_xlabel("字面检索权重 α（稠密检索权重为 1−α）")
    ax.set_ylabel("Top-1 Hit（%）")
    ax.set_title("验证集上的检索融合灵敏度（无 LLM 重排）")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_sensitivity.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    report = json.loads((ROOT / "results" / "test_report.json").read_text(encoding="utf-8"))
    rows = json.loads((ROOT / "results" / "test_predictions.json").read_text(encoding="utf-8"))
    architecture()
    performance(report)
    calibration(rows, report)
    sensitivity()
    print("figures written to", FIG)
