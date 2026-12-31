"""Minimal web demo for TrustPath-KGQA (Gradio).

Run in the Anaconda environment:
    python app.py
Then open http://127.0.0.1:7860.
"""

from __future__ import annotations

from html import escape
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr

from kgqa.pipeline import TrustPathPipeline


print("Loading TrustPath-KGQA resources (Qwen2.5-1.5B-Instruct on GPU) ...", flush=True)
PIPE = TrustPathPipeline(ROOT)
print("Ready.", flush=True)


def run(question: str, hop: str, threshold: float):
    if not question or not question.strip():
        return "<p>请输入问题。</p>", None
    try:
        pred = PIPE.predict(question.strip(), hop=int(hop), threshold=float(threshold))
    except Exception as exc:
        return f"<p style='color:#b42318'>无法运行：{escape(str(exc))}</p>", None
    status_color = "#067647" if pred.accepted else "#b54708"
    status_bg = "#ecfdf3" if pred.accepted else "#fffaeb"
    chain = " → ".join(pred.relations)
    witness_html = ""
    if pred.witness:
        witness_html = (
            "<div class='small-title'>可追溯证据链（由知识图谱实际执行得到的一条见证路径）</div>"
            "<div class='path'>"
            + "".join(
                f"<span class='entity'>{escape(step['head'])}</span>"
                f"<span class='rel'> --{escape(step['relation'])}→ </span>"
                for step in pred.witness
            )
            + f"<span class='entity'>{escape(pred.witness[-1]['tail'])}</span></div>"
        )
    html = f"""
    <div class='result'>
      <div class='status' style='background:{status_bg};color:{status_color}'>
        {"✓ 已接受" if pred.accepted else "⚠ 已拒答"} &nbsp;·&nbsp; {escape(pred.decision)}
      </div>
      <div class='small-title'>问题</div>
      <div>{escape(pred.question)}</div>
      <div class='small-title'>主题实体 / 推理跳数</div>
      <div>{escape(pred.subject)} &nbsp;·&nbsp; {pred.hop}-hop</div>
      <div class='small-title'>关系路径（{len(pred.relations)} 步）</div>
      <div class='chain'>{escape(chain)}</div>
      {witness_html}
      <div class='small-title'>答案</div>
      <div class='answer'>{escape(pred.answer)}</div>
      <div class='small-title'>置信度</div>
      <div>校准后 <b>{pred.confidence:.3f}</b> &nbsp;|&nbsp; LLM 原始票选概率 {pred.raw_confidence:.3f}</div>
    </div>
    """
    columns = ["序号", "关系路径", "检索融合分", "候选答案数", "LLM概率"]
    table = [[row.get(k, "") for k in columns] for row in pred.candidates]
    return html, table


CSS = """
.result {font-family: 'Microsoft YaHei', 'Segoe UI', sans-serif; line-height:1.7; color:#1d2939}
.status {padding:12px 16px;border-radius:10px;font-weight:600;margin-bottom:16px}
.small-title {font-size:12px;letter-spacing:.05em;text-transform:uppercase;color:#667085;margin-top:14px}
.chain {font-family:Consolas,monospace;background:#f2f4f7;padding:10px 12px;border-radius:8px;color:#344054;overflow-wrap:anywhere}
.entity {font-weight:700;color:#0b4a6f}
.rel {color:#b54708;margin:0 4px}
.path {background:#f2f4f7;padding:12px;border-radius:8px;line-height:2}
.answer {font-size:22px;font-weight:700;color:#0b4a6f}
"""


with gr.Blocks(theme=gr.themes.Soft(), css=CSS, title="TrustPath-KGQA 演示") as demo:
    gr.Markdown(
        "# TrustPath-KGQA：可信知识图谱多跳路径推理\n"
        "输入英文电影问题（建议保留 `[实体]` 标记），选择跳数后运行。系统只在大模型选中的**可执行关系路径**内产生答案；当校准置信度低于阈值时拒答。"
    )
    with gr.Row():
        with gr.Column(scale=5):
            qbox = gr.Textbox(
                label="问题",
                value="what are the genres of the films directed by [Jerry Lewis]",
                lines=3,
            )
            with gr.Row():
                hop = gr.Radio(["1", "2", "3"], value="2", label="跳数")
                threshold = gr.Slider(0.5, 0.95, value=0.9, step=0.01, label="拒答阈值")
            btn = gr.Button("运行 TrustPath", variant="primary")
            gr.Examples(
                examples=[
                    ["who directed the film [Inception]", "1", 0.9],
                    ["what are the genres of the films directed by [Jerry Lewis]", "2", 0.9],
                    [
                        "the films that share directors with the film [The Dance of Reality] were in which genres",
                        "3",
                        0.9,
                    ],
                ],
                inputs=[qbox, hop, threshold],
            )
        with gr.Column(scale=7):
            html = gr.HTML("<p>结果将在这里显示。</p>")
            table = gr.Dataframe(
                headers=["序号", "关系路径", "检索融合分", "候选答案数", "LLM概率"],
                label="候选关系路径（融合检索先验 + A*/GA/MCTS 混合搜索池）",
                interactive=False,
            )
    btn.click(run, inputs=[qbox, hop, threshold], outputs=[html, table])
    qbox.submit(run, inputs=[qbox, hop, threshold], outputs=[html, table])


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, show_error=True)
