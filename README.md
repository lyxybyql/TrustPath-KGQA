# TrustPath-KGQA

**面向知识图谱多跳问答的可校准混合路径推理**

作者：**张佳辉**（华南农业大学数学与信息学院（软件学院），计算机科学与技术，202414720126）  
GitHub 仓库：<https://github.com/lyxybyql/TrustPath-KGQA>

《人工智能》期末课程论文配套代码。项目实现了一个可本地运行、可复现实验、可展示证据路径并会在低置信度时拒答的多跳知识图谱问答系统。

> 核心思想：**事实来自知识图谱，语义判断来自小模型，置信度经过校准。**  
> 系统先枚举从主题实体出发的可执行关系骨架，再用双通道检索先验与 A*/遗传算法/MCTS 组织候选，由本地 Qwen2.5-1.5B-Instruct 对候选路径做相对选择，最后用 12 维逻辑回归给出校准置信度并决定接受或拒答。

![TrustPath-KGQA 架构](paper/figures/fig1_architecture.png)

## 主要结果

在 MetaQA 的 1/2/3 跳测试集上各随机抽取 300 题（合计 900 题，固定种子 4026+跳数），未参与训练或调参：

| 方法 | 1-hop | 2-hop | 3-hop | 总体 |
|---|---:|---:|---:|---:|
| 稠密检索 Dense | 81.67 | 61.33 | 50.33 | 64.44 |
| 字面检索 Lexical | 88.33 | 80.33 | 73.00 | 80.56 |
| 融合检索 Fused | 93.67 | 81.33 | 74.33 | 83.11 |
| A*（可采纳上界） | 93.67 | 81.33 | 74.33 | 83.11 |
| 遗传算法 GA | 93.67 | 81.33 | 74.33 | 83.11 |
| MCTS | 93.67 | 76.33 | 65.33 | 78.44 |
| LLM 无检索（随机候选） | 86.00 | 73.67 | 31.00 | 63.56 |
| **TrustPath（本文完整系统）** | **97.33** | **95.67** | **87.33** | **93.44** |

注：Hit@1 定义为预测答案集合与金标准答案集合至少有一个共同元素；答案统一转小写比较。集合宏平均 F1 为 0.8705，严格 EM 为 0.6189。

- 相比最强纯检索基线（融合检索 83.11%），TrustPath 总体提升 **10.33 个百分点**。
- 校准使 ECE 从 0.0275 降至 **0.0173**，NLL 从 0.1997 降至 **0.1727**，Brier 从 0.0538 降至 0.0498。
- 阈值 τ=0.90 时，系统接受 743/900 题（覆盖率 **82.56%**），被接受答案的准确率为 **98.12%**（14 个错误）。
- 全部 900 题的输出答案均由知识图谱可执行关系路径产生；系统不使用自由文本生成答案。

论文对 A*/GA 的负结果也做了如实报告：在当前强检索先验、小候选空间下，它们主要复现融合排序，MCTS 的探索性排序反而降低 Top-1。主要增益来自“检索先验 + LLM 语义仲裁”的协同。

## 目录结构

```text
kgqa-course-project/
├── app.py                         # Gradio 演示前端（真实调用模型）
├── requirements.txt
├── src/kgqa/
│   ├── graph.py                  # 知识图谱、双向关系、集合式执行、见证路径
│   ├── relations.py              # 18 种关系符号的自然语言说明
│   ├── encoder.py                # MiniLM 句编码器
│   ├── retrieval.py              # 字符 n-gram TF-IDF、稠密检索、融合
│   ├── search.py                 # A*、遗传算法、MCTS、混合候选池
│   ├── llm_guide.py              # Qwen2.5-1.5B-Instruct 候选路径裁判
│   ├── calibration.py            # 12 维校准器与选择性预测
│   └── pipeline.py               # 端到端推理流程
├── scripts/
│   ├── download_data.py          # 下载公开 MetaQA 文件
│   ├── build_memory.py           # 构建 257 题分层示例记忆
│   ├── encode_memory.py          # 编码示例记忆与开发集查询
│   ├── build_dev_calibration.py  # 在固定开发集上收集 TrustPath 预测
│   ├── fit_calibrator.py         # 300 题拟合校准器，600 题诊断
│   ├── run_final_test.py         # 冻结配置的测试集评测（含全部基线）
│   ├── make_figures.py           # 生成论文图 1–4
│   └── record_live_demo.py       # CDP 驱动并录制真实 Gradio 运行过程（非幻灯片）
├── data/
│   ├── metaqa/                   # MetaQA 原始文本（kb、train/dev/test）
│   └── processed/                # 记忆、嵌入、冻结校准器、开发集预测
├── results/
│   ├── test_report.json          # 最终测试指标（所有数字均由脚本写出）
│   ├── test_predictions.json     # 900 题的候选、票选、置信度、结果
│   ├── test_random_llm.json      # LLM 随机候选消融
│   ├── calibration_report.json   # 300 拟合 / 600 诊断的校准报告
│   └── sensitivity_alpha.json    # 开发集融合权重灵敏度
├── paper/
│   ├── TrustPath_KGQA_课程论文.docx
│   ├── TrustPath_KGQA_课程论文.pdf      # 19 页，含封面、6 表 4 图、24 条参考文献
│   ├── content.py
│   ├── build_paper.py
│   └── figures/
├── demo/
│   ├── TrustPath_KGQA_DEMO.mp4   # 29.9 s，1600×1000，10 fps，真实运行录屏（无声）
│   ├── app_initial.png
│   ├── app_result_twiggy.png     # 正确接受并给出见证路径
│   └── app_result_abstain.png    # 低置信度拒答
└── tests/test_core.py
```

## 环境

已在以下环境验证：

- Windows 11，Intel Core i3-13100F，16 GB 内存，NVIDIA GeForce RTX 5050 8 GB
- Anaconda 虚拟环境 `rag_lowres`，Python 3.10.19
- PyTorch 2.9.1+cu130，Transformers 4.51.3，scikit-learn 1.7.2
- Gradio 3.41.2、python-docx、Pillow、imageio-ffmpeg

```powershell
conda activate rag_lowres
pip install -r requirements.txt
```

PyTorch 需根据本机 CUDA 驱动选择相应安装源；本机使用 cu130 构建。无 GPU 时也可改为 CPU 运行，但 Qwen 推理会明显变慢。

### 预训练模型

模型权重不随仓库分发，请自行下载到本地目录：

- `Qwen/Qwen2.5-1.5B-Instruct`（约 3.1 GB，bf16）
- `sentence-transformers/all-MiniLM-L6-v2`（约 91 MB）

本机默认路径为：

```text
D:\Anaconda_envs\models\Qwen2.5-1.5B-Instruct
D:\Anaconda_envs\models\all-MiniLM-L6-v2
```

若路径不同，设置环境变量：

```powershell
$env:TRUSTPATH_QWEN = 'C:\path\to\Qwen2.5-1.5B-Instruct'
$env:TRUSTPATH_MINILM = 'C:\path\to\all-MiniLM-L6-v2'
$env:TOKENIZERS_PARALLELISM = 'false'
```

### 数据

MetaQA 是公开的电影域多跳 KGQA 数据集，源自 Zhang 等人在 AAAI 2018 的论文 *Variational Reasoning for Question Answering with Knowledge Graph*。本仓库包含用于复现的公开文本文件：知识图谱 43,234 个实体、134,741 条三元组、9 种基础关系；训练/开发/测试题按跳数保存于 `data/metaqa/`。

若只保留代码，可重新下载：

```powershell
python scripts/download_data.py
```

## 运行 Demo

```powershell
conda activate rag_lowres
python app.py
```

浏览器打开 `http://127.0.0.1:7860`。在文本框中输入英文问题（保留 `[实体]` 标记更稳），选择跳数 1/2/3 与拒答阈值，点击“运行 TrustPath”。可以试试：

```text
what genres do the movies acted by [Twiggy] fall under
```

应看到路径 `starred_actors_inv → has_genre`、答案 `Comedy；Horror；Musical` 和一条见证路径。

也可以试：

```text
the movies written by the screenwriter of [Gone] starred who
```

系统会给出较低校准置信度并拒答，尽管 LLM 原始票选看起来有把握。这就是选择性预测的价值。

## 复现实验

以下命令均在项目根目录执行。仓库已附带处理好的记忆、嵌入、校准器和测试结果，可直接检查；如需从原始数据完整重跑：

```powershell
$env:PYTHONPATH = "$pwd\src"
$env:TOKENIZERS_PARALLELISM = 'false'
$py = 'D:\Anaconda_envs\envs\rag_lowres\python.exe'

# 1) 若 data/metaqa 为空，先下载公开数据
& $py scripts/download_data.py

# 2) 从每跳 1,000 道训练题中分层构造 257 题记忆（固定种子）
& $py scripts/build_memory.py
& $py scripts/encode_memory.py

# 3) 在固定 900 道开发题上收集 TrustPath 预测（约 3 分钟）
& $py scripts/build_dev_calibration.py

# 4) 300 题拟合 / 600 题诊断校准器
& $py scripts/fit_calibrator.py

# 5) 冻结配置的测试集评测（900 题 TrustPath + 900 题随机候选消融）
& $py scripts/run_final_test.py --per-hop 300 --seed 4026 --tag test

# 6) 重新生成图与融合权重灵敏度
& $py scripts/make_figures.py

# 7) 重新生成论文 DOCX（作者信息已作为默认值写入 build_paper.py）
& $py paper/build_paper.py --out paper/TrustPath_KGQA_课程论文.docx

# 8) 可选：重录真实运行视频（先启动 app.py，并按 record_live_demo.py 文档启动调试 Chrome）
& $py scripts/record_live_demo.py
```

说明：步骤 3 逐题调用本地 Qwen，结果保存在 `data/processed/dev_trustpath_search_k6.json`；步骤 4 仅使用其中 300 题（每跳 100 题，numpy seed 42）拟合，剩余 600 题做校准诊断。测试集与校准器完全隔离。`run_final_test.py` 还保存了全部 900 题的候选、LLM 票选、校准置信度和基线命中，便于审计。

## 方法细节

1. **可执行关系骨架**：每个三元组同时建立正向和反向边，共 18 种关系符号。以前沿集合执行，只有 `Exec(s,π)` 非空的骨架才进入候选池。测试集每题候选数平均为 4.16 / 8.29 / 58.66（1/2/3 跳），比 3 跳全组合 5832 小两个数量级。
2. **双通道检索先验**：字面通道为字符 4-gram 次线性 TF-IDF，稠密通道为 all-MiniLM-L6-v2 的均值池化向量；同一骨架取 Top-3 正例相似度均值；`S_α = α·Lexical + (1−α)·minmax(Dense)`，α=0.9。
3. **混合搜索**：A* 用子树最大效用作可采纳上界；GA 以同一效用为适应度做交叉、变异、精英保留；MCTS 用 UCB1 和温度 rollout。融合 Top-4 加上三者各至多 2 条不同候选，截断到 6 条送 LLM。
4. **LLM 语义裁判**：Qwen2.5-1.5B-Instruct 只看到带方向解释的候选路径，被要求输出候选编号；其首 token 概率作为原始票选置信度。LLM 不生成答案、不修改答案集合。
5. **小样本校准**：12 维特征（LLM 置信度 logit、票选差、熵、检索分/间隔、选择位置、候选数、答案规模、跳数、位置一致性等）→ 逻辑回归 C=0.3。300 题拟合，600 题诊断；τ 可调，论文默认分析 τ=0.90。

## 结果文件说明

- `results/test_report.json`：权威机器可读结果，论文中所有数字取自该文件及校准诊断报告。
- `results/test_predictions.json`：逐题明细，包括问题、主题实体、金标准、6 条候选及其答案、检索分数、LLM 选择/概率、是否命中、见证答案、各基线是否正确。
- `data/processed/calibrator.json`：冻结的标准化均值、方差、12 个系数与截距，可直接用 `kgqa.calibration.Calibrator.load()` 加载。
- `paper/TrustPath_KGQA_课程论文.pdf`：19 页课程论文；同名 `.docx` 可继续编辑。

## 局限与提醒

- MetaQA 是封闭域、模板化的电影知识图谱，结论向 WebQSP、ComplexWebQuestions、开放域多源证据的迁移尚未验证。
- 当前实体链接依赖数据集方括号或最长名称匹配；知识图谱按标题合并同名作品，金标准答集有时是合法路径输出的子集，因此主指标为 Hit@1 并辅以 F1/EM。
- MCTS 与 GA 在本文小候选空间中的边际收益有限，论文如实报告该负结果，而不是把“模块更多”当作性能。
- 校准能降低期望风险，但不能保证所有被接受答案正确；τ=0.9 时仍有 14 个错误。高风险应用应人工复核。
- `demo/TrustPath_KGQA_DEMO.mp4` 是真实项目运行录屏（无声）：浏览器中逐字输入问题、点击运行、等待本地 GPU 推理、展示证据路径，然后切换到 3 跳拒答案例；全部帧来自运行中的 Gradio 页面，不含幻灯片或 PPT。
- 论文作者信息与 GitHub 仓库已按作者提供的信息填写并公开：<https://github.com/lyxybyql/TrustPath-KGQA>。

## 数据与引用

本项目仅用于课程学习与研究。MetaQA 数据版权归原作者；模型权重由 Qwen 与 sentence-transformers 社区按其许可发布。若在论文中使用，请引用：

> Zhang Y, Dai H, Kozareva Z, et al. Variational Reasoning for Question Answering with Knowledge Graph. AAAI 2018.

本项目为课程论文实践，不是已发表于期刊的成果；封面“拟投期刊”按课程模板填“无（按课程模板排版）”。若拟投稿，请先按目标期刊要求重新排版并补充作者信息。

## 许可

本项目代码采用 MIT License；第三方数据、模型与 PDF 模板沿用各自原许可。
