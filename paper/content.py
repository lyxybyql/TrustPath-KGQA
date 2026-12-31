"""Text content of the TrustPath-KGQA course paper.

Blocks are intentionally kept as data so that the DOCX builder can apply a
consistent academic layout and update numbers from the frozen result files.
"""

TITLE = "TrustPath-KGQA：面向知识图谱多跳问答的可校准混合路径推理"
AUTHOR = "张佳辉"
AFFILIATION = "（华南农业大学 数学与信息学院（软件学院），广州 510642）"
ADVISOR = "指导教师：王美华  副教授"
COVER_TITLE_1 = "TrustPath-KGQA："
COVER_TITLE_2 = "面向知识图谱多跳问答的可校准混合路径推理"

ABSTRACT = (
    "知识图谱多跳问答要求答案既正确又可追溯，但检索式路径规划容易选错关系组合，直接使用大模型又可能产生无图谱依据的“幻觉”。"
    "本文提出 TrustPath-KGQA，一个将可执行路径搜索、大模型语义引导与置信校准结合的框架。首先，在知识图谱上按跳数集合式执行关系骨架，"
    "得到语义上可落地、可审计的候选路径；其次，以仅含 257 道题的示例记忆构建字符 4-gram 与稠密句向量双通道检索先验，"
    "并用 A*、遗传算法和蒙特卡洛树搜索在关系前缀空间中产生候选；随后由本地 Qwen2.5-1.5B-Instruct 对至多 6 条候选路径作语义仲裁，"
    "大模型只“选路”，不生成事实；最后，用 300 道开发题拟合 12 维逻辑回归校准器，输出后验置信度并支持拒答。"
    "在 MetaQA 的 1/2/3 跳测试集上各随机抽取 300 题，共 900 题，TrustPath 的 Hit@1 达到 **93.44%**，"
    "较融合检索的 83.11% 提升 **10.33 个百分点**，较无检索的 LLM 候选选择（63.56%）提升 29.89 个百分点；"
    "所有返回答案均由知识图谱中的可执行关系路径支撑。校准使期望校准误差 ECE 从 0.0275 降至 0.0173，"
    "NLL 从 0.1997 降至 0.1727；当置信阈值取 0.9 时，系统接受 82.56% 的问题，被接受答案的准确率达到 **98.12%**。"
    "消融表明，大模型的语义重排是主要增益来源；在当前封闭域中，A* 与遗传算法主要复现了融合检索的排序，MCTS 的探索未带来准确率增益。"
    "检索召回、语义仲裁与校准分别承担“找得到”“选得对”“敢不敢答”的职责，三者互补而非相互替代。"
)

KEYWORDS = "知识图谱问答；多跳推理；混合路径搜索；检索增强生成；大语言模型；置信校准"

EN_TITLE = "TrustPath-KGQA: Calibrated Hybrid Path Reasoning for Multi-hop Question Answering over Knowledge Graphs"
EN_ABSTRACT = (
    "Multi-hop knowledge graph question answering (KGQA) demands answers that are both accurate and traceable. "
    "Purely retrieval-based planners may select the wrong relation composition, whereas unconstrained large language models (LLMs) can produce unsupported facts. "
    "We present TrustPath-KGQA, a framework that couples executable relation-path search with local LLM semantic arbitration and confidence calibration. "
    "Given a topic entity and a hop budget, it enumerates executable relation skeletons in the knowledge graph, builds a dual-channel retrieval prior from character n-gram and dense sentence representations over a 257-example memory, "
    "and explores the prefix space with A*, a genetic algorithm, and Monte Carlo tree search. "
    "A local Qwen2.5-1.5B-Instruct model then chooses among at most six candidate paths described in natural language; it never writes facts. "
    "A 12-feature logistic calibrator, fitted on 300 development examples, yields a confidence score and supports abstention. "
    "On a held-out MetaQA test sample of 300 questions per hop (900 total), TrustPath achieves 93.44% Hit@1, 10.33 points above fused retrieval (83.11%) and far above an LLM with random candidates (63.56%). "
    "Calibration reduces ECE from 0.0275 to 0.0173 and NLL from 0.1997 to 0.1727; "
    "at a confidence threshold of 0.9, the system accepts 82.56% of questions with 98.12% selective accuracy."
)
EN_KEYWORDS = "knowledge graph question answering; multi-hop reasoning; hybrid path search; retrieval-augmented generation; calibration"


BLOCKS = [
    ("h1", "一、引言"),
    ("p", "知识图谱（Knowledge Graph, KG）以“头实体—关系—尾实体”三元组组织事实，为问答系统提供了结构化、可核验的外部记忆。与把答案压缩在模型参数中的做法不同，基于知识图谱的问答（Knowledge Graph Question Answering, KGQA）有望同时给出结论和到达结论的证据路径，因而在医疗、金融、工业运维等高风险场景中具有重要价值。近年来，大语言模型展现出很强的语义理解与指令遵循能力，但其事实性错误和“看似合理却无依据”的生成仍然突出[20]。如何把神经模型的语义能力与符号知识的可验证性结合起来，是可信人工智能从实验室走向真实应用必须回答的问题。"),
    ("p", "当问题需要在图上连续走多步时，困难会进一步放大。以本文使用的 MetaQA 为例[1]，“与电影 [The Dance of Reality] 共享导演的其他电影分别属于什么类型”这一问题，需要先从电影走到导演，再沿导演的反向关系找回其他电影，最后读取类型。三步中任何一步的方向或关系选错，最终答案都会整体偏移。传统的稠密检索把整句问题压缩为一个向量，擅长语义相似却不一定理解关系的方向与组合；字面检索能捕捉题面线索，却容易受过时措辞和模板变化影响；直接让大模型回答则可能生成图谱中根本不存在的实体。即使把三元组放进上下文，模型仍可能被无关候选干扰，而一个无法指出证据路径的流畅回答，在真实场景中往往比明确的拒答更危险。"),
    ("p", "已有工作分别在语义解析、路径检索、图神经网络、检索增强生成（Retrieval-Augmented Generation, RAG）以及置信校准等方向取得了进展，但较少在同一个真实任务闭环中回答三个相互牵连的问题：检索先验能否把正确的多跳关系骨架稳定地送入小规模候选集？大模型能否在不掌握事实生成权的前提下充当语义裁判？当系统仍然可能出错时，能否用可解释的置信度决定“回答”还是“拒答”？此外，推荐研究主线中的 A*、蒙特卡洛树搜索（Monte Carlo Tree Search, MCTS）与遗传算法（Genetic Algorithm, GA）常常被并列写入混合框架，但它们在同一候选空间和同一先验下究竟贡献了什么，仍缺少受控比较。"),
    ("p", "围绕上述问题，本文提出 TrustPath-KGQA，并把它概括为一条“可执行候选生成—双通道检索—混合搜索—大模型仲裁—置信校准”的推理链。具体贡献如下："),
    ("bullet", "（1）将多跳 KGQA 显式表述为可执行关系骨架的选择问题。通过双向关系集合式执行，仅保留知识图谱上真实可达的路径；答案由符号执行产生，大模型不作为事实来源。这一分工从机制上避免了“模型编造实体”的幻觉，并为答案提供见证路径。"),
    ("bullet", "（2）设计面向小样本的检索先验与候选仲裁器。仅使用 257 道训练示例（约占训练题总数的 0.078%）构建字面 n-gram 与对比学习句编码器双通道记忆；由本地 Qwen2.5-1.5B-Instruct[21] 阅读候选路径的语义描述并投票，从而把语义判断与事实生成解耦。"),
    ("bullet", "（3）给出融合 A*、遗传算法和 MCTS 的候选路径池，并用 300 道开发题拟合 12 维置信校准器。在 900 道未见测试题上，TrustPath 的 Hit@1 为 **93.44%**，较最强纯检索基线提高 **10.33 个百分点**；阈值 0.9 时以 82.56% 的覆盖率取得 **98.12%** 的选择性准确率。"),
    ("bullet", "（4）给出诚实的机制分析而非仅堆砌模块。消融显示大模型语义重排是主要增益来源，无检索的大模型表现只有 63.56%；A* 与 GA 在本文的强先验、小候选空间下退化为与检索排序高度一致，MCTS 的探索性排序反而使 Top-1 降至 78.44%。这说明“混合”的价值取决于模块是否提供互补信息，而不是模块数量。"),
    ("p", "本文其余部分安排如下：第二节梳理相关工作；第三节给出问题定义、TrustPath 方法及复杂度；第四节介绍实验设置；第五节报告主结果、校准、消融与误差分析；第六节讨论局限，第七节总结全文。"),

    ("h1", "二、相关工作"),
    ("h2", "2.1 知识图谱多跳问答"),
    ("p", "早期 KGQA 多采用语义解析路线，将自然语言映射为知识库查询或逻辑形式，再通过符号执行得到答案。此类方法可解释性强，但对人工规则和标注查询图的依赖较重。MetaQA[1] 将电影域多跳问题组织为 1/2/3 跳，并指出潜在关系路径组合的数量随跳数急剧增加，为研究检索先验和路径排序提供了可控测试床。伴随表示学习的发展，研究者开始以嵌入评分或中间监督补全缺失的推理链：PullNet[2] 在黑盒知识库上迭代检索并构造子图，NSM[3] 引入中间状态监督以缓解稀疏奖励，QA-GNN[4] 在问题—图联合表示上做消息传递。这些方法通常需要端到端训练较多参数，且学到的关系评分未必直接对应可读的证据路径。"),
    ("p", "另一类工作只枚举与问题实体、关系类型相容的路径骨架，再对骨架评分。其优点是天然可解释、可输出实体级见证路径；缺点是骨架评分器往往依赖大量模板样本。本文延续这一“先执行、再评分”的思路，但把评分拆为廉价的检索先验、符号验证的大模型语义判断以及后验校准，并系统考察不同启发式搜索在这一空间中的表现。"),
    ("h2", "2.2 检索增强与大模型语义推理"),
    ("p", "RAG[6] 将检索器与生成器联合用于知识密集型任务；REALM[7] 将检索视作预训练的一部分；稠密段落检索 DPR[8] 证明双塔编码器能有效学习语义匹配。句编码器 Sentence-BERT[9] 及其轻量化模型 MiniLM[10] 进一步降低了语义检索的部署成本。针对生成事实性，Self-RAG[11] 让模型学习反思是否检索以及如何评判证据，思维链验证[12] 通过事后核验减少幻觉，Gao 等[13] 对 RAG 的检索、增强与生成环节进行了系统总结。"),
    ("p", "把大模型直接接入知识图谱的工作通常让模型多轮查询邻居或组织子图。例如，Think-on-Graph[5] 让大模型在图上迭代扩展和回溯；ReAct[23] 把推理与行动交替组织。此类方法灵活，但模型仍可能提出无效关系、忽略证据或在长上下文中“迷失”[24]。统一大模型与知识图谱的路线图[22] 指出，二者融合的关键在于让各自的优势可验证地互补。与这些生成式规划不同，本文不要求模型记住事实或输出最终答案，而是先由符号执行限定可行路径集合，再让模型在至多 6 个带方向说明的候选中做选择。模型的任务更窄，错误也更容易被定位和校准。"),
    ("h2", "2.3 启发式搜索、进化搜索与置信校准"),
    ("p", "A*[14] 以“已付出代价加剩余代价估计”驱动最佳优先展开，其可采性依赖启发函数不高估真实代价；MCTS[15] 用树上的 UCB 选择平衡利用与探索，适合大分支空间的在线规划；遗传算法[16] 则通过选择、交叉和变异在离散结构空间中进行全局搜索。三者在机器人规划、组合优化和神经架构搜索中被广泛使用，但在知识图谱路径选择这一天然离散且可精确执行的空间里，它们与一个强语义先验组合后是否仍然各有贡献，需要受控的消融证据。"),
    ("p", "模型置信度并不自动等于正确概率。Guo 等[17] 发现现代神经网络普遍存在过度自信，温度缩放和逻辑回归等事后校准可改善可靠性。Geifman 与 El-Yaniv[18] 将选择性分类引入深度模型，通过拒答换取被接受样本的低风险；Kadavath 等[19] 对语言模型“知道自己知道什么”进行了系统评测；Ji 等[20] 则将自然语言生成中的幻觉归纳为事实性、忠实性等多类问题。本文的校准目标不是单个候选的排序分数，而是“当前被选中路径的答案是否与金标准相交”这一事件的后验概率，并据此给出可选择、可审计的拒答策略。整体检索、语义仲裁与校准的分工，也回应了已有综述对可信 RAG 的需求[11,13]。"),

    ("h1", "三、问题定义与 TrustPath 方法"),
    ("h2", "3.1 问题定义"),
    ("p", "设知识图谱 G=(E,R,T)，其中 E、R、T 分别为实体集、关系集与三元组集合。给定包含主题实体 s 与跳数约束 H 的自然语言问题 q，令 KGGraph 的每条三元组 (h,r,t) 同时产生正向边 h→t（符号 r）与反向边 t→h（符号 r_inv），因而可以统一处理“X 的电影”“X 担任导演的电影”等不同方向。定义一条长度为 k 的关系骨架 π=(r_1,...,r_k)，其集合式执行结果为"),
    ("eq", "Exec(s,π) = (N_{r_k} ∘ … ∘ N_{r_1})({s})，  1 ≤ k ≤ H，"),
    ("p", "其中 N_r(e) 表示实体 e 沿关系 r 到达的邻居集合。若 Exec(s,π) 非空，则称 π 在 s 上可执行，其对应的候选答案为 Exec(s,π)。TrustPath 要解决的推理任务，是从可执行候选集合 C_H(s)={π:Exec(s,π)≠∅,1≤|π|≤H} 中选出正确骨架 π*，使 Exec(s,π*) 尽量贴近金标准答案集合，同时给出该选择的后验置信度。这里的答案集合可能包含多个实体；当知识图谱中同名作品合并时，一个正确的语义路径也可能返回略多于金标准的合法答案，这一点在评价中会专门处理。"),
    ("h2", "3.2 总体框架"),
    ("p", "TrustPath 的结构如图 1 所示，包含四个关键设计原则。第一是**事实与判断分离**：事实上只能由知识图谱的集合式执行产生，大模型只看到已经可执行的路径并做相对选择，不能自由生成实体或事实。第二是**先验与判断互补**：字面检索和稠密检索都便宜且覆盖广，但各自只擅长捕获一类信号，因此融合为连续效用；大模型在少量高价值候选中做细粒度语义判别。第三是**搜索按需分工**：A* 利用效用上界做最佳优先，遗传算法在关系序列空间中重组，MCTS 用随机 rollout 探索前缀树，三者共享效用函数以便公平比较与融合。第四是**可信输出可校准**：用开发集拟合一个小样本校准器，将原始票选概率转换为更可靠的正确概率，并允许系统在把握不足时拒答。"),
    ("figure", "fig1_architecture.png", "图 1  TrustPath-KGQA 总体框架。事实来自可执行的知识图谱路径，大模型只负责对候选路径做语义仲裁。", 15.6),
    ("h2", "3.3 可执行关系骨架枚举"),
    ("p", "如果把所有长度为 H 的关系串盲目组合，3 跳时有 18³=5832 种符号序列，其中绝大多数在给定主题实体上根本不可执行。TrustPath 在遍历时维护当前关系前缀对应的实体前沿集合，仅当沿某个关系扩展后前沿仍非空才继续；同一关系序列到达的多个实体合并成一个集合。这样既精确枚举了所有 1…H 跳可执行骨架，又利用关系值域和实体类型自动剪枝。在本文测试样本上，1/2/3 跳平均每题只有 4.16、8.29、58.66 条可执行骨架，最多分别为 7、24、116 条，远小于 5832。规模可控是后文能够直接、公平比较多种搜索算子的前提。"),
    ("p", "例如，主题实体为电影 The Dance of Reality、H=3 时，前缀 directed_by 到达导演 Alejandro Jodorowsky，再走 directed_by_inv 返回其执导的其他电影，最后走 has_genre 得到这些电影的类型。这条骨架每一步都对应真实三元组，执行得到的类型集合可以逐条回溯到具体电影，因此天然支持证据展示。"),
    ("h2", "3.4 双通道对比检索先验"),
    ("p", "本文不训练端到端问答网络，而是维护一个极小的带标签记忆 M={(q_i,π_i)}。从每跳训练集中随机抽取 1000 题，对每题在全部可执行骨架中选取与金标准答案集合 F1 最高的骨架作为伪标签，再按骨架频率分层、在同类中优先选择判别间隔大的题目，最终每跳保留约 80 题，共 257 题：1 跳 82 题、2 跳 83 题、3 跳 92 题。该记忆仅占训练题总数 329282 的 0.078%，用于检索而非参数训练。对查询 q 和候选骨架 c，定义两路分数："),
    ("eq", "L(q,c) = (1/k) Σ_{i∈Top-k(q,c)} cos( TF-IDF₄(q), TF-IDF₄(q_i) )，"),
    ("eq", "D(q,c) = (1/k) Σ_{i∈Top-k(q,c)} cos( h(q), h(q_i) )，  k = 3。"),
    ("p", "其中字面通道将文本转为字符 4-gram 的次线性 TF-IDF 向量，能够稳健匹配 write/written/writer、directed/director 等词形变化；稠密通道采用对比学习预训练的 all-MiniLM-L6-v2 句编码器，经均值池化与 L2 归一化得到 384 维向量，能够跨越模板措辞捕捉“同一部电影共享导演”等语义。两路都以“同一骨架的正例相似度”为分数，其他骨架的记忆构成隐式负例；每个骨架取与其相似度最高的 3 个正例求均值，以降低单个示例噪声。最后将稠密分数在当题全部候选上 min–max 归一化，并与字面分数线性融合："),
    ("eq", "S_α(c) = α L(q,c) + (1−α) D̃(q,c)，  α=0.9。"),
    ("p", "α 的选择来自开发集灵敏度分析（图 3）：字面匹配在模板化问题上非常强，少量稠密信息可以在措辞变化时补充召回。融合后的 S_α 既是纯检索器可用的排序分数，也是后文所有搜索算子的统一效用函数。这种“对比式”设计还体现在评价上：同一骨架的正例相互支持，而不同骨架的候选在 softmax 意义上相互竞争；大模型裁判看到的也是这些相互竞争的候选，而不是孤立的单条路径。"),
    ("h2", "3.5 混合路径搜索"),
    ("p", "可执行骨架在集合式执行下规模不大，但若直接全部交给大模型，既超出小模型的可靠上下文长度，也会带来很长延迟。因此需要搜索：在给定效用 S_α 下优先找到高价值候选，并提供可审计的候选池。TrustPath 使用三种机制，它们共享同一个效用函数但具有不同的偏置。"),
    ("p", "**（1）A* 最佳优先搜索。** 将关系前缀组织成树，空前缀是根，每个候选骨架是叶子。对任一前缀 n，记 Desc(n) 为以它为前缀的所有叶子，定义完成上界 h(n)=max_{c∈Desc(n)} S_α(c)。这是该子树内任意完成路径所能取得效用的上界，因而是可采纳的启发：搜索按 −h(n) 从大到小出队；当叶子出队时，它已经是当前效用最高的完整候选。由于候选空间有限，本文可以精确计算 h(n)，A* 因而退化为带前缀校验的精确最佳优先搜索。在实现中记录每个展开的前缀，用于审计搜索代价。"),
    ("p", "**（2）遗传算法（GA）。** 将每条可执行骨架视为定长染色体，适应度为 f(c)=S_α(c)。初始种群由适应度最高的若干候选与随机可执行候选混合组成，规模 24；每代采用二元锦标赛选择，精英保留 4 条，以 0.9 概率做单点交叉、以 0.25 概率按位置变异。交叉和变异产生的序列必须仍属于可执行候选集合，否则修复为父代或丢弃，从机制上保证染色体不越出图约束。迭代 18 代后返回末代最优的若干不同叶子。"),
    ("p", "**（3）MCTS。** 同样在关系前缀树上搜索，以 UCB1 在选择阶段平衡价值与探索：对父节点下的子节点 a，按 Q(a)+C√(ln N(parent)/N(a)) 选择，其中 Q 为历史 rollout 的平均效用，C=1.25。到达叶节点后，rollout 以温度为 0.08 的 softmax 从该前缀可到达的叶子中采样，并向前回溯更新访问次数与累计价值；共进行 96 次模拟。最终按访问次数对完整候选排序，访问多者优先。与 A*/GA 最大化当前适应度不同，MCTS 的随机性和探索项会主动检查低先验分支，因此 Top-1 不等于检索 Top-1。"),
    ("p", "**（4）混合候选池。** 为保证有限的大模型调用预算不被重复候选浪费，先取融合检索前 4 条，再依次加入 A*、GA、MCTS 返回的前 2 条不同候选，得到至多 6 条、按先验优先的关系骨架作为大模型裁判的候选清单。因此最终系统包含全部三种搜索机制；同时，后文会分别报告每种机制的单独 Top-1 与候选池召回，以识别其真实贡献。"),
    ("h2", "3.6 大模型语义仲裁"),
    ("p", "候选池送入本地 Qwen2.5-1.5B-Instruct[21]。每个候选被渲染为带方向解释的关系链，例如“starred_actors (movie → actors) → starred_actors_inv (actor → movies) → written_by”，连同问题一起组成单选提示，要求模型只输出候选编号。模型以 bfloat16 精度加载，采用贪心解码，最多生成 8 个 token。设第 k 个候选编号对应的首 token 归一化概率为 p_raw(k)，它作为未校准的原始置信度；被选中的编号决定最终输出。"),
    ("p", "这里大模型的作用被刻意限制为“相对语义判断”：它不知道金标准，不能添加候选之外的事实，也不改写答案集合；它比较的是同一问题的候选路径在方向和组合上是否符合题意。因此，即使模型判断错误，预测的答案仍来自知识图谱的可执行路径，属于“选错证据”而非“编造证据”。这为后文的误差分类和校准提供了清晰的物理含义。"),
    ("h2", "3.7 小样本置信校准与选择性预测"),
    ("p", "原始首 token 概率并不保证与正确概率一致。本文把“当前选中候选的答案集合是否与金标准相交（大小写不敏感）”定义为二元正确事件 y。对每个测试题从开发集抽取 300 题作为校准集，构造 12 维特征 φ：LLM 选中概率的 logit、第一与第二候选票选概率差、票选分布熵、融合检索第一名分数、检索前二名分差、LLM 选择位置、候选池大小的对数、被选路径答案数的对数、提交给 LLM 的候选数对数、是否 2 跳、是否 3 跳、是否与检索 Top-1 一致。用带 L2 正则的逻辑回归拟合"),
    ("eq", "p̂ = σ(wᵀ φ(q,c) + b)，  C = 0.3。"),
    ("p", "其中 σ 为 sigmoid。训练时只使用 300 道校准题的选中候选标签，不更新检索器、LLM 或校准器以外的任何参数；另外 600 道开发题作为校准诊断集，测试集完全隔离。推理时若 p̂≥τ 则接受并展示关系路径、答案与见证路径；否则拒答并提示人工核验。阈值 τ 可调：较高阈值对应较高覆盖率损失与较高精度，较低阈值接受更多问题但风险更大。默认分析取 τ=0.9，实际部署可根据误答代价在验证集上选择工作点。"),
    ("p", "从复杂度看，设某题可执行候选数为 N、最大跳数为 H，则关系骨架执行的时间与 N 及前沿大小成线性关系；GA 每代约 O(population×H)，MCTS 每次模拟至多 O(H) 次状态更新，A* 最多检查前缀树的全部节点。对本文 H≤3 的封闭域，四类计算均在毫秒到百毫秒级，真正昂贵的是一次本地 LLM 前向，因此将 LLM 输入限制在至多 6 条候选具有明确工程意义。"),

    ("h1", "四、实验设置"),
    ("h2", "4.1 数据集与划分"),
    ("p", "实验采用 MetaQA[1] 的电影领域知识图谱与自然语言问题。知识图谱共有 43234 个实体、134741 条三元组、9 种基础关系；对每个关系补充反向符号后，搜索空间中实际使用 18 种关系符号。三种跳数的训练/开发/测试集规模见表 1。训练集只用于按 3.4 节方式抽取 257 条记忆及构造骨架频率分层；开发集随机抽取 300×3=900 题用于方法选择，再固定种子分为 300 题的校准拟合集与 600 题的校准诊断集；测试集独立随机抽取 300×3=900 题，仅用于最终报告。所有随机种子固定为 4026+跳数，确保可复现。"),
    ("table", "dataset"),
    ("p", "MetaQA 的知识图谱按作品标题合并实体，同名电影、同名导演或类型字段可能使金标准只是语义正确路径输出集合的一个子集。例如某个问题只列出一部同名作品的主演，而图上该名称对应两部作品。因此本文把 Hit@1 定义为：系统最终预测的答案集合与金标准答案集合至少有一个共同元素（均转小写比较）；同时报告按集合计算的宏平均 F1 与严格完全匹配率 EM，以完整刻画“答对一部分”与“输出冗余”的差别。所有对比方法共用同一评价程序。"),
    ("h2", "4.2 实现细节与参数"),
    ("p", "实验在 Windows 11 工作站上完成：CPU 为 Intel Core i3-13100F，内存 15.8 GB，单卡 NVIDIA GeForce RTX 5050（8 GB 显存）；Anaconda 虚拟环境 rag_lowres 使用 Python 3.10.19、PyTorch 2.9.1+cu130、Transformers 4.51.3、scikit-learn 1.7.2。Qwen2.5-1.5B-Instruct 以 bfloat16 加载，MiniLM 以 384 维稠密向量编码。核心超参数在测试前冻结，见表 2；全部搜索算子与超参数选择只使用开发集，测试集未参与任何拟合或提示调整。"),
    ("table", "hyperparams"),
    ("p", "完整测试流程（TrustPath 的 900 次语义裁判，加上随机候选消融的额外 900 次裁判与全部搜索）在单卡上耗时约 173 s，说明在候选受限的封闭域中，采用本地 1.5B 模型做一次候选级判断具有可接受的交互延迟；系统不依赖外部 API，也不要求上传用户问题。"),
    ("h2", "4.3 评价指标与对比方法"),
    ("p", "除 Hit@1、宏平均答案 F1 和 EM 外，本文用期望校准误差 ECE（10 个等宽区间）、Brier 分数、负对数似然 NLL 评价置信度质量，并报告不同阈值下的覆盖率（被接受问题比例）与被接受样本准确率（选择性准确率）。好的校准器应使 ECE、Brier 和 NLL 同时下降，并使风险—覆盖率曲线向右下方移动。"),
    ("p", "为分离各环节贡献，设置以下对比：（1）稠密检索 Dense：只用 MiniLM 相似度取 Top-1；（2）字面检索 Lexical：只用字符 4-gram TF-IDF；（3）融合检索 Fused：3.4 节 S_α 取 Top-1，其排序与 A* 完全一致；（4）单独 GA；（5）单独 MCTS；（6）LLM 无检索：保留同一 LLM 与至多 6 条候选预算，但候选从全部可执行骨架中随机抽取（若总数≤6 则全部给出并打乱顺序），用于检验检索先验是否必要；（7）TrustPath：融合检索 + 混合搜索池 + LLM 语义裁判 + 校准。A* 与 GA 的最终 Top-1 在本文设置下与融合排序相同，表 3 如实列出各自结果而不人为制造差异。"),

    ("h1", "五、实验结果与分析"),
    ("h2", "5.1 主结果"),
    ("p", "表 3 与图 2 汇总了 900 道测试题上的 Hit@1。最直接的观察是：任何单路检索都不足以稳定处理多跳组合。稠密检索总体只有 64.44%，3 跳时降到 50.33%；字面检索总体 80.56%，明显更强但 3 跳仍只有 73.00%；二者融合后总体达到 83.11%，比稠密检索高 18.67 个百分点，比字面检索高 2.56 个百分点。融合有效，但上限仍然明显：每六个问题中约有一个会选错关系骨架。"),
    ("table", "main_results"),
    ("p", "TrustPath 在融合检索之上取得 **93.44%** 的总体 Hit@1（841/900），相对融合检索提高 **10.33 个百分点**，相对稠密检索提高 29.00 个百分点。分跳数看，1 跳为 97.33%（292/300），2 跳为 95.67%（287/300），3 跳为 87.33%（262/300）。值得注意的是 2 跳略高于 1 跳，部分原因是 1 跳中包含大量“用几个词描述/主题是什么”等需要 has_tags 的开放措辞，而 2 跳的任务模板与记忆中的关系骨架匹配更集中；3 跳仍是主要难点，错误数（38）占全部错误的近三分之二。宏平均答案集合 F1 为 0.8705，严格 EM 为 0.6189；EM 明显低于 Hit@1，主要因为同名作品合并和多答案题中路径常返回完整答案集合，而金标准只标注了其中部分实体。"),
    ("h2", "5.2 各模块贡献与机制分析"),
    ("p", "**检索先验是必要的，但不能替代语义判断。** 将 LLM 的候选由检索先验提供时，融合检索前 6 条的候选召回率达到 98.33%，1/2/3 跳分别为 100%、99.33%、95.67%；然而在候选已包含正确路径的题目中，LLM 仍需在方向和组合上做对选择。无检索消融中，LLM 只在随机候选上作判断，总体准确率降到 63.56%，3 跳仅 31.00%。这说明小模型并不具备独立解决全部多跳问题的能力，其主要价值是在强先验压缩后的短清单中做相对语义判别。"),
    ("p", "**大模型语义重排是最大增益源。** 同一个 LLM 在融合检索候选上把总体 Hit@1 从 83.11% 提升到 93.44%，尤其 2 跳从 81.33% 提升到 95.67%，说明候选路径的自然语言方向描述帮助模型区分了“演员出演的电影类型”与“演员执导的电影”这类近义但方向不同的路径。成功案例中，问题“what genres do the movies acted by [Twiggy] fall under”的融合检索 Top-1 错选了 starred_actors_inv→directed_by（分数 0.203），正确骨架 starred_actors_inv→has_genre 仅排第 2（0.178），但 LLM 以 0.998 的票选概率选中正确路径，校准置信度 0.988，输出喜剧、恐怖、歌舞三个类型，与金标准完全一致。这一例直观展示了“检索召回、语义择优”的互补性。"),
    ("p", "**三种搜索算子的表现并不对称。** A* 的 Top-1 与融合检索完全相同（83.11%），因为可采纳上界驱动的展开顺序就是按 S_α 从高到低；GA 的最优个体也几乎必然收敛到同一最高效用候选，总体同样为 83.11%；MCTS 为 78.44%，较融合检索低 4.67 个百分点，原因是其访问计数由早期随机 rollout 决定，探索项会把部分低先验骨架带到前列，在图谱歧义较大时反而挤掉正确的第 1 候选。混合池的候选召回虽达 98.33%，但相较直接用融合检索 Top-6，在 900 题开发集上完整混合池准确率为 93.11%，简单 Top-6 为 93.44%，两者仅差 0.33 个百分点。换言之，本文没有观察到“加入更多搜索”本身带来准确率提升；A*/GA 更适合作为可审计的排序复核器，MCTS 的探索在该封闭域中并不划算。这一负结果提醒我们：混合框架应通过受控消融证明每个组件的边际价值，而不是把组件并列就宣称性能提高。"),
    ("figure", "fig2_performance.png", "图 2  Test 集 900 题上不同路径选择策略的 Hit@1。TrustPath 的增益主要来自检索先验与大模型语义仲裁的协同。", 14.6),
    ("p", "图 3 给出 α 在开发集上的灵敏度。随着字面权重 α 从 0.8 增至 0.9，三种跳数的 Top-1 均达到或接近峰值；继续增大到纯字面时，3 跳的 Top-1 从 75.00% 下降到 73.33%，说明稠密通道仍提供少量互补语义信号，但过强会削弱字面线索。α=0.9 取得较好的折中，因此被冻结用于全部后续实验。"),
    ("figure", "fig4_sensitivity.png", "图 3  字面检索权重 α 在 900 题开发集上的灵敏度（无 LLM 重排，仅 Top-1 Hit，用于冻结融合权重）。", 12.4),
    ("h2", "5.3 置信校准与选择性预测"),
    ("p", "表 4 比较了校准前后对 900 道测试题选中候选的置信度质量。校准不改变系统的 Top-1 选择，因此准确率同为 93.44%；但平均置信度从 93.24% 调整为 93.70%，更接近实际准确率。ECE 从 0.0275 降至 0.0173，降幅 37.0%；Brier 从 0.0538 降至 0.0498，NLL 从 0.1997 降至 0.1727。三项指标同时改善，说明逻辑回归学到的并非简单平移，而是在 LLM 票选不确定性、检索间隔、答案规模和跳数之间做了有意义的组合。"),
    ("table", "calibration"),
    ("p", "图 4(a) 的可靠性图显示，原始 LLM 票选概率在中间区间存在较明显的非单调偏差；校准后各置信区间的经验准确率更贴近对角线。图 4(b) 的风险—覆盖率曲线进一步说明，校准后的曲线在较高覆盖率区间整体位于校准前曲线的右下方，即“同样拒答一部分题时，被接受部分更准”。表 5 给出三个代表性阈值：τ=0.9 时，校准前接受 726 题（覆盖率 80.67%），选择性准确率 97.25%，仍有 20 个错误；校准后接受 743 题（覆盖率 82.56%），准确率升至 **98.12%**，错误降至 14 个。也就是说，校准同时提高了覆盖率并降低了被接受风险。若把 τ 提高到 0.95，校准后仅接受 71.89% 的问题，但被接受答案的正确率达到 98.76%，展示出可按业务风险调节的精度—覆盖率权衡。"),
    ("figure", "fig3_calibration.png", "图 4  测试集置信校准效果。(a) 可靠性图；(b) 风险—覆盖率曲线。校准后曲线整体更低、更靠右。", 15.2),
    ("table", "selective"),
    ("p", "需要强调，校准并没有让系统“知道自己何时一定正确”。在 τ=0.9 时仍被接受的 743 题中还有 14 个错误，且这些错误往往来自多跳语义方向混淆。校准能降低期望风险，却不能替代证据审查；对高风险应用，应结合拒答阈值、外部人工复核和更丰富的验证信号共同使用。"),
    ("h2", "5.4 误差分析"),
    ("p", "对 59 个剩余错误（总体错误率 6.56%）按“错误路径从何而来”进行归类，结果见表 6。44 个错误的候选池中其实已经包含至少一条能命中金标准的路径，但 LLM 仍在语义上选错；15 个错误则是因为正确候选没有进入至多 6 条的提交清单（1 跳 0 个、2 跳 2 个、3 跳 13 个）。在 τ=0.9 时仍被接受的 14 个错误中，1/2/3 跳分别为 1、4、9 个。可见两个瓶颈同时存在：检索候选覆盖率仍有提升空间，尤其是 3 跳；即使候选已覆盖，1.5B 级 LLM 的方向语义判别也会失手。"),
    ("table", "errors"),
    ("p", "错误具有清晰的语言学模式。一个代表性的可安全拒答案例是“the movies written by the screenwriter of [Gone] starred who”：正确路径 written_by→written_by_inv→starred_actors 在融合检索中排第 1，但 LLM 误选了 directed_by→written_by_inv→starred_actors，原始票选概率 0.713；校准后置信度仅 0.475，低于 0.9，系统按规则拒答，没有把错误答案呈现给用户。另一个高置信度漏网案例是“the films that share actors with [Little Fish] are written by who”：系统把“共享演员”误当成“共享导演”，选择 directed_by→directed_by_inv→written_by，校准置信度仍高达 0.959，但结果与金标准不符。这类涉及相同关系词、不同关系类型（actor/director/writer）的题是当前小模型的主要失败模式，提示未来可加入第二条独立语义验证或显式关系对比提示。"),

    ("h1", "六、讨论与局限"),
    ("p", "本文实验支持三点讨论。第一，“可信”不等于“百分百正确”，而是错误被发现、被度量、能够选择不回答。TrustPath 在机制上保证答案来自图谱路径，令无依据实体的生成率降为零；在统计上通过校准和阈值把高置信区间的错误率压低。两者分别对应事实可追溯性与选择性预测，不能互相替代。第二，大模型的能力应被放置在合适的接口上。本文的 1.5B 小模型若被要求从零生成关系序列，容易发明 relation 名称；但让它在已执行、带方向说明的短清单中做选择时，却能贡献最大的准确率增益，这说明接口设计可以比盲目增大模型更有效。第三，经典搜索并非无用，但需诚实定位。A* 的上界展开与 GA 的适应度选择在本空间中都忠实复现了效用排序，适合作审计与备选生成；MCTS 的探索则没有带来收益。未来若把任务扩展到开放世界、关系更复杂或候选更多的大图，搜索的作用可能更明显。"),
    ("p", "本文存在以下局限。其一，MetaQA 是相对封闭、模板化的电影领域数据集，问题以“谁/什么/哪年”等事实型查询为主；结论能否推广到 WebQSP、ComplexWebQuestions 或开放域多源证据仍需检验。其二，实体链接使用了数据集提供的方括号标记或演示中的最长名称匹配，真实场景中的指代消解、同名消歧和链接错误尚未覆盖。其三，本文的“小样本”是 257 条检索记忆加 300 条校准样本，并非零样本；虽然远小于端到端训练数据，但依赖一定数量的开发标签。其四，知识图谱按标题合并同名实体导致金标准歧义，本文以 Hit@1 为主指标并辅以 F1/EM；在严格生产评价中还需要人工消歧或保留实体 ID。其五，实验只有一个 1.5B 模型、一个随机种子和固定的候选构造，虽已报告 900 题测试与三种跳跃，但统计波动和模型族差异仍待更多重复实验。最后，拒答目前只基于置信阈值，尚未检测问题本身错误前提、图谱时间过期或证据冲突；这些需要额外的事实性校验与风险控制机制。"),
    ("p", "后续工作可从四方面展开：在更大、更开放的数据集上检验混合搜索的真实收益；引入多种规模的 LLM 与独立验证器，研究置信度集成；采用 conformal prediction 或风险控制方法给出带统计保证的拒答阈值；结合人类可用性实验评估见证路径对用户信任与决策质量的影响。"),

    ("h1", "七、结论"),
    ("p", "本文围绕“知识图谱多跳问答能否同时做到答得对、说得清、可拒答”这一核心问题，提出 TrustPath-KGQA：先把问题转成知识图谱上可执行的 1–3 跳关系骨架，再用 257 条示例记忆上的字面与稠密双通道检索获得效用先验，用 A*、遗传算法和 MCTS 生成候选池，由本地 Qwen2.5-1.5B-Instruct 做只选路、不生事实的语义仲裁，最后以 300 题拟合的 12 维校准器给出后验置信度并决定是否拒答。在 MetaQA 900 道未见测试题上，系统取得 93.44% 的 Hit@1、0.8705 的宏平均集合 F1 和 100% 的路径支撑；校准把 ECE 降低 37.0%，在 82.56% 的覆盖率下使被接受答案准确率达到 98.12%。更重要的发现是：LLM 的语义重排是主要增益，检索先验是必要前提，A*/GA 主要起忠实复现排序的作用，MCTS 的探索在本域中未带来收益。可信推理不应是“更多模块”的堆叠，而应是事实来源、语义判断、搜索策略与风险校准各司其职并接受严格的消融检验。"),
    ("p", "**代码与实验材料可用性：** 本文全部源代码、固定随机种子的数据划分、示例记忆、校准器参数、结果 JSON 与绘图脚本一并整理在课程项目仓库中；运行入口、依赖环境与复现命令见仓库 README。GitHub 地址：https://github.com/lyxybyql/TrustPath-KGQA。"),

    ("h1", "参考文献"),
]

REFERENCES = [
    "ZHANG Y, DAI H, KOZAREVA Z, et al. Variational reasoning for question answering with knowledge graph[C]//Proceedings of the AAAI Conference on Artificial Intelligence. 2018: 6069-6076.",
    "SUN H, BEDRAX-WEISS T, COHEN W W. PullNet: open domain question answering with iterative retrieval on knowledge bases and text[C]//Proceedings of EMNLP-IJCNLP. 2019: 2380-2390.",
    "HE G, LAN Y, JIANG J, et al. Improving multi-hop knowledge base question answering by learning intermediate supervision signals[C]//Proceedings of the 14th ACM International Conference on Web Search and Data Mining. 2021: 553-561.",
    "YASUNAGA M, REN H, BOSSELUT A, et al. QA-GNN: reasoning with language models and knowledge graphs for question answering[C]//Proceedings of NAACL-HLT. 2021: 535-546.",
    "SUN J, XU C, TANG L, et al. Think-on-Graph: deep and responsible reasoning of large language model on knowledge graph[C]//International Conference on Learning Representations. 2024. arXiv:2307.07697.",
    "LEWIS P, PEREZ E, PIKTUS A, et al. Retrieval-augmented generation for knowledge-intensive NLP tasks[C]//Advances in Neural Information Processing Systems. 2020: 9459-9474.",
    "GUU K, LEE K, TUNG Z, et al. REALM: retrieval-augmented language model pre-training[C]//Proceedings of the 37th International Conference on Machine Learning. 2020: 3929-3938.",
    "KARPUKHIN V, OGUZ B, MIN S, et al. Dense passage retrieval for open-domain question answering[C]//Proceedings of EMNLP. 2020: 6769-6781.",
    "REIMERS N, GUREVYCH I. Sentence-BERT: sentence embeddings using Siamese BERT-networks[C]//Proceedings of EMNLP-IJCNLP. 2019: 3982-3992.",
    "WANG W, WEI F, DONG L, et al. MiniLM: deep self-attention distillation for task-agnostic compression of pre-trained transformers[C]//Advances in Neural Information Processing Systems. 2020: 5776-5788.",
    "ASAI A, WU Z, WANG Y, et al. Self-RAG: learning to retrieve, generate, and critique through self-reflection[C]//International Conference on Learning Representations. 2024.",
    "DHULIAWALA S, KOMEILI M, XU J, et al. Chain-of-verification reduces hallucination in large language models[C]//Findings of the Association for Computational Linguistics: ACL 2024. 2024: 3563-3578.",
    "GAO Y, XIONG Y, GAO X, et al. Retrieval-augmented generation for large language models: a survey[J]. arXiv preprint arXiv:2312.10997, 2023.",
    "HART P E, NILSSON N J, RAPHAEL B. A formal basis for the heuristic determination of minimum cost paths[J]. IEEE Transactions on Systems Science and Cybernetics, 1968, 4(2): 100-107.",
    "KOCSIS L, SZEPESVÁRI C. Bandit based Monte-Carlo planning[C]//Proceedings of the 17th European Conference on Machine Learning. 2006: 282-293.",
    "HOLLAND J H. Adaptation in natural and artificial systems[M]. Ann Arbor: University of Michigan Press, 1975.",
    "GUO C, PLEISS G, SUN Y, et al. On calibration of modern neural networks[C]//Proceedings of the 34th International Conference on Machine Learning. 2017: 1321-1330.",
    "GEIFMAN Y, EL-YANIV R. Selective classification for deep neural networks[C]//Advances in Neural Information Processing Systems. 2017: 4878-4887.",
    "KADAVATH S, CONERLY T, ASKELL A, et al. Language models (mostly) know what they know[J]. arXiv preprint arXiv:2207.05221, 2022.",
    "JI Z, LEE N, FRIESKE R, et al. Survey of hallucination in natural language generation[J]. ACM Computing Surveys, 2023, 55(12): 1-38.",
    "QWEN TEAM. Qwen2.5 technical report[J]. arXiv preprint arXiv:2412.15115, 2024.",
    "PAN S, LUO L, WANG Y, et al. Unifying large language models and knowledge graphs: a roadmap[J]. IEEE Transactions on Knowledge and Data Engineering, 2024, 36(7): 3580-3599.",
    "YAO S, ZHAO J, YU D, et al. ReAct: synergizing reasoning and acting in language models[C]//International Conference on Learning Representations. 2023.",
    "LIU N F, LIN K, HEWITT J, et al. Lost in the middle: how language models use long contexts[J]. Transactions of the Association for Computational Linguistics, 2024, 12: 157-173.",
]
