# 中文电商评论情感分析

## 1 引言

### 1.1 任务背景

电商评论是消费者在购买与售后环节留下的第一手文本，数量大、粒度细、时效性强。情感分析（sentiment analysis）判别文本对评价对象持正向还是负向态度，是差评预警与商家质检的基础。中文电商短评有明确形态：主线训练集字符长度中位数仅34个字符，口语化、错别字与网络用语混用，极性常由少数关键词承载。这使两条路线都可能有效——把文本当作词袋做稀疏特征工程，或把文本当作序列做表示学习——谁更强取决于任务性质，而不是模型新旧。

结论句: 情感分析既是短文本分类的典型场景，也是检验表示效率与模型容量是否匹配的试验场。

### 1.2 作业要求与口径

作业要求正、负、中性三分类。主线数据 online_shopping_10_cats 只有 0/1 标注，62774 条中无一条中评；JD_review 带 1–5 星，可按 1–2 星为负、3 星为中、4–5 星为正构造第三类。本项目的口径是三条并行：二分类主线承担全部结构比较、消融与跨域结论；正向概率派生连续极性刻度，以 35 与 65 为界给出三档描述，并声明它不构成第三类判别；JD 三分类承担中评能否被学出来的拓展实验。评价统一双报准确率与宏平均 F1（macro-F1），差异一律给绝对差值与是否落在标准误内的判断。

结论句: 三类要求以可测的二分类主线与有据可查的中评派生回应，而不是在二分类数据上编造标签。

### 1.3 主要工作

第一，建成可复现的数据管道：四份数据统一清洗、归一化去重、分层划分，跨集合重复率为零，并以 TF-IDF 加逻辑回归为强基线。

第二，在同一框架下比较字符级卷积网络、词级卷积网络与词级双向长短期记忆网络，配 3 组种子、配对显著性检验与 4 组单因素消融。

第三，用两套跨题材数据、京东三分类与阈值扫描刻画失效边界，并把主线模型封装为完全离线的本地界面。

结论句: 三项工作回答两个问题——深度学习未超过基线的证据是否成立，模型价值应当到哪里去找。

## 2 数据集与预处理

### 2.1 四份数据来源

online_shopping_10_cats 共 62774 条，字段为商品大类、标签与评论，覆盖十个品类，二分类且基本均衡（负向 30936 条、正向 31598 条），承担训练、验证与同分布测试。

JD_review 共 70000 条，字段含用户、商品、时间戳、标题、正文与 1–5 星评分，星级分布为 1 星 2795 条、2 星 2610 条、3 星 7899 条、4 星 16929 条、5 星 39173 条。按 1–2 星为负、3 星为中、4–5 星为正映射后为负 5405 条、中 7899 条、正 56102 条，中性类占 11.38%，承担三分类拓展实验。

ChnSentiCorp_htl_all 共 7766 条酒店评论，二分类，原设计为跨域集，核查后发现与训练集大面积重合（见 2.3）。waimai_10k 共 11987 条外卖评论，二分类，负正比约 2:1，是唯一与训练集几乎无重合的外部题材。

结论句: 四份数据分别覆盖同分布训练、星级到类别的映射、同题材外部来源与真正的外部题材。

### 2.2 清洗

清洗顺序固定且不可交换：去字节序标记、HTML 反转义并剥离标签、全角折叠为半角（覆盖 0xFF01–0xFF5F 与 0x3000）、删 URL、压缩空白、剔除空值与纯空白。反转义与全角折叠必须放在标签剥离之前，否则 "&quot;" 与全角尖括号会残留，早期版本正因此把 6 条脏样本带进了训练集。

空值删除量为主线 1 条、酒店 1 条、京东 1 条纯空白、外卖 0 条。模板刷评过滤用 8 条固定模板（如"此用户未填写评价""系统默认好评""默认好评"），四份数据中只有主线命中 2 条，其余为 0 条。

结论句: 清洗规则有限、顺序固定、删除量逐项记录，任何一条删除都可复算。

### 2.3 去重与划分

去重键是"去标点、转小写、去空白"后的摘要而非原文，标点差异无法绕过检查，同键只留首条。主线删除 237 条重复，京东删除 593 条；酒店与外卖的全量副本原样保留，评估时只用剔除重合后的子集。

划分按标签分层 8:1:1，种子 42，主线得到训练 50026 条、验证 6254 条、测试 6254 条，负正比分别为 49.47% 与 50.53%。划分后对三对集合两两求归一化键交集，重复条数均为 0，断言不通过即中止。

跨域核查的结果必须单独说明：酒店数据与训练集重合 5503 条，重合率 70.88%，标签一致率接近 100%，它本质是主线酒店品类的副本；剔除后只剩 2261 条（负 748、正 1513）。外卖数据只重合 22 条（0.18%），剔除内部重复后保留 11907 条（负 7944、正 3963）。

结论句: 三份划分互不重叠，两份跨域数据已剔除全部训练重合，指标不会因样本泄漏而虚高。

### 2.4 数据统计

主线训练集字符长度中位数为 34，90 分位 130，99 分位 376，最长 2876；分词后长度中位数 23，95 分位 117，99 分位 240，超过截断长度 256 的只占 0.88%，验证集与测试集为 0.66% 与 0.90%。京东测试集字符中位数 25，超长占 0.39%。酒店数据明显更长，字符中位数 84、99 分位 695，截断比例 4.64%，这直接影响 5.5 的跨域比较。

表 1 五份建模数据的规模、类别分布与长度统计（截断率按分词后长度计，阈值 256）

| 数据集 | 用途 | 行数 | 负向 | 正向 | 字符 P50 | 字符 P90 | 字符 P99 | 截断率 |
|---|---|---|---|---|---|---|---|---|
| 主线训练集 | 训练 | 50026 | 24748 | 25278 | 34 | 130 | 376 | 0.88% |
| 主线验证集 | 早停选择 | 6254 | 3094 | 3160 | 35 | 132 | 349 | 0.66% |
| 主线测试集 | 同分布测试 | 6254 | 3094 | 3160 | 34 | 134 | 372 | 0.90% |
| 外卖 heldout | 跨域测试 | 11907 | 7944 | 3963 | 17 | 50 | 126 | 0.02% |
| 酒店 heldout | 跨域测试 | 2261 | 748 | 1513 | 84 | 273 | 695 | 4.64% |

![图 1](report_assets/fig1_len_hist.png)

图 1 主线训练集字符长度分布。分布右偏且长尾，截断长度 256 只切到极右尾，长度截断不是主要瓶颈。

结论句: 短文本占绝对多数，256 的截断对主线与京东影响不到 1%，对酒店则影响近 5%。

### 2.5 关于中性类的说明

作业要求正、负、中性三分类，而主线数据只有二分类标注：62774 条原始样本的标签只有 0 与 1，没有一条被标为中评，也没有可映射到中性的有序标签。在它上面做三分类，必然要由实验者自行制造第三类，而这种制造没有数据依据。

JD_review 提供了唯一有据可查的三类来源：星级是用户给出的有序判断，把 3 星解释为中性有明确语义依据，映射规则写在预处理脚本里、可被任何人重算，得到负 5405 条、中 7899 条、正 56102 条，中性类占 11.38%。

据此方案为三条并行：二分类主线承担全部结构比较与消融；正向概率派生的连续刻度承担三档描述的交互需求；京东三分类承担中评能否被学出来的拓展实验，见 5.4。我们没有伪造第三个类，也不在主线数据上报告任何三分类指标，所有与中评相关的数字都来自京东星级映射。

结论句: 中性类没有被编造，而是被拆成两个可验证问题——概率刻度能否给出合理三档描述，真实中评能否被识别。

## 3 方法

### 3.1 文本表示

字符级把每个汉字当作符号，词表 3959，只由训练集统计，未登录率验证集 0.06%、测试集 0.08%，免分词、对错别字鲁棒，但单字信息量低。词级先用结巴分词，再以最小词频 3 建表，词表 21742，未登录率 3.36% 与 3.40%，比字符级高约 50 倍；词表中 1759 个单字词在词向量语料中不存在，只能随机初始化。两种表示共用一个训练入口，只在词表、分词与嵌入维度上分叉。

结论句: 字符级未登录率极低但语义粒度粗，词级粒度细但引入 3.4% 的未登录损失。

### 3.2 词向量

词向量用跳字模型（skip-gram，sg=1）在主线训练集单份语料上训练：维度 100、窗口 5、最小词频 3、迭代 8 轮、种子 42，验证集与测试集不参与，避免词向量层面的泄漏。共得到 19983 个词向量，覆盖词表 21740 个有效词的 91.92%，其余 1759 个按均值 0、标准差 0.1 的正态分布随机初始化并继续微调。嵌入维度由词向量文件推断为 100，字符级模型用 128 维随机嵌入；消融中的小嵌入把向量截断到前 50 维、不重新归一化。

结论句: 预训练覆盖九成以上词，缺口集中在低频单字，这决定了词级模型的上限。

### 3.3 卷积神经网络

文本卷积网络（TextCNN）的结构为：嵌入层（dropout 0.2）→ 三个并行一维卷积，核宽 3、4、5，每个核 100 通道 → 修正线性单元（ReLU）→ 时间维最大池化 → 拼接为 300 维 → dropout 0.5 → 全连接输出两类。三个核宽对应三字、四字、五字的局部搭配，最大池化使输出与长度无关。字符级版本参数量 661254，词级随机嵌入版本 2937478，词级预训练版本 2295102，差异主要来自词表规模与嵌入维度。

结论句: TextCNN 用三种核宽捕捉局部搭配，结构小、训练快，是检验表示质量的最小神经网络。

### 3.4 双向长短期记忆网络

双向长短期记忆网络（BiLSTM）的结构为：嵌入层（dropout 0.2）→ 单层双向 LSTM，隐藏维度 128，两个方向共 256 维 → 池化 → dropout 0.5 → 全连接输出两类。池化为"双向末状态拼接时间维最大池化"：前向末步与后向首步拼接成 256 维，再与整条序列在每个维度上的最大响应拼接，得到 512 维。选最大池化而非平均池化，是因为短评的情感线索常由少数关键词承载，平均会稀释强信号。总参数量 2410746，其中嵌入层占 21742×100，LSTM 占 4×128×(100+128+1)×2。

结论句: BiLSTM 以 241 万参数获得顺序信息，是主线模型，也是 5.2 的主角。

### 3.5 加性注意力

注意力为加性形式：对每个时间步输出 h_t 计算 score_t = vᵀtanh(W h_t + b)，在非填充位置上做 softmax 得权重 a_t，以加权和 Σ a_t h_t 替代最大池化作为序列表示。为使新增参数可控，投影矩阵 W 固定为单位阵，只有 v 与 b 可训练，注意力块恰好增加 2H+1=257 个参数，总参数量从 2410746 变为 2411003。

注意力权重可直接作为解释：权重高的词就是模型判得最重的词。为让解释可信，代码保留了向后兼容路径——关掉 attention 时前向输出与改造前逐位相同（最大绝对差为 0），因此注意力版本的全部差异只能来自注意力本身；填充位置权重被显式屏蔽为 0。

结论句: 257 个参数的加性注意力在几乎不增容量的前提下提供了可读的词级依据。

### 3.6 训练策略

优化器为 AdamW，学习率 0.001，权重衰减 0.0001，学习率恒定、不做衰减调度；批大小 64，最大轮数 15，早停耐心 3 轮；早停监控验证集宏平均 F1 而非损失，因为类别不平衡时宏平均 F1 更能反映少数类状态；梯度裁剪 5.0；GPU 上启用自动混合精度（AMP，fp16），CPU 上自动关闭。

损失为交叉熵，标签平滑系数 0.0，即未启用平滑：本任务标签噪声比例不高，平滑会压缩模型对高置信错例的区分度，也会让概率刻度变钝，不利于界面展示。每个 run 保存最佳轮次权重、逐轮指标、测试集逐条预测与高置信错例，全部落盘。

结论句: 训练策略以可复现、可解释、概率可用为优先，牺牲了少量潜在的正则化收益。

### 3.7 传统基线

基线为 TF-IDF 加逻辑回归。字符级视图用 1–3 元组，得 243241 维稀疏特征；词级视图用 1–2 元组，得 167316 维；正则化强度 C 在 1、2、4、8 中搜索，两视图都选中 C=4；字符级拟合 17.1 秒，词级 8.0 秒，合计 36.7 秒。

必须放这个基线的原因是它是本任务最强的对手：1–3 元组已把"不"加"好"、"太"加"差"这类搭配直接编码成特征，而 5 万条样本不足以让浅层网络从零学出同等质量的组合特征。没有它，任何神经网络指标都无法判断高低。

结论句: TF-IDF 基线不是陪衬，而是本任务的实力上限参照，5.2 的论证全部建立在它的 93.60% 之上。

## 4 实验设置

### 4.1 软硬件环境

全部实验在同一台笔记本上完成：Windows 11，Python 3.11.9，PyTorch 2.6.0+cu124，CUDA 12.4，显卡 NVIDIA GeForce RTX 4060 Laptop（8GB 显存）。训练全程在 GPU 上，单模型峰值显存远低于 8GB 上限，词级 BiLSTM 一轮约 6 秒，字符级 TextCNN 一轮约 5 秒。

### 4.2 超参数

表 6 环境与超参数

| 项目 | 取值 | 项目 | 取值 |
|---|---|---|---|
| 操作系统 | Windows 11 | 批大小 | 64 |
| Python | 3.11.9 | 初始学习率 | 0.001 |
| PyTorch | 2.6.0+cu124 | 权重衰减 | 0.0001 |
| CUDA | 12.4 | 最大轮数 | 15 |
| 显卡 | RTX 4060 Laptop 8GB | 早停耐心 | 3 |
| 优化器 | AdamW | 梯度裁剪 | 5.0 |
| 损失函数 | 交叉熵（平滑 0.0） | 最大长度 | 256 |
| 混合精度 | fp16（仅 GPU） | 随机种子 | 42、43、44 |

结论句: 环境与超参数在两个模型族、全部消融与跨域实验中保持一致，差异只来自被检验的单一因素。

### 4.3 评价指标

主指标为准确率与宏平均 F1。宏平均 F1 是各类 F1 的算术平均，F1 是精确率与召回率的调和平均；不采用加权 F1，是因为加权 F1 会被多数类主导，掩盖少数类的退化。双报的原因是二者在类别不平衡时给出不同结论：外卖负向占 66.72%、正向占 33.28%，酒店负向占 33.08%、正向占 66.92%，这两份数据上"全判多数类"的准确率就等于多数类占比（66.72% 或 66.92%），却没有任何判别能力，其宏平均 F1 只有 0.298 量级，因此跨域一律以宏平均 F1 为准。

测试集有 6254 条，在 93.46% 附近准确率的标准误约 0.31 个百分点，两个模型相差 0.14 个百分点时单看准确率无法区分，必须做配对检验：对同一批测试行做 McNemar 精确检验，并用 2000 次配对自助重采样给出差值置信区间。

结论句: 指标选择与检验方式共同决定结论强弱，单点准确率不足以支撑优劣判断。

### 4.4 实验矩阵

实验分五组。第一组主对比：两条 TF-IDF 基线与六条神经网络配置，另有三条配置各跑 42、43、44 三个种子。第二组单因素消融，以主线模型为参照，分别改动注意力、预训练、嵌入维度与最大长度。第三组跨域，主线权重与重新拟合的 TF-IDF 同时在两份外部数据上测试。第四组京东三分类，含不加权、加权与阈值扫描。第五组系统验证，含界面自检与逐条样例检查。

每组实验的产物落在固定位置：主对比与消融写 results 下的 csv，跨域与三分类写 md 与 json，系统验证写界面自检输出。所有测试集只评一次：训练只用验证集选轮次，测试集在权重冻结后统一推理，阈值扫描也在冻结权重上进行，不参与任何选择。

结论句: 五组实验各答一个独立问题，测试集在全部流程中保持只用一次的角色。

## 5 结果与分析

### 5.1 主对比

表 2 主对比（百分比，n=6254）

| 模型 | 表示 | 预训练 | dev macro-F1 | test macro-F1 | 特征/参数量 | 训练秒 |
|---|---|---|---|---|---|---|
| TF-IDF+LR | 字符 1–3 元组 | 无 | 94.34 | 93.60 | 243241 | 17.1 |
| TF-IDF+LR | 词 1–2 元组 | 无 | 93.96 | 93.59 | 167316 | 8.0 |
| TextCNN | 字符级 | 无 | 93.48 | 92.58 | 661254 | 55.7 |
| TextCNN | 词级 | 无 | 93.92 | 92.90 | 2937478 | 46.7 |
| TextCNN | 词级 | w2v | 93.92 | 93.32 | 2295102 | 49.6 |
| BiLSTM | 词级 | w2v | 93.97 | 93.46 | 2410746 | 47.6 |
| BiLSTM+Attention | 词级 | w2v | 93.92 | 93.04 | 2411003 | 62.5 |
| BiLSTM+Attention（种子 43） | 词级 | w2v | 93.81 | 93.67 | 2411003 | 154.0 |

第一个事实：最好的神经网络是词级 BiLSTM 加预训练词向量，测试宏平均 F1 为 93.46%，字符级 TF-IDF 基线为 93.60%，基线高出 0.14 个百分点。第二个事实：字符级 TextCNN 只有 92.58%，低于词级随机嵌入的 92.90% 与词级预训练的 93.32%，说明 5 万条样本下字符表示学不出足够的组合特征。第三个事实：预训练对 TextCNN 贡献 0.42 个百分点，对 BiLSTM 贡献 0.60 个百分点。

三条配置各跑三个种子后，词级 TextCNN 随机嵌入为 92.68%±0.30%，词级 TextCNN 预训练为 93.29%±0.04%，词级 BiLSTM 为 93.32%±0.12%；预训练初始化把不同种子钉得很近，随机初始化则把结果散开。注意力版本两种子为 93.04% 与 93.67%，均值 93.36%，种子间差 0.63 个百分点，大于注意力本身的变化量。

![图 2](report_assets/fig2_train_curve.png)

图 2 主线模型训练曲线。验证宏平均 F1 在第 2 轮达峰 93.97%，随后掉到 92.08%，又回升到 93.94% 与 93.70%；同一区间内训练损失从 0.2463 单调降到 0.0976，验证指标不再跟随，第 2 轮之后模型只在拟合训练集。

![图 3](report_assets/fig3_confusion.png)

图 3 主线模型测试集混淆矩阵。两类错误为 197 条与 212 条，接近对称，模型没有系统性偏向某一类。

结论句: 主对比给出没有悬念的排序——稀疏 n-gram 基线最高，预训练词级 BiLSTM 次之，字符级卷积网络最低。

### 5.2 深度学习没有超过基线

第一层是事实。字符级 TF-IDF 加逻辑回归在测试集取得 93.60% 的宏平均 F1，最好的神经网络 BiLSTM 加预训练词向量取得 93.46%，相差 0.14 个百分点。这个差值不能解读为基线更强：6254 条测试集上准确率的标准误约 0.31 个百分点，0.14 个百分点不到标准误的一半。配对检验更明确：McNemar 精确检验双侧 p 值为 0.6219，两模型在 263 条样本上判断不一致（基线对而模型错 136 条，模型对而基线错 127 条），差值 95% 置信区间为 -0.69 到 +0.38 个百分点，区间跨零。按统计口径，二者不可区分。

第二层是表示上的原因。TF-IDF 的字符 1–3 元组把 243241 个稀疏特征直接摊开，其中已包含三字以内的全部搭配，包括"不好""太差""不推荐"这类否定与程度组合。神经网络要从 50026 条训练样本里学出同等质量的组合，需要模型容量、轮数与数据量同时到位；本项目把容量压到 241 万参数、只训 2 到 5 轮，词级表示还要承受 3.36% 的未登录损失。基线把特征工程做在前面，神经网络把它交给梯度，在 5 万条这个量级上前者的信息效率更高。

第三层是任务本身的原因。电商短评的极性高度依赖关键词："质量差，用两天就坏了"的极性几乎由"差""坏"决定，字符中位数只有 34 个字符，可承载的上下文很少。这类词袋友好的任务正是线性模型的主场，稀疏 n-gram 加逻辑回归已接近该表示下的上限；神经网络擅长的长距离依赖与组合语义在这里能发挥的空间有限。

第四层是结论。0.14 个百分点、p 值为 0.6219、置信区间跨零，这三个数字说明的不是失败，而是任务性质决定的持平：在短文本、强关键词、5 万条样本三个条件下，稀疏 n-gram 基线就是当前数据的实力上限。神经网络的收益不能在同分布准确率上找，只能到别处找——词级依据（图 4）、跨域长文本桶的优势（5.5）、概率转刻度的能力（5.4、6.3）。主线仍定为 BiLSTM，理由是它在长文本与可解释性上留有扩展空间，而不是它的测试指标更高。

结论句: 深度学习在本任务上没有超过强基线的证据，差距在统计上不可区分；写清这一点比把 0.14 个百分点包装成提升更有价值。

### 5.3 消融

表 3 单因素消融（参照为主线模型，种子 42，百分比）

| 配置 | 改动 | dev macro-F1 | test macro-F1 | 相对完整模型 | 参数量 | 训练秒 |
|---|---|---|---|---|---|---|
| 完整模型 | 无（参照） | 93.97 | 93.46 | 0.00 | 2410746 | 47.6 |
| 加注意力 | 加性注意力替代最大池化 | 93.92 | 93.04 | -0.42 | 2411003 | 62.5 |
| 去预训练 | 随机初始化嵌入 | 93.28 | 92.86 | -0.60 | 3048194 | 41.1 |
| 小嵌入 | 嵌入截断到 50 维 | 93.83 | 93.03 | -0.43 | 1272446 | 58.8 |
| 短截断 | 最大长度改为 64 | 93.88 | 93.49 | +0.03 | 2410746 | 45.1 |

加注意力下降 0.42 个百分点：它把"最强单点响应"换成"全序列加权平均"，在关键词承载极性的短文本上削弱了强信号，与 3.4 的池化取舍一致。去预训练下降 0.60 个百分点，是四组中最大的一项，说明预训练先验仍有效；该行嵌入维度变为 128，是去掉词向量文件的连带后果，不是第二个变量。小嵌入下降 0.43 个百分点，参数减半仍保留大部分效果，但代价与去预训练接近，不宜作压缩手段。短截断反而高 0.03 个百分点，验证集有 14.10% 的样本超过 64 个词被截断，模型却几乎不受影响，说明长尾长度不承载判别信息，256 是为了不丢样本而非提升效果。

四组改动把测试指标限制在 -0.60 到 +0.03 个百分点之间，没有一组带来提升，与 5.2 的判断一致：模型已处在数据与表示共同决定的上限附近。

结论句: 消融的结果是没有可调出提升的旋钮，预训练是唯一损失明显的因素。

### 5.4 京东三分类与中评不可分性

京东三分类用与主线相同的 BiLSTM，但词表改为京东训练集自建（21017 词），词向量命中不足，改用 128 维随机初始化，参数量 2955907。测试集 6940 条（负 540、中 790、正 5610），不加权训练结果为准确率 84.12%、宏平均 F1 58.95%。逐类看，正向召回 95.81%、负向召回 57.78%、中性类召回只有 19.11%，中性类 F1 仅 26.15%。作为参照，"全判正向"的常数基线准确率 80.84%、宏平均 F1 29.80%，三分类模型只比常数基线高 3.28 个百分点准确率。

表 5 京东三分类结果（n=6940，百分比）

| 类别 | 精确率 | 召回率 | F1 | 支持数 |
|---|---|---|---|---|
| 负向 | 59.20 | 57.78 | 58.48 | 540 |
| 中性 | 41.37 | 19.11 | 26.15 | 790 |
| 正向 | 88.87 | 95.81 | 92.21 | 5610 |
| 整体 | — | 84.12（准确率） | 58.95（宏平均） | 6940 |
| 阈值规则 tau=0.35 | — | 83.54（准确率） | 60.34（宏平均） | 6940 |

中评不可分是结构性的：3 星评论多是"东西还行，就是有点小瑕疵"这类混合表达，同时含正负词，模型在没有中性训练信号时会把它们推向样本量最大的正向类。加权损失可部分纠正：类别权重与样本量成反比后，中性类召回从 19.11% 升到 47.47%，F1 从 26.15% 升到 35.70%，但准确率从 84.12% 跌到 75.45%，宏平均 F1 反降到 58.32%——召回是用准确率与正向召回（95.81% 降到 80.09%）换来的，三类平均没有变好。

阈值规则的写法是：p(中性) 大于 tau 时判中性，否则在负向与正向间取较大者。扫描 0.05 到 0.95 共 19 点，宏平均 F1 在 tau=0.35 达峰 60.34%，此时中性精确率 38.75%、召回率 29.87%、F1 33.74%；tau=0.50 时中性 F1 只有 13.42%。中性类自身的 F1 峰值出现在更低的阈值（0.20，39.39%），两个峰不重合，说明"整体最好"与"中评尽量被识别"是两个口径，报数必须说明用的是哪一个。

![图 5](report_assets/fig5_threshold_cn.png)

图 5 中性类阈值扫描。宏平均 F1 在 tau=0.35 达峰，中性 F1 在 tau=0.20 达峰并随阈值上升迅速塌陷，两个峰错位。

![图 6](report_assets/fig6_pr_cn.png)

图 6 中性类精确率-召回率曲线。曲线下面积 0.3356，远高于 11.38% 的随机基线，但绝对水平低。

结论句: 中评在真实三分类中不可分，加权与阈值只能移动误差分布，不能把它从多数类里分离出来。

### 5.5 跨域结果

表 4 跨域评估（百分比为宏平均 F1 口径）

| 模型 | 数据 | n | 准确率 | macro-F1 | 相对同域 |
|---|---|---|---|---|---|
| BiLSTM | 主线测试集 | 6254 | 93.46 | 93.46 | — |
| TF-IDF | 主线测试集 | 6254 | 93.60 | 93.60 | — |
| BiLSTM | 外卖 heldout | 11907 | 85.36 | 84.06 | -9.40 |
| TF-IDF | 外卖 heldout | 11907 | 85.58 | 84.18 | -9.42 |
| BiLSTM | 酒店 heldout | 2261 | 78.90 | 77.42 | -16.04 |
| TF-IDF | 酒店 heldout | 2261 | 78.33 | 76.36 | -17.24 |

外卖数据上 BiLSTM 宏平均 F1 为 84.06%、TF-IDF 为 84.18%，相差 0.12 个百分点，与同域的 0.14 个百分点同量级，换题材后两者相对位置未变；迁移造成的损失远大于模型差异，两者都下降约 9.40 个百分点。分长度看，BiLSTM 只在 100 字符以上的长文本桶占优（+2.04 个百分点），在 50–99 字符桶落后 3.04 个百分点，短文本桶基本打平，这推翻了"神经网络在稀疏特征上吃亏"的直觉假设。

酒店数据上 BiLSTM 为 77.42%、TF-IDF 为 76.36%，高 1.06 个百分点，相对同域下降 16.04 个百分点；这个领先几乎全部来自 100 字符以上的长文本桶（+4.17 个百分点），而酒店有一半样本落在长文本桶，且题材与训练集的酒店品类同源，因此 1.06 个百分点不能作为跨域优势的证据。

结论句: 跨域场景下模型差异始终小于题材迁移造成的损失，神经网络的优势只稳定出现在长文本桶，幅度在 2 到 4 个百分点之间。

### 5.6 错误分析

主线模型测试集错 409 条，按置信度最高的错例可分三类。

标签噪声。原句"快递太差 没收到都显示本人签收"被判成负向的概率只有 0.02%，标签却是正向，置信度 0.9996；"收到宝贝非常满意,和卖家描述一致"以 0.9973 的置信度判成正向，标签是负向。两条文本极性几乎没有歧义，错的是标签，模型在替标注者纠错。

抱怨式好评。原句"硬件还算平衡,屏幕不错,音效也还行,但是……"以 0.9974 的置信度判成正向，标签为负向；转折词之后的省略号承载了真实态度，模型抓住了前半句的三个褒义词。"商品包装很好,做工很好!性价比高!但是……收费不便宜"以 0.9938 的置信度判成正向，标签为负向，模型没把"但是"之后的抱怨计入整体。

反讽与语境缺失。"为什么抵制我很看好 坚决抵制蒙牛"以 0.9968 的置信度判成负向，标签为正向，句中"看好"与"抵制"并存，指向对象需要外部知识；"老子是为了京东的两分钱才发图评价的"以 0.9947 的置信度判成负向，标签为正向，这句话不含稳定情感，模型被口语标记带偏。

![图 4](report_assets/fig4a_attn_highlight.png)

图 4a 注意力高亮（域内样例）。"很差""面料""油漆味"获得最高权重，说明模型判负向时看的是情感词而非虚词。

![图 4](report_assets/fig4b_attn_highlight.png)

图 4b 注意力高亮（跨域失败样例）。模型把"设施太旧了,服务也不行"判成正向，注意力却集中在"太旧""不行""推来推去"上——看到了正确的词却给出相反结论。

结论句: 三类错误指向同一件事——模型对局部极性词高度敏感，一旦整体态度由转折、反讽或外部语境决定，它就会给出高置信度的错误答案。

## 6 系统实现

### 6.1 代码结构

项目按数据、模型、实验、应用四层组织，脚本从项目根目录运行，路径不含绝对盘符：

~~~
src/        data.py vocab.py models.py train.py predict.py tags.py
scripts/    prepare_data.py train_word2vec.py baseline_tfidf.py ablation.py
            stats_test.py cross_eval.py jd_threshold.py viz_attention.py
            collect_numbers.py
data/       raw/（只读） processed/（划分与词表）
runs/       每个配置一目录：权重、逐轮指标、测试预测、错例
results/    compare.csv ablation.csv cross_domain.md jd_threshold.md
reports/    figs/ report_assets/
weights/    sentiment_bilstm.pt（主线冻结权重）
~~~

训练入口统一为 src/train.py，模型、词表、预训练、注意力、类别权重都是命令行参数，不在代码里写死；实验脚本只读 runs 与 results 下的产物，不重复训练；主线冻结权重与某次训练权重逐字节相同，可用哈希核对。

结论句: 目录划分保证训练一次、多次复算，报告中每个数字都能追到某个文件的具体行。

### 6.2 一键启动与离线运行

系统以本地 Web 界面交付，双击启动脚本即可使用：脚本把临时目录、缓存目录与环境变量全部指向项目内的临时文件夹，不向系统盘写入内容，也不创建快捷方式或注册表项；服务只监听本机回环地址，默认端口 7860，被占用时自动顺延。启动后自动打开浏览器，关闭浏览器不停止服务，再次双击复用已有服务；若已有服务跑的是旧版本，脚本会先结束它再按当前代码重启。

整个系统不联网：权重、词表、配置都在项目内，分词器离线工作，界面不加载外部字体或脚本。机房网络不可控，离线可用意味着演示不会被网络状况打断。

结论句: 启动被压缩到一次双击，运行期不依赖网络与系统盘。

### 6.3 界面设计取舍

界面只有两个页签：单条判断与批量判断。单条页展示四层信息——一句结论（好评、中评、差评三档及配色）、一条红黄绿刻度（指针位置由正向概率换算成 0 到 100 的分数，35 与 65 为分界）、至多四个关键词胶囊、一个默认折叠的依据词高亮区。批量页接受文件或粘贴文本，输出评论内容、判断、偏向分数、关键词与依据词五列，并给出汇总句。

设计上做了三个取舍。不展示原始概率与类别编号，只展示三档结论与刻度，因为使用者关心的是"偏哪边"而非具体取值。依据词高亮默认折叠，避免首屏过载，但保留入口让想追问的人看到模型看的词。中评只在刻度上以中间区间呈现，不宣称模型能识别中评——这与 5.4 的结论一致，界面任何一处都不能暗示二分类模型具备三类判别能力。

结论句: 界面上每一处展示都对应一个可被数据支持的结论，模型做不到的事情界面不做承诺。

## 7 局限与改进

第一，同分布指标没有超过强基线。最好的神经网络为 93.46%，TF-IDF 基线为 93.60%，配对检验 p 值 0.6219，置信区间跨零。改进方向不是继续调网络，而是换任务口径：在更长文本、更多类别或跨领域迁移上比较。

第二，词级表示有 3.36% 的未登录损失，是字符级的约 50 倍，1759 个单字词没有预训练向量。可改为字符级与词级拼接，或改用子词切分，把未登录率降到字符级水平。

第三，中评不可分。中性类召回只有 19.11%，加权后升到 47.47%，代价是准确率跌到 75.45%、宏平均 F1 跌到 58.32%。在中评只占 11.38% 且语义混合的情况下，损失加权无法解决，需要序数回归或成对比较建模。

第四，方差估计不完整。主对比只有三条配置跑了 3 个种子，注意力版本只有 2 个，其余为单种子；单种子与多种子均值最多相差 0.14 个百分点（BiLSTM 单种子 93.46% 对三种子均值 93.32%），报告中所有单种子数字都应理解为一次抽样。

第五，未做预训练语言模型对比。BERT 类模型有较大概率超过 93.60%，但需额外下载数百兆权重，单轮训练时间约为 BiLSTM 的十倍以上，8GB 显存还要把序列长度压到 128、批大小降到 32；在课程周期与离线演示约束下选择不做，代价是无法回答更大模型能否突破上限。

第六，标签体系过粗。二分类把"一般"与"极差"压成同一类，5.6 中"硬件还算平衡……但是"这类混合评价的标签本身就值得商榷；二分类还丢失强度信息，而强度对差评预警恰恰重要。改进方向是引入星级或序数标签做序数回归。

结论句: 六条局限中有四条可在现有数据上直接改进，两条需要新数据或新算力，报告不为它们找借口。

## 8 结论

对照四项提交物：代码方面，数据管道、训练框架、基线与全部实验脚本可从一条命令复现，主线权重与配置已冻结；实验方面，完成 8 组主对比、4 组单因素消融、2 份跨域评估、京东三分类及其加权与阈值变体，并对主要差异做了配对检验；报告方面，全部数字来自脚本产出的结果文件并可逐行追溯；系统方面，交付完全离线的本地界面，支持单条与批量判断。

对照评分表：功能完成度上，正负二分类主线完整，中性类以京东三星映射的三分类与概率派生的三档刻度两条路径回应，没有伪造标签；技术深度上，给出深度学习未超过基线的统计证据与四层归因；工程规范上，划分断言、单次测试、权重冻结与数字追溯四项约束贯穿始终。

没有做到的事情同样明确：未做 BERT 对比，未做多种子全覆盖，中评仍不可分，字符级表示未与词级融合。

结论句: 本项目的价值不在于把指标做高，而在于把"为什么高不上去"讲清楚，并让每个数字都能被复查。

## 参考文献

1. Kim Y. Convolutional Neural Networks for Sentence Classification. EMNLP, 2014.
2. Hochreiter S, Schmidhuber J. Long Short-Term Memory. Neural Computation, 1997.
3. Bahdanau D, Cho K, Bengio Y. Neural Machine Translation by Jointly Learning to Align and Translate. ICLR, 2015.
4. Zhang X, Zhao J, LeCun Y. Character-level Convolutional Networks for Text Classification. NIPS, 2015.
5. Devlin J, Chang M W, Lee K, Toutanova K. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL, 2019.
6. Mikolov T, Sutskever I, Chen K, Corrado G, Dean J. Distributed Representations of Words and Phrases and their Compositionality. NIPS, 2013.
7. 赵妍妍, 秦兵, 刘挺. 文本情感分析. 软件学报, 2010.
8. 张紫琼, 叶强, 李一军. 互联网商品评论情感分析研究综述. 管理科学学报, 2010.

## 附录 A 数字来源表

下表由 scripts/collect_numbers.py 生成，每行的来源列指向承载该数字的文件与行号；正文全部数值均可在本表中查到。

| name | value | source | note |
|---|---|---|---|
| 10cats.raw_rows | 62774 | data/processed/stats.json:13 |  |
| 10cats.dropped_null | 1 | data/processed/stats.json:14 |  |
| 10cats.template_removed | 2 | data/processed/stats.json:26 |  |
| 10cats.dedupe_removed | 237 | data/processed/stats.json:27 |  |
| 10cats.kept_rows | 62534 | data/processed/stats.json:28 |  |
| 10cats.label0_all | 30936 | data/processed/stats.json:31 |  |
| 10cats.label1_all | 31598 | data/processed/stats.json:32 |  |
| JD.raw_rows | 70000 | data/processed/stats.json:270 |  |
| JD.dropped_blank | 1 | data/processed/stats.json:272 |  |
| JD.dedupe_removed | 593 | data/processed/stats.json:284 |  |
| JD.kept_rows | 69406 | data/processed/stats.json:286 |  |
| JD.neg_rows | 5405 | data/processed/stats.json:289 |  |
| JD.neu_rows | 7899 | data/processed/stats.json:290 |  |
| JD.pos_rows | 56102 | data/processed/stats.json:291 |  |
| JD.rating1 | 2795 | data/processed/stats.json:300 |  |
| JD.rating2 | 2610 | data/processed/stats.json:301 |  |
| JD.rating3 | 7899 | data/processed/stats.json:302 |  |
| JD.rating4 | 16929 | data/processed/stats.json:303 |  |
| JD.rating5 | 39173 | data/processed/stats.json:304 |  |
| chsenti.raw_rows | 7766 | data/processed/stats.json:142 |  |
| chsenti.rows | 7765 | data/processed/stats.json:159 |  |
| chsenti.dropped_null | 1 | data/processed/stats.json:143 |  |
| waimai.raw_rows | 11987 | data/processed/stats.json:206 |  |
| split.train | 50026 | data/processed/stats.json:40 |  |
| split.dev | 6254 | data/processed/stats.json:41 |  |
| split.test | 6254 | data/processed/stats.json:42 |  |
| train.label0 | 24748 | data/processed/stats.json:49 |  |
| train.label1 | 25278 | data/processed/stats.json:50 |  |
| overlap.train_dev | 0 | data/processed/stats.json:451 |  |
| overlap.train_test | 0 | data/processed/stats.json:455 |  |
| overlap.dev_test | 0 | data/processed/stats.json:459 |  |
| chsenti.overlap_train | 5503 | data/processed/stats.json:465 |  |
| chsenti.overlap_rate | 0.708784 | data/processed/stats.json:466 |  |
| waimai.overlap_train | 22 | data/processed/stats.json:469 |  |
| waimai.overlap_rate | 0.001844 | data/processed/stats.json:470 |  |
| waimai.heldout_rows | 11907 | data/processed/stats.json:253 |  |
| waimai.heldout_internal_dups | 57 | data/processed/stats.json:255 |  |
| chsenti.heldout_rows | 2261 | data/processed/stats.json:189 |  |
| chsenti.heldout_label0 | 748 | data/processed/stats.json:194 |  |
| chsenti.heldout_label1 | 1513 | data/processed/stats.json:195 |  |
| waimai.heldout_label0 | 7944 | data/processed/stats.json:258 |  |
| waimai.heldout_label1 | 3963 | data/processed/stats.json:259 |  |
| JD.split_train | 55526 | data/processed/stats.json:307 |  |
| JD.split_dev | 6940 | data/processed/stats.json:308 |  |
| JD.split_test | 6940 | data/processed/stats.json:309 |  |
| JD.test_neg | 540 | runs/jd_bilstm_3c/test_metrics.json:14 |  |
| JD.test_neu | 790 | runs/jd_bilstm_3c/test_metrics.json:20 |  |
| JD.test_pos | 5610 | runs/jd_bilstm_3c/test_metrics.json:26 |  |
| JD.test_neu_ratio | 0.1138 | data/processed/stats.json:355 |  |
| JD.test_pos_ratio | 0.8084 | data/processed/stats.json:389 |  |
| dev.char_p50 | 35 | data/processed/stats.json:89 |  |
| dev.char_p90 | 132 | data/processed/stats.json:90 |  |
| dev.char_p99 | 349 | data/processed/stats.json:92 |  |
| test.char_p99 | 372 | data/processed/stats.json:123 |  |
| chsenti.char_p90 | 273 | data/processed/stats.json:172 |  |
| train.char_max | 2876 | data/processed/stats.json:62 |  |
| dev.label0 | 3094 | data/processed/stats.json:80 |  |
| dev.label1 | 3160 | data/processed/stats.json:81 |  |
| waimai.trunc_token | 0.0002 | data/processed/stats.json:251 |  |
| gpu.model | 4060 | runs/word_bilstm_w2v_s42/config.json device + MODEL_CARD.md | RTX 4060 Laptop 8GB |
| cuda.version | 12.4 | MODEL_CARD.md environment table | torch 2.6.0+cu124 |
| bilstm.params_wan | 241 | derived: 2410746 / 10000, rounded | 241 wan |
| vocab.word_effective | 21740 | derived: 21742 - pad/unk | 2 special tokens |
| bilstm.pooled_dim | 512 | derived: 2 x 256 (last fwd + first bwd, max-pool over time) | concat 512 |
| train.char_p50 | 34 | data/processed/stats.json:58 |  |
| train.char_p90 | 130 | data/processed/stats.json:59 |  |
| train.char_p99 | 376 | data/processed/stats.json:61 |  |
| train.token_p50 | 23 | data/processed/stats.json:67 |  |
| train.token_p90 | 83 | data/processed/stats.json:68 |  |
| train.token_p95 | 117 | data/processed/stats.json:69 |  |
| train.token_p99 | 240 | data/processed/stats.json:70 |  |
| train.trunc_token | 0.0088 | data/processed/stats.json:74 |  |
| dev.trunc_token | 0.0066 | data/processed/stats.json:105 |  |
| test.trunc_token | 0.009 | data/processed/stats.json:136 |  |
| test.char_p50 | 34 | data/processed/stats.json:120 |  |
| test.char_p90 | 134 | data/processed/stats.json:121 |  |
| chsenti.char_p50 | 84 | data/processed/stats.json:171 |  |
| chsenti.char_p99 | 695 | data/processed/stats.json:174 |  |
| chsenti.token_trunc | 0.0464 | data/processed/stats.json:187 |  |
| waimai.char_p50 | 17 | data/processed/stats.json:235 |  |
| waimai.char_p99 | 126 | data/processed/stats.json:238 |  |
| JD.test.char_p50 | 25 | data/processed/stats.json:393 |  |
| JD.test.token_trunc | 0.0039 | data/processed/stats.json:409 |  |
| vocab.char_size | 3959 | data/processed/vocab_char.json (entry count) | len(vocab) |
| vocab.word_size | 21742 | data/processed/vocab_word.json (entry count) | len(vocab) |
| vocab.word_jd_size | 21017 | data/processed/vocab_word_jd.json (entry count) | len(vocab) |
| w2v.vectors | 19983 | data/processed/w2v_100d.txt (line count) | one line per vector |
| w2v.min_count | 3 | scripts/train_word2vec.py:39 | PARAMS |
| w2v.sg | 1 | scripts/train_word2vec.py:39 | skip-gram |
| w2v.epochs | 8 | scripts/train_word2vec.py:39 | PARAMS |
| oov.dev | 0.0336 | MODEL_CARD.md:71 |  |
| oov.test | 0.0340 | MODEL_CARD.md:71 |  |
| w2v.coverage | 0.9192 | derived: 19983 / 21740 | 21742 minus pad/unk |
| w2v.missing_single_char | 1759 | MODEL_CARD.md:24 | N(0, 0.1) init |
| tfidf.char13.test_macroF1 | 0.936 | results/baseline_tfidf.json:34 |  |
| tfidf.word12.test_macroF1 | 0.9359 | results/baseline_tfidf.json:100 |  |
| tfidf.char13.dev_macroF1 | 0.9434 | results/baseline_tfidf.md:7 |  |
| tfidf.word12.dev_macroF1 | 0.9396 | results/baseline_tfidf.md:8 |  |
| tfidf.char13.test_acc | 0.936 | results/baseline_tfidf.md:7 |  |
| tfidf.word12.test_acc | 0.9359 | results/baseline_tfidf.md:8 |  |
| tfidf.best_C | 4 | results/baseline_tfidf.json:3 |  |
| tfidf.char13.n_features | 243241 | results/baseline_tfidf.json:66 |  |
| tfidf.word12.n_features | 167316 | results/baseline_tfidf.json:132 |  |
| tfidf.char13.total_sec | 17.1 | results/baseline_tfidf.json:138 |  |
| tfidf.word12.total_sec | 8.0 | results/baseline_tfidf.json:143 |  |
| tfidf.all.total_sec | 36.7 | results/baseline_tfidf.json:145 |  |
| cnn_rand.dev_macroF1 | 0.9392 | results/compare.csv:2 |  |
| cnn_w2v.dev_macroF1 | 0.9392 | results/compare.csv:6 |  |
| attn_s42.dev_macroF1 | 0.9392 | results/compare.csv:15 |  |
| attn_s43.dev_macroF1 | 0.9381 | results/compare.csv:16 |  |
| attn_s43.params | 2411003 | results/compare.csv:16 |  |
| attn_two_seed_mean | 0.9336 | derived: (0.9304 + 0.9367) / 2 | 2 seeds |
| attn_seed_spread_pp | 0.63 | derived: 0.9367 - 0.9304 | pp, larger than the attn effect |
| char_cnn.test_macroF1 | 0.9258 | runs/textcnn_char_s42/test_metrics.json:7 |  |
| char_cnn.params | 661254 | runs/textcnn_char_s42/config.json:16 |  |
| char_cnn.train_sec | 55.7 | runs/textcnn_char_s42/config.json:19 |  |
| char_cnn.best_epoch | 5 | runs/textcnn_char_s42/config.json:17 |  |
| char_cnn.dev_macroF1 | 0.9348 | runs/textcnn_char_s42/config.json:18 |  |
| cnn_rand.test_macroF1 | 0.929 | results/compare.csv:2 |  |
| cnn_rand.params | 2937478 | results/compare.csv:2 |  |
| cnn_rand.train_sec | 46.7 | results/compare.csv:2 |  |
| cnn_w2v.test_macroF1 | 0.9332 | results/compare.csv:6 |  |
| cnn_w2v.params | 2295102 | results/compare.csv:6 |  |
| cnn_w2v.train_sec | 49.6 | results/compare.csv:6 |  |
| bilstm.test_macroF1 | 0.9346 | results/compare.csv:7 |  |
| bilstm.params | 2410746 | results/compare.csv:7 |  |
| bilstm.train_sec | 47.6 | results/compare.csv:7 |  |
| bilstm.dev_macroF1 | 0.9397 | results/compare.csv:7 |  |
| bilstm.best_epoch | 2 | results/compare.csv:7 |  |
| attn_s42.test_macroF1 | 0.9304 | results/compare.csv:15 |  |
| attn_s42.params | 2411003 | results/compare.csv:15 |  |
| attn_s42.train_sec | 62.5 | results/compare.csv:15 |  |
| attn_s43.test_macroF1 | 0.9367 | results/compare.csv:16 |  |
| attn_s43.train_sec | 154.0 | results/compare.csv:16 |  |
| attn_params_added | 257 | derived: 2411003 - 2410746 | 2H + 1 |
| seed3.cnn_rand_mean | 0.9268 | results/compare_multi.csv:2 |  |
| seed3.cnn_rand_std | 0.003 | results/compare_multi.csv:2 |  |
| seed3.cnn_w2v_mean | 0.9329 | results/compare_multi.csv:3 |  |
| seed3.cnn_w2v_std | 0.0004 | results/compare_multi.csv:3 |  |
| seed3.bilstm_mean | 0.9332 | results/compare_multi.csv:4 |  |
| seed3.bilstm_std | 0.0012 | results/compare_multi.csv:4 |  |
| mcnemar.bilstm.p | 0.621884 | results/stats_test.md:9 |  |
| mcnemar.bilstm.delta | -0.0014 | results/stats_test.md:9 |  |
| mcnemar.bilstm.ci_low | -0.0069 | results/stats_test.md:9 |  |
| mcnemar.bilstm.ci_high | 0.0038 | results/stats_test.md:9 |  |
| mcnemar.bilstm.b | 136 | results/stats_test.md:9 |  |
| main.loss_ep1 | 0.2463 | runs/word_bilstm_w2v_s42/metrics.csv:2 |  |
| main.loss_ep5 | 0.0976 | runs/word_bilstm_w2v_s42/metrics.csv:6 |  |
| main.dev_ep3 | 0.9208 | runs/word_bilstm_w2v_s42/metrics.csv:4 |  |
| main.dev_ep4 | 0.9394 | runs/word_bilstm_w2v_s42/metrics.csv:5 |  |
| main.dev_ep5 | 0.9370 | runs/word_bilstm_w2v_s42/metrics.csv:6 |  |
| mcnemar.bilstm.discordant | 263 | derived: b + c = 136 + 127 |  |
| mcnemar.bilstm.p4 | 0.6219 | results/stats_test.md rounded to 4 dp |  |
| mcnemar.bilstm.c | 127 | results/stats_test.md:9 |  |
| se.acc_pp | 0.31 | derived: sqrt(0.9346*(1-0.9346)/6254) | runs/word_bilstm_w2v_s42/test_metrics.json:5 + n 6254 |
| gap.bilstm_vs_tfidf_pp | 0.14 | derived: 0.9360 - 0.9346 | percentage points |
| abl.attn.dev | 0.9392 | results/ablation.csv:3 |  |
| abl.attn.params | 2411003 | results/ablation.csv:3 |  |
| abl.attn.train_sec | 62.5 | results/ablation.csv:3 |  |
| abl.nopretrained.dev | 0.9328 | results/ablation.csv:4 |  |
| abl.nopretrained.params | 3048194 | results/ablation.csv:4 |  |
| abl.nopretrained.train_sec | 41.1 | results/ablation.csv:4 |  |
| abl.embed50.dev | 0.9383 | results/ablation.csv:5 |  |
| abl.embed50.params | 1272446 | results/ablation.csv:5 |  |
| abl.embed50.train_sec | 58.8 | results/ablation.csv:5 |  |
| abl.len64.dev | 0.9388 | results/ablation.csv:6 |  |
| abl.len64.params | 2410746 | results/ablation.csv:6 |  |
| abl.len64.train_sec | 45.1 | results/ablation.csv:6 |  |
| abl.full | 0.9346 | results/ablation.csv:2 |  |
| abl.attn | 0.9304 | results/ablation.csv:3 |  |
| abl.attn.delta | -0.0042 | results/ablation.csv:3 |  |
| abl.nopretrained | 0.9286 | results/ablation.csv:4 |  |
| abl.nopretrained.delta | -0.006 | results/ablation.csv:4 |  |
| abl.embed50 | 0.9303 | results/ablation.csv:5 |  |
| abl.embed50.delta | -0.0043 | results/ablation.csv:5 |  |
| abl.len64 | 0.9349 | results/ablation.csv:6 |  |
| abl.len64.delta | 0.0003 | results/ablation.csv:6 |  |
| abl.len64.trunc_share | 0.1410 | results/ablation.md:18 |  |
| jd.test_acc | 0.8412 | runs/jd_bilstm_3c/test_metrics.json:6 |  |
| jd.test_macroF1 | 0.5895 | runs/jd_bilstm_3c/test_metrics.json:7 |  |
| jd.neu_recall | 0.1911 | runs/jd_bilstm_3c/test_metrics.json:18 |  |
| jd.neu_precision | 0.4137 | runs/jd_bilstm_3c/test_metrics.json:17 |  |
| jd.neu_f1 | 0.2615 | runs/jd_bilstm_3c/test_metrics.json:19 |  |
| jd.neg_recall | 0.5778 | runs/jd_bilstm_3c/test_metrics.json:12 |  |
| jd.pos_recall | 0.9581 | runs/jd_bilstm_3c/test_metrics.json:24 |  |
| jd.dev_macroF1 | 0.582 | runs/jd_bilstm_3c/test_metrics.json:5 |  |
| jd.params | 2955907 | results/compare.csv:14 |  |
| jd.train_sec | 47.6 | results/compare.csv:14 |  |
| jd.allpos_acc | 0.8084 | results/cross_domain.md:56 |  |
| jd.allpos_macroF1 | 0.298 | results/cross_domain.md:56 |  |
| thr.tau_min | 0.05 | results/jd_threshold.json:6 |  |
| thr.tau_max | 0.95 | results/jd_threshold.json:150 |  |
| thr.best_tau | 0.35 | results/jd_threshold.json:54 |  |
| thr.best_acc | 0.8354 | results/jd_threshold.md:17 |  |
| thr.best_macroF1 | 0.6034 | results/jd_threshold.md:17 |  |
| thr.best_neu_p | 0.3875 | results/jd_threshold.md:17 |  |
| thr.best_neu_r | 0.2987 | results/jd_threshold.md:17 |  |
| thr.best_neu_f1 | 0.3374 | results/jd_threshold.md:17 |  |
| thr.tau50_acc | 0.8406 | results/jd_threshold.md:20 |  |
| thr.tau50_macroF1 | 0.5450 | results/jd_threshold.md:20 |  |
| thr.tau50_neu_f1 | 0.1342 | results/jd_threshold.md:20 |  |
| thr.ap | 0.3356 | results/jd_threshold.md:37 |  |
| thr.roc_auc | 0.8039 | results/jd_threshold.md:39 |  |
| thr.n | 6940 | results/jd_threshold.md:3 |  |
| thr.argmax_acc | 0.8415 | results/jd_threshold.md:35 |  |
| thr.argmax_macroF1 | 0.5895 | results/jd_threshold.md:35 |  |
| thr.neu_f1_peak | 0.3939 | results/jd_threshold.md:14 |  |
| thr.neu_f1_peak_tau | 0.20 | results/jd_threshold.md:14 |  |
| weighted.acc | 0.7545 | runs/jd_bilstm_3c_weighted/test_metrics.json:6 |  |
| weighted.macroF1 | 0.5832 | runs/jd_bilstm_3c_weighted/test_metrics.json:7 |  |
| weighted.neu_recall | 0.4747 | runs/jd_bilstm_3c_weighted/test_metrics.json:18 |  |
| weighted.neu_f1 | 0.357 | runs/jd_bilstm_3c_weighted/test_metrics.json:19 |  |
| weighted.pos_recall | 0.8009 | runs/jd_bilstm_3c_weighted/test_metrics.json:24 |  |
| cross.bilstm_waimai | 0.8406 | results/cross_domain.md:13 |  |
| cross.tfidf_waimai | 0.8418 | results/cross_domain.md:14 |  |
| cross.delta_waimai_bilstm | -0.0940 | results/cross_domain.md:13 |  |
| cross.bilstm_chsenti | 0.7742 | results/cross_domain.md:15 |  |
| cross.tfidf_chsenti | 0.7636 | results/cross_domain.md:16 |  |
| cross.delta_chsenti_bilstm | -0.1604 | results/cross_domain.md:15 |  |
| cross.long_bucket_waimai | 0.0204 | results/cross_domain.md:60 |  |
| cross.long_bucket_chsenti | 0.0417 | results/cross_domain.md:60 |  |
| cross.acc_bilstm_waimai | 0.8536 | results/cross_domain.md:13 |  |
| cross.acc_tfidf_waimai | 0.8558 | results/cross_domain.md:14 |  |
| cross.acc_bilstm_chsenti | 0.7890 | results/cross_domain.md:15 |  |
| cross.acc_tfidf_chsenti | 0.7833 | results/cross_domain.md:16 |  |
| cross.delta_waimai_tfidf | -0.0942 | results/cross_domain.md:14 |  |
| cross.delta_chsenti_tfidf | -0.1724 | results/cross_domain.md:16 |  |
| cross.long_bucket_waimai_pp | 2.04 | derived: Table B 0.6852 - 0.6648 | >=100 bucket |
| cross.mid_bucket_waimai_pp | 3.04 | derived: Table B 0.7934 - 0.7630 | 50-99 bucket |
| cross.short_bucket_waimai_pp | 0.06 | derived: Table B 0.8472 - 0.8466 | <20 bucket |
| cross.long_bucket_chsenti_pp | 4.17 | derived: Table B 0.8204 - 0.7787 | >=100 bucket |
| cross.mid_bucket_chsenti_pp | 1.15 | derived: Table B 0.7630 - 0.7515 | 50-99 bucket |
| cross.short_bucket_chsenti_pp | 0.10 | derived: Table B 0.7333 - 0.7034 | 20-49 bucket |
| gap.pretrained_cnn_pp | 0.42 | derived: 0.9332 - 0.9290 | word CNN pre vs rand |
| gap.pretrained_bilstm_pp | 0.60 | derived: ablation delta -0.0060 | pretrained off |
| abl.attn_pp | -0.42 | derived: results/ablation.csv delta -0.0042 | attention on |
| abl.nopretrained_pp | -0.60 | derived: results/ablation.csv delta -0.0060 | no pretrained |
| abl.embed50_pp | -0.43 | derived: results/ablation.csv delta -0.0043 | embed 50 |
| abl.len64_pp | 0.03 | derived: results/ablation.csv delta +0.0003 | max_len 64 |
| ci.pp_low | -0.69 | derived: results/stats_test.md CI -0.0069 | percentage points |
| ci.pp_high | 0.38 | derived: results/stats_test.md CI +0.0038 | percentage points |
| jd.gap_allpos_pp | 3.28 | derived: 0.8412 - 0.8084 | acc vs all-pos |
| gap.cross_waimai_pp | 0.12 | derived: 0.8418 - 0.8406 | tfidf vs bilstm |
| gap.cross_chsenti_pp | 1.06 | derived: 0.7742 - 0.7636 | bilstm vs tfidf |
| main.conf_neg_to_pos | 197 | runs/word_bilstm_w2v_s42/test_metrics.json confusion[0][1] | false positive |
| main.conf_pos_to_neg | 212 | runs/word_bilstm_w2v_s42/test_metrics.json confusion[1][0] | false negative |
| main.errors | 409 | derived: 6254 - 2897 - 2948 - 197 - 212 | misclassified rows |
| sys.port | 7860 | app.py default --port | loopback only |
| main.f1_neg | 0.9341 | runs/word_bilstm_w2v_s42/test_metrics.json per_class 0 f1 |  |
| main.f1_pos | 0.9351 | runs/word_bilstm_w2v_s42/test_metrics.json per_class 1 f1 |  |
| jd.neg_f1 | 0.5848 | runs/jd_bilstm_3c/test_metrics.json per_class 0 f1 |  |
| jd.pos_f1 | 0.9221 | runs/jd_bilstm_3c/test_metrics.json per_class 2 f1 |  |
| jd.neu_prec | 0.4137 | runs/jd_bilstm_3c/test_metrics.json per_class 1 precision |  |
| jd.neg_prec | 0.592 | runs/jd_bilstm_3c/test_metrics.json per_class 0 precision |  |
| jd.pos_prec | 0.8887 | runs/jd_bilstm_3c/test_metrics.json per_class 2 precision |  |
| cfg.batch_size | 64 | runs/word_bilstm_w2v_s42/config.json:4 |  |
| cfg.lr | 0.001 | runs/word_bilstm_w2v_s42/config.json:5 |  |
| cfg.weight_decay | 0.0001 | runs/word_bilstm_w2v_s42/config.json:6 |  |
| cfg.max_len | 256 | runs/word_bilstm_w2v_s42/config.json:7 |  |
| cfg.epochs | 15 | runs/word_bilstm_w2v_s42/config.json:3 |  |
| cfg.seed | 42 | runs/word_bilstm_w2v_s42/config.json:8 |  |
| cfg.patience | 3 | runs/word_bilstm_w2v_s42/config.json:9 |  |
| cfg.amp | true | runs/word_bilstm_w2v_s42/config.json:11 |  |
| cfg.clip_norm | 5.0 | src/train.py:50 |  |
| cfg.label_smoothing | 0.0 | src/train.py:368 |  |
| model.kernels | 3,4,5 | src/models.py:25 |  |
| model.filters | 100 | src/models.py:25 |  |
| model.bilstm_hidden | 128 | src/models.py:72 |  |
| model.bilstm_layers | 1 | src/models.py:72 |  |
| model.dropout_embed | 0.2 | src/models.py:25 |  |
| model.dropout_clf | 0.5 | src/models.py:41 |  |
| oov.char_dev | 0.0006 | MODEL_CARD.md:71 |  |
| oov.char_test | 0.0008 | MODEL_CARD.md:71 |  |
| ngram.char | 1-3 | scripts/baseline_tfidf.py:5 |  |
| ngram.word | 1-2 | scripts/baseline_tfidf.py:5 |  |
| ratio.10cats_neg | 0.4947 | data/processed/stats.json:35 |  |
| ratio.10cats_pos | 0.5053 | data/processed/stats.json:36 |  |
| ratio.waimai_neg | 0.6672 | data/processed/stats.json:262 |  |
| ratio.waimai_pos | 0.3328 | data/processed/stats.json:263 |  |
| ratio.chsenti_neg | 0.3308 | data/processed/stats.json:198 |  |
| ratio.chsenti_pos | 0.6692 | data/processed/stats.json:199 |  |
| err.labelnoise_a | 0.9996 | runs/word_bilstm_w2v_s42/errors_test.csv:2 |  |
| err.labelnoise_b | 0.9973 | runs/word_bilstm_w2v_s42/errors_test.csv:11 |  |
| err.complaint_a | 0.9974 | runs/word_bilstm_w2v_s42/errors_test.csv:9 |  |
| err.complaint_b | 0.9938 | runs/word_bilstm_w2v_s42/errors_test.csv:18 |  |
| err.irony_a | 0.9968 | runs/word_bilstm_w2v_s42/errors_test.csv:12 |  |
| err.irony_b | 0.9947 | runs/word_bilstm_w2v_s42/errors_test.csv:16 |  |

[rows] 287
[missing_source] 0
[duplicate_names_dropped] 2
