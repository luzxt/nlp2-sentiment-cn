# 中文电商评论情感分析（NLP-2 课程项目）

主线模型是**词级 BiLSTM + word2vec 预训练词向量**，任务是在中文电商评论上判正/负情感；
仓库里同时有 TF-IDF 线性基线、字符级/词级 TextCNN、Attention 可视化、跨域评测、京东三分类（含中性类阈值与类别加权），
以及一个**完全离线**的本地 Gradio 界面（不联网、不上传数据）。

主线权重：`weights/sentiment_bilstm.pt`（2,410,746 参数），测试集 acc / macro-F1 = **0.9346**。
完整实验报告：[reports/report.md](reports/report.md)（8 节，含 287 行数字来源表）。

## 在线试用（浏览器直接打开）

**https://luzxt.github.io/nlp2-sentiment-cn/**

点开就是这个工作台，左侧六项和本机版完全一致：**数据管理 / 模型配置 / 本机完整训练 / 模型管理 / 结果评估 / 推理预测**。

- 数据管理、模型管理、结果评估三页读的是发布产物的快照（`docs/data/bundle.json`，由 `scripts/export_web_data.py` 从 `data/MANIFEST.json`、`weights/registry.json`、`results/compare.csv` 导出），数字与仓库里的一致；
- 「推理预测」是真的能算：字符级 TextCNN 的权重（2.6 MB）下载到浏览器里，单条判断、逐字归因、批量（最多 500 条）全在本地算完，不联网、不上传输入；
- 「本机完整训练」在在线版里是空的并写明了原因——没有 Python 进程就没有训练，那一页留给你在自己的电脑上跑。

两点说明：GitHub Pages 只能托管静态文件，所以在线版跑的是字符级模型（测试 0.9258），主线词级 BiLSTM + 注意力（0.9346）要在本机用 `python app.py` 打开完整工作台才能用。

## 三个结论（先说结果）

1. **深度学习没有赢过强基线，而且这是可证的**：TF-IDF 字符 1–3gram + 逻辑回归 macro-F1 0.9360，主线 BiLSTM 0.9346，差 0.14 个百分点；6254 条测试集上 McNemar 精确检验 p = 0.62、2000 次配对 bootstrap 的 95% CI 为 [−0.69, +0.38] 个百分点，跨 0 —— 两者**统计上不可区分**。
2. **提升卡在数据而不是表示**：TF-IDF 与 BiLSTM 在 95.8% 的样本上同对同错；人工抽查 20 条高置信错例，15 条是原始标签本身就错（dev 估计噪声率 0.43%）。
3. **模型的价值在别处**：注意力能指出判断依据；跨域掉点集中在 50–99 字长桶；京东中性类用阈值从 F1 0.134 提到 0.337。

## 快速开始

### 1. 只要看界面（不需要原始数据）

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py            # 打开 http://127.0.0.1:7860
python app.py --check    # 自检，末行打印 PASS 且退出码 0
```

首次 `pip install` 约 1–2 GB（torch 占大头），装完整个流程即可断网运行。
仓库已附带 `weights/`（两份约 9.6 MB 的权重）、`data/processed/`（划分好的 csv 与词表）、`reports/`（图与报告），所以**不装数据也能直接跑 Demo 和推理**。

Windows 上双击 `启动Demo.bat` 也可以启动（会用 `pythonw` 后台起服务并自动开浏览器，服务地址与日志写在 `logs/`）；双击 `关闭Demo.bat` 停止。

### 2. 复现实验

原始数据未随仓库分发（见 `data/README.md`），把老师下发的四份 csv 放到 `data/raw/` 之后：

```bash
python scripts/prepare_data.py        # 清洗/去重/分层划分 -> data/processed/split_*.csv + stats.json
python scripts/baseline_tfidf.py      # TF-IDF 基线 -> results/baseline_tfidf.{json,md}
python -m src.train --model bilstm --vocab word \
    --pretrained data/processed/w2v_100d.txt --max_len 256 --seed 42 \
    --run_name word_bilstm_w2v_s42    # 主线，约 48 秒（RTX 4060）
python scripts/cross_eval.py          # 跨域评测 -> results/cross_domain.{json,md}
python scripts/ablation.py            # 四组单因素消融 -> results/ablation.{csv,md}
python scripts/stats_test.py          # McNemar + bootstrap -> results/stats_test.{json,md}
python scripts/viz_attention.py       # 12 张注意力图 -> reports/figs/
```

上面这一串就是 `scripts/run_all.py` 的默认步骤，也可以直接 `python scripts/run_all.py` 一次跑完（产物已存在则跳过，加 `--force` 重跑）。

`data/processed/` 里的划分、词表与 `w2v_100d.txt` 已经在仓库里，**第 1 步可以跳过**，直接从基线或训练开始；
词向量重训（`scripts/train_word2vec.py`）需要额外的 `gensim`，不装也能用现成的 `w2v_100d.txt`。

## 仓库里有什么

| 内容 | 位置 | 大小 |
| --- | --- | --- |
| 冻结权重（主线 + Attention） | `weights/` | 18.4 MB |
| 划分好的数据、词表、word2vec 向量 | `data/processed/` | 31 MB |
| 每次训练的超参与指标（不含 best.pt） | `runs/*/config.json,test_metrics.json,metrics.csv` | 0.5 MB |
| 汇总结果：compare / 消融 / 跨域 / 阈值 / 统计检验 | `results/` | 0.14 MB |
| 报告与插图 | `reports/` | 0.9 MB |
| 源码（库、脚本、Demo） | `src/`、`scripts/`、`app.py` 等 | 0.2 MB |

**没有随仓库分发的内容**：`data/raw/`（原始语料，版权归各数据集）、`data/processed/jd_*.csv`（京东评论，仅课程内使用）、
`runs/*/best.pt`（中间权重，可用训练脚本重新生成）、`_pylibs/`、`_tmp/`、`logs/`。
因此 `scripts/jd_threshold.py`、`scripts/jd_weighted_compare.py` 需要自备 JD 评论数据才能重跑，它们产出的结论表已在 `results/`。

## 数据与模型管理

数据、权重、实验记录都不是"散在文件夹里"，各自有一份机器可读的清单，并且都能用一条命令重新校验：

| 清单 | 生成脚本 | 内容 | 校验 |
| --- | --- | --- | --- |
| `data/MANIFEST.json` | `scripts/build_manifest.py` | 10 个随仓库发布的数据文件的 role / source / bytes / sha256，csv 另记行数、列名、类别计数；另列**未发布**的 `jd_*.csv` 及原因 | `--check` 逐项比对字节、sha256、行数 |
| `weights/registry.json` | `scripts/build_registry.py` | 每个权重的 sha256 / 参数量 / 结构 / 词表 / 预处理口径 / 来源 run 与 best_epoch / 测试指标 / 用途；`default` 指明 Demo 默认用哪个 | `--check` 用 state_dict 复算参数量并比对 sha256 |
| `weights/<stem>.config.json` | 同上 | 权重侧车：推理所需的最小元数据（labels / max_len / embed_dim / attention / vocab 文件 / 参数量 / sha256）。`src/predict.py` 优先读它来复原模型 | 与 registry、与 `runs/<run>/test_metrics.json` 三方比对 |
| `results/experiments.md` | `scripts/build_index.py` | 20 次训练的索引：模型 / 词表 / seed / best epoch / dev 与 test 指标 / 参数量 / 耗时 / 指向 `runs/<run>/test_metrics.json` 的链接，按主线、Attention、消融、京东、字符级分组 | 断言每个 run 都出现在表里 |

这些东西合起来解决两个常见问题：**"这个权重是哪次训练出来的、用什么词表和预处理"**（registry + 侧车）和
**"这份 csv 是不是原来那份"**（MANIFEST 的 sha256）。权重换了而侧车没更新、数据被改过一个字节，
`scripts/verify_artifacts.py` 都会报出来：

```bash
python scripts/verify_artifacts.py     # 125 项检查，末行 [verify] 125 checks, 0 failed -> PASS
```

一条命令跑完整条流水线（数据 → 基线 → 主线训练 → 跨域 → 消融 → 统计检验 → 注意力图 → 三份清单 → 校验）：

```bash
python scripts/run_all.py --dry-run    # 先看会跑什么、哪些步骤会因产物已存在而跳过
python scripts/run_all.py              # 真跑；--force 重跑已有产物，--only/--skip 选步骤
```

## 目录结构

```text
app.py                 离线 Gradio Demo（两页签：试试看 / 批量判断）
ui_text.py             界面文案（中文集中在这一个文件）
ui.css                 界面样式
configs/final.yaml     冻结主线的超参记录
src/
  vocab.py             字级/词级词表，encode/tokenize
  data.py              Dataset 与 collate
  models.py            TextCNN、BiLSTM（可选加性 Attention）、预训练嵌入加载
  train.py             统一训练入口（--model/--vocab/--pretrained/--attention/--class_weight/--infer）
  predict.py           从权重自动复原结构并推理的封装（CLI + Python API）
  tags.py              方面词/关键词抽取（界面用）
scripts/
  fetch_data.py        取数（HF 镜像）
  prepare_data.py      清洗、模板刷评过滤、去重、分层划分、统计
  train_word2vec.py    在训练集上训练 100 维 word2vec
  baseline_tfidf.py    TF-IDF 线性基线 + 逐条预测导出
  cross_eval.py        跨域评测与长度分桶
  ablation.py          单因素消融表
  stats_test.py        McNemar 精确检验 + 配对 bootstrap
  summarize_seeds.py   多种子聚合
  viz_attention.py     注意力高亮图
  jd_threshold.py      中性类阈值扫描 + PR 曲线
  jd_weighted_compare.py  类别加权对照
  collect_numbers.py   报告附录 A 的数字来源表
  build_manifest.py    生成 data/MANIFEST.json（数据清单 + sha256）
  build_registry.py    生成 weights/registry.json 与每个权重的侧车 config
  build_index.py       生成 results/experiments.md（20 次训练的索引）
  verify_artifacts.py  交叉校验清单/权重/结果表/索引，一条命令 PASS/FAIL
  run_all.py           一条命令跑完整个流水线
data/MANIFEST.json     数据清单（随 data/processed/ 一起发布）
data/processed/        划分、词表、w2v 向量、stats.json
runs/                  训练元数据（config/metrics/test_metrics）
weights/               冻结权重 + registry.json + 每权重侧车 config
results/               CSV / Markdown / JSON 结果
reports/               报告正文与插图
```

## 结果速览

| 模型 | dev macro-F1 | test macro-F1 | 备注 |
| --- | --- | --- | --- |
| TF-IDF char 1–3gram + LR | – | **0.9360** | 基线，C=4 |
| TextCNN（字符级，随机嵌入） | 0.9348 | 0.9258 | 首版基线 |
| word_cnn_w2v | 0.9392 | 0.9332 | 3 seed 均值 0.9329 ± 0.0004 |
| **word_bilstm_w2v（主线）** | **0.9397** | **0.9346** | 3 seed 均值 0.9332 ± 0.0012 |
| 主线 + 加性 Attention | 0.9392 / 0.9381 | 0.9304 / 0.9367 | seed 间差 0.63pp > Attention 效应 |

消融（相对主线，单因素）：去预训练 −0.0060、嵌入降到 50 维 −0.0043、max_len 256→64 +0.0003、加 Attention −0.0042。
所有差值都在 1 个标准误（0.31pp）上下，报告里按「落在噪声内」处理，没有一条写成显著。

跨域（macro-F1，均用同一份权重）：waimai_10k 0.8406（同域 0.9346，掉 9.4pp）、ChnSentiCorp 0.7742（掉 16.0pp）；
后者原始 7765 条里有 70.87% 与训练集重合，因此**它只能算近域**，报告里已明确降级表述。

## Demo 说明

界面是一个本地工作台：左侧竖排六项，右侧是内容区。整页离线运行，推理走 CPU 也够快（单条约 27 ms）。

| 模块 | 能做什么 |
| --- | --- |
| 数据管理 | 每份数据的用途、行数、大小、指纹；划分统计（正负比例、长度分位、截断率）；上传 csv 预览前 8 行；一键重跑清单校验 |
| 模型配置 | 选网络（双向 LSTM / 双向 LSTM + 注意力 / 文本卷积）、词表、预训练、向量维度、最大长度、batch、学习率、轮数、种子；按真实 `build_model` 统计逐层参数量；可把配置存成 `configs/workbench_*.yaml` |
| 本机完整训练 | 一键起一次真训练（子进程调 `src.train`），日志每秒刷新，结束显示测试准确率 / 综合 F1 / 最佳轮次，可中途停止；产物落在 `runs/<run>/` |
| 模型管理 | 权重清单（结构、参数量、测试成绩、来源 run）；单个权重的完整元数据与指纹；一键跑 `scripts/verify_artifacts.py` |
| 结果评估 | 从 20 次训练里选一次，看测试成绩、逐类别精确率 / 召回率 / F1、混淆矩阵、逐轮曲线表，以及全文对比表 |
| 推理预测 | 下面这两个页签 |

推理预测页里有两个页签：

1. **试试看**：输入一条评论，右栏给四个层次 —— 好评/中评/差评徽章与一句话、红黄绿三色刻度条（指针位置 = 正类概率 ×100，<35 差评、35–65 中评、>65 好评）、关键词标签（最多 4 个方面词）、以及收起的「模型看的是哪几个词」高亮面板（颜色越深影响越大，权重 <0.02 不上色）。下拉框可切「看依据 / 只看结果」——没有注意力权重的权重文件只显示纯文本，不造假高亮。
2. **批量判断**：上传 csv（自动找 `text` 列）或粘贴多行，最多 2000 条，给汇总句、明细表与可下载的 csv（UTF-8-SIG，Excel 直接打开不乱码）。

所有输入都先经 `html.escape` 再进高亮 HTML，`<script>` 只会显示成文字。

自检：`python app.py --check`（8 条样例 + 批量 32 条 + 注入转义）与 `python app.py --check-ui`（抓真实页面断言 19 项，含"页面上不出现内部术语"）。

## 环境与依赖

- Python 3.11（开发与验收在 3.11.9 上完成），Windows 11 + RTX 4060 Laptop 8GB；只在 CPU 上也能跑完 Demo 与推理，训练会慢 1–2 个数量级。
- 依赖见 `requirements.txt`，版本即验收时所用版本。默认 `pip install torch==2.6.0` 装的是 CPU wheel；要 CUDA 版用：

  ```bash
  pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
  ```

- 全程不需要联网（装依赖除外）：数据、词表、权重、图都在仓库里；Demo 不上传任何输入。
- 训练脚本会检测 `torch.cuda.is_available()`，无 GPU 时自动用 CPU；显存需求 < 2 GB（不跑 BERT）。

## 可复现性

- 所有指标都能追到文件：`runs/<run>/test_metrics.json`（单次训练）、`results/*.csv|md`（汇总）、`reports/report.md` 附录 A（正文每个数字的 `文件:行号`）。
- 数据与权重都有指纹：`data/MANIFEST.json` 记每个数据文件的 sha256 与行数，`weights/registry.json` 记每个权重的 sha256、参数量与来源 run；`scripts/verify_artifacts.py` 一条命令交叉校验（125 项）。
- 数据划分固定 `seed=42` 分层；词表、词向量、权重都随仓库冻结，重跑不会漂。
- 结论句由脚本按 sign 生成（`results/ablation.md`、`results/cross_domain.md` 的结论段），避免手写叙述与数字矛盾。
- 差异判断一律用配对检验（McNemar 精确检验 + 配对 bootstrap），不用「多跑几个 seed 取均值」代替显著性。

## 已知限制

- 标签噪声：20 条高置信错例中 15 条是原始标签错，dev 噪声率约 0.43%，这构成准确率的天花板之一。
- 主线与基线统计上不可区分，不能宣称深度学习更优；同时 CI 下界是 −0.69pp，小于 0.7pp 的差距本实验检测不出。
- ChnSentiCorp 与训练集大面积重合（70.87%，同酒店题材），跨域结论只能谨慎表述。
- 京东中性类（占 11.4%）是难点：不加权时召回 0.19，加权后 0.47 但整体 acc 从 0.84 掉到 0.75；阈值 τ=0.35 时 neu F1 0.34，仍谈不上可用。
- 界面只做二分类主线与「正类概率派生的三档刻度」，**没有**三分类判别器；报告 1.2 节对此有明确声明。

## 数据与许可

代码以 MIT 许可发布；四份语料各有出处与使用限制，详见 `data/README.md`。若你要复用本仓库的数据划分，请先确认原始语料的许可。

## 引用

```text
Kim, Y. Convolutional Neural Networks for Sentence Classification. EMNLP 2014.
Hochreiter, S., Schmidhuber, J. Long Short-Term Memory. Neural Computation, 1997.
Bahdanau, D., Cho, K., Bengio, Y. Neural Machine Translation by Jointly Learning to Align and Translate. ICLR 2015.
Zhang, X., Zhao, J., LeCun, Y. Character-level Convolutional Networks for Text Classification. NeurIPS 2015.
```

报告正文的 8 条参考文献见 `reports/report.md` 末尾。

