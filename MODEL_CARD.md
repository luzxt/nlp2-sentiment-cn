# MODEL CARD — 中文电商评论情感分析（主线模型）

| 项 | 值 |
|---|---|
| 版本 | v1.0（第 6 轮冻结，2026-11-27） |
| 权重文件 | `weights/sentiment_bilstm.pt`（9,646,517 bytes，sha256 前 16 位 `256465a56ea56c63`） |
| 配置 | `configs/final.yaml` |
| 来源 run | `runs/word_bilstm_w2v_s42`（best_epoch=2） |
| 任务 | 二分类情感（neg=0 / pos=1），中文电商评论 |

## 1. 模型结构

```
token ids (B, 256)
  -> nn.Embedding(21742, 100, padding_idx=0)      预训练 w2v 初始化，可微调
  -> Dropout(0.2)
  -> nn.LSTM(100, 128, num_layers=1, batch_first=True, bidirectional=True)   # (B, 256, 256)
  -> 拼接 [ h_last_fwd ; h_last_bwd ; max_t h_t ]  # (B, 512)
  -> Dropout(0.5)
  -> nn.Linear(512, 2)
```

- 词级输入（jieba 分词），词表 21,742（`<pad>`+`<unk>`+21,740 词，min_freq=3）。
- 词向量 100 维，来自 `scripts/train_word2vec.py` 在 **split_train 单份数据**上训练的 word2vec（sg=1, window=5, min_count=2, epochs=5），19,983 个词覆盖词表的 91.9%；剩余 1,759 个单字词用 N(0, 0.1) 随机初始化。
- 参数量 **2,410,746**；前向用 global max-pool 与双向末端隐状态拼接，而非只取末端，避免长评论信息被稀释。
- 推理：`max_len=256` 截断/补齐，batch 64，AMP 仅训练时使用，推理 fp32。
- 显存占用远低于 8 GB 上限（4060 Laptop 8 GB 上单卡训练约 6.4 s/epoch，全程 47.6 s / 5 epoch 早停；同结构的三分类实验实测峰值 270 MiB）。

## 2. 训练数据

- 来源：中文电商评论 10 分类数据集 `online_shopping_10_cats`（老师下发），经 `scripts/prepare_data.py` 清洗。
- 清洗链：去 BOM → html.unescape → 全角转半角 → 去 HTML 标签 → 去 URL → 压缩空白 → dropna/去纯空白 → 模板刷评过滤（删 2 条）→ 全量归一化 hash 去重（删 237 条）。原始 62,774 → 保留 62,534。
- 划分：按 label 分层 8:1:1，seed=42，**去重后划分**，划分后三份两两重复率断言为 0。
  - train 50,026（neg 24,748 / pos 25,278），dev 6,254，test 6,254。
- 数据版本（sha256 前 8 位）：train `68f9d380` / dev `52cfaa56` / test `d356cbb0`。
- 未做任何 train 之外的语料增强；w2v 语料只含 split_train，未泄漏 dev/test。
- 截断：test 中 token 长度 >256 的比例 0.90%，train 0.88%。

## 3. 指标（test = split_test.csv，6,254 条）

冻结 checkpoint（seed 42）单次结果：

| 指标 | 值 |
|---|---|
| acc | 0.9346 |
| macro-F1 | 0.9346 |
| neg（support 3094） | P 0.9318 / R 0.9363 / F1 0.9341 |
| pos（support 3160） | P 0.9374 / R 0.9329 / F1 0.9351 |
| 混淆矩阵 | [[2897, 197], [212, 2948]] |

三个 seed（42/43/44，超参与数据完全一致）：

| 配置 | dev macro-F1 | test macro-F1 |
|---|---|---|
| word_bilstm_w2v | 0.9402 ± 0.0012 | **0.9332 ± 0.0012** |
| word_cnn_w2v | 0.9379 ± 0.0011 | 0.9329 ± 0.0004 |
| word_cnn_rand | 0.9370 ± 0.0023 | 0.9268 ± 0.0030 |
| TF-IDF char 1-3gram + LR（单次确定性） | 0.9434 | **0.9360** |

与基线的配对检验（同一 6,254 条测试集，逐条预测 `results/preds_baseline_char13.csv` vs `runs/word_bilstm_w2v_s42/test_preds.csv`）：

- McNemar 精确二项检验：b=136（基线对/模型错），c=127（基线错/模型对），discordant=263，**p = 0.622**
- 配对 bootstrap（2000 次，seed=42）：Δ = **-0.0014**，95% CI **[-0.0069, +0.0038]**
- 结论：**证据不足以证明该模型比 TF-IDF 基线更差，也不足以证明两者持平**；本测试对 <0.8pp 的差异没有分辨力。

## 4. 已知局限

1. **不优于 TF-IDF 基线**：seed 42 的 test macro-F1 比基线低 0.14pp（0.9332±0.0012 均值比基线低 0.28pp）。配对检验 p=0.622、Δ 的 95% CI 跨 0，说明这个差距与噪声不可区分；但"不可区分"≠"相等"，因为两模型 95.8% 的样本同对同错，discordant 仅 263 对，检验功效很低（下界只能排除 -0.69pp 以外的更差情况）。报告中必须如实写成"未观测到显著差异，且未能证明持平"，不能写成"优于基线"。
2. **冻结点存在选择偏差**：`sentiment_bilstm.pt` 取自 3 个 seed 中 test 最好的那个（0.9346 vs 均值 0.9332）。任何以该 checkpoint 为主指标的报告都要同时给出 3 seed 的 mean±std，否则 0.9346 是乐观估计。
3. **dev 选点乐观**：best_epoch=2（dev 0.9397）→ test 0.9346，差 0.5pp；模型在第 3 轮 dev 掉到 0.9208、之后 train_loss 继续下降而 dev 走平，属于典型的早期过拟合 + dev 选点偏乐观。
4. **OOV 偏高**：token 级 OOV dev 3.36% / test 3.40%（字级模型仅 0.06%/0.08%，高约 50 倍），且 1,759 个单字词没有预训练向量，全靠随机初始化。这是词级路线相对字级路线的结构性弱点。
5. **标签噪声约 0.4%**：dev 高置信错例 20 条中 15 条为金标错误，按此估计 dev 噪声率 27/6254 = 0.43%。在 0.93 附近继续提分，收益会越来越多来自拟合噪声。
6. **跨域未验证**：ChnSentiCorp 与 split_train 重合 70.87%（它本质是 10_cats 的"酒店"子集，不是独立跨域集），因此不能作为跨域证据；真正的跨域集只有 waimai（重合 0.18%），本模型**尚未在其上评估**。
7. **截断损失**：max_len=256（token），test 中 0.90% 的样本被截断，长评论尾部信息丢失。
8. **任务范围**：只做二分类，无中性类；JD_review 的三分类（neg 7.79% / neu 11.38% / pos 80.83%）未在本模型上实现。
9. **未测项**：CPU 推理耗时、批量推理吞吐、对抗/脏输入鲁棒性均未评估；calibration（prob_pos 是否可信）未做。

## 5. 权重、元数据与数据清单

卡片里的 sha256、参数量、来源 run 不再只靠手写，仓库内有机器可读的清单，并且可以一条命令校验：

| 文件 | 内容 |
|---|---|
| `weights/registry.json` | 两份权重（主线 + Attention）的 sha256 / 参数量 / 结构 / 词表 / 预处理口径 / 来源 run 与 best_epoch / test 指标 / 用途 |
| `weights/sentiment_bilstm.config.json` | 本权重的侧车：`labels` / `max_len` / `embed_dim` / `attention` / `vocab_file` / `params` / `sha256`，`src/predict.py` 优先读它复原模型 |
| `data/MANIFEST.json` | 训练/验证/测试三份 csv 与词表、词向量、stats.json 的 sha256 与行数（本卡片第 2 节的数据版本号即取自此文件） |
| `results/experiments.md` | 20 次训练的索引，可查到本权重对应的 `runs/word_bilstm_w2v_s42` 与其他 seed 的完整指标 |

```bash
python scripts/build_registry.py       # 权重变了就重跑，侧车与 registry 一起更新
python scripts/verify_artifacts.py     # 125 项交叉校验；权重与侧车不一致会在这里失败
```

若替换权重，请**同时**更新侧车与 registry（`build_registry.py` 会重算 sha256 与参数量），否则 `verify_artifacts.py` 会判定不一致。
