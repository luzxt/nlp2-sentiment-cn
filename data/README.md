# data/ —— 数据卡

## 1. 仓库里带了什么

| 文件 | 内容 | 来源 |
| --- | --- | --- |
| `processed/split_train.csv` / `split_dev.csv` / `split_test.csv` | 主线二分类，8:1:1 分层（50026 / 6254 / 6254） | online_shopping_10_cats |
| `processed/cross_heldout_waimai.csv` | 跨域测试（11907 条） | waimai_10k |
| `processed/cross_heldout_chsenticorp.csv` | 近域测试（2261 条，已剔除与训练集重合的 5503 条） | ChnSentiCorp_htl_all |
| `processed/vocab_{char,word,word_jd}.json` | 三套词表（3959 / 21742 / 21017） | 由划分训练集构建 |
| `processed/w2v_100d.txt` | 100 维 word2vec（19983 个词） | 由划分训练集训练 |
| `processed/stats.json` | 清洗、去重、长度分位数、截断率、交集检查 | 脚本生成 |

原始 `data/raw/` **不随仓库分发**：四份语料的版权归各自作者，且 JD 评论明确只限课程内使用。

上面每个文件的 sha256、字节数与 csv 行数都记在 `data/MANIFEST.json`（由 `scripts/build_manifest.py` 生成，可重复生成、结果一致）；
拿到别人的副本时可以用 `python scripts/build_manifest.py --check` 或 `python scripts/verify_artifacts.py` 确认文件没被改动。
同一份清单里还列了**未随仓库发布**的 `jd_train/dev/test.csv` 及原因，避免读者以为漏了文件。

## 2. 四份语料

| 数据集 | 规模 | 标签 | 在本项目中的角色 | 出处 |
| --- | --- | --- | --- | --- |
| online_shopping_10_cats | 62,774 | 0/1（负 30,936 / 正 31,598） | 主线训练+验证+测试 | 中文情感分析常用数据集 |
| JD_review | 70,000 | 1–5 星 | 三分类拓展（1–2 星负 / 3 星中 / 4–5 星正） | 京东评论抽样，仅课程使用 |
| ChnSentiCorp_htl_all | 7,766 | 0/1 | 近域测试 | 谭松波，中科院计算所 |
| waimai_10k | 11,987 | 0/1（负 7,944 / 正 3,963） | 跨域测试（唯一真正外部题材） | 外卖平台评论（教学用） |

取数脚本：`scripts/fetch_data.py`（经 hf-mirror.com 镜像下载，`--check` 只校验本地文件）。
文件大小与 sha256 前 16 位见原始仓库的 `data/raw/SOURCES.md`。

## 3. 必须知道的三个数据事实

1. **ChnSentiCorp 不是真正的跨域集**：它的 7765 条里有 5503 条（70.87%）与训练集重合，来源是 10_cats 的「酒店」类，标签一致率 99.99%。仓库里的 `cross_heldout_chsenticorp.csv` 已剔除重合，剩下 2261 条；但题材仍然同为酒店，所以报告里只称「近域」。
2. **JD 三分类极不均衡**：负 7.79% / 中 11.38% / 正 80.83%，全判「正」就有 0.8084 的 acc，所以这一类实验一律报 macro-F1 与各类召回。
3. **标签噪声存在**：主线模型 20 条高置信错例里 15 条是原始标签错；dev 上估计噪声率约 0.43%。清洗时没有删这些样本（删了会让测试集失真），只在错误分析里点名。

## 4. 清洗口径（`scripts/prepare_data.py`）

去 BOM → HTML 反转义 → 全角转半角 → 剥 HTML 标签 → 去 URL → 压缩空白 → 丢空值/纯空白 → 过滤 8 条模板刷评 → 归一化（去标点、小写、去空白）后 sha1 去重保留首条 → 按 label 分层划分（seed=42）。
划分后断言 train/dev/test 两两重合率为 0，不为 0 直接 `SystemExit`。

## 5. 许可

各语料的许可以其原始发布方为准，本仓库只包含课程作业所需的衍生划分与统计，不再分发 JD 评论原文。