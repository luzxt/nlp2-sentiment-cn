# 变更记录

只记对使用者有影响的变化：接口、产物、口径。每次训练的数字不在这里，见 `results/experiments.md`。

## v1.1 — 2026-12-09 数据与模型管理

对照公开项目常见的工程组织，补齐"产物可追溯"这一层。**模型与数据本身没有变化**：两份权重的 sha256、
三份划分的 sha256、所有测试指标与 v1.0 完全一致（`scripts/verify_artifacts.py` 已交叉校验）。

新增：

- `data/MANIFEST.json` + `scripts/build_manifest.py`：10 个随仓库发布的数据文件的 role / source / bytes / sha256，
  csv 另记行数、列名、类别计数；同时列出**未发布**的 `jd_*.csv` 及原因。
- `weights/registry.json` + `scripts/build_registry.py`：每个权重的 sha256、参数量、结构、词表、预处理口径、
  来源 run 与 best_epoch、测试指标、用途；并为每个权重写一份侧车 `weights/<stem>.config.json`。
- `results/experiments.md` + `scripts/build_index.py`：20 次训练的索引表（分组 + 指向 `runs/<run>/test_metrics.json`）。
- `scripts/verify_artifacts.py`：125 项交叉校验（清单 vs 磁盘、registry vs state_dict、侧车 vs registry、
  compare.csv vs test_metrics.json、索引 vs runs/），失败即退出码非 0。
- `scripts/run_all.py`：一条命令跑完整条流水线；`--dry-run` / `--list` / `--only` / `--skip` / `--force`。

变更：

- `src/predict.py`：复原模型时优先读权重旁的侧车 `<stem>.config.json`，其次 `runs/<name>/config.json`，
  最后才是"按 embedding 行数在 `data/processed/` 里唯一匹配词表"。行为向后兼容，旧的用法仍然可用。
- `configs/final.yaml` 里写的 `python scripts/run_all.py` 之前是悬空引用，现在这个脚本存在了。

## v1.0 — 2026-11-27 冻结主线

- 主线 `weights/sentiment_bilstm.pt`（词级 BiLSTM + word2vec，2,410,746 参数，test macro-F1 0.9346）冻结。
- 3 seed × 3 配置、四组单因素消融、McNemar + 配对 bootstrap、跨域评测、JD 三分类（含阈值与类别加权）全部跑完。
- 报告 `reports/report.md`（8 节 + 287 行数字来源表）与离线 Demo（两页签）完成。
- 打包为可在别人电脑上直接运行的仓库：附带权重、划分好的数据与词表、结果表、报告与插图；
  排除 `data/raw/`、`data/processed/jd_*.csv`、`runs/*/best.pt`。

## v0.x — 2026-11 开发过程（简记）

- TF-IDF 字符 1–3gram 基线 test macro-F1 0.9360，成为后续模型的及格线。
- 字符级 TextCNN 0.9258 → 词级 + word2vec → 词级 BiLSTM 0.9346；加性 Attention 两 seed 0.9304 / 0.9367。
- 结论定为"与基线统计上不可区分"（p = 0.62，CI 跨 0），而不是"深度学习更优"。
