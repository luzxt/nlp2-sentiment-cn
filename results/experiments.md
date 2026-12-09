# 实验索引（每次训练一行）

> 本文件由 `scripts/build_index.py` 根据 `runs/*/config.json` 与 `runs/*/test_metrics.json` 生成，请勿手改；改脚本后重跑。

一行对应 `runs/<名字>/` 一次真实训练。test 列只评一次，不参与选点；选点看 dev。

没有出现在 `results/compare.csv` 的运行（消融、JD、字符级首版）在上表里仍然列出，因为文件都在。

## 主线（word_bilstm_w2v 及其种子重复）

| 运行 | 模型 | 词表 | 预训练 | seed | best epoch | dev macro-F1 | test acc | test macro-F1 | 参数量 | 训练秒 | 详情 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| word_bilstm_w2v （旧名） | bilstm | word | yes | 42 | 2 | 0.9397 | 0.9346 | 0.9346 | 2410746 | 48.7 | [json](runs/word_bilstm_w2v/test_metrics.json) |
| word_bilstm_w2v_s42 | bilstm | word | yes | 42 | 2 | 0.9397 | 0.9346 | 0.9346 | 2410746 | 47.6 | [json](runs/word_bilstm_w2v_s42/test_metrics.json) |
| word_bilstm_w2v_s43 | bilstm | word | yes | 43 | 2 | 0.9416 | 0.9325 | 0.9325 | 2410746 | 48.0 | [json](runs/word_bilstm_w2v_s43/test_metrics.json) |
| word_bilstm_w2v_s44 | bilstm | word | yes | 44 | 3 | 0.9394 | 0.9325 | 0.9325 | 2410746 | 54.1 | [json](runs/word_bilstm_w2v_s44/test_metrics.json) |
| word_cnn_rand （旧名） | textcnn | word | no | 42 | 2 | 0.9392 | 0.9290 | 0.9290 | 2937478 | 46.7 | [json](runs/word_cnn_rand/test_metrics.json) |
| word_cnn_rand_s42 | textcnn | word | no | 42 | 2 | 0.9392 | 0.9290 | 0.9290 | 2937478 | 44.7 | [json](runs/word_cnn_rand_s42/test_metrics.json) |
| word_cnn_rand_s43 | textcnn | word | no | 43 | 2 | 0.9346 | 0.9279 | 0.9279 | 2937478 | 43.9 | [json](runs/word_cnn_rand_s43/test_metrics.json) |
| word_cnn_rand_s44 | textcnn | word | no | 44 | 1 | 0.9372 | 0.9234 | 0.9234 | 2937478 | 40.4 | [json](runs/word_cnn_rand_s44/test_metrics.json) |
| word_cnn_w2v （旧名） | textcnn | word | yes | 42 | 3 | 0.9392 | 0.9332 | 0.9332 | 2295102 | 51.5 | [json](runs/word_cnn_w2v/test_metrics.json) |
| word_cnn_w2v_s42 | textcnn | word | yes | 42 | 3 | 0.9392 | 0.9332 | 0.9332 | 2295102 | 49.6 | [json](runs/word_cnn_w2v_s42/test_metrics.json) |
| word_cnn_w2v_s43 | textcnn | word | yes | 43 | 2 | 0.9373 | 0.9324 | 0.9324 | 2295102 | 44.8 | [json](runs/word_cnn_w2v_s43/test_metrics.json) |
| word_cnn_w2v_s44 | textcnn | word | yes | 44 | 2 | 0.9372 | 0.9330 | 0.9330 | 2295102 | 45.2 | [json](runs/word_cnn_w2v_s44/test_metrics.json) |

## 加性 Attention 对照

| 运行 | 模型 | 词表 | 预训练 | seed | best epoch | dev macro-F1 | test acc | test macro-F1 | 参数量 | 训练秒 | 详情 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bilstm_attn_s42 | bilstm | word | yes | 42 | 3 | 0.9392 | 0.9304 | 0.9304 | 2411003 | 62.5 | [json](runs/bilstm_attn_s42/test_metrics.json) |
| bilstm_attn_s43 | bilstm | word | yes | 43 | 2 | 0.9381 | 0.9367 | 0.9367 | 2411003 | 154.1 | [json](runs/bilstm_attn_s43/test_metrics.json) |

## 单因素消融（相对主线）

| 运行 | 模型 | 词表 | 预训练 | seed | best epoch | dev macro-F1 | test acc | test macro-F1 | 参数量 | 训练秒 | 详情 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| abl_embed50_s42 | bilstm | word | yes | 42 | 4 | 0.9383 | 0.9303 | 0.9303 | 1272446 | 58.8 | [json](runs/abl_embed50_s42/test_metrics.json) |
| abl_len64_s42 | bilstm | word | yes | 42 | 2 | 0.9388 | 0.9349 | 0.9349 | 2410746 | 45.1 | [json](runs/abl_len64_s42/test_metrics.json) |
| abl_nopretrained_s42 | bilstm | word | no | 42 | 1 | 0.9328 | 0.9287 | 0.9286 | 3048194 | 41.1 | [json](runs/abl_nopretrained_s42/test_metrics.json) |

## JD 三分类拓展

| 运行 | 模型 | 词表 | 预训练 | seed | best epoch | dev macro-F1 | test acc | test macro-F1 | 参数量 | 训练秒 | 详情 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| jd_bilstm_3c | bilstm | vocab_word_jd.json | no | 42 | 2 | 0.5820 | 0.8412 | 0.5895 | 2955907 | 47.6 | [json](runs/jd_bilstm_3c/test_metrics.json) |
| jd_bilstm_3c_weighted | bilstm | vocab_word_jd.json | no | 42 | 2 | 0.5874 | 0.7545 | 0.5832 | 2955907 | 49.7 | [json](runs/jd_bilstm_3c_weighted/test_metrics.json) |

## 字符级 TextCNN 首版基线

| 运行 | 模型 | 词表 | 预训练 | seed | best epoch | dev macro-F1 | test acc | test macro-F1 | 参数量 | 训练秒 | 详情 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| textcnn_char_s42 | textcnn | char | no | 42 | 5 | 0.9348 | 0.9258 | 0.9258 | 661254 | 55.7 | [json](runs/textcnn_char_s42/test_metrics.json) |

> 带 `（旧名）` 的行与后来的 `_s42` 行超参、数据、结果完全一致，是早期命名遗留；报告只引用 `_s42` 那一行。

## 3 个 seed 的均值 ± 标准差

| 配置 | 模型 | dev macro-F1 | test acc | test macro-F1 | seed 数 |
| --- | --- | --- | --- | --- | --- |
| word_cnn_rand | textcnn | 0.937 ± 0.0023 | 0.9268 ± 0.003 | 0.9268 ± 0.003 | 3 |
| word_cnn_w2v | textcnn | 0.9379 ± 0.0011 | 0.9329 ± 0.0004 | 0.9329 ± 0.0004 | 3 |
| word_bilstm_w2v | bilstm | 0.9402 ± 0.0012 | 0.9332 ± 0.0012 | 0.9332 ± 0.0012 | 3 |

> 直接读 `results/compare_multi.csv`；单次种子结果见上表。

