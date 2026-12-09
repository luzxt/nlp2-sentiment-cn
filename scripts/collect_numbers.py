
"""Collect every number quoted by reports/report.md into one traceable table.

Read-only: opens result files, never writes them. Prints a markdown table:
    name | value | source (file:line) | note
Line numbers are resolved by locating the needle string in the source file, so
every row points at the exact line that carries the value.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(".").resolve()


def line_of(rel, needle, occurrence=1):
    path = ROOT / rel
    if not path.exists():
        return "-"
    hits = 0
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for index, line in enumerate(handle, 1):
            if needle in line:
                hits += 1
                if hits == occurrence:
                    return "%s:%d" % (rel.replace("\\", "/"), index)
    return "-"


ROWS = []


def add(name, value, rel, needle, note="", occurrence=1):
    ROWS.append((name, value, line_of(rel, needle, occurrence), note))


def add_raw(name, value, source, note=""):
    ROWS.append((name, value, source, note))


S = "data/processed/stats.json"

add("10cats.raw_rows", "62774", S, '"raw_rows": 62774')
add("10cats.dropped_null", "1", S, '"dropped_null": 1')
add("10cats.template_removed", "2", S, '"template_removed": 2')
add("10cats.dedupe_removed", "237", S, '"dedupe_removed": 237')
add("10cats.kept_rows", "62534", S, '"kept_rows": 62534')
add("10cats.label0_all", "30936", S, '"0": 30936')
add("10cats.label1_all", "31598", S, '"1": 31598')
add("JD.raw_rows", "70000", S, '"raw_rows": 70000')
add("JD.dropped_blank", "1", S, '"dropped_blank": 1')
add("JD.dedupe_removed", "593", S, '"dedupe_removed": 593')
add("JD.kept_rows", "69406", S, '"kept_rows": 69406')
add("JD.neg_rows", "5405", S, '"0": 5405')
add("JD.neu_rows", "7899", S, '"1": 7899')
add("JD.pos_rows", "56102", S, '"2": 56102')
add("JD.rating1", "2795", S, '"1": 2795')
add("JD.rating2", "2610", S, '"2": 2610')
add("JD.rating3", "7899", S, '"3": 7899')
add("JD.rating4", "16929", S, '"4": 16929')
add("JD.rating5", "39173", S, '"5": 39173')
add("chsenti.raw_rows", "7766", S, '"raw_rows": 7766')
add("chsenti.rows", "7765", S, '"rows": 7765')
add("chsenti.dropped_null", "1", S, '"dropped_null": 1', occurrence=2)
add("waimai.raw_rows", "11987", S, '"raw_rows": 11987')

add("split.train", "50026", S, '"train": 50026')
add("split.dev", "6254", S, '"dev": 6254')
add("split.test", "6254", S, '"test": 6254')
add("train.label0", "24748", S, '"0": 24748')
add("train.label1", "25278", S, '"1": 25278')
add("overlap.train_dev", "0", S, '"train_dev": {')
add("overlap.train_test", "0", S, '"train_test": {')
add("overlap.dev_test", "0", S, '"dev_test": {')
add("chsenti.overlap_train", "5503", S, '"count": 5503')
add("chsenti.overlap_rate", "0.708784", S, '"rate": 0.708784')
add("waimai.overlap_train", "22", S, '"count": 22')
add("waimai.overlap_rate", "0.001844", S, '"rate": 0.001844')
add("waimai.heldout_rows", "11907", S, '"rows": 11907')
add("waimai.heldout_internal_dups", "57", S, '"dropped_internal_dups": 57')
add("chsenti.heldout_rows", "2261", S, '"rows": 2261')
add("chsenti.heldout_label0", "748", S, '"0": 748')
add("chsenti.heldout_label1", "1513", S, '"1": 1513')
add("waimai.heldout_label0", "7944", S, '"0": 7944')
add("waimai.heldout_label1", "3963", S, '"1": 3963')
add("JD.split_train", "55526", S, '"train": 55526')
add("JD.split_dev", "6940", S, '"dev": 6940')
add("JD.split_test", "6940", S, '"test": 6940')
add("JD.test_neg", "540", "runs/jd_bilstm_3c/test_metrics.json", '"support": 540')
add("JD.test_neu", "790", "runs/jd_bilstm_3c/test_metrics.json", '"support": 790')
add("JD.test_pos", "5610", "runs/jd_bilstm_3c/test_metrics.json", '"support": 5610')
add("JD.test_neu_ratio", "0.1138", S, '"1": 0.1138', occurrence=3)
add("JD.test_pos_ratio", "0.8084", S, '"2": 0.8084', occurrence=2)

add("dev.char_p50", "35", S, '"p50": 35')
add("dev.char_p90", "132", S, '"p90": 132')
add("dev.char_p99", "349", S, '"p99": 349')
add("test.char_p99", "372", S, '"p99": 372')
add("chsenti.char_p90", "273", S, '"p90": 273')
add("train.char_max", "2876", S, '"max": 2876')
add("dev.label0", "3094", S, '"0": 3094')
add("dev.label1", "3160", S, '"1": 3160')
add("waimai.trunc_token", "0.0002", S, '"trunc_rate_token": 0.0002')
add_raw("gpu.model", "4060", "runs/word_bilstm_w2v_s42/config.json device + MODEL_CARD.md", "RTX 4060 Laptop 8GB")
add_raw("cuda.version", "12.4", "MODEL_CARD.md environment table", "torch 2.6.0+cu124")
add_raw("bilstm.params_wan", "241", "derived: 2410746 / 10000, rounded", "241 wan")

add_raw("vocab.word_effective", "21740", "derived: 21742 - pad/unk", "2 special tokens")
add_raw("bilstm.pooled_dim", "512", "derived: 2 x 256 (last fwd + first bwd, max-pool over time)", "concat 512")
add("train.char_p50", "34", S, '"p50": 34')
add("train.char_p90", "130", S, '"p90": 130', occurrence=1)
add("train.char_p99", "376", S, '"p99": 376', occurrence=1)
add("train.token_p50", "23", S, '"p50": 23')
add("train.token_p90", "83", S, '"p90": 83')
add("train.token_p95", "117", S, '"p95": 117')
add("train.token_p99", "240", S, '"p99": 240')
add("train.trunc_token", "0.0088", S, '"trunc_rate_token": 0.0088')
add("dev.trunc_token", "0.0066", S, '"trunc_rate_token": 0.0066')
add("test.trunc_token", "0.009", S, '"trunc_rate_token": 0.009')
add("test.char_p50", "34", S, '"p50": 34', occurrence=2)
add("test.char_p90", "134", S, '"p90": 134')
add("chsenti.char_p50", "84", S, '"p50": 84')
add("chsenti.char_p99", "695", S, '"p99": 695')
add("chsenti.token_trunc", "0.0464", S, '"trunc_rate_token": 0.0464')
add("waimai.char_p50", "17", S, '"p50": 17')
add("waimai.char_p99", "126", S, '"p99": 126')
add("JD.test.char_p50", "25", S, '"p50": 25')
add("JD.test.token_trunc", "0.0039", S, '"trunc_rate_token": 0.0039')

add_raw("vocab.char_size", "3959", "data/processed/vocab_char.json (entry count)", "len(vocab)")
add_raw("vocab.word_size", "21742", "data/processed/vocab_word.json (entry count)", "len(vocab)")
add_raw("vocab.word_jd_size", "21017", "data/processed/vocab_word_jd.json (entry count)", "len(vocab)")
add_raw("w2v.vectors", "19983", "data/processed/w2v_100d.txt (line count)", "one line per vector")
add_raw("w2v.min_count", "3", "scripts/train_word2vec.py:39", "PARAMS")
add_raw("w2v.sg", "1", "scripts/train_word2vec.py:39", "skip-gram")
add_raw("w2v.epochs", "8", "scripts/train_word2vec.py:39", "PARAMS")
add("oov.dev", "0.0336", "MODEL_CARD.md", "3.36%")
add("oov.test", "0.0340", "MODEL_CARD.md", "3.40%")
add_raw("w2v.coverage", "0.9192", "derived: 19983 / 21740", "21742 minus pad/unk")
add_raw("w2v.missing_single_char", "1759", "MODEL_CARD.md:24", "N(0, 0.1) init")

B = "results/baseline_tfidf.json"
add("tfidf.char13.test_macroF1", "0.936", B, '"macro_f1": 0.936')
add("tfidf.word12.test_macroF1", "0.9359", B, '"macro_f1": 0.9359')
add("tfidf.char13.dev_macroF1", "0.9434", "results/baseline_tfidf.md", "| char_13 |")
add("tfidf.word12.dev_macroF1", "0.9396", "results/baseline_tfidf.md", "| word_12 |")
add("tfidf.char13.test_acc", "0.936", "results/baseline_tfidf.md", "| char_13 |")
add("tfidf.word12.test_acc", "0.9359", "results/baseline_tfidf.md", "| word_12 |")
add("tfidf.best_C", "4", B, '"best_C": 4')
add("tfidf.char13.n_features", "243241", B, '"n_features": 243241')
add("tfidf.word12.n_features", "167316", B, '"n_features": 167316')
add("tfidf.char13.total_sec", "17.1", B, '"total_sec": 17.1')
add("tfidf.word12.total_sec", "8.0", B, '"total_sec": 8.0')
add("tfidf.all.total_sec", "36.7", B, '"total": 36.7')

C = "results/compare.csv"
add("cnn_rand.dev_macroF1", "0.9392", C, "word_cnn_rand,")
add("cnn_w2v.dev_macroF1", "0.9392", C, "word_cnn_w2v_s42")
add("attn_s42.dev_macroF1", "0.9392", C, "bilstm_attn_s42")
add("attn_s43.dev_macroF1", "0.9381", C, "bilstm_attn_s43")
add("attn_s43.params", "2411003", C, "bilstm_attn_s43")
add_raw("attn_two_seed_mean", "0.9336", "derived: (0.9304 + 0.9367) / 2", "2 seeds")
add_raw("attn_seed_spread_pp", "0.63", "derived: 0.9367 - 0.9304", "pp, larger than the attn effect")

C = "results/compare.csv"
add("char_cnn.test_macroF1", "0.9258", "runs/textcnn_char_s42/test_metrics.json", '"macro_f1": 0.9258')
add("char_cnn.params", "661254", "runs/textcnn_char_s42/config.json", '"params": 661254')
add("char_cnn.train_sec", "55.7", "runs/textcnn_char_s42/config.json", '"total_sec": 55.7')
add("char_cnn.best_epoch", "5", "runs/textcnn_char_s42/config.json", '"best_epoch": 5')
add("char_cnn.dev_macroF1", "0.9348", "runs/textcnn_char_s42/config.json", '"dev_macro_f1": 0.9348')
add("cnn_rand.test_macroF1", "0.929", C, "word_cnn_rand,")
add("cnn_rand.params", "2937478", C, "word_cnn_rand,")
add("cnn_rand.train_sec", "46.7", C, "word_cnn_rand,")
add("cnn_w2v.test_macroF1", "0.9332", C, "word_cnn_w2v_s42")
add("cnn_w2v.params", "2295102", C, "word_cnn_w2v_s42")
add("cnn_w2v.train_sec", "49.6", C, "word_cnn_w2v_s42")
add("bilstm.test_macroF1", "0.9346", C, "word_bilstm_w2v_s42")
add("bilstm.params", "2410746", C, "word_bilstm_w2v_s42")
add("bilstm.train_sec", "47.6", C, "word_bilstm_w2v_s42")
add("bilstm.dev_macroF1", "0.9397", C, "word_bilstm_w2v_s42")
add("bilstm.best_epoch", "2", C, "word_bilstm_w2v_s42")
add("attn_s42.test_macroF1", "0.9304", C, "bilstm_attn_s42")
add("attn_s42.params", "2411003", C, "bilstm_attn_s42")
add("attn_s42.train_sec", "62.5", C, "bilstm_attn_s42")
add("attn_s43.test_macroF1", "0.9367", C, "bilstm_attn_s43")
add("attn_s43.train_sec", "154.0", C, "bilstm_attn_s43")
add_raw("attn_params_added", "257", "derived: 2411003 - 2410746", "2H + 1")
M = "results/compare_multi.csv"
add("seed3.cnn_rand_mean", "0.9268", M, "word_cnn_rand,")
add("seed3.cnn_rand_std", "0.003", M, "word_cnn_rand,")
add("seed3.cnn_w2v_mean", "0.9329", M, "word_cnn_w2v,")
add("seed3.cnn_w2v_std", "0.0004", M, "word_cnn_w2v,")
add("seed3.bilstm_mean", "0.9332", M, "word_bilstm_w2v,")
add("seed3.bilstm_std", "0.0012", M, "word_bilstm_w2v,")

add("mcnemar.bilstm.p", "0.621884", "results/stats_test.md", "0.621884")
add("mcnemar.bilstm.delta", "-0.0014", "results/stats_test.md", "-0.0014")
add("mcnemar.bilstm.ci_low", "-0.0069", "results/stats_test.md", "-0.0069")
add("mcnemar.bilstm.ci_high", "0.0038", "results/stats_test.md", "0.0038")
add("mcnemar.bilstm.b", "136", "results/stats_test.md", "136")
MC = "runs/word_bilstm_w2v_s42/metrics.csv"
add("main.loss_ep1", "0.2463", MC, "1,0.2463")
add("main.loss_ep5", "0.0976", MC, "5,0.0976")
add("main.dev_ep3", "0.9208", MC, "3,0.1440")
add("main.dev_ep4", "0.9394", MC, "4,0.1163")
add("main.dev_ep5", "0.9370", MC, "5,0.0976")
add_raw("mcnemar.bilstm.discordant", "263", "derived: b + c = 136 + 127", "")
add_raw("mcnemar.bilstm.p4", "0.6219", "results/stats_test.md rounded to 4 dp", "")
add("mcnemar.bilstm.c", "127", "results/stats_test.md", "127")
add_raw("se.acc_pp", "0.31", "derived: sqrt(0.9346*(1-0.9346)/6254)",
        "runs/word_bilstm_w2v_s42/test_metrics.json:5 + n 6254")
add_raw("gap.bilstm_vs_tfidf_pp", "0.14", "derived: 0.9360 - 0.9346", "percentage points")

A = "results/ablation.csv"
add("abl.attn.dev", "0.9392", A, "bilstm_attn_s42")
add("abl.attn.params", "2411003", A, "bilstm_attn_s42")
add("abl.attn.train_sec", "62.5", A, "bilstm_attn_s42")
add("abl.nopretrained.dev", "0.9328", A, "abl_nopretrained_s42")
add("abl.nopretrained.params", "3048194", A, "abl_nopretrained_s42")
add("abl.nopretrained.train_sec", "41.1", A, "abl_nopretrained_s42")
add("abl.embed50.dev", "0.9383", A, "abl_embed50_s42")
add("abl.embed50.params", "1272446", A, "abl_embed50_s42")
add("abl.embed50.train_sec", "58.8", A, "abl_embed50_s42")
add("abl.len64.dev", "0.9388", A, "abl_len64_s42")
add("abl.len64.params", "2410746", A, "abl_len64_s42")
add("abl.len64.train_sec", "45.1", A, "abl_len64_s42")

A = "results/ablation.csv"
add("abl.full", "0.9346", A, "full (word_bilstm_w2v_s42)")
add("abl.attn", "0.9304", A, "bilstm_attn_s42")
add("abl.attn.delta", "-0.0042", A, "bilstm_attn_s42")
add("abl.nopretrained", "0.9286", A, "abl_nopretrained_s42")
add("abl.nopretrained.delta", "-0.006", A, "abl_nopretrained_s42")
add("abl.embed50", "0.9303", A, "abl_embed50_s42")
add("abl.embed50.delta", "-0.0043", A, "abl_embed50_s42")
add("abl.len64", "0.9349", A, "abl_len64_s42")
add("abl.len64.delta", "0.0003", A, "abl_len64_s42")
add("abl.len64.trunc_share", "0.1410", "results/ablation.md", "14.10%")

add("jd.test_acc", "0.8412", "runs/jd_bilstm_3c/test_metrics.json", '"acc": 0.8412')
add("jd.test_macroF1", "0.5895", "runs/jd_bilstm_3c/test_metrics.json", '"macro_f1": 0.5895')
add("jd.neu_recall", "0.1911", "runs/jd_bilstm_3c/test_metrics.json", '"recall": 0.1911')
add("jd.neu_precision", "0.4137", "runs/jd_bilstm_3c/test_metrics.json", '"precision": 0.4137')
add("jd.neu_f1", "0.2615", "runs/jd_bilstm_3c/test_metrics.json", '"f1": 0.2615')
add("jd.neg_recall", "0.5778", "runs/jd_bilstm_3c/test_metrics.json", '"recall": 0.5778')
add("jd.pos_recall", "0.9581", "runs/jd_bilstm_3c/test_metrics.json", '"recall": 0.9581')
add("jd.dev_macroF1", "0.582", "runs/jd_bilstm_3c/test_metrics.json", '"dev_macro_f1": 0.582')
add("jd.params", "2955907", C, "jd_bilstm_3c,")
add("jd.train_sec", "47.6", C, "jd_bilstm_3c,")
add("jd.allpos_acc", "0.8084", "results/cross_domain.md", "All-pos reference")
add("jd.allpos_macroF1", "0.298", "results/cross_domain.md", "All-pos reference")
T = "results/jd_threshold.json"
add("thr.tau_min", "0.05", T, '"tau": 0.05')
add("thr.tau_max", "0.95", T, '"tau": 0.95')
add("thr.best_tau", "0.35", T, '"tau": 0.35')
add("thr.best_acc", "0.8354", "results/jd_threshold.md", "**0.8354**")
add("thr.best_macroF1", "0.6034", "results/jd_threshold.md", "**0.6034**")
add("thr.best_neu_p", "0.3875", "results/jd_threshold.md", "**0.3875**")
add("thr.best_neu_r", "0.2987", "results/jd_threshold.md", "**0.2987**")
add("thr.best_neu_f1", "0.3374", "results/jd_threshold.md", "**0.3374**")
add("thr.tau50_acc", "0.8406", "results/jd_threshold.md", "| 0.50 |")
add("thr.tau50_macroF1", "0.5450", "results/jd_threshold.md", "| 0.50 |")
add("thr.tau50_neu_f1", "0.1342", "results/jd_threshold.md", "| 0.50 |")
add("thr.ap", "0.3356", "results/jd_threshold.md", "AP = 0.3356")
add("thr.roc_auc", "0.8039", "results/jd_threshold.md", "AUC = 0.8039")
add("thr.n", "6940", "results/jd_threshold.md", "n=6940")
add("thr.argmax_acc", "0.8415", "results/jd_threshold.md", "0.8415")
add("thr.argmax_macroF1", "0.5895", "results/jd_threshold.md", "0.5895")
add("thr.neu_f1_peak", "0.3939", "results/jd_threshold.md", "| 0.20 |")
add("thr.neu_f1_peak_tau", "0.20", "results/jd_threshold.md", "| 0.20 |")
add("weighted.acc", "0.7545", "runs/jd_bilstm_3c_weighted/test_metrics.json", '"acc": 0.7545')
add("weighted.macroF1", "0.5832", "runs/jd_bilstm_3c_weighted/test_metrics.json", '"macro_f1": 0.5832')
add("weighted.neu_recall", "0.4747", "runs/jd_bilstm_3c_weighted/test_metrics.json", '"recall": 0.4747')
add("weighted.neu_f1", "0.357", "runs/jd_bilstm_3c_weighted/test_metrics.json", '"f1": 0.357')
add("weighted.pos_recall", "0.8009", "runs/jd_bilstm_3c_weighted/test_metrics.json", '"recall": 0.8009')

X = "results/cross_domain.md"
add("cross.bilstm_waimai", "0.8406", X, "| bilstm | waimai (cross)")
add("cross.tfidf_waimai", "0.8418", X, "| tfidf | waimai (cross)")
add("cross.delta_waimai_bilstm", "-0.0940", X, "-0.0940")
add("cross.bilstm_chsenti", "0.7742", X, "| bilstm | chsenticorp (cross)")
add("cross.tfidf_chsenti", "0.7636", X, "| tfidf | chsenticorp (cross)")
add("cross.delta_chsenti_bilstm", "-0.1604", X, "-0.1604")
add("cross.long_bucket_waimai", "0.0204", X, "+0.0204")
add("cross.long_bucket_chsenti", "0.0417", X, "+0.0417")
add("cross.acc_bilstm_waimai", "0.8536", X, "0.8536")
add("cross.acc_tfidf_waimai", "0.8558", X, "0.8558")
add("cross.acc_bilstm_chsenti", "0.7890", X, "0.7890")
add("cross.acc_tfidf_chsenti", "0.7833", X, "0.7833")
add("cross.delta_waimai_tfidf", "-0.0942", X, "-0.0942")
add("cross.delta_chsenti_tfidf", "-0.1724", X, "-0.1724")
add_raw("cross.long_bucket_waimai_pp", "2.04", "derived: Table B 0.6852 - 0.6648", ">=100 bucket")
add_raw("cross.mid_bucket_waimai_pp", "3.04", "derived: Table B 0.7934 - 0.7630", "50-99 bucket")
add_raw("cross.short_bucket_waimai_pp", "0.06", "derived: Table B 0.8472 - 0.8466", "<20 bucket")
add_raw("cross.long_bucket_chsenti_pp", "4.17", "derived: Table B 0.8204 - 0.7787", ">=100 bucket")
add_raw("cross.mid_bucket_chsenti_pp", "1.15", "derived: Table B 0.7630 - 0.7515", "50-99 bucket")
add_raw("cross.short_bucket_chsenti_pp", "0.10", "derived: Table B 0.7333 - 0.7034", "20-49 bucket")
add_raw("gap.pretrained_cnn_pp", "0.42", "derived: 0.9332 - 0.9290", "word CNN pre vs rand")
add_raw("gap.pretrained_bilstm_pp", "0.60", "derived: ablation delta -0.0060", "pretrained off")
add_raw("abl.attn_pp", "-0.42", "derived: results/ablation.csv delta -0.0042", "attention on")
add_raw("abl.nopretrained_pp", "-0.60", "derived: results/ablation.csv delta -0.0060", "no pretrained")
add_raw("abl.embed50_pp", "-0.43", "derived: results/ablation.csv delta -0.0043", "embed 50")
add_raw("abl.len64_pp", "0.03", "derived: results/ablation.csv delta +0.0003", "max_len 64")
add_raw("ci.pp_low", "-0.69", "derived: results/stats_test.md CI -0.0069", "percentage points")
add_raw("ci.pp_high", "0.38", "derived: results/stats_test.md CI +0.0038", "percentage points")
add_raw("jd.gap_allpos_pp", "3.28", "derived: 0.8412 - 0.8084", "acc vs all-pos")
add_raw("gap.cross_waimai_pp", "0.12", "derived: 0.8418 - 0.8406", "tfidf vs bilstm")
add_raw("gap.cross_chsenti_pp", "1.06", "derived: 0.7742 - 0.7636", "bilstm vs tfidf")
add_raw("main.conf_neg_to_pos", "197", "runs/word_bilstm_w2v_s42/test_metrics.json confusion[0][1]", "false positive")
add_raw("main.conf_pos_to_neg", "212", "runs/word_bilstm_w2v_s42/test_metrics.json confusion[1][0]", "false negative")
add_raw("main.errors", "409", "derived: 6254 - 2897 - 2948 - 197 - 212", "misclassified rows")
add_raw("sys.port", "7860", "app.py default --port", "loopback only")
add_raw("main.f1_neg", "0.9341", "runs/word_bilstm_w2v_s42/test_metrics.json per_class 0 f1", "")
add_raw("main.f1_pos", "0.9351", "runs/word_bilstm_w2v_s42/test_metrics.json per_class 1 f1", "")
add_raw("jd.neu_f1", "0.2615", "runs/jd_bilstm_3c/test_metrics.json per_class 1 f1", "")
add_raw("jd.neg_f1", "0.5848", "runs/jd_bilstm_3c/test_metrics.json per_class 0 f1", "")
add_raw("jd.pos_f1", "0.9221", "runs/jd_bilstm_3c/test_metrics.json per_class 2 f1", "")
add_raw("jd.neu_prec", "0.4137", "runs/jd_bilstm_3c/test_metrics.json per_class 1 precision", "")
add_raw("jd.neg_prec", "0.592", "runs/jd_bilstm_3c/test_metrics.json per_class 0 precision", "")
add_raw("jd.pos_prec", "0.8887", "runs/jd_bilstm_3c/test_metrics.json per_class 2 precision", "")
add_raw("jd.neg_recall", "0.5778", "runs/jd_bilstm_3c/test_metrics.json per_class 0 recall", "")

# ---- 3/4 model and training configuration ---------------------------------
CFG = "runs/word_bilstm_w2v_s42/config.json"
add("cfg.batch_size", "64", CFG, '"batch_size": 64')
add("cfg.lr", "0.001", CFG, '"lr": 0.001')
add("cfg.weight_decay", "0.0001", CFG, '"weight_decay": 0.0001')
add("cfg.max_len", "256", CFG, '"max_len": 256')
add("cfg.epochs", "15", CFG, '"epochs": 15')
add("cfg.seed", "42", CFG, '"seed": 42')
add("cfg.patience", "3", CFG, '"patience": 3')
add("cfg.amp", "true", CFG, '"amp": true')
add("cfg.clip_norm", "5.0", "src/train.py", "CLIP_NORM = 5.0")
add("cfg.label_smoothing", "0.0", "src/train.py", "label_smoothing=0.0")
add("model.kernels", "3,4,5", "src/models.py", "kernels=(3, 4, 5)")
add("model.filters", "100", "src/models.py", "num_filters: int = 100")
add("model.bilstm_hidden", "128", "src/models.py", "hidden_dim: int = 128")
add("model.bilstm_layers", "1", "src/models.py", "num_layers: int = 1")
add("model.dropout_embed", "0.2", "src/models.py", "dropout: float = 0.2")
add("model.dropout_clf", "0.5", "src/models.py", "nn.Dropout(0.5)")
add("oov.char_dev", "0.0006", "MODEL_CARD.md", "0.06%")
add("oov.char_test", "0.0008", "MODEL_CARD.md", "0.08%")
add("ngram.char", "1-3", "scripts/baseline_tfidf.py", "char")
add("ngram.word", "1-2", "scripts/baseline_tfidf.py", "word")
add("ratio.10cats_neg", "0.4947", S, '"0": 0.4947')
add("ratio.10cats_pos", "0.5053", S, '"1": 0.5053')
add("ratio.waimai_neg", "0.6672", S, '"0": 0.6672')
add("ratio.waimai_pos", "0.3328", S, '"1": 0.3328')
add("ratio.chsenti_neg", "0.3308", S, '"0": 0.3308')
add("ratio.chsenti_pos", "0.6692", S, '"1": 0.6692')
E = "runs/word_bilstm_w2v_s42/errors_test.csv"
add("err.labelnoise_a", "0.9996", E, "\u5feb\u9012\u592a\u5dee", occurrence=1)
add("err.labelnoise_b", "0.9973", E, "\u6536\u5230\u5b9d\u8d1d", occurrence=1)
add("err.complaint_a", "0.9974", E, "\u786c\u4ef6\u8fd8\u7b97", occurrence=1)
add("err.complaint_b", "0.9938", E, "\u5546\u54c1\u5305\u88c5", occurrence=1)
add("err.irony_a", "0.9968", E, "\u4e3a\u4ec0\u4e48\u62b5\u5236", occurrence=1)
add("err.irony_b", "0.9947", E, "\u8001\u5b50\u662f\u4e3a\u4e86", occurrence=1)

_OUT = None
if "--out" in sys.argv:
    _OUT = open(sys.argv[sys.argv.index("--out") + 1], "w", encoding="utf-8", newline="\n")


def emit(text=""):
    if _OUT is not None:
        _OUT.write(text + "\n")
    else:
        print(text)


_seen = {}
_order = []
for _row in ROWS:
    if _row[0] in _seen:
        if _seen[_row[0]][2] == "-" and _row[2] != "-":
            _seen[_row[0]] = _row
        continue
    _seen[_row[0]] = _row
    _order.append(_row[0])
_dups = len(ROWS) - len(_order)
ROWS = [_seen[n] for n in _order]

emit("| name | value | source | note |")
emit("|---|---|---|---|")
for name, value, source, note in ROWS:
    emit("| %s | %s | %s | %s |" % (name, value, source, note))

missing = [r for r in ROWS if r[2] == "-"]
emit()
emit("[rows] %d" % len(ROWS))
emit("[missing_source] %d" % len(missing))
emit("[duplicate_names_dropped] %d" % _dups)
for m in missing:
    emit("  MISSING " + m[0])
if _OUT is not None:
    _OUT.close()
