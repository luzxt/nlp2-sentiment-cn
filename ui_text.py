"""All user-visible copy for the sentiment demo (UTF-8, no BOM).

Only strings and tiny HTML helpers live here; app.py keeps the logic and stays
pure ASCII.  Nothing in this module may contain the words the UI contract bans
(neg / pos / neu / token / alpha / macro-f1 / acc / sha256 / logits / softmax /
attention / embedding / checkpoint / epoch / absa / polarity / prob).

Round 12: the third tab (JD three-class) is gone.  The result card is now a
badge plus one sentence, a red-yellow-green scale, keyword tags, and the
evidence highlight folded into an accordion.
"""

TITLE = "这条评论是好评还是差评？"
SUBTITLE = "输入一句话，模型会在 0.03 秒内给出判断，并标出它依据的是哪几个词。"

TAB_TRY = "试试看"
TAB_BATCH = "批量判断"

LABEL_GOOD = "好评"
LABEL_BAD = "差评"
LABEL_MID = "中评"

SECTION_INPUT = "输入一条评论"
PLACEHOLDER = "例如：包装很严实，物流也快，就是容量比想象中小一点"
BTN_JUDGE = "判断"
BTN_LOADING = "判断中…"
BTN_CLEAR = "清空"
HINT_CTRL = "按 Ctrl+Enter 也能判断"
SEC_EXAMPLES = "没有想法？点一个试试"
CHIPS = ["很喜欢", "东西不错但物流太慢", "质量差，用两天就坏", "还行吧，一般般"]

MODEL_EVIDENCE = "看依据（推荐）"
MODEL_PLAIN = "只看结果"

EMPTY_RESULT_TEXT = "结果会显示在这里"
EMPTY_RESULT_SUB = "点“判断”后会显示一条红黄绿刻度，指针越靠右越像好评"
EMPTY_EVIDENCE = "判断之后，这里会显示模型看重的几个词"
EMPTY_HINT = "先输入一句话吧"
TRUNC_NOTE = "已截断到前 500 字"
LOADING_TEXT = "正在判断…"

SAY_TMPL = "这条评论更像{label}"
SAY_MID = "这条评论两边都像，模型拿不准"
BIAS_CAP = "模型的偏向"
BIAS_TMPL = "偏{label} {pct}%"

TAGS_TITLE = "这条评论提到"
TAGS_EMPTY = "没认出明显的方面词"
TAGS_NOTE = "标签是从评论里挑出的词，不是逐方面打分"

EVID_ACCORDION = "模型看的是哪几个词"
EVIDENCE_CAP = "模型主要看这几个词："
EVIDENCE_NOTE = "颜色越深，说明这个词对判断的影响越大"

BATCH_TITLE = "把一批评论一起判断"
UPLOAD_LABEL = "上传 CSV"
UPLOAD_HINT = "把 CSV 拖到这里，或点击选择文件（需要一列名为 text）"
OR_TEXT = "或者"
PASTE_LABEL = "粘贴评论，每行一条"
PASTE_PLACEHOLDER = "每行粘贴一条评论，例如：\n质量很好，物流很快\n用两天就坏了，再也不买"
BTN_BATCH = "开始判断"
BATCH_EMPTY = "上传文件或粘贴几条评论，结果会显示在这里"
BATCH_LOADING = "正在判断…"
H_COMMENT = "评论内容"
H_LABEL = "判断"
H_BIAS = "偏向"
H_TAGS = "关键词"
H_WORDS = "依据词"
DOWNLOAD = "下载结果（CSV）"
NO_TEXT_COL = "CSV 里没有名为 text 的列，已改用第一列。"
BATCH_LIMIT = "一次最多 2,000 条。"
BATCH_DONE = "已判断 {n} 条。"
BATCH_READ_FAIL = "文件读不出来，换一个 CSV 试试。"
BATCH_NONE = "没有读到内容：请上传 CSV 或粘贴几行评论。"
WORDS_NONE = "—"
WORD_SEP = "、"

ABOUT_SUMMARY = "关于这个 Demo"
ABOUT_1 = "模型学的是 5 万条电商评论，好评差评各一半，它只学了两类"
ABOUT_2 = "红黄绿条上的位置，是它对“这是好评”的把握；落在黄区说明两边都像、它拿不准"
ABOUT_3 = "关键词是从评论里认出来的方面词（物流、质量、包装这类），不是逐方面打分"

GONE_MARKERS = ["AP=0", "tau", "prevalence", "三分类", "中评为什么难判"]

BANNED_WORDS = [
    "neg", "pos", "neu", "token", "alpha", "macro-f1", "acc", "sha256",
    "logits", "softmax", "attention", "embedding", "checkpoint", "epoch",
    "absa", "polarity", "prob",
]

CLS = {LABEL_GOOD: "good", LABEL_BAD: "bad", LABEL_MID: "mid"}


def esc(text):
    import html
    return html.escape(str(text), quote=True)


def header_html():
    return '<div class="hero"><h1>' + esc(TITLE) + "</h1><p>" + esc(SUBTITLE) + "</p></div>"


def section_html(text):
    return '<div class="sec">' + esc(text) + "</div>"


def hint_html(text):
    return '<div class="hint">' + esc(text) + "</div>"


def or_html():
    return '<div class="hint" style="text-align:center;margin:14px 0;">' + esc(OR_TEXT) + "</div>"


def about_html():
    return (
        '<div class="about-fab"><details><summary>'
        + esc(ABOUT_SUMMARY)
        + '</summary><div class="about-panel">'
        + "<p>" + esc(ABOUT_1) + "</p>"
        + "<p>" + esc(ABOUT_2) + "</p>"
        + "<p>" + esc(ABOUT_3) + "</p>"
        + "</div></details></div>"
    )


def empty_result():
    return (
        '<div class="res empty"><div class="empty-inner">'
        '<svg width="40" height="40" viewBox="0 0 24 24" fill="none" '
        'stroke="#D6D3D1" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="3" y="5" width="18" height="14" rx="2"></rect>'
        '<path d="M7 10h10M7 14h6"></path></svg>'
        '<div class="empty-title">' + esc(EMPTY_RESULT_TEXT) + "</div>"
        '<div class="empty-sub">' + esc(EMPTY_RESULT_SUB) + "</div></div></div>"
    )


def empty_evidence():
    return '<div class="ev-note">' + esc(EMPTY_EVIDENCE) + "</div>"


def empty_hint_result():
    return '<div class="res"><div class="skel">' + esc(EMPTY_HINT) + "</div></div>"


def loading_result():
    return '<div class="res"><div class="skel">' + esc(LOADING_TEXT) + "</div></div>"


def banner(text):
    return '<div class="hint" style="margin:8px 0 0;color:#B91C1C;">' + esc(text) + "</div>"


def trunc_note_html():
    return '<div class="hint" style="margin:6px 0 0;">' + esc(TRUNC_NOTE) + "</div>"


def bias_text(label, pct):
    return BIAS_TMPL.format(label=label, pct=pct)


def result_html(label, pct, tags):
    cls = CLS.get(label, "mid")
    pct = int(pct)
    if pct < 0:
        pct = 0
    if pct > 100:
        pct = 100
    if label == LABEL_MID:
        say = SAY_MID
    else:
        say = SAY_TMPL.format(label=esc(label))
    pills = "".join('<span class="tag">' + esc(t) + "</span>" for t in (tags or []))
    if not pills:
        pills = '<span class="tag-none">' + esc(TAGS_EMPTY) + "</span>"
    return (
        '<div class="res">'
        + '<div class="verdict"><span class="badge '
        + cls
        + '">'
        + esc(label)
        + '</span><span class="verdict-say">'
        + say
        + "</span></div>"
        + '<div class="bias"><div class="bias-head"><span class="bias-cap">'
        + esc(BIAS_CAP)
        + '</span><span class="bias-val '
        + cls
        + '">'
        + esc(bias_text(label, pct))
        + "</span></div>"
        + '<div class="bias-track"><div class="bias-pin" style="left:calc('
        + str(pct)
        + '% - 1.5px)"></div></div>'
        + '<div class="bias-axis"><span>'
        + esc(LABEL_BAD)
        + "</span><span>"
        + esc(LABEL_MID)
        + "</span><span>"
        + esc(LABEL_GOOD)
        + "</span></div></div>"
        + '<div class="tags"><div class="tags-cap">'
        + esc(TAGS_TITLE)
        + '</div><div class="tag-row">'
        + pills
        + '</div><div class="tags-note">'
        + esc(TAGS_NOTE)
        + "</div></div></div>"
    )


def evidence_card(evidence_html):
    return (
        '<div class="ev"><div class="ev-cap">'
        + esc(EVIDENCE_CAP)
        + '</div><div class="ev-body">'
        + evidence_html
        + '</div><div class="ev-note">'
        + esc(EVIDENCE_NOTE)
        + "</div></div>"
    )


def plain_evidence(text):
    return '<span>' + esc(text) + "</span>"


def span_evidence(token, alpha):
    import html as _h
    return '<span style="background:rgba(%d,%d,%d,%.2f)">%s</span>' % (
        alpha[0], alpha[1], alpha[2], alpha[3], _h.escape(token, quote=True)
    )


def badge_html(label):
    cls = CLS.get(label, "mid")
    return '<span class="badge ' + cls + '">' + esc(label) + "</span>"


def batch_empty_summary():
    return '<div class="sum">&nbsp;</div>'


def batch_loading():
    return '<div class="res"><div class="skel">' + esc(BATCH_LOADING) + "</div></div>"


def batch_empty():
    return '<div class="res empty">' + esc(BATCH_EMPTY) + "</div>"


def batch_summary(n, good, mid, bad):
    return (
        '<div class="sum">共 '
        + str(n)
        + ' 条：<span class="good-num">好评 '
        + str(good)
        + ' 条</span>，<span class="mid-num">中评 '
        + str(mid)
        + ' 条</span>，<span class="bad-num">差评 '
        + str(bad)
        + " 条</span></div>"
    )


def batch_table(rows):
    head = (
        "<thead><tr><th>"
        + H_COMMENT
        + "</th><th>"
        + H_LABEL
        + "</th><th>"
        + H_BIAS
        + "</th><th>"
        + H_TAGS
        + "</th><th>"
        + H_WORDS
        + "</th></tr></thead>"
    )
    body = []
    for r in rows:
        body.append(
            '<tr><td class="c-text" title="'
            + esc(r["text"])
            + '">'
            + esc(r["text"])
            + '</td><td>'
            + badge_html(r["label"])
            + '</td><td class="c-num">'
            + esc(r["bias"])
            + '</td><td class="c-tags">'
            + esc(r["tags"])
            + '</td><td class="c-words">'
            + esc(r["words"])
            + "</td></tr>"
        )
    return '<div class="tbl-wrap"><table class="tbl">' + head + "<tbody>" + "".join(body) + "</tbody></table></div>"

# ---------------------------------------------------------------------------
# Workbench shell (round 14): a left nav with six sections wraps the pages.
# ---------------------------------------------------------------------------

WB_TITLE = "情感分析工作台"
WB_ITEMS = ["数据管理", "模型配置", "本机完整训练", "模型管理", "结果评估", "推理预测"]
WB_SUBS = [
    "语料清单与指纹",
    "网络结构与超参",
    "一键启动并看日志",
    "权重、出处与指标",
    "训练记录与对比",
    "单条判断与批量",
]
WB_FOOT = "离线运行 · 本机 PyTorch · 不联网"
WB_BADGE = "课程项目 · 中文电商评论"

PANEL_DATA_SUB = "课程语料已切分并冻结：训练 50,026 条、验证 6,254 条、测试 6,254 条，另有跨域测试两份。"
PANEL_CFG_SUB = "选网络、词表与超参，先看参数量，再决定要不要真的开训。"
PANEL_TRAIN_SUB = "在这台机器上真跑一次训练；日志实时刷新，结束后自动读回测试指标。"
PANEL_WGT_SUB = "两个发布权重都有出处、指纹和并列的测试成绩。"
PANEL_EVAL_SUB = "20 次训练记录都在这里：单次详情、逐轮曲线数字、横向对比表。"
PANEL_PRED_SUB = "工作台的正事：一条评论，或者一整批。"

TH_FILE = "文件"
TH_ROLE = "用途"
TH_ROWS = "行数"
TH_SIZE = "大小"
TH_FP = "指纹"
TH_CLASS = "结构"
TH_PARAMS = "参数量"
TH_SCORE = "测试准确率"
TH_RUN = "对应训练"
TH_EPOCH = "轮次"
TH_LOSS = "训练损失"
TH_DEV_ACC = "验证准确率"
TH_DEV_F1 = "验证 F1"
TH_LR = "学习率"
TH_SEC = "耗时(秒)"
TH_BEST = "最佳"
TH_METRIC = "指标"
TH_VALUE = "数值"
TH_CLASSNAME = "类别"
TH_PREC = "精确率"
TH_REC = "召回率"
TH_F1 = "F1"
TH_SUPPORT = "条数"

BTN_VERIFY_DATA = "校验数据指纹"
BTN_SAVE_CFG = "保存这份配置"
BTN_ESTIMATE = "估算参数量"
BTN_START = "开始训练"
BTN_STOP = "停止"
BTN_VERIFY_WGT = "校验权重登记"
BTN_REFRESH = "刷新"

DATA_MANIFEST_CAP = "已发布的数据文件"
DATA_STATS_CAP = "切分与长度"
DATA_UPLOAD_CAP = "拿自己的 CSV 看一眼"
DATA_UPLOAD_HINT = "只读取前 200 行做预览，不会写进项目的数据目录。"
DATA_UPLOAD_NONE = "还没有选文件。"
DATA_VERIFY_CAP = "核对发布数据的指纹"
DATA_VERIFY_HINT = "逐个比对清单里的行数与文件指纹，确认这份拷贝没被改动。"
WGT_REGISTRY_CAP = "已发布的权重"
WGT_DETAIL_CAP = "选择权重"
WGT_VERIFY_CAP = "核对权重登记"
WGT_VERIFY_HINT = "比对参数量、词表与权重指纹，确认权重和登记表一致。"
DATA_VERIFY_RUNNING = "正在逐项比对……"

CFG_ARCH = "网络结构"
CFG_VOCAB = "词表"
CFG_PRETRAINED = "使用预训练词向量"
CFG_DIM = "向量维度"
CFG_LEN = "最大长度"
CFG_BATCH = "批大小"
CFG_LR = "学习率"
CFG_EPOCHS = "训练轮数"
CFG_SEED = "随机种子"
CFG_NOTE = "本页只做配置与估算，不会改动任何已发布的权重和数据。"
ARCH_CHOICES = ["双向 LSTM", "双向 LSTM + 注意力", "文本卷积"]
VOCAB_CHOICES = ["词级（21,740 词）", "字级（3,957 字）"]

TRAIN_IDLE = "还没有开始训练。"
TRAIN_RUNNING = "训练进行中，第 {n} 秒……"
TRAIN_DONE = "训练结束：测试准确率 {acc}，综合 F1 {f1}，最佳轮次第 {best} 轮。"
TRAIN_FAIL = "训练退出码 {code}，看下面的日志末尾。"
TRAIN_STARTED = "已启动：{run}"

EVAL_PICK = "选一次训练"
EVAL_METRICS_CAP = "测试集成绩"
EVAL_HISTORY_CAP = "逐轮记录"
EVAL_COMPARE_CAP = "所有训练横向对比"
EVAL_CONFUSION_CAP = "混淆矩阵（行是真实，列是判断）"

MSG_NO_FILE = "先选一个 CSV 文件。"
MSG_BAD_FILE = "这个文件读不出来，换一个试试。"
MSG_CFG_SAVED = "配置已保存到 {path}"
MSG_TRAIN_BUSY = "已经有一次训练在跑，先等它结束或点停止。"
MSG_CHAR_NO_W2V = "字级词表配不上词向量，改用词级或关掉预训练。"
DATASET_CN = {
    "main": "主线",
    "jd_3class": "京东三类",
    "jd_3class_weighted": "京东三类（加权）",
}

ROLE_CN = {
    "main train split (80%)": "训练集",
    "main dev split (10%, model selection)": "验证集（选模型）",
    "main test split (10%, evaluated once per model)": "测试集",
    "cross-domain test": "跨域测试",
    "near-domain test (train overlap removed)": "近域测试（已去重）",
    "character vocabulary": "字级词表",
    "word vocabulary": "词级词表",
    "word vocabulary (jieba, min_freq=3)": "词级词表（jieba，词频≥3）",
    "word vocabulary for the JD 3-class task": "京东三类任务词表",
    "word2vec vectors (100d)": "词向量 100 维",
    "100-d word2vec, words with len>=2": "词向量 100 维（长度≥2）",
    "dataset statistics": "数据统计",
    "cleaning / dedup / split statistics": "清洗、去重与切分统计",
}

STAT_LABEL = "正负比例"
STAT_LEN = "长度分位"
STAT_TRUNC = "截断率"
STAT_ROWS = "条数"
STAT_SPLIT = "切分"

DET_ARCH = "结构"
DET_PARAMS = "参数量"
DET_MAXLEN = "最大长度"
DET_DIM = "向量维度"
DET_ATTN = "注意力"
DET_VOCAB = "词表大小"
DET_RUN = "对应训练"
DET_FP = "指纹"
DET_BYTES = "文件大小"
DET_TASK = "任务"
DET_BEST = "最佳轮次"
DET_ACC = "测试准确率"
DET_F1 = "综合 F1"
DET_DEV = "验证集成绩"
YES = "有"
NO = "无"

CFG_PREVIEW_CAP = "这份配置会写成"
CFG_EST_CAP = "按当前选择搭出来的网络"
CFG_LAYERS_CAP = "各层参数"

EVAL_NONE = "先选一次训练。"
EVAL_RUNS_CAP = "可选训练"

def wb_header_html():
    return (
        '<div class="hero wb-hero"><div class="wb-kicker">'
        + esc(WB_BADGE)
        + '</div><h1>'
        + esc(WB_TITLE)
        + "</h1><p>"
        + esc(SUBTITLE)
        + "</p></div>"
    )


def nav_title_html():
    return '<div class="nav-title">' + esc(WB_TITLE) + "</div>"


def nav_foot_html():
    return '<div class="nav-foot">' + esc(WB_FOOT) + "</div>"

TRAIN_NOTE = "用「模型配置」页当前的选择；训练结果写到 runs/wb_*，不会改动已发布的对比表和数据。"


def label_cn(name):
    return {
        "neg": LABEL_BAD,
        "pos": LABEL_GOOD,
        "neu": LABEL_MID,
    }.get(str(name), str(name))
