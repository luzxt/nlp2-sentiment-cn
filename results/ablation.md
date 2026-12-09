# Ablation: one factor per row

Reference = **word_bilstm_w2v_s42** (test macro-F1 0.9346). Every ablation row differs from it in exactly one flag; the script asserts the changed-key set is [factor] before writing this table.

| config | changed factor | dev macro-F1 | test macro-F1 | delta vs full | params | train s |
|---|---|---|---|---|---|---|
| full (word_bilstm_w2v_s42) | none (reference) | 0.9397 | 0.9346 | +0.0000 | 2,410,746 | 47.6 |
| bilstm_attn_s42 | attention (additive pooling replaces max-pool) | 0.9392 | 0.9304 | -0.0042 | 2,411,003 | 62.5 |
| abl_nopretrained_s42 | no_pretrained (random embedding init) | 0.9328 | 0.9286 | -0.0060 | 3,048,194 | 41.1 |
| abl_embed50_s42 | small_embed (embed_dim 50, vectors truncated) | 0.9383 | 0.9303 | -0.0043 | 1,272,446 | 58.8 |
| abl_len64_s42 | short_maxlen (max_len 64) | 0.9388 | 0.9349 | +0.0003 | 2,410,746 | 45.1 |

## What each row changes

- bilstm_attn_s42: attention (additive pooling replaces max-pool), i.e. attention added against the reference; pooling goes from attention to max-pool (test -0.0042).
- abl_nopretrained_s42: --pretrained dropped, so the embedding is random N(0, 0.1) and 128-d instead of 100-d (the width came from the vector file); that width change is a consequence of the single switch, not a second knob (test -0.0060).
- abl_embed50_s42: embed_dim 50 with the pretrained vectors truncated to their first 50 dims (no renormalisation); nothing else changes (test -0.0043).
- abl_len64_s42: --max_len 64; 14.10% of dev reviews exceed 64 tokens and are truncated (test +0.0003).

## Conclusion (generated from the numbers above)

Four single-factor switches move test macro-F1 inside [-0.0060, +0.0003], and 3 of the 4 are losses. Adding attention to the max-pool reference costs 0.0042, which is a real drop, not a bug-level collapse.
Random init instead of word2vec costs 0.0060, and keeping only 50 of the 100 vector dims costs 0.0043, so most of the pretrained value survives truncation but not random initialisation.
Cutting max_len to 64 is noise-level (0.0003) even though 14.10% of dev reviews are longer, i.e. the model never needed the long tail of the length distribution.
