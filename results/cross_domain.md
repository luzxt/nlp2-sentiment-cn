# Cross-domain evaluation and failure shape

Mainline checkpoint `weights/sentiment_bilstm.pt` (word BiLSTM + w2v, seed 42).
Control: TF-IDF char 1-3gram + LR, C=4, refit on split_train.csv.
Both cross sets are evaluated as-is (no filtering, no resampling); both are class-skewed, so macro-F1 is the headline metric.

## Table A: in-domain vs cross-domain

| model | domain | n | acc | macro-F1 | F1 neg | F1 pos | delta vs same-domain |
|---|---|---|---|---|---|---|---|
| bilstm | 10cats test (in-domain) | 6254 | 0.9346 | 0.9346 | 0.9341 | 0.9351 | - |
| tfidf | 10cats test (in-domain) | 6254 | 0.9360 | 0.9360 | 0.9354 | 0.9367 | - |
| bilstm | waimai (cross) | 11907 | 0.8536 | 0.8406 | 0.8861 | 0.7951 | -0.0940 |
| tfidf | waimai (cross) | 11907 | 0.8558 | 0.8418 | 0.8888 | 0.7948 | -0.0942 |
| bilstm | chsenticorp (cross) | 2261 | 0.7890 | 0.7742 | 0.7162 | 0.8321 | -0.1604 |
| tfidf | chsenticorp (cross) | 2261 | 0.7833 | 0.7636 | 0.6953 | 0.8318 | -0.1724 |

### Per-class detail and confusion matrices

- **bilstm / in-domain** - 0 P 0.9318 R 0.9363 F1 0.9341 (n=3094) / 1 P 0.9374 R 0.9329 F1 0.9351 (n=3160); confusion (rows=true neg,pos) [[2897, 197], [212, 2948]]
- **bilstm / waimai** - 0 P 0.9210 R 0.8539 F1 0.8861 (n=7944) / 1 P 0.7444 R 0.8531 F1 0.7951 (n=3963); confusion (rows=true neg,pos) [[6783, 1161], [582, 3381]]
- **bilstm / chsenticorp** - 0 P 0.6452 R 0.8048 F1 0.7162 (n=748) / 1 P 0.8901 R 0.7812 F1 0.8321 (n=1513); confusion (rows=true neg,pos) [[602, 146], [331, 1182]]
- **tfidf / in-domain** - 0 P 0.9348 R 0.9360 F1 0.9354 (n=3094) / 1 P 0.9373 R 0.9361 F1 0.9367 (n=3160); confusion (rows=true neg,pos) [[2896, 198], [202, 2958]]
- **tfidf / waimai** - 0 P 0.9150 R 0.8642 F1 0.8888 (n=7944) / 1 P 0.7550 R 0.8390 F1 0.7948 (n=3963); confusion (rows=true neg,pos) [[6865, 1079], [638, 3325]]
- **tfidf / chsenticorp** - 0 P 0.6500 R 0.7473 F1 0.6953 (n=748) / 1 P 0.8651 R 0.8011 F1 0.8318 (n=1513); confusion (rows=true neg,pos) [[559, 189], [301, 1212]]

## Table B: macro-F1 by character length

| model | domain | <20 (n) | 20-49 (n) | 50-99 (n) | >=100 (n) |
|---|---|---|---|---|---|
| bilstm | 10cats test | 0.9426 (n=1408) | 0.9404 (n=2756) | 0.9211 (n=1194) | 0.9157 (n=896) |
| tfidf | 10cats test | 0.9462 (n=1408) | 0.9400 (n=2756) | 0.9195 (n=1194) | 0.9235 (n=896) |
| bilstm | waimai | 0.8472 (n=6728) | 0.8129 (n=3939) | 0.7630 (n=1004) | 0.6852 (n=236) |
| tfidf | waimai | 0.8466 (n=6728) | 0.8119 (n=3939) | 0.7934 (n=1004) | 0.6648 (n=236) |
| bilstm | chsenticorp | n=30 | 0.7034 (n=599) | 0.7515 (n=622) | 0.8204 (n=1010) |
| tfidf | chsenticorp | n=30 | 0.7333 (n=599) | 0.7630 (n=622) | 0.7787 (n=1010) |

## Table C: JD 3-class (bilstm, random embedding)

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| neg | 0.5920 | 0.5778 | 0.5848 | 540 |
| neu | 0.4137 | 0.1911 | 0.2615 | 790 |
| pos | 0.8887 | 0.9581 | 0.9221 | 5610 |

acc **0.8412**, macro-F1 **0.5895**, best_epoch 2 (dev macro-F1 0.5820).

Confusion matrix (rows = true neg/neu/pos, columns = predicted):

```
   312      66     162
   128     151     511
    87     148    5375
```

All-pos reference: acc 0.8084, macro-F1 0.2980.

## Conclusions

**Q1 (does the DL model overtake TF-IDF once the domain changes?).** On the only truly unseen domain the answer is no: on waimai BiLSTM reaches 0.8406 macro-F1 against 0.8418 for TF-IDF (delta -0.0012), the same magnitude as the -0.0014 in-domain gap. The single place where BiLSTM leads is chsenticorp (0.7742 vs 0.7636, delta +0.0106), and even there the lead comes from the long-text bucket alone (+0.0417 at >=100 chars against -0.0299 at 20-49 and -0.0115 at 50-99) - a set that shares its genre with the training hotel class (70.87% of the original 7765 rows overlapped split_train and were removed, but the remaining rows are the same hotel-review genre, i.e. same domain as a training class), so it is not an unseen domain. Domain shift dominates the comparison: both systems lose 9.4pp on waimai and 16.0/17.2pp on chsenticorp, an order of magnitude more than the 0.12pp that separates them on waimai (the >=100 bucket is the only one where BiLSTM is clearly ahead there, +0.0204).

**Q2 (can the model separate the neutral class?).** Barely: neutral recall is only 0.1911 (639 of 790 neutral rows wander off, 511 of them straight to pos), against neg 0.5778 and pos 0.9581, so the single headline accuracy 0.8412 mostly reflects the 80.8% all-pos majority (macro-F1 0.5895 is the honest number). Neutral is therefore not learned - it is absorbed by the dominant class rather than separated from it.
