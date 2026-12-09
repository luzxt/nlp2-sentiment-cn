# JD 3-class: class-weighted vs unweighted cross-entropy

Same data, vocabulary, model, seed (42) and hyper-parameters; the only change is the loss. Unweighted = runs/jd_bilstm_3c, weighted = runs/jd_bilstm_3c_weighted.

Weights passed to CrossEntropyLoss: neg 4.28 / neu 2.93 / pos 0.41, i.e. N/(K*n_c) over the 55526 training rows; the script recomputed exactly these values from the label counts [4325, 6319, 44882].

| metric | unweighted | weighted | delta |
|---|---|---|---|
| accuracy | 0.8412 | 0.7545 | -0.0867 |
| macro-F1 | 0.5895 | 0.5832 | -0.0063 |
| recall neg | 0.5778 | 0.6815 | +0.1037 |
| recall neu | 0.1911 | 0.4747 | +0.2836 |
| recall pos | 0.9581 | 0.8009 | -0.1572 |
| precision neg | 0.5920 | 0.4299 | -0.1621 |
| precision neu | 0.4137 | 0.2860 | -0.1277 |
| precision pos | 0.8887 | 0.9413 | +0.0526 |
| F1 neg | 0.5848 | 0.5272 | -0.0576 |
| F1 neu | 0.2615 | 0.3570 | +0.0955 |
| F1 pos | 0.9221 | 0.8655 | -0.0566 |

Confusion matrices (rows = true neg/neu/pos, columns = predicted):

unweighted (best epoch 2, acc 0.8412, macro-F1 0.5895):

      312     66    162
      128    151    511
       87    148   5375

weighted (best epoch 2, acc 0.7545, macro-F1 0.5832):

      368    120     52
      187    375    228
      301    816   4493

## Answers (generated from the table above)

1. neu recall went from 0.1911 to 0.4747 (+0.2836, i.e. +28.4 points), so the 0.35 acceptance bar is met.
2. accuracy fell by 0.0867 (0.8412 -> 0.7545): the model buys minority recall with pos recall, which drops by 0.1572, while neg recall rises by 0.1037.
3. macro-F1 did not rise (0.5895 -> 0.5832, -0.0063): neg F1 loses 0.0576, neu F1 gains 0.0955, pos F1 loses 0.0566, and the three-class average is the sum of those moves.

Read together with the all-pos reference (acc 0.8084, macro-F1 0.2980): the weighted model finally predicts neu at a useful rate, but its accuracy now sits below that constant, which is the price of no longer collapsing into pos.
