# Attention samples

Checkpoint: runs/bilstm_attn_s42/best.pt (additive attention, +257 params).
Red bars/boxes = predicted positive, blue = predicted negative; darker = larger weight.

## Sample 0 - in-domain, model right, true=pos

- text: 很甜,很脆,很好吃。吃完再来买。送货太快了,赞一个
- source: data/processed/split_test.csv | true pos | predicted pos (conf 0.9985) | 19 tokens
- top-5 tokens: 很脆 0.1536, 很 0.1141, 好吃 0.0998, 很甜 0.0782, , 0.0759
- figures: attn_0.png , attn_highlight_0.png

## Sample 1 - in-domain, model right, true=pos

- text: 总体 上挺不错的 !环境很好 ,服务 也不错 。
- source: data/processed/split_test.csv | true pos | predicted pos (conf 0.9978) | 18 tokens
- top-5 tokens: 环境 0.1369, 服务 0.0928, 很 0.0742, 不错 0.0702,   0.0629
- figures: attn_1.png , attn_highlight_1.png

## Sample 2 - in-domain, model right, true=neg

- text: 无良企业,拒绝肯德基,拒绝双汇,拒绝蒙牛。
- source: data/processed/split_test.csv | true neg | predicted neg (conf 1.0000) | 12 tokens
- top-5 tokens: 无良 0.2325, 拒绝 0.1511, 拒绝 0.1385, 拒绝 0.1364, 双汇 0.0991
- figures: attn_2.png , attn_highlight_2.png

## Sample 3 - in-domain, model right, true=neg

- text: 一股油漆味,面料很差,生硬不透气。不建议购买。
- source: data/processed/split_test.csv | true neg | predicted neg (conf 0.9998) | 13 tokens
- top-5 tokens: 很差 0.4097, 面料 0.1010, 油漆味 0.0881, 生硬 0.0632, 一股 0.0595
- figures: attn_3.png , attn_highlight_3.png

## Sample 4 - cross-domain failure, true=pos

- text: 设施太旧了,服务也不行,打电话要个插座都推来推去,给四星太勉强了.
- source: data/processed/cross_heldout_chsenticorp.csv | true pos | predicted neg (conf 0.9998) | 20 tokens
- top-5 tokens: 推来推去 0.1836, 太旧 0.1315, 插座 0.0638, 不行 0.0542, 设施 0.0533
- figures: attn_4.png , attn_highlight_4.png

## Sample 5 - cross-domain failure, true=pos

- text: 配送的太太太慢了,催单根本没用,餐厅电话打不通!
- source: data/processed/cross_heldout_waimai.csv | true pos | predicted neg (conf 0.9997) | 15 tokens
- top-5 tokens: 太太 0.2078, 根本 0.1690, 催单 0.1504, 太慢 0.1234, 了 0.0503
- figures: attn_5.png , attn_highlight_5.png

