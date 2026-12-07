# Hybrid 3-tier Evaluation

## metadata

- run_id: `20261204T125950687687-31ac4c98`
- split: leave_one_out, k=10
- beta: cf=0.1 seq=0.8 cb=0.1 (val_ndcg@10=0.19177770818439355)
- strongest base: `sasrec`

## test_metrics

| model | ndcg@10 | recall@10 | hit@10 | coverage | diversity | novelty |
| --- | --- | --- | --- | --- | --- | --- |
| popularity | 0.0092 | 0.0185 | 0.0185 | 0.0261 | 0.4573 | 2.3126 |
| item_knn | 0.0372 | 0.0784 | 0.0784 | 0.4014 | 0.4461 | 2.6448 |
| content_based | 0.0194 | 0.0393 | 0.0393 | 0.2693 | 0.2835 | 4.3280 |
| knowledge_based | 0.0238 | 0.0467 | 0.0467 | 0.1181 | 0.4184 | 2.8413 |
| lightgcn | 0.0244 | 0.0490 | 0.0490 | 0.0416 | 0.4134 | 1.3004 |
| sasrec | 0.1055 | 0.1995 | 0.1995 | 0.6622 | 0.4595 | 3.2062 |
| hybrid_3tier | 0.1163 | 0.2172 | 0.2172 | 0.5980 | 0.4400 | 2.8281 |
| hybrid_uniform | 0.0520 | 0.1026 | 0.1026 | 0.1096 | 0.3953 | 1.5393 |
| hybrid_capped_2000 | 0.1082 | 0.1983 | 0.1983 | 0.4486 | 0.4391 | 2.6803 |
| no_cf | 0.1098 | 0.2066 | 0.2066 | 0.6610 | 0.4351 | 3.2233 |
| no_seq | 0.0291 | 0.0584 | 0.0584 | 0.0469 | 0.3880 | 1.4297 |
| no_cb | 0.1124 | 0.2072 | 0.2072 | 0.5933 | 0.4633 | 2.8136 |
| hybrid_3tier_rerank | 0.1091 | 0.2001 | 0.2001 | 0.6053 | 0.4512 | 2.9786 |
| hybrid_3tier_rerank_capped | 0.0995 | 0.1818 | 0.1818 | 0.4512 | 0.4509 | 2.8006 |
| rerank_no_cf | 0.1044 | 0.1955 | 0.1955 | 0.6730 | 0.4421 | 3.2400 |
| rerank_no_cb | 0.1023 | 0.1892 | 0.1892 | 0.5863 | 0.4812 | 2.9328 |
| rerank_no_kb | 0.1082 | 0.2006 | 0.2006 | 0.5998 | 0.4589 | 2.9479 |
| rerank_no_metadata | 0.0988 | 0.1901 | 0.1901 | 0.6267 | 0.4547 | 3.1067 |

## significance

- hybrid vs strongest: delta=0.0108 [0.0071, 0.0149]

| comparison | p | p_holm |
| --- | --- | --- |
| hybrid vs sasrec | 0.0000 | 0.0000 |
| hybrid vs hybrid_uniform | 0.0000 | 0.0000 |
- hybrid_3tier_rerank vs sasrec: delta=0.0036 [-0.0013, 0.0084]
| hybrid_3tier_rerank vs sasrec | 0.0272 | 0.0544 |
- hybrid_3tier_rerank_capped vs sasrec: delta=-0.0060 [-0.0119, -0.0003]
| hybrid_3tier_rerank_capped vs sasrec | 0.3270 | 0.3270 |
- hybrid_3tier_rerank vs hybrid_3tier: delta=-0.0072 [-0.0117, -0.0030]
| hybrid_3tier_rerank vs hybrid_3tier | 0.0110 | 0.0329 |

## beta_grid

Full grid: `results/tuning/beta_grid.csv` (66 rows).

## diversity_novelty

Diversity and novelty are computed from each model's recommendation samples and the training split.

## cold_start

Cold-start was skipped for this run.
