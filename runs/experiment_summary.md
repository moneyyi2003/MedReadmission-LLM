| run | selection | epoch | val_auprc | val_auroc | val_f1 | test_auprc | test_auroc | test_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clinicalbert_chunk_attention_6x256_ce_unweighted | best | 2 | 0.4444 | 0.7263 | 0.1966 | 0.4621 | 0.7311 | 0.2054 |
| clinicalbert_head_tail_twotower_256x2_ce_unweighted | best | 2 | 0.4199 | 0.7084 | 0.2535 | 0.4308 | 0.7123 | 0.2686 |
| clinicalbert_head_tail_512w_ce_unweighted | best | 2 | 0.4148 | 0.7048 | 0.2380 | 0.4291 | 0.7095 | 0.2543 |
| clinicalbert_256w_ce_unweighted | best | 2 | 0.4059 | 0.6947 | 0.2038 | 0.4206 | 0.7004 | 0.2117 |
| clinicalbert_256w_full | best | 2 | 0.4027 | 0.6942 | 0.4285 | 0.4149 | 0.6998 | 0.4346 |
| clinicalbert_192w_full | best | 2 | 0.4021 | 0.6931 | 0.4266 | 0.4126 | 0.6966 | 0.4331 |
| clinicalbert_128w_full | best | 2 | 0.3914 | 0.6853 | 0.4197 | 0.4022 | 0.6888 | 0.4238 |
| torch_fusion_128w | best | 6 | 0.3894 | 0.6929 | 0.4298 | 0.3975 | 0.6914 | 0.4272 |
| torch_fusion_128w_tuned | best | 9 | 0.3852 | 0.6925 | 0.4256 | 0.3953 | 0.6921 | 0.4293 |
| torch_text_meanpool_128w | best_from_history | 6 | 0.3690 | 0.6739 | 0.4109 | 0.3804 | 0.6726 | 0.4111 |
| hashing_fusion_sgd_128w | final | 4 | 0.3569 | 0.6900 | 0.4305 | 0.3636 | 0.6911 | 0.4292 |
| structured_logreg | metrics |  | 0.3002 | 0.6282 | 0.3772 | 0.2991 | 0.6262 | 0.3804 |
| clinicalbert_chunk_attention_smoke_2x64 | best | 1 | 0.2614 | 0.4454 | 0.0000 | 0.2520 | 0.6510 | 0.0000 |
| clinicalbert_128w_smoke_local | best | 1 | 0.2609 | 0.4505 | 0.0000 | 0.3026 | 0.6198 | 0.0000 |
