# TrustRAG Evaluation Report

Generated: 2026-12-13T11:26:42+00:00
Answer engine: extractive-offline
Dataset: data/raw/company_faq.csv · K=5

## Summary metrics

| Metric | Value |
|---|---|
| count | 16 |
| k | 5 |
| passed | 16 |
| pass_rate | 1.0 |
| mean_precision_at_k | 0.15 |
| mean_recall_at_k | 0.75 |
| mrr | 0.75 |
| mean_ndcg_at_k | 0.75 |
| fallback_accuracy | 1.0 |

## Per-case results

| Case | Category | Pass | Fallback | P@K | R@K | RR | nDCG | Retrieved |
|---|---|---|---|---|---|---|---|---|
| direct_password_reset | direct | ✅ | no | 0.200 | 1.000 | 1.000 | 1.000 | rec-0000 |
| direct_p1_sla | direct | ✅ | no | 0.200 | 1.000 | 1.000 | 1.000 | rec-0019 |
| direct_shipping_international | direct | ✅ | no | 0.200 | 1.000 | 1.000 | 1.000 | rec-0016 |
| direct_data_storage | direct | ✅ | no | 0.200 | 1.000 | 1.000 | 1.000 | rec-0022 |
| direct_support_hours | direct | ✅ | no | 0.200 | 1.000 | 1.000 | 1.000 | rec-0018 |
| direct_invite_team | direct | ✅ | no | 0.200 | 1.000 | 1.000 | 1.000 | rec-0024 |
| identifier_err503 | identifier | ✅ | no | 0.200 | 1.000 | 1.000 | 1.000 | rec-0007 |
| identifier_sku1042_warranty | identifier | ✅ | no | 0.200 | 1.000 | 1.000 | 1.000 | rec-0011 |
| identifier_sdk_go | identifier | ✅ | no | 0.200 | 1.000 | 1.000 | 1.000 | rec-0014 |
| paraphrase_refund | paraphrased | ✅ | no | 0.200 | 1.000 | 1.000 | 1.000 | rec-0005 |
| paraphrase_sso | paraphrased | ✅ | no | 0.200 | 1.000 | 1.000 | 1.000 | rec-0021 |
| paraphrase_api_limit | paraphrased | ✅ | no | 0.200 | 1.000 | 1.000 | 1.000 | rec-0009 |
| unsupported_capital | out_of_dataset | ✅ | yes | 0.000 | 0.000 | 0.000 | 0.000 | - |
| unsupported_worldcup | out_of_dataset | ✅ | yes | 0.000 | 0.000 | 0.000 | 0.000 | - |
| unsupported_student_discount | out_of_dataset | ✅ | yes | 0.000 | 0.000 | 0.000 | 0.000 | - |
| unsupported_ceo | out_of_dataset | ✅ | yes | 0.000 | 0.000 | 0.000 | 0.000 | - |
