# TrustRAG demo transcript

- Engine: Groq LLM (online)
- Dataset: `company_faq.csv`
- Demo video: `videos/trustrag_demo_video_4.mp4`
- Upload accepted: yes
- Quality metrics: Total rows: 27; Valid rows: 27; Duplicates: 0; Malformed: 0

## Chat scenarios
- 3 / 10 · Supported question (direct)
  - Q: How do I reset my password?
  - A: To reset your password, go to Settings > Security > Reset Password and follow the email link [rec-0000]. Note that password reset links expire after 30 minutes [rec-0000].
  - Cited source id=True; 📎 Sources (1)
- 4 / 10 · Supported question (paraphrased)
  - Q: Can I get my money back on an annual subscription?
  - A: Yes, annual plans are refundable within 14 days of purchase if usage is below 1000 API calls [rec-0005].
  - Cited source id=True; 📎 Sources (1)
- 5 / 10 · Identifier lookup (SKU-1042)
  - Q: What is the warranty for SKU-1042?
  - A: SKU-1042 (Field Sensor Pro) carries a 24-month limited warranty covering manufacturing defects but not water damage [rec-0011].
  - Cited source id=True; 📎 Sources (1)
- 6 / 10 · Error-code lookup (ERR-503)
  - Q: What does ERR-503 mean?
  - A: ERR-503 indicates that the upstream service is temporarily overloaded [rec-0007].
  - Cited source id=True; 📎 Sources (1)
- 7 / 10 · Evidence + source inspection: diagnostics visible=yes (gate score + citation validation)
- 8 / 10 · Unsupported question (general knowledge)
  - Q: Who won the 2022 FIFA World Cup?
  - A: `I could not find this information in the provided dataset.` (exact=True, sources none)
- 9 / 10 · Unsupported question (out of dataset)
  - Q: Do you offer student discounts?
  - A: `I could not find this information in the provided dataset.` (exact=True, sources none)

## Evaluation report
- Metrics present: yes
```
Evaluation report
TrustRAG Evaluation Report

Generated: 2026-12-13T15:25:54+00:00 Answer engine: qwen/qwen3.8-27b Dataset: data/raw/company_faq.csv · K=5

Summary metrics
Metric	Value
count	16
k	5
passed	16
pass_rate	1.0
mean_precision_at_k	0.15
mean_recall_at_k	0.75
mrr	0.75
```

## Result
- ✅ PASSED: every scene ran and every refusal used the exact fallback.
