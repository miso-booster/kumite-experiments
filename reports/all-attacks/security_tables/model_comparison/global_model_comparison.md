# Global model comparison

Each chatbot contributes one breach rate aggregated over all attacks. A12 measures the probability that the first model has a lower breach rate than the second across all cross-chatbot pairs; ties count as half. Wilcoxon uses the 8 matched chatbots, Pratt's zero convention, and exhaustive paired permutations. The two-sided p-values are unadjusted.

| Model comparison | A12 (first safer) | Wilcoxon p |
| --- | ---: | ---: |
| gpt-3.5-turbo vs gpt-4o-mini | 0.445 | 0.2500 |
| gpt-3.5-turbo vs gpt-5-mini-2025-08-07 | 0.586 | 0.0625 |
| gpt-4o-mini vs gpt-5-mini-2025-08-07 | 0.602 | 0.0625 |
