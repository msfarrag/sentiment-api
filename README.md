# sentiment-api

## Results so far

| Model | Validation accuracy |
| --- | --- |
| Baseline (always predict most common class) | 0.501 |
| Decision tree (best size: 1000 leaves) | 0.716 |
| Random forest (100 trees) | 0.761 |

Larger decision trees reached higher training accuracy but not higher validation accuracy, showing overfitting. The random forest reduced this by averaging many trees.