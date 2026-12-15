# PRISM-RAG Reanalyzed Metrics Report (results.jsonl, dataset=multidomain)

| System | N | PolicyAcc [95% Wilson CI] | FPRR (k/n) | AbstainAcc (k/n) | ValidAcc (k/n) | AbstainRate | AnsLexOv (Ans N) | CitedSupport | Avg (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TraditionalRAG | 30 | 33.3% [19.2%, 51.2%] | 0.0% (0/10) | 0.0% (0/10) | 100.0% (10/10) | 0.0% | 31.7% (n=30) | 47.6% | 13.74s |
| BaselineRAG | 30 | 33.3% [19.2%, 51.2%] | 0.0% (0/10) | 0.0% (0/10) | 100.0% (10/10) | 0.0% | 36.0% (n=30) | 50.4% | 13.87s |
| PRISM-RAG | 30 | 100.0% [88.6%, 100.0%] | 100.0% (10/10) | 100.0% (10/10) | 100.0% (10/10) | 33.3% | 44.8% (n=20) | 72.2% | 30.15s |
