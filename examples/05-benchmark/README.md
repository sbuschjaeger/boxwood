# 05: Benchmark against CatBoost

[`benchmark.py`](benchmark.py) trains larger models (1,000 trees on 50,000 observations) and times boxwood's
prediction against CatBoost's for several batch sizes, thread counts, leaf types and backends.

```bash
python examples/05-benchmark/benchmark.py            # all scenarios, a few minutes
python examples/05-benchmark/benchmark.py --quick    # small models, a few seconds
```

See [Benchmark against CatBoost](../../docs/site/how-to/benchmark.md) and the results in
[Performance](../../docs/site/reference/performance.md).
