# Примеры

Статистика и интервалы (этап 2):

```python
from threatstats import describe, mean_confidence_interval

summary = describe([1, 2, 4, 5], quantiles=[0.1, 0.9])
print(summary)
print(mean_confidence_interval([1, 2, 4, 5]))
```

Полные контракты: [API](../docs/api.md).
Примеры моделирования и экспорта появятся на следующих этапах;
они будут использовать синтетические данные и фиксированный seed.
