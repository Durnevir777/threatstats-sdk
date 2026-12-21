# Примеры

Статистика и интервалы (этап 2):

```python
from threatstats import describe, mean_confidence_interval

summary = describe([1, 2, 4, 5], quantiles=[0.1, 0.9])
print(summary)
print(mean_confidence_interval([1, 2, 4, 5]))
```

Полные контракты: [API](../docs/api.md).
Пример моделирования приведён ниже; файловый экспорт показан в полном примере этапа 4.

## Моделирование угрозы

`python examples/threat_simulation.py` — синтетические инциденты восстановления
доступа: Poisson-события, логнормальный ущерб, 100 000 периодов, seed=2026.
Выводит аналитическое ожидание, Monte Carlo, интервал среднего и вероятность
строгого превышения 250 000 RUB/year. Параметры учебные.

## Полный эксперимент этапа 4

`python examples/visualization_and_export.py --output outputs/stage4`: два
синтетических сценария, 100 000 периодов, seed=2026; статистика, CSV+JSON,
гистограмма, ECDF, сходимость с E[L] и кривая строгого превышения в PNG.
Результаты в outputs игнорируются Git; повторная запись запрещена.
