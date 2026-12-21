# Архитектура и алгоритмы

Схемы Mermaid редактируются как текст. Они отражают версию0.1.0 после
аудита этапа6. Математические контракты не менялись.

## Компоненты SDK

```mermaid
flowchart TB
    API["threatstats: единый публичный API"]
    VAL["validation: типы, конечность, диапазоны"]
    MODELS["models: неизменяемые параметры"]
    SIM["simulation: локальный PCG64, блоки65536"]
    DATA["SimulationResult / LossSample / metadata"]
    STATS["statistics: сводки и интервалы"]
    RISK["risk: ожидание и строгое превышение"]
    PLOTS["visualization: Figure/Agg, без pyplot"]
    IO["io: CSV, JSON, PNG, staging"]
    API --> MODELS & SIM & STATS & RISK & PLOTS & IO
    MODELS --> VAL
    SIM --> MODELS & VAL
    SIM --> DATA
    RISK --> STATS & VAL
    PLOTS --> DATA & VAL
    IO --> DATA & STATS & RISK & PLOTS
    STATS --> VAL
```

## Клиенты и управление GUI

```mermaid
sequenceDiagram
    participant U as Пользователь
    participant A as app.py / главный Tk-поток
    participant S as Session / ревизия
    participant W as JobRunner / spawn-процесс
    participant SDK as threatstats API
    U->>A: Изменить параметры
    A->>S: invalidate: новая ревизия, старые оценки недоступны
    U->>A: Запустить
    A->>S: begin: ticket, запрет повторного запуска
    A->>W: Request со снимком параметров
    W->>SDK: simulate / analyze / plot / IO
    loop Опрос root.after
        A->>W: poll
    end
    W-->>A: Результат или ошибка
    A->>S: finish: проверить ticket и ревизию
    S-->>A: Принять либо отбросить устаревшее
    A->>A: stop Progressbar → value0; обновить виджеты
    Note over A,W: Закрытие CPU: terminate/join; экспорт: дождаться записи
```

Demo.logic проверяет формы и вызывает API без Tk; state хранит ревизии,
jobs управляет процессом, app отображает результаты. Ядро не знает о demo.
Benchmarks — отдельный воспроизводимый клиент SDK с независимыми эталонами.

## Monte Carlo

```mermaid
flowchart TD
    START["Проверить модели, единицы, n, seed, max_events"] --> RNG["Создать Generator PCG64 seed"]
    RNG --> ALLOC["Выделить losses: float64, n элементов"]
    ALLOC --> COUNT["Следующий сценарий и блок: Bernoulli/Poisson counts"]
    COUNT --> LIMIT{"Число событий превысило max_events?"}
    LIMIT -- Да --> ERROR["ValueError, без частичного результата/усечения"]
    LIMIT -- Нет --> LOSS{"Постоянный ущерб?"}
    LOSS -- Да --> MULT["losses += counts × amount"]
    LOSS -- Нет --> DRAW["Генерировать тяжести блоками; searchsorted → владельцы событий; add.at"]
    DRAW --> FINITE{"Все значения конечны?"}
    MULT --> FINITE
    FINITE -- Нет --> ERROR
    FINITE -- Да --> MORE{"Остались блоки/сценарии?"}
    MORE -- Да --> COUNT
    MORE -- Нет --> RESULT["Read-only losses + метаданные эксперимента"]
```

## Статистика, риск и сходимость

```mermaid
flowchart LR
    X["Готовая выборка"] --> V["Копия float64; валидация"]
    V --> D["mean / var ddof / quantile linear"]
    D --> T["Student: x̄ ± t × s/√n"]
    V --> K["k = count x > T"]
    K --> W["Wilson: k/n и двусторонние границы"]
    V --> P["Один проход Уэлфорда по префиксам"]
    P --> C["O(n) время, O(k) оценки; интервалы при j≥2"]
    C --> F["Figure: накопленное среднее/точечный ДИ"]
```

Для записи SDK сначала валидирует данные и метаданные, готовит временные
файлы в целевом каталоге, затем публикует hard link без замены либо
os.replace при overwrite=True. CSV+JSON не является общей crash-транзакцией.
