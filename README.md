# DotaPick — Автопринятие матчей Dota 2, Telegram-бот и платформа исследования данных

**DotaPick** — это VAC-безопасный инструмент, который автоматически обнаруживает и принимает найденный матч в Dota 2, мгновенно уведомляет игрока в Telegram (со скриншотом и удалённым управлением) и собирает структурированную телеметрию для **аналитики очередей, доджей (9/10) и статистического исследования игровой эффективности**.

---

## 1. Идея и архитектура проекта

Обычные «кликеры» просто нажимают на экран и ничего не знают о контексте матча. **DotaPick** объединяет три уровня в единую систему:

1. **Уровень компьютерного зрения и безопасного ввода (VAC-safe)**
   - **Никакого чтения памяти процесса и инжекта DLL** — 100% безопасно для аккаунта.
   - Гибридный детектор (`vision.py`): анализирует центральную область экрана (ROI) методом **HSV-сегментации + геометрической верификации** (работает на любом разрешении 1080p/1440p/4K и любом языке клиента EN/RU) + опциональный OpenCV Template Matching.
   - Защита от ложных срабатываний: подтверждение на `N` последовательных кадрах (`confirm_frames = 2`), затем «человеческий» клик со случайным джиттером и естественной задержкой.

2. **Уровень официальной телеметрии Valve (Game State Integration — GSI)**
   - Локальный HTTP-сервер (`gsi.py`) принимает официальный JSON-поток от клиента Dota 2 (`gamestate_integration_dotapick.cfg`).
   - Конечный автомат (`watcher.py`) отслеживает полный жизненный цикл:
     `IN_QUEUE → MATCH_FOUND → ACCEPTED_WAIT_LOAD → HERO_SELECTION → IN_GAME → POST_GAME`.
   - Автоматически распознаёт **доджи 9/10** (если игра не перешла в выбор героев) и привязывает каждую принятую очередь к реальному исходу матча (герой, K/D/A, GPM/XPM, победа/поражение).

3. **Telegram-бот и аналитика / Data Research**
   - Мгновенные уведомления в Telegram: «Игра найдена» (с обрезанным скриншотом), «Выбор героев начался — пора за ПК», «Додж 9/10», «Итоги матча».
   - Интерактивные команды: `/status`, `/pause`, `/resume`, `/stats`.
   - Реляционная БД **SQLite** (`queue_sessions`, `match_events`, `match_outcomes`, `detector_metrics`) + экспорт в **CSV** для Jupyter/Pandas.
   - Встроенный **статистический движок** (`analytics.py`) и генератор **Markdown-отчётов + HTML/SVG-дашборда** (`reporting.py`).

```mermaid
flowchart LR
    Screen["Экран Dota 2"] --> CV["CV-детектор<br/>(HSV + Template)"]
    CV --> FSM["Watcher FSM<br/>(watcher.py)"]
    GSI["Dota 2 GSI<br/>(HTTP JSON)"] --> FSM
    FSM --> Click["Safe Input<br/>(Jitter + Delay)"]
    FSM --> TG["Telegram Bot<br/>(Алерты + /pause /stats)"]
    FSM --> DB[("SQLite Telemetry<br/>4 таблицы")]
    DB --> DS["Analytics Engine<br/>(Z-test, Welch t, Bootstrap)"]
    DS --> Rep["Отчёты: MD, HTML+SVG, CSV"]
```

---

## 2. Связь с аналитикой и исследованием данных (Data Research)

Встроенный модуль `dotapick.analytics` позволяет проверять реальные исследовательские гипотезы на собственных данных:

| Гипотеза | Исследовательский вопрос | Статистический метод |
|---|---|---|
| **H1** | Влияет ли долгое ожидание в очереди на снижение винрейта? | Two-proportion Z-test (Short vs Long Queue) |
| **H2** | Есть ли «кривая усталости» (Session Fatigue) на 3+ игре подряд? | Two-proportion Z-test (Игры 1–2 vs Игры 3+) + KDA/GPM по номеру игры |
| **H3** | Насколько быстрее поиск в прайм-тайм (18:00–23:00)? | Welch's two-sample t-test + 95% Bootstrap CI |
| **EDA** | Какая роль (Core / Support / All Roles) даёт лучший баланс скорости поиска и винрейта? | Группировка по часам, ролям и вероятности доджа 9/10 |
| **CV Ops** | Насколько стабилен и быстр CV-детектор? | Распределение `frame_time_ms` и `confidence_score` |

---

## 3. Быстрый старт

### Установка
```bash
pip install -e .
# Для живого режима на рабочем столе (скриншоты + клики + OpenCV):
pip install -e ".[desktop]"
```

### Настройка Telegram-бота
1. Создайте бота через `@BotFather` и получите `BOT_TOKEN`.
2. Узнайте свой `CHAT_ID` (например, через `@userinfobot`).
3. Задайте переменные окружения:
```bash
export DOTAPICK_TELEGRAM_TOKEN="123456:ABC-DEF..."
export DOTAPICK_TELEGRAM_CHAT_ID="987654321"
```
4. Проверьте подключение:
```bash
python -m dotapick test-telegram
```

### Подключение официального Dota 2 GSI
```bash
python -m dotapick gsi-config
```
Скопируйте созданный файл `gamestate_integration_dotapick.cfg` в папку:
- **Windows:** `Steam/steamapps/common/dota 2 beta/game/dota/cfg/gamestate_integration/`
- **Linux:** `~/.local/share/Steam/steamapps/common/dota 2 beta/game/dota/cfg/gamestate_integration/`

### Запуск
```bash
# Боевой режим (отслеживание экрана + GSI + Telegram)
python -m dotapick run

# Безопасный тест без Dota 2 (dry-run с синтетическим кадром)
python -m dotapick run --dry-run

# Демо-пайплайн аналитики: генерация датасета за 60 дней + HTML-дашборд + MD + CSV
python -m dotapick demo

# Построение отчёта по вашей реальной БД
python -m dotapick report

# Обогащение данных из публичного OpenDota API (по вашему Steam32 account_id)
python -m dotapick import-opendota 123456789 --limit 50
```

---

## 4. Структура репозитория

```text
DotaPick/
├── config.example.yaml          # Пример конфигурации
├── pyproject.toml               # Зависимости и точка входа CLI
├── notebooks/
│   └── dotapick_research.ipynb  # Интерактивный Jupyter Notebook (EDA + гипотезы)
├── src/dotapick/
│   ├── config.py                # Pydantic-конфигурация + env-переменные
│   ├── models.py                # Доменные модели и состояния FSM
│   ├── storage.py               # SQLite-репозиторий телеметрии и экспорт CSV
│   ├── vision.py                # CV-детектор кнопки ACCEPT (HSV + Template)
│   ├── input_ctrl.py            # Безопасный кликер (Desktop + Dry-Run)
│   ├── gsi.py                   # Локальный сервер Dota 2 Game State Integration
│   ├── telegram_bot.py          # Telegram Bot API (алерты, скриншоты, команды)
│   ├── watcher.py               # Главный конечный автомат (FSM)
│   ├── analytics.py             # Статистический движок и проверка гипотез
│   ├── reporting.py             # Генератор MD-отчёта и HTML/SVG-дашборда
│   ├── simulator.py             # Генератор синтетической телеметрии + OpenDota
│   └── cli.py                   # CLI-интерфейс
└── tests/
    └── test_dotapick.py         # Модульные и интеграционные тесты
```
