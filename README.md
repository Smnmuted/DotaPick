# DotaPick

Утилита на Python для Dota 2: сама нажимает кнопку принятия матча, шлёт уведомление в Telegram и собирает статистику по поискам и сыгранным играм в локальную SQLite.

Делал для себя, чтобы можно было отойти от компа во время поиска и не словить бан поиска, а заодно собрать нормальные данные по времени ожидания, доджам 9/10 и тому, как проседает винрейт на 3-4 игре подряд.

## Как это работает

В память игры ничего не лезет и никаких инжектов нет, так что для VAC это безопасно:

- **Поиск кнопки по экрану (`vision.py`, `input_ctrl.py`)** - берёт центральную область экрана и ищет зелёную кнопку `ACCEPT` / `ПРИНЯТЬ` по цвету в HSV и геометрии (если нужно, можно подкинуть свой шаблон для OpenCV). Работает на 1080p/1440p/4K и любом языке клиента. Чтобы не кликало по случайным зелёным окнам, кнопка должна появиться на двух кадрах подряд, после чего идёт клик с небольшой случайной задержкой и смещением.
- **Dota 2 Game State Integration (`gsi.py`, `watcher.py`)** - поднимает локальный HTTP-сервер, куда сама Dota 2 шлёт JSON о текущем состоянии матча. Через GSI скрипт понимает, загрузились ли игроки в выбор героев или кто-то задоджил 9/10, а в конце матча записывает героя, K/D/A, GPM/XPM и исход.
- **Telegram-бот (`telegram_bot.py`)** - присылает уведомление, когда нашлась игра (с обрезанным скриншотом), когда начался пик героев, если кто-то не принял 9/10, и короткую сводку после матча. Под сообщениями есть inline-кнопки (`Пауза`, `Продолжить`, `Прогноз`, `Статистика`), плюс работают команды `/status`, `/pause`, `/resume`, `/stats` и `/predict`.
- **Прогноз и Tilt Guard (`predictor.py`)** - обучает лёгкую логистическую регрессию на NumPy по твоим сыгранным матчам (когда накопится 15+ игр) и оценивает ожидаемый винрейт следующей игры и риск тильта/усталости (`LOW` / `MEDIUM` / `HIGH`) с учётом лузстрика, номера игры в сессии и времени суток. Если риск высокий, бот после матча предложит нажать паузу.
- **Аналитика (`storage.py`, `analytics.py`, `reporting.py`)** - всё складывается в SQLite (`queue_sessions`, `match_events`, `match_outcomes`, `detector_metrics`). Можно выгрузить CSV, открыть готовый ноутбук `notebooks/dotapick_research.ipynb` или сгенерировать HTML-отчёт с графиками.

```mermaid
flowchart LR
    Screen[Экран Dota 2] --> CV[vision.py]
    CV --> FSM[watcher.py]
    GSI[Dota 2 GSI] --> FSM
    FSM --> Click[input_ctrl.py]
    FSM --> TG[Telegram]
    FSM --> DB[(SQLite)]
    DB --> Stats[analytics.py]
    Stats --> Out[HTML / MD / CSV / ipynb]
```

## Что считается в аналитике

В `analytics.py` и в ноутбуке [notebooks/dotapick_research.ipynb](notebooks/dotapick_research.ipynb) проверяются несколько простых гипотез по накопленным матчам:

- **Долгий поиск vs винрейт** - падает ли процент побед, если игру искало дольше медианы (Z-тест для долей).
- **Усталость за сессию** - как меняются винрейт, KDA и GPM на 1-2 игре по сравнению с 3+ игрой подряд.
- **Прайм-тайм (18:00-23:00) vs остальное время** - насколько реально быстрее ищет вечером (t-тест Уэлча + 95% bootstrap доверительный интервал).
- **Роли и доджи** - сравнение `Core` / `Support` / `All Roles` по времени поиска, частоте 9/10 и среднему GPM.
- **Метрики детектора** - сколько миллисекунд занимает обработка кадра и какая средняя уверенность распознавания.

## Установка и настройка

Требуется Python 3.11+.

```bash
pip install -e .
# Для работы с экраном и мышкой на десктопе:
pip install -e ".[desktop]"
# Если нужны графики в Jupyter (matplotlib + scipy):
pip install -e ".[viz]"
```

На Linux с Wayland (например, Fedora KDE) для скриншотов используется `spectacle` (на GNOME - `gnome-screenshot`, на Sway/Hyprland - `grim`), а для кликов нужен `ydotool`:

```bash
sudo dnf install ydotool
systemctl --user enable --now ydotool
```

### Telegram

1. Создайте бота через `@BotFather` и скопируйте токен.
2. Узнайте свой `chat_id` (например, через `@userinfobot`).
3. Скопируйте `config.example.yaml` в `config.yaml` (он в `.gitignore`) и впишите туда токен с `chat_id`, либо передайте через переменные окружения:

```bash
export DOTAPICK_TELEGRAM_TOKEN="123456:ABC-DEF..."
export DOTAPICK_TELEGRAM_CHAT_ID="987654321"
```

Проверка связи:

```bash
PYTHONPATH=src python3 -m dotapick test-telegram
```

### Dota 2 GSI

Сгенерируйте конфиг прямо в папку с Dota 2 (нужная директория создастся сама):

```bash
# Linux Steam:
PYTHONPATH=src python3 -m dotapick gsi-config -o ~/.local/share/Steam/steamapps/common/"dota 2 beta"/game/dota/cfg/gamestate_integration/gamestate_integration_dotapick.cfg
```

На Windows путь обычно такой: `Steam\steamapps\common\dota 2 beta\game\dota\cfg\gamestate_integration\gamestate_integration_dotapick.cfg`.

## Команды

```bash
# Основной запуск (отслеживание экрана + GSI + Telegram)
PYTHONPATH=src python3 -m dotapick run

# Тестовый прогон на синтетическом кадре без запущенной доты
PYTHONPATH=src python3 -m dotapick run --dry-run

# Сгенерировать демо-базу за 60 дней и собрать HTML/MD/CSV отчёт
PYTHONPATH=src python3 -m dotapick demo

# Собрать отчёт по своей реальной базе
PYTHONPATH=src python3 -m dotapick report

# Подтянуть прошлые публичные матчи из OpenDota по Steam32 account_id
PYTHONPATH=src python3 -m dotapick import-opendota 123456789 --limit 50

# Оценить прогноз винрейта и риск тильта перед следующей игрой
PYTHONPATH=src python3 -m dotapick predict --game-index 3 --role Core
```

## Тесты

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Файлы проекта

```text
DotaPick/
├── config.example.yaml
├── pyproject.toml
├── notebooks/
│   └── dotapick_research.ipynb
├── src/dotapick/
│   ├── config.py        # загрузка yaml и env-переменных
│   ├── models.py        # структуры данных и состояния FSM
│   ├── storage.py       # работа с SQLite и экспорт в CSV
│   ├── vision.py        # захват экрана и поиск кнопки ACCEPT
│   ├── input_ctrl.py    # клики мышкой + dry-run
│   ├── gsi.py           # локальный HTTP-приёмник Dota 2 GSI
│   ├── telegram_bot.py  # отправка сообщений/скриншотов и polling команд
│   ├── watcher.py       # основной цикл и переходы состояний
│   ├── predictor.py     # логистическая регрессия и Tilt Guard
│   ├── analytics.py     # расчёт метрик и стат. тестов
│   ├── reporting.py     # генерация Markdown и HTML/SVG дашборда
│   ├── simulator.py     # генератор синтетических данных + импорт OpenDota
│   └── cli.py           # CLI-команды
└── tests/
    └── test_dotapick.py
```
