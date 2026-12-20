# Генетический алгоритм для задачи о рюкзаке 0/1

Курсовой проект № 118. Реализация, тесты и сценарии замеров. Нужен Python 3.10 или новее, внешних зависимостей нет.

## Запуск

Из корня репозитория:

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m knapsack_ga.experiments --quick
```

Быстрый опыт сохраняет результаты в `results/pilot/`.

## Полные замеры

```sh
PYTHONPATH=src python3 scripts/run_full_experiments.py
PYTHONPATH=src python3 -m knapsack_ga.benchmark --fetch
PYTHONPATH=src python3 scripts/run_followup.py
PYTHONPATH=src python3 scripts/validate_followup.py
PYTHONPATH=src python3 -m knapsack_ga.order_experiment
```

Для второй команды нужен интернет. Она загружает входы из [kplib](https://github.com/likr/kplib) (CC BY 4.0). Дополнительная серия использует её результаты. Выходные CSV и графики лежат в `results/`.

Опыт с перестановками сохраняет пары запусков в `results/item_order/runs.csv` и сводку в `results/item_order/summary.json`.
