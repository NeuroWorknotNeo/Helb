# Коробка vs эллипсоид: множества неопределённости в Markowitz++

Мини-исследование к статье S. Boyd, K. Johansson, R. Kahn, P. Schiele, T. Schmelzer,
*Markowitz Portfolio Construction at Seventy* (arXiv:2401.05080, JPM 2024).
В статье неопределённость прогноза среднего и ковариации задаётся **коробкой**
($|\delta_i|\le\rho_i$, $|\Delta_{ij}|\le\varrho\,s_is_j$). Здесь та же теория и те же эксперименты
повторены для **эллипсоида** ($\delta^T\Omega^{-1}\delta\le\kappa^2$, $\|D^{-1}\Delta D^{-1}\|_F\le\varrho$).

| файл | что внутри |
|---|---|
| [`theory.md`](theory.md) | вывод робастных формул для эллипса, сравнение с коробкой, калибровка $\kappa$, структура решений («эллипс = сжатие ковариации, коробка = сжатие среднего»), сложность |
| [`report.md`](report.md) | результаты экспериментов, чувствительность к $\kappa$ и $\Omega$, реальные данные, время, интерпретация и выводы |
| [`presentation/slides.pdf`](presentation/slides.pdf) | презентация (Beamer, 10 слайдов + 2 запасных, ~10 минут); исходник `slides.tex`, сборка: `pdflatex slides.tex` дважды |
| [`pdf/theory.pdf`](pdf/theory.pdf), [`pdf/report.pdf`](pdf/report.pdf) | теория и отчёт в PDF (LaTeX: pandoc + XeLaTeX), сборка — `pdf/build.sh` |
| `authors_patch/` | минимальный патч к `markowitz.py` авторов (листинг из приложения B статьи) — `ellipsoid.patch` |
| `mkell/` | код: данные и прогнозы (`data.py`), множества неопределённости и калибровки $\kappa$ (`uncertainty.py`), параметризованные (DPP) политики (`policies.py`), бэктест (`backtest.py`) |
| `experiments/` | `sweep.py` (все бэктесты), `analyze.py` (таблицы, графики), `scaling.py` (время решения), `runner.py` (параллельный запуск и кэш) |
| `tests/test_theory.py` | численная проверка всех утверждений из `theory.md` |
| `results/` | таблицы метрик (`tables/`) и графики (`figures/`) |

## Как запустить

```bash
pip install cvxpy clarabel numpy pandas scipy matplotlib tabulate pytest
```

```bash
./data/fetch_data.sh
```

```bash
python -m pytest tests -q
```

```bash
python experiments/sweep.py sp100 synthetic
```

```bash
python experiments/analyze.py sp100 synthetic
```

```bash
python experiments/scaling.py
```

Данные (`data/fetch_data.sh`): набор S&P100 из репозитория авторов
([cvxgrp/markowitz-reference](https://github.com/cvxgrp/markowitz-reference), 74 актива, 2000–2023, тикеры скрыты)
и наборы с реальными тикерами из [skfolio-datasets](https://github.com/skfolio/skfolio-datasets):
FTSE100 (64 актива, 2000–2023) и NASDAQ (1455 активов, 2018–2023).

Солвер — Clarabel (в статье MOSEK; лицензии нет). Код бэктеста и метрики взяты у авторов (Apache-2.0),
воспроизведение таблицы 1 статьи — в `report.md`.
