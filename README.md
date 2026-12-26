# PCMConsistency_2026

Методы улучшения согласованности матриц парных сравнений (МПС): код, тестовые матрицы и результаты
расчётов к статье «Сравнение методов улучшения согласованности матриц парных сравнений».

*Methods for improving the consistency of pairwise comparison matrices: Python code, test matrices
and computational results.*

## Авторы

* А. А. Филиппов (A. A. Filippov), СПбПУ
* В. А. Пархоменко (V. A. Parkhomenko), СПбПУ

## Методы

| Метод | Источник | Команда `--method` |
|---|---|---|
| R4: наименьшее число изменений при CM ≤ α | Bozóki и др., 2015 | `lp4` |
| R4 в лексикографическом режиме | предложен в статье | `lp4 --lex` |
| R6: наименьшая CM при заданном числе изменений | Bozóki и др., 2015 | `lp6` |
| MILFP, линейный аналог R11 | Rácz, 2022 | `milfp` |
| MILFP с порогом | предложен в статье | `milfp-thr` |
| итеративный MILFP | предложен в статье | `milfp-iter` |
| градиентный | Magnot и др., 2022 | `gradient` |
| гибридный: позиции из R4, значения градиентным методом | предложен в статье | `hybrid` |

CM — индекс несогласованности Кочкодая, α — порог приемлемости, по умолчанию 0,1.
Номера моделей R4, R6, R11 — номера формул в статье Rácz (2022).

## Установка

Нужен Python 3.10 или новее. Команды для Windows (cmd):

```bat
git clone https://github.com/Artfilll/PCMConsistency_2026.git
cd PCMConsistency_2026
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
```

В Linux и macOS вместо `.venv\Scripts\activate` — `source .venv/bin/activate`.
Ожидаемый итог: `46 passed`.

## Использование

```bash
# индексы несогласованности и веса
python -m pcmc analyze examples/T.json
# коррекция матрицы
python -m pcmc reduce examples/T.json --method lp4 --lex
# ранжирование альтернатив с коррекцией
python -m pcmc rank examples/repo_xlsx_example.json --weights cogger_yu --correction lp4
# ввод своей матрицы с клавиатуры
python -m pcmc survey --out my.json
```

Матрицы читаются из JSON и CSV, форматы описаны в `pcmc/io.py`.

## Расчёты

```bash
python -m experiments.e1_magnot                      # таблицы Magnot и др.
python -m experiments.e2_racz                        # таблица 2 Rácz
python -m experiments.e3_compare --data data/epcm    # сравнение исходных методов
python -m experiments.e4_ranking                     # влияние коррекции на ранжирование
python -m experiments.e5_extensions                  # предложенные методы на EPCM
python -m experiments.e6_lazarenko                   # матрицы CoggerYuDecisionHelper
```

Полученные результаты лежат в `results/`.

## Состав

* `pcmc/` — программа;
* `experiments/` — расчёты;
* `tests/` — тесты;
* `examples/` — примеры входных файлов;
* `data/` — матрицы и их источники (`data/README.md`), все матрицы в одном файле: `data/matrices.xlsx`;
* `results/` — результаты расчётов.

## Источники

1. Bozóki S., Fülöp J., Poesz A. On reducing inconsistency of pairwise comparison matrices below an
   acceptance threshold // Central European Journal of Operations Research. 2015. Vol. 23, no. 4.
   P. 849–866. doi:10.1007/s10100-014-0346-7
2. Rácz A. Mixed-integer linear-fractional programming model and it's linear analogue for reducing
   inconsistency of pairwise comparison matrices // Information Sciences. 2022. Vol. 592.
   P. 192–205. doi:10.1016/j.ins.2022.01.077
3. Magnot J.-P., Mazurek J., Čerňanová V. A gradient method for inconsistency reduction of pairwise
   comparisons matrices. 2022. arXiv:2108.04034
4. Cogger K. O., Yu P. L. Eigenweight vectors and least-distance approximation for revealed
   preference in pairwise weight ratios // Journal of Optimization Theory and Applications. 1985.
   Vol. 46, no. 4. P. 483–491. doi:10.1007/BF00939153
5. Lazarenko A. A., Parkhomenko V. A. CoggerYuDecisionHelper.
   https://github.com/Th3Spac3/CoggerYuDecisionHelper

## Лицензия

Код распространяется по лицензии GPL-3.0 (файл `LICENSE`): часть логики перенесена из проекта
CoggerYuDecisionHelper с той же лицензией.

Лицензия не распространяется на тестовые матрицы в `data/` и `examples/` и на опубликованные значения
в `data/reference/`. Они взяты из статей и открытых коллекций и остаются под лицензией их авторов.
Источник каждой матрицы указан в `data/README.md`.
