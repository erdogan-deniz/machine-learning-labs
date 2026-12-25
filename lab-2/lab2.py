# Лабораторная работа № 2. Однофакторные регрессионные модели: линейная и полиномиальная.
# Вариант 16: файл ml-1-16.csv, предиктор — температура испытания (°C), отклик — прочность (МПа).
# Запуск: python lab2.py — строит рисунки в папке figures/ и печатает все числа отчёта.
import json
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
FIG = HERE / 'figures'
FIG.mkdir(exist_ok=True)
DEGREES = range(1, 7)               # степени полинома: 1 — линейная модель, 2…6 — полиномиальные
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 13})

# 1. Загрузка данных: файл варианта лежит в архиве с данными всех вариантов
with zipfile.ZipFile(HERE / 'ML-1-2026.zip') as z:
    with z.open('ml-1-16.csv') as f:
        raw = pd.read_csv(f)
print('Исходные данные:', raw.shape[0], 'строк')
print(raw[['predictor', 'response']].describe().round(2))

# 2. Обработка данных: каждое правило помечает строки-артефакты, причина — в столбце reason
df = raw.copy()
df['reason'] = ''

# 2.1. Пропуск прочности — строку не к чему приложить, удаляем
df.loc[df['response'].isna(), 'reason'] = 'пропуск прочности'


# 2.2. Целые «круглые» значения: измеренная величина почти никогда не бывает ровно целой —
# такие числа похожи на заглушки при вводе данных (−10 °C, 600 МПа)
def is_round(s):
    return s.notna() & (s == s.round())


rest = df['reason'] == ''
round_val = is_round(df['predictor']) | is_round(df['response'])
df.loc[rest & round_val, 'reason'] = 'круглое значение'

# 2.3. Отрицательная прочность физически невозможна
rest = df['reason'] == ''
df.loc[rest & (df['response'] < 0), 'reason'] = 'отрицательная прочность'

# 2.4. Грубый выброс: остаток линейной модели больше трёх стандартных отклонений остатков
rest = df['reason'] == ''
x0, y0 = df.loc[rest, 'predictor'], df.loc[rest, 'response']
b = np.polyfit(x0, y0, 1)
resid0 = y0 - np.polyval(b, x0)
s0 = np.sqrt((resid0 ** 2).sum() / (len(resid0) - 2))
df.loc[resid0[np.abs(resid0) > 3 * s0].index, 'reason'] = 'выброс (остаток > 3s)'

print('\nУдалено по причинам:')
print(df.loc[df['reason'] != '', 'reason'].value_counts())
print('Образцы — круглые значения и выбросы:')
print(df.loc[df['reason'].isin(['круглое значение', 'выброс (остаток > 3s)']),
             ['sample_index', 'predictor', 'response', 'reason']].round(1).to_string(index=False))

clean = df[df['reason'] == ''].sort_values('predictor')
x, y = clean['predictor'].to_numpy(), clean['response'].to_numpy()
n = len(x)
neg_t = df.loc[df['reason'] == 'отрицательная прочность', 'predictor']
print(f'\nОсталось {n} образцов, температура {x.min():.1f}…{x.max():.1f} °C; '
      f'отрицательная прочность — при T от {neg_t.min():.1f} °C')

# Рисунок 1. Исходные данные с артефактами и без
fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
ok = df['reason'] == ''
ax[0].scatter(df.loc[ok, 'predictor'], df.loc[ok, 'response'], s=18, c='tab:blue',
              label='оставлены')
for reason, color, mark in [('отрицательная прочность', 'tab:orange', 's'),
                            ('круглое значение', 'tab:red', 'x'),
                            ('выброс (остаток > 3s)', 'tab:purple', 'D')]:
    part = df[df['reason'] == reason]
    ax[0].scatter(part['predictor'], part['response'], s=24, c=color, marker=mark, label=reason)
miss = df[df['reason'] == 'пропуск прочности']
# пропуски прочности — вертикальные штрихи на их температуре
for t in miss['predictor']:
    ax[0].axvline(t, color='grey', lw=0.6, ls=':')
ax[0].plot([], [], color='grey', lw=0.6, ls=':', label='пропуск прочности')
ax[0].set_title('а) исходные данные, 80 образцов')
ax[0].legend(fontsize=10)
ax[1].scatter(x, y, s=18, c='tab:blue')
ax[1].set_title(f'б) после обработки, {n} образцов')
for a in ax:
    a.set_xlabel('Температура, °C')
    a.set_ylabel('Прочность, МПа')
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / 'fig1-data.png', dpi=200)
plt.close(fig)

# 3–4. Линейная и полиномиальные модели: numpy.polyfit находит коэффициенты методом наименьших
# квадратов, poly1d превращает их в функцию T → σ. coef — коэффициенты b0, b1, …, bd
models = {d: np.poly1d(np.polyfit(x, y, d)) for d in DEGREES}
coef = {d: models[d].coeffs[::-1] for d in DEGREES}          # polyfit отдаёт их от старшего к младшему
for d in (1, 2):
    print(f'd = {d}: коэффициенты b0…b{d} =', np.round(coef[d], 5))


# 6. Качество моделей. k = d + 1 — число коэффициентов модели
def loocv_rmse(d):
    """Скользящий контроль: каждая точка по очереди исключается, модель строится на остальных
    и предсказывает исключённую. RMSE этих ошибок показывает качество на новых данных."""
    errors = []
    for i in range(n):
        keep = np.arange(n) != i
        m = np.poly1d(np.polyfit(x[keep], y[keep], d))
        errors.append(y[i] - m(x[i]))
    return np.sqrt(np.mean(np.square(errors)))


rows = []
for d, m in models.items():
    e = y - m(x)                                             # остатки
    rss = np.sum(e ** 2)
    k = d + 1
    r2 = 1 - rss / np.sum((y - y.mean()) ** 2)
    rows.append({'d': d,
                 'R2': r2,
                 # скорректированный R²: штраф за число коэффициентов
                 'R2adj': 1 - (1 - r2) * (n - 1) / (n - k),
                 'RMSE': np.sqrt(rss / n),
                 'AIC': n * np.log(rss / n) + 2 * k,
                 'BIC': n * np.log(rss / n) + k * np.log(n),
                 'RMSE_LOOCV': loocv_rmse(d),
                 # критерий Шапиро — Уилка: нормально ли распределены остатки
                 'SW_p': stats.shapiro(e).pvalue})
table = pd.DataFrame(rows).set_index('d')
print('\nКачество моделей:')
print(table.round(4).to_string())
best = {c: int(table[c].idxmin()) for c in ('AIC', 'BIC', 'RMSE_LOOCV')}
best['R2adj'] = int(table['R2adj'].idxmax())
print('Лучшая степень по критериям:', best)

# Рисунок 2. Аппроксимирующие кривые всех моделей
grid = np.linspace(x.min(), x.max(), 300)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.scatter(x, y, s=18, c='black', label='данные', zorder=3)
styles = ['-', '--', '-.', ':', '--', '-']                  # разные линии: кривые 2–5 почти совпадают
for (d, m), ls in zip(models.items(), styles):
    ax.plot(grid, m(grid), lw=1.4, ls=ls, label=f'd = {d}')
ax.set_xlabel('Температура, °C')
ax.set_ylabel('Прочность, МПа')
ax.legend(ncol=2, fontsize=11)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / 'fig2-curves.png', dpi=200)
plt.close(fig)

# Рисунки 3 и 4. Остатки и квантильные (QQ) графики для каждой модели
fig_r, ax_r = plt.subplots(2, 3, figsize=(10, 5.6), sharey=True)
fig_q, ax_q = plt.subplots(2, 3, figsize=(10, 5.6))
for a_r, a_q, (d, m) in zip(ax_r.flat, ax_q.flat, models.items()):
    e = y - m(x)
    a_r.scatter(x, e, s=12)
    a_r.axhline(0, color='black', lw=0.8)
    a_r.set_title(f'd = {d}')
    a_r.grid(alpha=0.3)
    stats.probplot(e, dist='norm', plot=a_q)                 # квантили остатков против нормальных
    a_q.set_title(f'd = {d}')
    a_q.set_xlabel('Теоретические квантили')
    a_q.set_ylabel('Квантили остатков')
    a_q.get_lines()[0].set_markersize(3)
    a_q.grid(alpha=0.3)
for a in ax_r[1]:
    a.set_xlabel('Температура, °C')
for a in ax_r[:, 0]:
    a.set_ylabel('Остаток, МПа')
for f, name in ((fig_r, 'fig3-residuals.png'), (fig_q, 'fig4-qq.png')):
    f.tight_layout()
    f.savefig(FIG / name, dpi=200)
    plt.close(f)

# Рисунок 5. Ошибка на обучающих данных и на скользящем контроле в зависимости от степени
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(table.index, table['RMSE'], 'o-', label='RMSE на обучающих данных')
ax.plot(table.index, table['RMSE_LOOCV'], 's-', label='RMSE скользящего контроля')
ax.set_xlabel('Степень полинома d')
ax.set_ylabel('RMSE, МПа')
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / 'fig5-degree.png', dpi=200)
plt.close(fig)

# 8. Применимость: где парабола (лучшая модель) достигает минимума и уходит ниже нуля
c2 = coef[2]
vertex = -c2[1] / (2 * c2[2])
roots = np.sort(models[2].roots.real)
pred_int = 1.96 * np.sqrt(np.sum((y - models[2](x)) ** 2) / (n - 3))
print(f'\nПарабола: минимум при T = {vertex:.0f} °C, σ < 0 на {roots[0]:.0f}…{roots[1]:.0f} °C; '
      f'разброс точек вокруг кривой ±{pred_int:.1f} МПа (95 %)')
for t in (0, 250, 300):
    print(f'T = {t} °C: ' + ', '.join(f'd = {d}: {models[d](t):.0f}' for d in (1, 2, 6)) + ' МПа')

# Числа для отчёта
removed = df.loc[df['reason'] != '', 'reason'].value_counts().to_dict()
special = df.loc[df['reason'].isin(['круглое значение', 'выброс (остаток > 3s)']),
                 ['sample_index', 'predictor', 'response', 'reason']]
with open(HERE / 'results.json', 'w', encoding='utf-8') as out:
    json.dump({'n_raw': len(raw), 'n': n, 'x_min': x.min(), 'x_max': x.max(), 'neg_t_min': neg_t.min(),
               'y_max': y.max(), 'raw_t_max': raw['predictor'].max(),
               'removed': removed, 'special': special.to_dict('records'), 'outlier_s': s0,
               'coef': {d: coef[d].tolist() for d in DEGREES},
               'table': table.reset_index().to_dict('records'), 'best': best,
               'vertex': vertex, 'roots': roots.tolist(), 'pred_int': pred_int,
               'extrap': {t: {d: float(models[d](t)) for d in DEGREES} for t in (0, 250, 300)}},
              out, ensure_ascii=False, indent=1, default=float)
