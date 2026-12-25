# Лабораторная работа № 1. Разведочный анализ экспериментальных данных (EDA)
# в рамках CRISP-ML(Q). Вариант 16: файл ml-1-16.csv,
# предиктор — температура испытания (°C), отклик — прочность образца (МПа).
# Запуск: python lab1.py — рисунки в папке figures/, числа отчёта — на экран
# и в results.json.
import json
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIG = HERE / 'figures'
FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 13})
R = {}                                          # числа для отчёта

# 1. Загрузка данных: файл варианта лежит в архиве с данными всех вариантов
with zipfile.ZipFile(HERE / 'ML-1-2026.zip') as z:
    with z.open('ml-1-16.csv') as f:
        df = pd.read_csv(f)

# 2. Структура и типы переменных
print('Строк:', len(df), '| столбцов:', df.shape[1])
print(df.dtypes)
# лаборатория и оператор — категориальные признаки
df['lab'] = df['lab'].astype('category')
df['operator'] = df['operator'].astype('category')
print(df[['predictor', 'response']].describe().round(2))
print('Лаборатории:', df['lab'].value_counts().sort_index().to_dict())
print('Операторы:', df['operator'].value_counts().sort_index().to_dict())
R['n'] = len(df)
R['labs'] = {k: int(v) for k, v in df['lab'].value_counts().sort_index().items()}
R['operators'] = {k: int(v)
                  for k, v in df['operator'].value_counts().sort_index().items()}
R['describe'] = {c: {k: float(v) for k, v in df[c].describe().items()}
                 for c in ['predictor', 'response']}

# 3. Пропуски: сколько, в каких столбцах и лабораториях
na = df.isna().sum()
print('\nПропуски по столбцам:', na[na > 0].to_dict())
na_lab = df.groupby('lab', observed=True)['response'].apply(
    lambda s: int(s.isna().sum()))
print('Пропуски прочности по лабораториям:', na_lab.to_dict())
R['na_total'] = int(na.sum())
R['na_lab'] = na_lab.to_dict()
R['na_samples'] = df.loc[df['response'].isna(), 'sample_index'].tolist()

# Рисунок 1. Карта пропусков (тёмная клетка — пропуск) и пропуски по лабораториям
fig, ax = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={'width_ratios': [2, 1]})
cols = ['predictor', 'response', 'lab', 'operator']
n = len(df)
ax[0].imshow(df[cols].isna().T.to_numpy(), aspect='auto', cmap='Greys',
             interpolation='nearest', extent=[0.5, n + 0.5, len(cols) - 0.5, -0.5])
ax[0].set_yticks(range(len(cols)), cols)
ax[0].set_xlabel('номер образца (sample_index)')
ax[0].set_title('(а) карта пропусков')
na_lab.plot.bar(ax=ax[1], color='tab:gray', rot=0)
ax[1].set_xlabel('лаборатория')
ax[1].set_ylabel('пропусков прочности')
ax[1].set_title('(б) пропуски по лабораториям')
fig.tight_layout()
fig.savefig(FIG / 'fig1-missing.png', dpi=200)
plt.close(fig)

# 4. Распределения: гистограммы предиктора и отклика
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].hist(df['predictor'], bins=15, color='tab:blue', edgecolor='white')
ax[0].set_xlabel('температура, °C')
ax[0].set_ylabel('число образцов')
ax[1].hist(df['response'].dropna(), bins=25, color='tab:orange', edgecolor='white')
ax[1].set_xlabel('прочность, МПа')
ax[1].set_ylabel('число образцов')
fig.tight_layout()
fig.savefig(FIG / 'fig2-hist.png', dpi=200)
plt.close(fig)

# Рисунок 3. Диаграммы размаха (boxplot) прочности по лабораториям и операторам
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, col in zip(ax, ['lab', 'operator']):
    groups = [g['response'].dropna() for _, g in df.groupby(col, observed=True)]
    a.boxplot(groups, tick_labels=list(df[col].cat.categories))
    a.set_xlabel('лаборатория' if col == 'lab' else 'оператор')
    a.set_ylabel('прочность, МПа')
fig.tight_layout()
fig.savefig(FIG / 'fig3-box.png', dpi=200)
plt.close(fig)
R['median_lab'] = df.groupby('lab', observed=True)['response'].median().round(1).to_dict()
R['median_op'] = df.groupby('operator', observed=True)['response'].median().round(1).to_dict()

# 5. Выбросы и заведомо ошибочные значения


# 5.1. «Круглые» значения: остальные числа в файле записаны с 12–15 знаками после
# запятой, а эти — ровно целые; такие числа похожи на заглушки при вводе данных
def is_round(s):
    return s.notna() & (s == s.round())


rnd = is_round(df['predictor']) | is_round(df['response'])
show = ['sample_index', 'predictor', 'response', 'lab', 'operator']
R['round'] = df.loc[rnd, show].astype({'lab': str, 'operator': str}).to_dict('records')
print('\nКруглые значения:\n', df.loc[rnd, show])

# 5.2. Физически невозможные: прочность не бывает отрицательной
neg = df['response'] < 0
R['neg'] = int(neg.sum())
# граница по температуре — без образца 39 (−10 °C, −15 МПа): он отнесён к круглым
R['neg_t_min'] = float(df.loc[neg & ~rnd, 'predictor'].min())
above = df['predictor'] >= R['neg_t_min']
R['above_n'] = int(above.sum())
R['above_neg'] = int((above & neg).sum())
R['above_na'] = int((above & df['response'].isna()).sum())
print(f'Отрицательная прочность: {R["neg"]} образцов; без образца 39 все '
      f'{int((neg & ~rnd).sum())} — при T ≥ {R["neg_t_min"]:.1f} °C. '
      f'Из {R["above_n"]} строк с такой температурой {R["above_neg"]} отрицательные, '
      f'{R["above_na"]} — пропуски')

# 5.3. Статистические выбросы прочности по правилу межквартильного размаха (IQR):
# значения за пределами Q1 − 1,5·IQR … Q3 + 1,5·IQR
q1, q3 = df['response'].quantile([0.25, 0.75])
iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
out_iqr = (df['response'] < lo) | (df['response'] > hi)
R['iqr'] = {'q1': float(q1), 'q3': float(q3), 'lo': float(lo), 'hi': float(hi),
            'samples': df.loc[out_iqr, 'sample_index'].tolist()}
print(f'IQR: границы {lo:.1f}…{hi:.1f} МПа, выбросы — образцы {R["iqr"]["samples"]}')

# 5.4. Грубый выброс относительно тренда: прочность сильно зависит от температуры,
# поэтому значение, обычное для всей выборки, может быть выбросом при своей
# температуре. Прямая — по строкам без пропусков, круглых и отрицательных значений;
# s — стандартное отклонение остатков; выброс — |остаток| > 3s
ok = df['response'].notna() & ~rnd & ~neg
b = np.polyfit(df.loc[ok, 'predictor'], df.loc[ok, 'response'], 1)
res = df.loc[ok, 'response'] - np.polyval(b, df.loc[ok, 'predictor'])
s = np.sqrt((res ** 2).sum() / (ok.sum() - 2))
out_tr = res.index[np.abs(res) > 3 * s]
R['trend_n'] = int(ok.sum())
R['trend_s'] = float(s)
R['trend_out'] = df.loc[out_tr, show].astype({'lab': str, 'operator': str}).to_dict('records')
print(f'Грубые выбросы (строк для прямой: {R["trend_n"]}, |остаток| > 3s = {3 * s:.1f} МПа):')
print(df.loc[out_tr, ['sample_index', 'predictor', 'response']])

# Сводная разметка строк: первая подходящая причина
df['reason'] = ''
df.loc[df['response'].isna(), 'reason'] = 'пропуск прочности'
df.loc[(df['reason'] == '') & rnd, 'reason'] = 'круглое значение'
df.loc[(df['reason'] == '') & neg, 'reason'] = 'отрицательная прочность'
df.loc[out_tr, 'reason'] = 'грубый выброс'
R['reasons'] = df.loc[df['reason'] != '', 'reason'].value_counts().to_dict()
R['clean_n'] = int((df['reason'] == '').sum())
print('Аномалии по причинам:', R['reasons'], '| правдоподобных строк:', R['clean_n'])

# Рисунок 4. Диаграмма рассеяния «температура — прочность» с разметкой аномалий
fig, ax = plt.subplots(figsize=(10, 5))
good = df['reason'] == ''
ax.scatter(df.loc[good, 'predictor'], df.loc[good, 'response'], s=20, c='tab:blue',
           label='правдоподобные')
for reason, color, mark in [('отрицательная прочность', 'tab:orange', 's'),
                            ('круглое значение', 'tab:red', 'x'),
                            ('грубый выброс', 'tab:purple', 'D')]:
    part = df[df['reason'] == reason]
    ax.scatter(part['predictor'], part['response'], s=30, c=color, marker=mark,
               label=reason)
for t in df.loc[df['reason'] == 'пропуск прочности', 'predictor']:
    ax.axvline(t, color='gray', lw=0.8, ls=':')
ax.plot([], [], color='gray', lw=0.8, ls=':', label='пропуск прочности (температура)')
ax.axhline(0, color='black', lw=0.6)
ax.set_xlabel('температура, °C')
ax.set_ylabel('прочность, МПа')
ax.legend(fontsize=10)
fig.tight_layout()
fig.savefig(FIG / 'fig4-scatter.png', dpi=200)
plt.close(fig)

# 6. Гипотеза о форме зависимости: прямая и парабола по правдоподобным строкам
x, y = df.loc[good, 'predictor'].to_numpy(), df.loc[good, 'response'].to_numpy()
R['x_min'], R['x_max'], R['y_max'] = float(x.min()), float(x.max()), float(y.max())
R['r_xy'] = float(np.corrcoef(x, y)[0, 1])
fits = {}
for d in (1, 2):
    c = np.polyfit(x, y, d)
    rss = ((y - np.polyval(c, x)) ** 2).sum()
    fits[d] = {'coef': c[::-1].tolist(), 'R2': float(1 - rss / ((y - y.mean()) ** 2).sum()),
               'RMSE': float(np.sqrt(rss / len(x)))}
    print(f'Полином степени {d}: b0, b1, … = {np.round(c[::-1], 5)}, '
          f'R² = {fits[d]["R2"]:.3f}, RMSE = {fits[d]["RMSE"]:.2f} МПа')
R['fits'] = fits
print(f'Корреляция Пирсона (правдоподобные строки): {R["r_xy"]:.3f}')

# Рисунок 5. Правдоподобные данные с прямой и параболой
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.scatter(x, y, s=20, c='tab:blue', label='правдоподобные данные')
t = np.linspace(x.min(), x.max(), 200)
ax.plot(t, np.polyval(fits[1]['coef'][::-1], t), 'k--', label='прямая')
ax.plot(t, np.polyval(fits[2]['coef'][::-1], t), 'tab:red', label='парабола')
ax.set_xlabel('температура, °C')
ax.set_ylabel('прочность, МПа')
ax.legend()
fig.tight_layout()
fig.savefig(FIG / 'fig5-hypothesis.png', dpi=200)
plt.close(fig)

with open(HERE / 'results.json', 'w', encoding='utf-8') as out:
    json.dump(R, out, ensure_ascii=False, indent=1, default=float)
