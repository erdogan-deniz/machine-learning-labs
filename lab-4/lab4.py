# Лабораторная работа № 4. Модели кластеризации: k-средних, иерархическая (метод Уорда), DBSCAN.
# Вариант 16: файл cls-3-16.csv, признаки current и speed, метка класса quality (good / defective)
# используется только для внешних метрик качества.
# Запуск: python -X utf8 lab4.py — строит рисунки в папке figures/ и печатает все числа отчёта.
import json
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             normalized_mutual_info_score, silhouette_score)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
FIG = HERE / 'figures'
FIG.mkdir(exist_ok=True)
SEED = 16                     # номер варианта — зерно генератора, результаты воспроизводимы
FEATURES = ['current', 'speed']
KS = range(2, 11)             # перебираемое число кластеров
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 15, 'legend.fontsize': 12})
COMMA = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ','))    # десятичная запятая на осях


def commas(*axes):
    for a in axes:
        a.xaxis.set_major_formatter(COMMA)
        a.yaxis.set_major_formatter(COMMA)


# 1. Загрузка данных (тот же файл, что в ЛР-3; архив lab-4-data.zip лежит рядом с программой)
with zipfile.ZipFile(HERE / 'lab-4-data.zip') as z:
    name = next(n for n in z.namelist() if n.endswith('/cls-3-16.csv'))
    with z.open(name) as f:
        df = pd.read_csv(f)
X_raw = df[FEATURES].to_numpy()
y = (df['quality'] == 'defective').astype(int).to_numpy()     # метки — только для ARI и NMI
n = len(df)
print('Данные:', n, 'строк; классы:', df['quality'].value_counts().to_dict())

# 2. Предварительный анализ: пропуски, повторы, выбросы по правилу 1,5 IQR, «круглые»
# значения (округлены до сотых — ровно целое число случайно встречается с вероятностью 1/100)
print('Пропусков:', int(df.isna().sum().sum()),
      '; повторяющихся строк:', int(df.duplicated().sum()))
for c in FEATURES:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
    print(f'{c}: {df[c].min():.2f}…{df[c].max():.2f}, стандартное отклонение {df[c].std():.2f},'
          f' выбросов {n_out}, целых значений {int((df[c] == df[c].round()).sum())}')
# Равномерность: число точек в 7 равных интервалах каждого признака
hist = {c: np.histogram(df[c], bins=7)[0].tolist() for c in FEATURES}
print('Число точек в 7 равных интервалах:', hist)

# Масштабирование: стандартное отклонение current в 17 раз больше, чем speed, а все три метода
# работают с евклидовыми расстояниями — без масштабирования speed почти не влиял бы на результат
X = StandardScaler().fit_transform(X_raw)


def scores(Xs, labels):
    """Внутренние (SS, CH) и внешние (ARI, NMI) метрики. Шум DBSCAN (метка −1) в SS и CH
    не учитывается, в ARI и NMI считается отдельной группой."""
    keep = labels != -1
    k = len(set(labels[keep]))
    ss = silhouette_score(Xs[keep], labels[keep]) if k > 1 else np.nan
    ch = calinski_harabasz_score(Xs[keep], labels[keep]) if k > 1 else np.nan
    return {'k': k, 'noise': int((~keep).sum()), 'SS': ss, 'CH': ch,
            'ARI': adjusted_rand_score(y, labels), 'NMI': normalized_mutual_info_score(y, labels)}


# 3–4. Подбор числа кластеров k для k-средних и иерархической кластеризации (метод Уорда:
# на каждом шаге объединяются два кластера, при которых меньше всего растёт внутрикластерная
# сумма квадратов WCSS — та же величина, которую минимизирует k-средних)
sel = []
for k in KS:
    km = KMeans(k, n_init=10, random_state=SEED).fit(X)
    wd = AgglomerativeClustering(k, linkage='ward').fit_predict(X)
    sel.append({'k': k, 'WCSS': km.inertia_,
                'SS_km': silhouette_score(X, km.labels_),
                'CH_km': calinski_harabasz_score(X, km.labels_),
                'SS_w': silhouette_score(X, wd), 'CH_w': calinski_harabasz_score(X, wd)})
sel = pd.DataFrame(sel).set_index('k')
print('\nПодбор k:')
print(sel.round(3).to_string())
K_BEST = int(sel['SS_km'].idxmax())       # наибольший средний силуэт
print('Наибольший силуэт: k =', K_BEST, '; у метода Уорда: k =', int(sel['SS_w'].idxmax()))
print('Наибольший CH: k-средних k =', int(sel['CH_km'].idxmax()),
      '; Уорд k =', int(sel['CH_w'].idxmax()))

# Рисунок 2. Графики для подбора k
fig, ax = plt.subplots(1, 3, figsize=(14, 4.8))
ks = list(KS)
for a, col, t in ((ax[0], 'WCSS', 'а) WCSS k-средних (метод локтя)'),
                  (ax[1], 'SS_km', 'б) средний силуэт SS'),
                  (ax[2], 'CH_km', 'в) индекс Калински — Харабаса CH')):
    a.plot(ks, sel[col], 'o-', color='tab:blue', label='k-средних')
    if col != 'WCSS':
        a.plot(ks, sel[col.replace('km', 'w')], 's--', color='tab:orange', label='метод Уорда')
    a.set_title(t, fontsize=14)
    a.set_xlabel('Число кластеров k')
    a.grid(alpha=0.3)
commas(*ax)
fig.legend(*ax[1].get_legend_handles_labels(), loc='lower center', ncol=2)   # легенда под графиками
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(FIG / 'fig2-choose-k.png', dpi=200)
plt.close(fig)

# Модели с выбранным k
labels = {}
labels['k-средних'] = KMeans(K_BEST, n_init=10, random_state=SEED).fit_predict(X)
labels['Метод Уорда'] = AgglomerativeClustering(K_BEST, linkage='ward').fit_predict(X)
ari_km_w = adjusted_rand_score(labels['k-средних'], labels['Метод Уорда'])
print('ARI между k-средних и методом Уорда:', round(ari_km_w, 3))

# Рисунок 3. Дендрограмма метода Уорда с сечением на уровне K_BEST кластеров:
# сечение проходит между высотами (K_BEST − 1)-го и K_BEST-го объединений с конца
Z = linkage(X, method='ward')
cut = (Z[-K_BEST, 2] + Z[-K_BEST + 1, 2]) / 2
fig, ax = plt.subplots(figsize=(12, 4.5))
dendrogram(Z, ax=ax, no_labels=True, color_threshold=cut, above_threshold_color='grey')
ax.axhline(cut, color='black', lw=1, ls='--', label=f'сечение: {K_BEST} кластера')
ax.set_ylabel('Расстояние объединения')
ax.yaxis.set_major_formatter(COMMA)
ax.legend()
fig.tight_layout()
fig.savefig(FIG / 'fig3-dendrogram.png', dpi=200)
plt.close(fig)
print('Высоты последних объединений:', np.round(Z[-7:, 2], 2).tolist(), '; сечение', round(cut, 2))

# DBSCAN. min_samples — минимальное число точек (включая саму точку) в eps-окрестности ядерной
# точки; взято 5 — значение по умолчанию в scikit-learn, около рекомендуемого
# 2 × число признаков = 4. eps — радиус окрестности; подбирается по графику расстояний
# до 5-й ближайшей точки, считая саму точку
MS = 5
dist5 = np.sort(NearestNeighbors(n_neighbors=MS).fit(X).kneighbors(X)[0][:, -1])
print('Расстояние до 5-й точки: перцентили 10, 50, 80, 90, 95 % =',
      np.round(np.percentile(dist5, [10, 50, 80, 90, 95]), 3).tolist())
grid = [(eps, ms) for ms in (5, 10) for eps in (0.25, 0.30, 0.35)]
db = {(eps, ms): DBSCAN(eps=eps, min_samples=ms).fit_predict(X) for eps, ms in grid}
for (eps, ms), lab in db.items():
    s = scores(X, lab)
    print(f'DBSCAN eps = {eps}, min_samples = {ms}: кластеров {s["k"]}, шум {s["noise"]}, '
          f'ARI {s["ARI"]:.3f}')
# «Колено» графика есть только у последних краевых точек, eps по нему даёт один кластер;
# 0,30 — наибольшее значение сетки, при котором кластеров больше одного
EPS = 0.30
labels['DBSCAN'] = db[(EPS, MS)]
db_sizes = np.bincount(labels['DBSCAN'][labels['DBSCAN'] >= 0]).tolist()
print('Размеры кластеров DBSCAN:', db_sizes)

# Чувствительность к масштабу: k-средних при k = 2 на масштабированных и исходных признаках.
# На масштабированных признаках сравниваются два разреза — по speed и по current
km2 = KMeans(2, n_init=10, random_state=SEED).fit(X)
labels['k-средних, k = 2'] = km2.labels_
# разрез по current: начальные центры слева и справа по оси current
km2_cur = KMeans(2, init=np.array([[-1.0, 0.0], [1.0, 0.0]]), n_init=1).fit(X)
print(f'WCSS при k = 2: разрез k-средних {km2.inertia_:.1f}, '
      f'разрез по current {km2_cur.inertia_:.1f}')
km2_raw = KMeans(2, n_init=10, random_state=SEED).fit(X_raw)
labels['k-средних, k = 2, без масштабирования'] = km2_raw.labels_
raw_mid = km2_raw.cluster_centers_[:, 0].mean()
ss_raw_own = silhouette_score(X_raw, km2_raw.labels_)
print(f'Без масштабирования: граница current ≈ {raw_mid:.1f}, силуэт в исходных единицах '
      f'{ss_raw_own:.3f}')

# 5. Качество моделей. Внутренние метрики считаются на масштабированных признаках у всех моделей
table = pd.DataFrame({name: scores(X, lab) for name, lab in labels.items()}).T
print('\nКачество моделей:')
print(table.round(3).to_string())
centers = pd.DataFrame(X_raw).groupby(labels['k-средних']).mean().round(1).values.tolist()
print('Центры k-средних (current, speed):', centers)

# Функция связи при иерархической кластеризации (к контрольному вопросу 3)
links, sizes = {}, {}
for lk in ('ward', 'complete', 'average', 'single'):
    lab = AgglomerativeClustering(K_BEST, linkage=lk).fit_predict(X)
    links[lk] = scores(X, lab)
    sizes[lk] = np.bincount(lab).tolist()
print('Функции связи при k =', K_BEST, ':',
      {lk: {m: round(s[m], 3) for m in ('SS', 'ARI')} for lk, s in links.items()})
print('Размеры кластеров:', sizes)

# Рисунок 1. Данные: классы на плоскости признаков и распределения признаков
CLS = {0: ('tab:blue', 'годные (good)'), 1: ('tab:red', 'брак (defective)')}
fig, ax = plt.subplots(1, 3, figsize=(13, 4), gridspec_kw={'width_ratios': [2, 1, 1]})
for k, (c, lab) in CLS.items():
    ax[0].scatter(X_raw[y == k, 0], X_raw[y == k, 1], s=14, c=c, label=lab)
ax[0].set_xlabel('current')
ax[0].set_ylabel('speed')
ax[0].set_ylim(1.5, 11.3)
ax[0].legend(ncol=2, loc='upper center')
ax[0].set_title('а) классы на плоскости признаков')
for a, c, t in ((ax[1], 'current', 'б) current'), (ax[2], 'speed', 'в) speed')):
    a.hist(df[c], bins=7, color='grey', edgecolor='black')
    a.set_title(t)
    a.set_ylabel('Число точек')
for a in ax:
    a.grid(alpha=0.3)
commas(*ax)
fig.tight_layout()
fig.savefig(FIG / 'fig1-data.png', dpi=200)
plt.close(fig)


def draw(a, lab, s=12, cmap=plt.cm.tab10):
    """Точки, раскрашенные по кластерам; шум DBSCAN — чёрные крестики."""
    for j, cl in enumerate(sorted(set(lab))):
        m = lab == cl
        if cl == -1:
            a.scatter(X_raw[m, 0], X_raw[m, 1], s=s + 10, c='black', marker='x')
        else:
            a.scatter(X_raw[m, 0], X_raw[m, 1], s=s, color=cmap(j % cmap.N))


# Рисунок 4. DBSCAN: график расстояний до 5-й точки и разбиения при разных параметрах
fig = plt.figure(figsize=(12, 9))
a0 = fig.add_subplot(2, 4, 1)
a0.plot(dist5)
a0.axhline(EPS, color='black', lw=0.8, ls='--')
a0.set_title('а) расстояние до 5-й точки', fontsize=14)
a0.set_xlabel('Точки по возрастанию')
a0.set_ylabel('Расстояние')
a0.grid(alpha=0.3)
commas(a0)
for p, (eps, ms) in zip([2, 3, 4, 6, 7, 8], grid):
    a = fig.add_subplot(2, 4, p)
    draw(a, db[(eps, ms)], s=8, cmap=plt.cm.tab20)
    s = scores(X, db[(eps, ms)])
    a.set_title(f'eps = {eps:.2f}, min_samples = {ms}\nкластеров {s["k"]}, шум {s["noise"]}'
                .replace('.', ','), fontsize=15)
    a.set_xlabel('current', fontsize=14)
    a.set_ylabel('speed', fontsize=14)
    a.tick_params(labelsize=12)
    commas(a)
fig.tight_layout()
fig.savefig(FIG / 'fig4-dbscan.png', dpi=200)
plt.close(fig)

# Рисунок 5. Истинные классы и разбиения на кластеры в пространстве признаков
fig, ax = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True)
for k, (c, lab) in CLS.items():
    ax[0, 0].scatter(X_raw[y == k, 0], X_raw[y == k, 1], s=12, c=c)
ax[0, 0].set_title('Истинные классы', fontsize=14)
for a, (name, lab) in zip(ax.flat[1:], labels.items()):
    draw(a, lab)
    title = {'k-средних': f'k-средних, k = {K_BEST}', 'Метод Уорда': f'Метод Уорда, k = {K_BEST}',
             'DBSCAN': f'DBSCAN, eps = {EPS:.2f}, min_samples = {MS}'.replace('.', ',')
             }.get(name, name)
    a.set_title(title.replace(', без', ',\nбез'), fontsize=14)
for a in ax.flat:
    a.grid(alpha=0.3)
for a in ax[1]:
    a.set_xlabel('current')
for a in ax[:, 0]:
    a.set_ylabel('speed')
commas(*ax.flat)
fig.tight_layout()
fig.savefig(FIG / 'fig5-partitions.png', dpi=200)
plt.close(fig)

# Числа для отчёта
res = {'n': n, 'classes': df['quality'].value_counts().to_dict(), 'hist': hist,
       'sd': df[FEATURES].std().to_dict(),
       'range': {c: [df[c].min(), df[c].max()] for c in FEATURES},
       'sel': sel.reset_index().to_dict('records'), 'k_best': K_BEST,
       'ari_km_w': ari_km_w, 'centers': centers,
       'dend_last': Z[-7:, 2].tolist(), 'cut': cut,
       'dist5_pct': np.percentile(dist5, [10, 50, 80, 90, 95]).tolist(), 'eps': EPS, 'ms': MS,
       'dbscan_grid': [{'eps': e, 'ms': m, **scores(X, db[(e, m)])} for e, m in grid],
       'wcss2': [km2.inertia_, km2_cur.inertia_], 'raw_mid': raw_mid, 'ss_raw_own': ss_raw_own,
       'table': table.to_dict('index'), 'links': links, 'link_sizes': sizes, 'db_sizes': db_sizes}
with open(HERE / 'results.json', 'w', encoding='utf-8') as out:
    json.dump(res, out, ensure_ascii=False, indent=1, default=float)
