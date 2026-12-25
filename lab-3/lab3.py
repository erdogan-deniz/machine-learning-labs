# Лабораторная работа № 3. Модели бинарной классификации: логистическая регрессия, SVM,
# дерево решений. Вариант 16: файл cls-3-16.csv, признаки current и speed,
# метка класса quality (good / defective).
# Запуск: python -X utf8 lab3.py — строит рисунки в папке figures/ и печатает все числа отчёта.
import json
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.ticker import FuncFormatter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text

HERE = Path(__file__).resolve().parent
FIG = HERE / 'figures'
FIG.mkdir(exist_ok=True)
SEED = 16                     # номер варианта — зерно генератора, результаты воспроизводимы
FEATURES = ['current', 'speed']
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 15, 'legend.fontsize': 12})
COMMA = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ','))    # десятичная запятая на осях


def commas(*axes):
    for a in axes:
        a.xaxis.set_major_formatter(COMMA)
        a.yaxis.set_major_formatter(COMMA)


# 1. Загрузка данных: файл варианта лежит в архиве с данными всех вариантов lab-3-data.zip,
# архив должен лежать рядом с программой
with zipfile.ZipFile(HERE / 'lab-3-data.zip') as z:
    name = next(n for n in z.namelist() if n.endswith('/cls-3-16.csv'))
    with z.open(name) as f:
        df = pd.read_csv(f)
print('Данные:', df.shape[0], 'строк; классы:', df['quality'].value_counts().to_dict())

# 2. Предварительный анализ: пропуски, повторы, выбросы, «круглые» значения
print('Пропусков:', int(df.isna().sum().sum()),
      '; повторяющихся строк:', int(df.duplicated().sum()))


def far_out(s):
    """Правило ящика с усами: значение дальше 1,5 IQR от квартилей — выброс."""
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)


outliers = {c: int(far_out(df[c]).sum()) for c in FEATURES}
print('Выбросов по правилу 1,5 IQR:', outliers)
# Внутри классов: точки, далёкие от своего класса по current, лежат в области чужого класса
cls_out = []
for q, part in df.groupby('quality'):
    far = part[far_out(part['current'])]
    cls_out += [{'row': int(i), 'quality': q, 'current': r.current, 'speed': r.speed}
                for i, r in far.iterrows()]
print('Выбросы по current внутри классов:', cls_out)
# Значения округлены до сотых, поэтому ровно целое число встречается случайно
# с вероятностью 1/100
round_cnt = {c: int((df[c] == df[c].round()).sum()) for c in FEATURES}
print('Целых значений:', round_cnt, '; ожидается случайно около', len(df) * 0.01)
print('Отрицательных значений:', (df[FEATURES] < 0).sum().to_dict())
print(df.groupby('quality')[FEATURES].agg(['mean', 'std']).round(2))

# Положительный класс (1) — брак: модель нужна, чтобы находить бракованные изделия
X = df[FEATURES].to_numpy()
y = (df['quality'] == 'defective').astype(int).to_numpy()

# Обучающая (70 %) и тестовая (30 %) выборки со стратификацией: доли классов в них одинаковые
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
print(f'Обучающая выборка: {len(y_tr)}, тестовая: {len(y_te)}')

# Рисунок 1. Классы на плоскости признаков и диаграммы размаха признаков по классам
COL = {0: 'tab:blue', 1: 'tab:red'}
LAB = {0: 'годные (good)', 1: 'брак (defective)'}
fig, ax = plt.subplots(1, 3, figsize=(12, 4), gridspec_kw={'width_ratios': [2, 1, 1]})
for k in (0, 1):
    ax[0].scatter(X[y == k, 0], X[y == k, 1], s=14, c=COL[k], label=LAB[k])
ax[0].set_xlabel('current')
ax[0].set_ylabel('speed')
ax[0].set_ylim(1.5, 11.3)                                   # место для легенды над точками
ax[0].legend(ncol=2, loc='upper center')
ax[0].set_title('а) классы на плоскости признаков')
for a, j, t in ((ax[1], 0, 'б) current'), (ax[2], 1, 'в) speed')):
    a.boxplot([X[y == 0, j], X[y == 1, j]], tick_labels=['good', 'defective'])
    a.set_title(t)
for a in ax:
    a.grid(alpha=0.3)
commas(ax[0])
for a in ax[1:]:                    # по оси x — подписи классов, запятая только по оси y
    a.yaxis.set_major_formatter(COMMA)
fig.tight_layout()
fig.savefig(FIG / 'fig1-data.png', dpi=200)
plt.close(fig)

# 3. Модели. Признаки масштабируются (среднее 0, стандартное отклонение 1) по обучающей
# выборке: current измеряется сотнями, speed — единицами, без масштабирования SVM
# и сравнение коэффициентов искажаются. Дерево решений масштаб не учитывает, поэтому
# строится на исходных признаках — его правила читаются в единицах данных.
scaler = StandardScaler().fit(X_tr)
models = {
    'Логистическая регрессия': make_pipeline(StandardScaler(), LogisticRegression(penalty=None)),
    'SVM (линейное ядро)': make_pipeline(StandardScaler(), SVC(kernel='linear', C=1)),
}
# Глубина дерева выбирается скользящим контролем на обучающей выборке (5 блоков):
# слишком глубокое дерево переобучается
cv5 = StratifiedKFold(5, shuffle=True, random_state=SEED)
depth_acc = {}
for d in range(1, 11):
    t = DecisionTreeClassifier(max_depth=d, random_state=SEED)
    depth_acc[d] = cross_val_score(t, X_tr, y_tr, cv=cv5).mean()
best_depth = max(depth_acc, key=depth_acc.get)
print('Точность дерева на скользящем контроле по глубине:',
      {d: round(a, 3) for d, a in depth_acc.items()})
print('Выбранная глубина дерева:', best_depth)
models['Дерево решений'] = DecisionTreeClassifier(max_depth=best_depth, random_state=SEED)
for m in models.values():
    m.fit(X_tr, y_tr)

# 5.1. Значимость коэффициентов логистической регрессии: тест Вальда (z = b / SE)
# и тест отношения правдоподобия для модели в целом
logit = sm.Logit(y_tr, sm.add_constant(scaler.transform(X_tr))).fit(disp=0)
print(logit.summary(xname=['const', 'current', 'speed']))
print(f'Тест отношения правдоподобия: LR = {logit.llr:.1f}, p = {logit.llr_pvalue:.2e}')
lr = models['Логистическая регрессия'][-1]
# sklearn и statsmodels строят одну и ту же модель
assert np.allclose(lr.coef_[0], logit.params[1:], atol=1e-3)
# Коэффициенты в исходных единицах: b / s, s — стандартное отклонение признака
b_raw = logit.params[1:] / scaler.scale_
b0_raw = logit.params[0] - np.sum(logit.params[1:] * scaler.mean_ / scaler.scale_)
print('Логистическая регрессия в исходных единицах: b0 = %.3f, b(current) = %.4f, '
      'b(speed) = %.4f' % (b0_raw, *b_raw))
b_line = {s: -(b0_raw + b_raw[1] * s) / b_raw[0] for s in (2, 10)}   # current при P = 0,5
print('Граница логистической регрессии: current =',
      {s: round(v, 1) for s, v in b_line.items()})
print('Отношения шансов на 1 стандартное отклонение:', np.round(np.exp(logit.params[1:]), 3))

# 5.2. У SVM нет готовых p-значений: значимость весов оценивается бутстрепом — 1000 раз
# модель строится по случайной выборке с возвращением; если 95 % интервал веса
# не содержит нуль, признак значим
rng = np.random.default_rng(SEED)
svm = models['SVM (линейное ядро)'][-1]
boot = []
for _ in range(1000):
    i = rng.integers(0, len(y_tr), len(y_tr))
    boot.append(SVC(kernel='linear', C=1).fit(scaler.transform(X_tr[i]), y_tr[i]).coef_[0])
svm_ci = np.percentile(np.array(boot), [2.5, 97.5], axis=0)
print('SVM: веса', np.round(svm.coef_[0], 3), '; 95 % интервалы:', np.round(svm_ci.T, 3).tolist())
tree = models['Дерево решений']
print('Дерево решений, важность признаков:', np.round(tree.feature_importances_, 3))
print(export_text(tree, feature_names=FEATURES, decimals=1))
leaf_p = np.unique(tree.predict_proba(X_tr)[:, 1])          # оценки вероятности брака в листьях
print('Доля брака в листьях дерева:', np.round(leaf_p, 3))

# 5.3. Метрики на тестовой выборке. Оценка для ROC: вероятность брака у логистической
# регрессии и дерева, у SVM — f(x) = w·x + b (decision_function), пропорциональная
# расстоянию до разделяющей прямой
rows, cms, rocs = [], {}, {}
cv10 = StratifiedKFold(10, shuffle=True, random_state=SEED)
for name, m in models.items():
    pred = m.predict(X_te)
    score = m.decision_function(X_te) if name.startswith('SVM') else m.predict_proba(X_te)[:, 1]
    cms[name] = confusion_matrix(y_te, pred)
    rocs[name] = roc_curve(y_te, score)
    acc10 = cross_val_score(m, X, y, cv=cv10)
    rows.append({'model': name,
                 'Accuracy': accuracy_score(y_te, pred),
                 'Precision': precision_score(y_te, pred),
                 'Recall': recall_score(y_te, pred),
                 'F1': f1_score(y_te, pred),
                 'AUC': roc_auc_score(y_te, score),
                 # устойчивость: точность на 10-блочном скользящем контроле по всем данным
                 'CV_mean': acc10.mean(), 'CV_std': acc10.std()})
table = pd.DataFrame(rows).set_index('model')
print('\nКачество на тестовой выборке:')
print(table.round(3).to_string())
for name, cm in cms.items():
    print(name, 'матрица ошибок [[TN FP] [FN TP]]:', cm.tolist())

# Рисунок 2. Кривые отклика логистической регрессии: вероятность брака при изменении
# одного признака, другой признак зафиксирован на нескольких уровнях
logreg = models['Логистическая регрессия']
fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
cur = np.linspace(X[:, 0].min(), X[:, 0].max(), 300)
spd = np.linspace(X[:, 1].min(), X[:, 1].max(), 300)
for s in (3, 6, 9):
    p = logreg.predict_proba(np.column_stack([cur, np.full_like(cur, s)]))[:, 1]
    ax[0].plot(cur, p, label=f'speed = {s}')
for c in (130, 150, 170):
    p = logreg.predict_proba(np.column_stack([np.full_like(spd, c), spd]))[:, 1]
    ax[1].plot(spd, p, label=f'current = {c}')
for a, xl, t in ((ax[0], 'current', 'а) от current'), (ax[1], 'speed', 'б) от speed')):
    a.axhline(0.5, color='grey', lw=0.8, ls='--')
    a.set_xlabel(xl)
    a.set_ylabel('Вероятность брака')
    a.set_title(t)
    a.set_ylim(0, 1.02)
    a.grid(alpha=0.3)
# легенды под графиками: на поле они закрывали бы кривые
ax[0].legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3)
ax[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3)
commas(*ax)
fig.tight_layout()
fig.savefig(FIG / 'fig2-response.png', dpi=200)
plt.close(fig)

# Рисунок 3. Данные и границы решений: фон — предсказанный класс в каждой точке плоскости;
# кружки — обучающая выборка, треугольники — тестовая
gx, gy = np.meshgrid(np.linspace(75, 222, 400), np.linspace(1.5, 10.5, 400))
grid = np.column_stack([gx.ravel(), gy.ravel()])
fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
for a, (name, m) in zip(ax, models.items()):
    zz = m.predict(grid).reshape(gx.shape)
    a.contourf(gx, gy, zz, levels=[-0.5, 0.5, 1.5], colors=['#cfe2f3', '#f4cccc'])
    a.contour(gx, gy, zz, levels=[0.5], colors='black', linewidths=1)
    for k in (0, 1):
        a.scatter(X_tr[y_tr == k, 0], X_tr[y_tr == k, 1], s=10, c=COL[k])
        a.scatter(X_te[y_te == k, 0], X_te[y_te == k, 1], s=26, c=COL[k], marker='^',
                  edgecolors='black', linewidths=0.5)
    a.set_title(name)
    a.set_xlabel('current')
ax[0].set_ylabel('speed')
commas(*ax)
fig.tight_layout()
fig.savefig(FIG / 'fig3-boundaries.png', dpi=200)
plt.close(fig)

# Рисунок 4. ROC-кривые на тестовой выборке
fig, ax = plt.subplots(figsize=(6, 5.4))
for (name, (fpr, tpr, _)), ls in zip(rocs.items(), ['-', '--', '-.']):
    auc = f'{table.loc[name, "AUC"]:.3f}'.replace('.', ',')
    ax.plot(fpr, tpr, ls=ls, lw=1.6, label=f'{name}, AUC = {auc}')
ax.plot([0, 1], [0, 1], color='grey', lw=0.8, ls=':')
ax.set_xlabel('Доля ложноположительных (FPR)')
ax.set_ylabel('Доля истинноположительных (TPR)')
ax.legend(loc='lower right')
ax.grid(alpha=0.3)
commas(ax)
fig.tight_layout()
fig.savefig(FIG / 'fig4-roc.png', dpi=200)
plt.close(fig)

# Рисунок 5. Матрицы ошибок: число объектов и доля от истинного класса — оценка
# вероятности ответа модели для объекта этого класса
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, (name, cm) in zip(ax, cms.items()):
    share = cm / cm.sum(axis=1, keepdims=True)
    a.imshow(share, cmap='Blues', vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            a.text(j, i, f'{cm[i, j]}\n({share[i, j]:.2f})'.replace('.', ','), ha='center',
                   va='center', color='white' if share[i, j] > 0.5 else 'black', fontsize=16)
    a.set_xticks([0, 1], ['good', 'defective'])
    a.set_yticks([0, 1], ['good', 'defective'])
    a.set_xlabel('Предсказанный класс')
    a.set_title(name)
ax[0].set_ylabel('Истинный класс')
fig.tight_layout()
fig.savefig(FIG / 'fig5-confusion.png', dpi=200)
plt.close(fig)

# Числа для отчёта
res = {'n': len(df), 'classes': df['quality'].value_counts().to_dict(), 'outliers': outliers,
       'round_cnt': round_cnt, 'cls_out': cls_out,
       'means': df.groupby('quality')[FEATURES].mean().to_dict(),
       'n_tr': len(y_tr), 'n_te': len(y_te), 'te_pos': int(y_te.sum()),
       'scale_mean': scaler.mean_.tolist(), 'scale_sd': scaler.scale_.tolist(),
       'depth_acc': depth_acc, 'best_depth': best_depth,
       'logit': {'b': logit.params.tolist(), 'se': logit.bse.tolist(),
                 'z': logit.tvalues.tolist(), 'p': logit.pvalues.tolist(),
                 'llr': logit.llr, 'llr_p': logit.llr_pvalue, 'pseudo_r2': logit.prsquared,
                 'b_raw': [b0_raw, *b_raw.tolist()], 'odds': np.exp(logit.params[1:]).tolist(),
                 'boundary': b_line},
       'svm': {'w': svm.coef_[0].tolist(), 'b': float(svm.intercept_[0]), 'ci': svm_ci.tolist(),
               'n_sv': int(svm.n_support_.sum())},
       'tree': {'importance': tree.feature_importances_.tolist(),
                'leaves': int(tree.get_n_leaves()),
                'threshold': float(tree.tree_.threshold[0]), 'leaf_p': leaf_p.tolist()},
       'table': table.reset_index().to_dict('records'),
       'cm': {k: v.tolist() for k, v in cms.items()}}
with open(HERE / 'results.json', 'w', encoding='utf-8') as out:
    json.dump(res, out, ensure_ascii=False, indent=1, default=float)
