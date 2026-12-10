# %% [markdown]
# # Лабораторная работа № 2
# **Введение в интеллектуальный анализ данных**
#
# Тема: «Обнаружение аномалий и выбросов в данных».
#
# Цель: найти подозрительные наблюдения разными методами, сравнить результаты и принять обоснованное решение об обработке данных.
#
# ## Задание 1. Постановка задачи и первичные гипотезы
#
# Использую классический набор Iris (Fisher, 1936) из библиотеки scikit-learn. Одна строка — один цветок ириса. В наборе 150 наблюдений трёх видов. Измерения представлены в сантиметрах. Для анализа я выбрал длину и ширину чашелистика: это размеры одной и той же части цветка. Исходного идентификатора нет, поэтому добавляю номер строки от 1 до 150 (ID). Вид цветка — категориальный признак.
#
# Гипотезы:
# 1. Очень широкий или узкий чашелистик может быть результатом ошибки измерения либо естественной изменчивости цветков.
# 2. Большая длина и небольшая ширина (или наоборот) могут образовать редкое сочетание, даже если отдельно размеры допустимы.
# 3. Различия между видами могут давать необычные точки при анализе всей выборки; такие точки не обязательно являются ошибками.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

iris = load_iris(as_frame=True)
df = iris.frame.rename(columns={
    'sepal length (cm)': 'sepal_length',
    'sepal width (cm)': 'sepal_width',
    'petal length (cm)': 'petal_length',
    'petal width (cm)': 'petal_width'
})
df['species'] = df.pop('target').map(dict(enumerate(iris.target_names)))
df.index = range(1, len(df) + 1)
df.index.name = 'ID'
features = ['sepal_length', 'sepal_width']
names = {'sepal_length': 'Длина чашелистика', 'sepal_width': 'Ширина чашелистика'}
x = df[features]
print(df.head())
df.info()
print('\nОписательные статистики:')
print(df.describe().round(3))
print('\nПропуски:')
print(df.isna().sum())
print('\nКоличество уникальных категорий:')
print(df.select_dtypes(include=['object', 'category', 'string']).nunique())
print('\nКоличество наблюдений каждого вида:')
print(df['species'].value_counts())

# %% [markdown]
# Пропусков нет, все 150 строк подходят для дальнейшего анализа. По 50 наблюдений каждого вида. ID не является измерением и не включается в расчёт расстояний.
#
# ## Задание 2. Визуальный анализ и профилирование
#
# Сначала строю гистограммы и диаграммы размаха. Красным отмечаю значения за пределами предварительных границ 1,5 IQR, точный расчёт границ приведён в задании 4.

# %%
profile = x.describe().T[['min','max','mean','50%','std','25%','75%']].copy()
profile.columns = ['min','max','mean','median','std','Q1','Q3']
profile['skew'] = x.skew()
profile['kurtosis'] = x.kurt()
print(profile.round(4).to_string())

q1 = x.quantile(0.25)
q3 = x.quantile(0.75)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr
iqr_flag = (x < lower) | (x > upper)

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for i, col in enumerate(features):
    s = x[col]
    axes[i, 0].hist(s, bins=12, color='steelblue', edgecolor='white')
    axes[i, 0].scatter(s[iqr_flag[col]], np.zeros(iqr_flag[col].sum()),
                       color='crimson', marker='x', s=65, label='Подозрительные')
    if iqr_flag[col].any():
        axes[i, 0].legend()
    axes[i, 0].set(title=names[col] + ': гистограмма', xlabel='см', ylabel='Частота')
    axes[i, 1].boxplot(s, flierprops={'markerfacecolor':'crimson','markeredgecolor':'crimson'})
    axes[i, 1].set(title=names[col] + ': boxplot', ylabel='см')
plt.tight_layout()
plt.show()

# %% [markdown]
# | Признак | Форма распределения | Подозрительные значения | Возможное объяснение | Доп. проверка |
# |---|---|---|---|---|
# | Длина | Слабая правая асимметрия, более плоское, чем нормальное | По boxplot нет | Смешение размеров трёх видов | Нет (на этом этапе) |
# | Ширина | Близко к симметричному, небольшой правый хвост | 2,0; 4,1; 4,2; 4,4 см | Редкие размеры, особенности вида либо ошибка измерения | Да |
#
# Асимметрия положительна у обоих признаков, но небольшая. Эксцесс длины отрицательный, ширины — положительный (используется эксцесс относительно нормального распределения).
#
# ## Задание 3. Проверка нормальности распределения
#
# H0: данные получены из нормально распределённой генеральной совокупности.
#
# H1: данные не получены из нормально распределённой генеральной совокупности.
#
# Уровень значимости alpha = 0,05. При p < 0,05 отвергаю H0; иначе нет достаточных оснований её отвергнуть. Неотвержение H0 не доказывает нормальность.

# %%
alpha = 0.05
normality = []
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for i, col in enumerate(features):
    stats.probplot(x[col], dist='norm', plot=axes[i])
    axes[i].set_title('QQ: ' + names[col])
    axes[i].set_xlabel('Теоретические квантили')
    axes[i].set_ylabel('Выборочные квантили (см)')
    w, p = stats.shapiro(x[col])
    qq = 'Отклонения от линии' if col == 'sepal_length' else 'Близко к линии, отклонения в хвостах'
    conclusion = 'H0 отвергается' if p < alpha else 'Нет оснований отвергнуть H0'
    normality.append([names[col], x[col].skew(), x[col].kurt(), qq, w, p, conclusion])
plt.tight_layout()
plt.show()
normality = pd.DataFrame(normality, columns=['Признак','Асимметрия','Эксцесс','QQ','W','p-value','Вывод'])
print(normality.round(5).to_string(index=False))

# %% [markdown]
# По длине p = 0,01018 < 0,05, поэтому H0 отвергается. На QQ-графике заметны систематические отклонения от прямой; возможная причина — различия трёх видов.
#
# По ширине p = 0,10115 > 0,05, поэтому оснований отвергнуть H0 нет. Точки в основном близки к прямой, хотя крайние квантили отличаются. Это не доказывает нормальность. Размер выборки 150, ограничение для n > 5000 не применяется.
#
# ## Задание 4. Одномерные выбросы: Z-score и IQR
#
# Z-score: z = (x - среднее) / s, где s — выборочное стандартное отклонение (ddof=1). Выбросы: |z| > 3.
#
# IQR = Q3 - Q1; L = Q1 - 1,5 IQR; U = Q3 + 1,5 IQR. Выбросы — строго вне [L; U].

# %%
z = (x - x.mean()) / x.std(ddof=1)
z_flag = z.abs() > 3
bounds = pd.DataFrame({'Q1': q1, 'Q3': q3, 'IQR': iqr, 'L': lower, 'U': upper})
print('Границы IQR:')
print(bounds.round(3))
comparison = []
fig, axes = plt.subplots(2, 3, figsize=(15, 7))
for i, col in enumerate(features):
    a = z_flag[col]
    b = iqr_flag[col]
    comparison.append([names[col], a.sum(), b.sum(), (a & b).sum(),
                       (a & ~b).sum(), (b & ~a).sum()])
    axes[i,0].scatter(x.index, z[col], s=14, color='steelblue')
    axes[i,0].scatter(x.index[a], z.loc[a,col], color='crimson', s=40)
    axes[i,0].axhline(3, color='gray', linestyle='--')
    axes[i,0].axhline(-3, color='gray', linestyle='--')
    axes[i,0].set(title=names[col]+': Z-score', xlabel='ID', ylabel='z')
    axes[i,1].boxplot(x[col], flierprops={'markerfacecolor':'crimson','markeredgecolor':'crimson'})
    axes[i,1].set(title=names[col]+': IQR boxplot', ylabel='см')
    axes[i,2].scatter(x.index, x[col], s=14, color='steelblue')
    axes[i,2].scatter(x.index[b], x.loc[b,col], color='crimson', s=40)
    axes[i,2].axhline(lower[col], color='gray', linestyle='--')
    axes[i,2].axhline(upper[col], color='gray', linestyle='--')
    axes[i,2].set(title=names[col]+': IQR', xlabel='ID', ylabel='см')
    print('\n', names[col], 'Z-score ID:', x.index[a].tolist(), 'IQR ID:', x.index[b].tolist())
plt.tight_layout()
plt.show()
comparison = pd.DataFrame(comparison, columns=['Признак','Z-score','IQR','Оба','Только Z','Только IQR'])
print(comparison.to_string(index=False))
z_ids = set(x.index[z_flag.any(axis=1)])
iqr_ids = set(x.index[iqr_flag.any(axis=1)])
print('\nОбъекты, найденные только IQR:')
print(df.loc[sorted(iqr_ids-z_ids), features+['species']].assign(z_width=z['sepal_width']).round(4))

# %% [markdown]
# **Разбор расхождений:**
#
# - ID 33: длина 5,2 см, ширина 4,1 см (setosa). 4,1 > 4,05, поэтому IQR выделяет объект. Z = 2,392 < 3: Z-score его не выделяет. Правый хвост распределения и разброс увеличивают допустимый диапазон Z-score, а квартильный метод ориентируется на центральные 50%. Вероятно, редкое допустимое значение, требуется сверка измерения.
# - ID 34: длина 5,5 см, ширина 4,2 см (setosa). 4,2 > 4,05, но Z = 2,622 < 3. Причина аналогична: IQR менее чувствителен к влиянию хвоста на разброс, чем Z-score. Возможна естественная особенность размера. Сохранить до проверки.
# - ID 61: длина 5,0 см, ширина 2,0 см (versicolor). 2,0 < 2,05, но |Z| = 2,426 < 3. Нижний край распределения попал за квартильную границу, однако не за три стандартных отклонения. Ошибка не доказана.
#
# ID 16 (ширина 4,4 см) выделен обоими методами. По длине выбросов нет, хотя распределение не является нормальным по Шапиро–Уилку.
#
# ## Задание 5. Метод локальной плотности
#
# Объект может быть обычным по отдельным признакам, но находиться далеко от соседей по их сочетанию. Использую StandardScaler, чтобы оба признака имели одинаковый масштаб. Вычисляю евклидово и манхэттенское расстояния, k = 5, 7, 9, 10. Для каждого объекта исключаю его самого (диагональ матрицы расстояний заменяю на бесконечность).
#
# Оценки: расстояние до k-го соседа Dk, среднее расстояние до k соседей Dmean, локальная плотность rho = 1 / Dmean. Чем больше первые две оценки или меньше плотность, тем подозрительнее точка. Это не вероятность аномалии.
#
# Верхние 5% по величине оценки (для плотности — нижние 5%): 150 * 0,05 = 7,5, округляю вверх до 8 объектов (5,33%). При равенстве оценок выбираю меньший ID; для сравнения равенства округляю оценки до 12 знаков. Порог — оценка последнего включённого объекта.

# %%
scaled = StandardScaler().fit_transform(x)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, values, title in zip(axes, [x.to_numpy(), scaled], ['До масштабирования (см)', 'После масштабирования']):
    for species in iris.target_names:
        mask = df['species'] == species
        ax.scatter(values[mask,0], values[mask,1], label=species, s=22, alpha=.7)
    ax.set(title=title, xlabel='Длина', ylabel='Ширина')
    ax.legend()
plt.tight_layout()
plt.show()
print('Средние после масштабирования:', scaled.mean(axis=0).round(8))
print('Стандартные отклонения:', scaled.std(axis=0).round(8))

# %%
n_top = int(np.ceil(len(x) * 0.05))
ks = [5, 7, 9, 10]
methods = ['Dk', 'Dmean', 'rho']
sets = {}
rows = []
all_scores = pd.DataFrame(index=x.index)
for metric in ['euclidean', 'cityblock']:
    distances = cdist(scaled, scaled, metric=metric)
    np.fill_diagonal(distances, np.inf)
    distances = np.sort(distances, axis=1)
    fig, axes = plt.subplots(4, 3, figsize=(13, 14), sharex=True, sharey=True)
    for i, k in enumerate(ks):
        dk = distances[:, k-1]
        dmean = distances[:, :k].mean(axis=1)
        rho = 1 / np.maximum(dmean, 1e-12)
        for j, (method, scores) in enumerate(zip(methods, [dk, dmean, rho])):
            rank = scores if method == 'rho' else -scores
            order = np.lexsort((x.index, np.round(rank, 12)))
            ids = set(x.index[order[:n_top]])
            key = (metric, k, method)
            sets[key] = ids
            all_scores[f'{metric}_{k}_{method}'] = scores
            rows.append([metric, k, method, scores[order[n_top-1]], len(ids),
                         len(ids & z_ids), len(ids & iqr_ids), len(ids - (z_ids | iqr_ids)),
                         ', '.join(map(str, sorted(ids)))])
            ax = axes[i,j]
            ax.scatter(x.iloc[:,0], x.iloc[:,1], s=14, color='steelblue', alpha=.50)
            ax.scatter(x.loc[sorted(ids),features[0]], x.loc[sorted(ids),features[1]],
                       color='crimson', s=36, edgecolor='white', linewidth=.4)
            ax.set_title(f'k={k}, {method}')
            if i == 3:
                ax.set_xlabel('Длина, см')
            if j == 0:
                ax.set_ylabel('Ширина, см')
    fig.suptitle('Евклидово расстояние' if metric=='euclidean' else 'Манхэттенское расстояние')
    plt.tight_layout()
    plt.show()

results = pd.DataFrame(rows, columns=['Метрика','k','Оценка','Порог','Число','Совп. Z','Совп. IQR',
                                     'Только соседи','ID'])
# Дополнительно считаю находки, уникальные для одной конфигурации.
unique_config = []
for key, ids in sets.items():
    others = set.union(*(s for k, s in sets.items() if k != key))
    unique_config.append(len(ids - others))
results['Только эта конф.'] = unique_config
print(results.round(5).to_string(index=False))

# %%
neighbor_union = set.union(*sets.values())
neighbor_common = set.intersection(*sets.values())
only_neighbors = neighbor_union - (z_ids | iqr_ids)
print('Объединение всех методов соседей:', sorted(neighbor_union))
print('Устойчивые во всех конфигурациях:', sorted(neighbor_common))
print('Только методы соседей:', sorted(only_neighbors))
print(df.loc[sorted(only_neighbors),features+['species']].to_string())
print('\nПовторяемость объектов (из 24 конфигураций):')
print(pd.Series({i: sum(i in ids for ids in sets.values()) for i in sorted(neighbor_union)}).sort_values(ascending=False))
print('\nКоэффициент Жаккара при изменении k (относительно k=5):')
for metric in ['euclidean', 'cityblock']:
    for method in methods:
        base = sets[metric, 5, method]
        print(metric, method, [round(len(base & sets[metric,k,method])/len(base | sets[metric,k,method]),3) for k in ks])
# Сколько находок принадлежит только одной конкретной конфигурации.
print('\nОбъекты, встречающиеся ровно в одной конфигурации:')
for key, ids in sets.items():
    others = set.union(*(s for k, s in sets.items() if k != key))
    if ids - others:
        print(key, sorted(ids-others))

# %% [markdown]
# В таблице cityblock означает манхэттенское расстояние. Столбец «Только соседи» — число объектов, не выделенных ни Z-score, ни IQR. Сравнение проводится по объединениям одномерных выбросов двух признаков. Плотность и среднее расстояние дают одинаковый порядок, поскольку rho — обратная величина Dmean.
#
# ID 42 (4,5; 2,3) — небольшие оба размера, каждый в допустимых интервалах IQR и Z-score, но совместно точка находится в разреженной области. ID 132 (7,9; 3,8) — большая длина и довольно большая ширина, отдельно значения тоже не выходят за границы. Эти цветки выделяются методами соседей, хотя одномерные методы их пропускают. ID 118, 119 и другие virginica также редки в общей выборке.
#
# Только методами соседей найдены ID 15, 42, 63, 110, 118, 119, 123, 132. Во всех 24 конфигурациях обнаружены ID 16, 42, 61, 118, 119, 132. ID 63 найден только при манхэттенском расстоянии Dk с k=5.
#
# Изменение k влияет на пограничные объекты (особенно оценки Dk). Для Dk коэффициент Жаккара относительно k=5 меняется от 0,6 до 1; для евклидовых Dmean и rho он равен 1 при всех k, а для манхэттенских — 0,778 при k=7, 9, 10. Среднее расстояние устойчивее, так как учитывает не только одного крайнего соседа. Разные метрики могут по-разному оценивать сочетания признаков. Точки, устойчиво найденные при всех k, следует проверить первыми, но это не доказывает наличие ошибок.
#
# ## Задание 6. Решения по подозрительным объектам
#
# Ниже рассмотрены пять наблюдений. Методы соседей перечисляю по фактическим результатам всех 24 конфигураций, включая число срабатываний.

# %%
cards = [16, 33, 61, 42, 132]
for i in cards:
    methods_found = []
    if i in z_ids:
        methods_found.append('Z-score')
    if i in iqr_ids:
        methods_found.append('IQR')
    count = sum(i in ids for ids in sets.values())
    if count:
        methods_found.append(f'соседи ({count}/24)')
    print(f'ID {i}: {[float(v) for v in df.loc[i,features]]}, {df.loc[i,"species"]}; ' + ', '.join(methods_found))

# %% [markdown]
# | Поле | ID 16 | ID 33 | ID 61 | ID 42 | ID 132 |
# |---|---|---|---|---|---|
# | Идентификатор | 16 | 33 | 61 | 42 | 132 |
# | Длина; ширина (см) | 5,7; 4,4 | 5,2; 4,1 | 5,0; 2,0 | 4,5; 2,3 | 7,9; 3,8 |
# | Методы | Z-score, IQR, соседи | IQR | IQR, соседи | Соседи | Соседи |
# | Что необычно | Максимальная ширина | Ширина выше 4,05 | Минимальная ширина | Оба размера небольшие | Оба размера большие |
# | Возможное объяснение | Недостаточно данных; редкий широкий setosa или ошибка | Редкий допустимый setosa | Редкий versicolor или ошибка | Особенность маленького setosa | Особенность крупного virginica |
# | Решение | Отправить на проверку | Сохранить | Отправить на проверку | Сохранить | Сохранить |
# | Обоснование | Признак выделен несколькими методами, но не доказана ошибка | Превышение границы всего 0,05 см | Узкий чашелистик требует сверки, удалять без неё нельзя | Отдельные признаки допустимы; редкое сочетание | Большие размеры биологически возможны |
# | Что уточнить | Первичный протокол, единицы, повтор измерения | Измерения других setosa | Протокол измерения, вид | Возраст, условия роста, размеры лепестков | Измерения других virginica, стадия роста |
#
# ### Оценка последствий обработки
#
# Выбираю среднюю ширину чашелистика и дополнительно медиану. Исходные данные не изменяю. Сценарий: временно исключить ID 16 и 61 из расчёта ширины до проверки исходных измерений (они имеют максимальную и минимальную ширину и отмечены несколькими методами). Это только анализ чувствительности, а не окончательная очистка.

# %%
scenario = df.drop([16, 61])
before = df['sepal_width']
after = scenario['sepal_width']
effect = pd.DataFrame({
    'Исходные': [len(before), before.mean(), before.median()],
    'Временное исключение': [len(after), after.mean(), after.median()]
}, index=['Количество', 'Среднее (см)', 'Медиана (см)'])
effect['Изменение'] = effect['Временное исключение'] - effect['Исходные']
print(effect.round(5))
print('Изменение среднего, %:', round((after.mean()/before.mean()-1)*100, 4))

# %% [markdown]
# ### Общий вывод
#
# Z-score и IQR выделили разные числа объектов, потому что используют разные меры положения и разброса. Метод соседей нашёл редкие сочетания признаков, пропущенные одномерными методами. Объекты, найденные всеми конфигурациями, устойчивы к изменению k, но это лишь кандидаты на проверку.
#
# После временного исключения крайних значений средняя ширина меняется с 3,05733 до 3,05541 см (на -0,00193 см, или -0,0631%), медиана остаётся 3,0 см. Содержательный вывод о типичной ширине около 3 см сохраняется. Автоматическое удаление всех подозрительных наблюдений не обосновано: часть из них отражает естественные различия цветов и видов. Рекомендую проверять первичные измерения, а при дальнейшем анализе учитывать вид ириса. Исходные данные следует сохранять.
#
# Источник данных: встроенный набор Iris из scikit-learn (R. A. Fisher, 1936, 150 цветков, 3 вида); загружается функцией load_iris().
