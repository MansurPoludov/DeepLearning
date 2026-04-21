# ============================================================
# CREDIT CARD FRAUD DETECTION
# Метод машинного обучения: SUPERVISED LEARNING
# Тип задачи: BINARY CLASSIFICATION (0 — норм, 1 — мошенничество)
# Основной алгоритм: RANDOM FOREST
# ============================================================


# =========================
# 1. ИМПОРТ БИБЛИОТЕК
# =========================

# pandas — работа с таблицами (DataFrame)
import pandas as pd

# numpy — численные операции
import numpy as np

# matplotlib — визуализация данных
import matplotlib.pyplot as plt

# Counter — подсчёт элементов (используется для анализа классов)
from collections import Counter


# =========================
# БИБЛИОТЕКИ SKLEARN
# =========================

# StandardScaler — масштабирование признаков
from sklearn.preprocessing import StandardScaler

# train_test_split — разделение данных на train / test
from sklearn.model_selection import train_test_split

# DecisionTreeClassifier — алгоритм "Дерево решений"
from sklearn.tree import DecisionTreeClassifier

# RandomForestClassifier — ансамблевый алгоритм (лес из деревьев)
from sklearn.ensemble import RandomForestClassifier

# Метрики оценки качества классификации
from sklearn.metrics import (
    accuracy_score,     # общая точность
    precision_score,    # точность fraud-предсказаний
    recall_score,       # сколько fraud найдено
    f1_score,           # баланс precision и recall
    confusion_matrix    # матрица ошибок
)

# SMOTE — метод борьбы с дисбалансом классов
from imblearn.over_sampling import SMOTE


# =========================
# 2. ЗАГРУЗКА ДАННЫХ
# =========================

# Загружаем CSV-файл с транзакциями
dataframe = pd.read_csv("creditcard.csv")

# Просмотр первых строк — понимание структуры данных
print(dataframe.head())


# =========================
# 3. АНАЛИЗ ДАННЫХ (EDA)
# =========================

# Проверяем, есть ли пропущенные значения
# Это важно, потому что ML-модели не умеют работать с NaN
print(dataframe.isnull().values.any())  # False → данных чистые


# Анализ признака Amount (сумма транзакции)
# Позволяет понять диапазон значений и масштаб
print(dataframe["Amount"].describe())


# Анализ дисбаланса классов
# 0 — нормальная транзакция
# 1 — мошенничество
non_fraud = len(dataframe[dataframe.Class == 0])
fraud = len(dataframe[dataframe.Class == 1])

print("Genuine:", non_fraud)
print("Fraud:", fraud)

# 👉 ВАЖНО:
# Fraud ≈ 0.17%
# Это КРАЙНЕ несбалансированный датасет


# Визуализация дисбаланса
dataframe["Class"].value_counts().plot(kind="bar")
plt.title("Class Distribution")
plt.show()


# =========================
# 4. ПРЕДОБРАБОТКА ДАННЫХ
# =========================

# Масштабирование Amount
# Метод: StandardScaler (z-нормализация)
# Нужно, потому что суммы сильно отличаются по масштабу
scaler = StandardScaler()
dataframe["NormalizedAmount"] = scaler.fit_transform(
    dataframe["Amount"].values.reshape(-1, 1)
)

# Удаляем:
# Amount — заменён нормализованным
# Time — не даёт полезной информации для модели
dataframe.drop(["Amount", "Time"], axis=1, inplace=True)


# Разделяем данные:
# X — признаки
# Y — целевая переменная (Class)
X = dataframe.drop("Class", axis=1)
Y = dataframe["Class"]


# =========================
# 5. РАЗДЕЛЕНИЕ НА TRAIN / TEST
# =========================

# 70% — обучение
# 30% — тестирование
train_X, test_X, train_Y, test_Y = train_test_split(
    X, Y, test_size=0.3, random_state=42
)

# Это SUPERVISED LEARNING:
# модель учится на размеченных данных


# =========================
# 6. ОБУЧЕНИЕ МОДЕЛЕЙ
# =========================

# ---- Decision Tree ----
# Алгоритм: дерево решений
# Работает по принципу "если — то"
decision_tree = DecisionTreeClassifier(random_state=42)
decision_tree.fit(train_X, train_Y)
pred_dt = decision_tree.predict(test_X)


# ---- Random Forest ----
# Алгоритм ансамблевого обучения
# Состоит из множества деревьев решений
# Уменьшает переобучение
random_forest = RandomForestClassifier(
    n_estimators=100,   # количество деревьев
    random_state=42,
    n_jobs=-1           # использование всех ядер процессора
)

random_forest.fit(train_X, train_Y)
pred_rf = random_forest.predict(test_X)


# =========================
# 7. ОЦЕНКА КАЧЕСТВА МОДЕЛЕЙ
# =========================

def print_metrics(y_true, y_pred, model_name):
    print(f"\nМетрики для {model_name}")
    print("Accuracy :", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall   :", recall_score(y_true, y_pred))
    print("F1-score :", f1_score(y_true, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))


# Оценка Decision Tree
print_metrics(test_Y, pred_dt, "Decision Tree")

# Оценка Random Forest
print_metrics(test_Y, pred_rf, "Random Forest")


# =========================
# 8. ПРОБЛЕМА ДИСБАЛАНСА КЛАССОВ
# =========================

# Accuracy высокая, но recall низкий
# Модель "боится" предсказывать fraud
# Решение — OVERSAMPLING


# =========================
# 9. SMOTE — СИНТЕТИЧЕСКОЕ УВЕЛИЧЕНИЕ FRAUD
# =========================

# SMOTE генерирует новые fraud-примеры,
# интерполируя существующие
smote = SMOTE(random_state=42)
X_resampled, Y_resampled = smote.fit_resample(X, Y)

# Теперь классы сбалансированы
print(Counter(Y_resampled))


# =========================
# 10. ОБУЧЕНИЕ RANDOM FOREST ПОСЛЕ SMOTE
# =========================

train_X, test_X, train_Y, test_Y = train_test_split(
    X_resampled, Y_resampled, test_size=0.3, random_state=42
)

rf_smote = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_smote.fit(train_X, train_Y)
pred_smote = rf_smote.predict(test_X)


# =========================
# 11. ИТОГОВАЯ ОЦЕНКА
# =========================

# После SMOTE:
# - recall значительно выше
# - модель лучше находит мошенничество
print_metrics(test_Y, pred_smote, "Random Forest + SMOTE")
