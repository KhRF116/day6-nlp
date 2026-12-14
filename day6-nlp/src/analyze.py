from pathlib import Path
import re
import json
import warnings

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.decomposition import LatentDirichletAllocation
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "reviews.csv"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

def normalize(text):
    """Осторожная нормализация: сохраняет отрицания, числа и пунктуацию."""
    text = str(text).lower().replace("ё", "е")
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Не найден файл с данными: {DATA}")

    df = pd.read_csv(DATA)
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError("CSV должен содержать столбцы text и label")

    original_rows = len(df)
    missing_before = df[["text", "label"]].isna().sum().to_dict()
    duplicate_count = int(df["text"].duplicated().sum())
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["label"].fillna("").astype(str)
    df = df[df["text"].str.strip().ne("") & df["label"].str.strip().ne("")].copy()
    df["text_normalized"] = df["text"].map(normalize)

    if df["label"].nunique() < 2:
        raise ValueError("Для классификации нужно не менее двух классов меток.")

    # Сохраняем очищенный корпус отдельно, исходный CSV не изменяем.
    df.to_csv(REPORTS / "cleaned_reviews.csv", index=False, encoding="utf-8-sig")

    counts = df["label"].value_counts()
    plt.figure(figsize=(7, 4))
    counts.plot(kind="bar")
    plt.title("Распределение классов тональности")
    plt.xlabel("Класс")
    plt.ylabel("Количество отзывов")
    plt.tight_layout()
    plt.savefig(REPORTS / "class_distribution.png", dpi=160)
    plt.close()

    # Стратифицированное разбиение; при очень малом наборе данных сообщаем об ошибке.
    X_train, X_test, y_train, y_test = train_test_split(
        df["text_normalized"], df["label"],
        test_size=0.25, random_state=42, stratify=df["label"]
    )

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_pred = baseline.predict(X_test)

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2), min_df=1, max_df=1.0,
            sublinear_tf=True, max_features=50000
        )),
        ("classifier", LogisticRegression(
            max_iter=1000, class_weight="balanced"
        ))
    ])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_train, y_train)
    pred = model.predict(X_test)

    report = classification_report(y_test, pred, zero_division=0)
    baseline_f1 = f1_score(y_test, baseline_pred, average="macro", zero_division=0)
    model_f1 = f1_score(y_test, pred, average="macro", zero_division=0)

    fig, ax = plt.subplots(figsize=(7, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, xticks_rotation=45, cmap="Blues", ax=ax
    )
    ax.set_title("Матрица ошибок — Logistic Regression")
    fig.tight_layout()
    fig.savefig(REPORTS / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    errors = pd.DataFrame({"text": X_test, "true": y_test, "pred": pred})
    errors = errors[errors["true"] != errors["pred"]]
    errors.to_csv(REPORTS / "prediction_errors.csv", index=False, encoding="utf-8-sig")

    # LDA обучается на частотной матрице Bag-of-Words, отдельно от TF-IDF.
    topic_vectorizer = CountVectorizer(
        max_df=1.0, min_df=1, max_features=30000, ngram_range=(1, 1)
    )
    X_bow = topic_vectorizer.fit_transform(df["text_normalized"])
    terms = topic_vectorizer.get_feature_names_out()
    topic_rows = []
    best_lda = None
    best_k = None
    # Несколько значений K сравниваются по читаемости top-слов и perplexity.
    for k in (2, 3, 4):
        lda = LatentDirichletAllocation(
            n_components=k, max_iter=15,
            learning_method="batch", random_state=42
        )
        doc_topics = lda.fit_transform(X_bow)
        perplexity = float(lda.perplexity(X_bow))
        for topic_id, weights in enumerate(lda.components_):
            top_idx = weights.argsort()[-10:][::-1]
            topic_rows.append({
                "K": k,
                "topic": topic_id,
                "top_words": ", ".join(terms[top_idx]),
                "perplexity": round(perplexity, 2)
            })
        if best_lda is None or perplexity < best_lda.perplexity(X_bow):
            best_lda, best_k = lda, k

    topics_df = pd.DataFrame(topic_rows)
    topics_df.to_csv(REPORTS / "topic_words.csv", index=False, encoding="utf-8-sig")

    # График 10 наиболее весомых слов для первой темы выбранной модели.
    weights = best_lda.components_[0]
    top_idx = weights.argsort()[-10:][::-1]
    plt.figure(figsize=(9, 5))
    plt.barh(terms[top_idx][::-1], weights[top_idx][::-1])
    plt.title(f"Топ-10 слов темы 1 (LDA, K={best_k})")
    plt.xlabel("Вес слова")
    plt.tight_layout()
    plt.savefig(REPORTS / "topic_words.png", dpi=160)
    plt.close()

    joblib.dump(model, REPORTS / "sentiment_model.joblib")

    summary = f"""ПРОЕКТ DAY 6 NLP
Автор: Расим
Контакт: texno1st@gmail.co

1. ДАННЫЕ И ПРЕДОБРАБОТКА
Исходных строк: {original_rows}
Строк после удаления пустых текстов/меток: {len(df)}
Пропуски до очистки: {missing_before}
Количество повторяющихся текстов до очистки: {duplicate_count}
Распределение классов:
{counts.to_string()}

Нормализация: нижний регистр, ё заменяется на е, URL заменяются токеном URL,
лишние пробелы удаляются. Отрицания, числа и пунктуация автоматически не удаляются.

2. КЛАССИФИКАЦИЯ ТОНАЛЬНОСТИ
Разбиение: test_size=0.25, random_state=42, stratify=label.
Baseline: DummyClassifier(strategy='most_frequent')
Модель: TF-IDF (1–2 граммы) + Logistic Regression.
Macro-F1 baseline: {baseline_f1:.3f}
Macro-F1 Logistic Regression: {model_f1:.3f}

Отчёт по классам:
{report}

Количество ошибок на тестовой выборке: {len(errors)}
См. prediction_errors.csv и confusion_matrix.png.

3. ТЕМАТИЧЕСКОЕ МОДЕЛИРОВАНИЕ
LDA обучена на Bag-of-Words матрице, значения K: 2, 3, 4.
Выбранное по минимальной обучающей perplexity значение K: {best_k}.
См. topic_words.csv и topic_words.png.
Перплексия сама по себе не доказывает интерпретируемость тем;
необходимо прочитать типичные документы и присвоить темам человеческие названия.

4. ОГРАНИЧЕНИЯ И СЛЕДУЮЩИЕ ШАГИ
Датасет демонстрационный и синтетический; метрики не являются оценкой качества
на реальных пользовательских отзывах. Для содержательных выводов нужен
лицензированный корпус с проверенными метками и достаточным числом примеров.
Следующий шаг: проверить ошибки вручную, оценить темы по примерам документов,
а затем повторить эксперимент на реальном разрешённом корпусе.
"""
    (REPORTS / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print("Готово. Результаты сохранены в папке reports/")

if __name__ == "__main__":
    main()
