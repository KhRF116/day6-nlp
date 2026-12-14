# День 6 · NLP — проект Расима

**Автор:** Расим  
**Контакт:** texno1st@gmail.co

## Описание
Учебный проект по предобработке текстов, классификации тональности с TF-IDF и Logistic Regression,
сравнению с majority baseline и тематическому моделированию LDA.

> В `data/reviews.csv` находится демонстрационный синтетический набор данных, созданный для
> проверки запуска проекта. Он не является реальными отзывами, а метрики не следует трактовать
> как результат исследования реальных пользователей.

## Структура
```text
day6-nlp-rasim/
├── data/
│   └── reviews.csv
├── src/
│   └── analyze.py
├── reports/
│   ├── class_distribution.png
│   ├── cleaned_reviews.csv
│   ├── confusion_matrix.png
│   ├── prediction_errors.csv
│   ├── sentiment_model.joblib
│   ├── summary.txt
│   ├── topic_words.csv
│   └── topic_words.png
└── requirements.txt
```

## Запуск в Windows PowerShell
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/analyze.py
```

Для Linux/macOS активируйте окружение командой `source .venv/bin/activate`.

## Входные данные
CSV-файл должен содержать два столбца:
- `text` — текст отзыва;
- `label` — метка тональности.

Чтобы использовать собственный корпус, замените `data/reviews.csv`, предварительно сохранив
исходный файл отдельно. Рекомендуется проверить пропуски, дубликаты, язык и баланс классов.

## Методика
1. Нормализация: нижний регистр, `ё` → `е`, замена URL, нормализация пробелов.
2. Стратифицированное train/test-разбиение.
3. Сравнение `DummyClassifier` с Pipeline `TfidfVectorizer + LogisticRegression`.
4. Оценка precision, recall, F1 и построение матрицы ошибок.
5. LDA на отдельной частотной матрице Bag-of-Words для K=2, 3, 4.

LDA темы требуют ручной интерпретации. Перплексия на обучающих данных сама по себе
не является достаточным критерием качества тем.

## Конфиденциальность
Используйте только лицензированные и разрешённые данные. Не включайте в отчёты
идентифицирующие и чувствительные тексты.
