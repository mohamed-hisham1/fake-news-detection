# Fake News Detection — NLP & Deep Learning

Binary classification of news articles as **Real** or **Fake** using the [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) (44,898 articles). Compares a classical NLP baseline against an LSTM neural network, then runs controlled experiments on optimizer choice and activation functions.

## Pipeline

1. **EDA** — inspected class balance and subject-category distribution across both Fake.csv and True.csv
2. **Preprocessing** — merged the two files into one DataFrame with a binary `category` label (1 = fake, 0 = real); dropped 631 rows with empty article text (44,898 → 44,267)
3. **Text cleaning** — lowercased text, stripped Reuters bylines and dateline prefixes via regex, removed a combined stopword set (spaCy's 326 + NLTK's 198 → 401 unique after merging), and applied WordNet lemmatization
4. **Visualization** — class distribution plots and word clouds for real vs. fake corpora to inspect discriminative vocabulary
5. **Baseline model** — TF-IDF + LinearSVC
6. **Neural network** — Keras LSTM with EarlyStopping
7. **Optimizer comparison** — Adam vs. SGD on identical architecture
8. **Activation comparison** — ReLU vs. Tanh vs. Sigmoid on an added hidden dense layer

## Results

### Baseline: TF-IDF + LinearSVC

| Metric | Score |
|---|---|
| Accuracy | 99.10% |
| Precision (both classes) | 0.99 |
| Recall (both classes) | 0.99 |
| F1-score (both classes) | 0.99 |

Confusion matrix: `[[6354, 71], [48, 6808]]` — only 119 misclassifications out of 13,281 test samples.

### LSTM

Architecture: `Embedding(64-dim) → LSTM(64) → Dropout(0.3) → Dense(1, sigmoid)`, trained with `binary_crossentropy` and `EarlyStopping(patience=2, restore_best_weights=True)`.

| Metric | Score |
|---|---|
| Accuracy | 95.89% |
| Precision (Real / Fake) | 0.94 / 0.98 |
| Recall (Real / Fake) | 0.98 / 0.94 |
| F1-score (Real / Fake) | 0.96 / 0.96 |

The classical TF-IDF + LinearSVC baseline actually **outperformed** the LSTM here — a reminder that simpler models can win on tasks with strong lexical signal (byline patterns, phrasing conventions) once the text is well-cleaned.

### Optimizer comparison: Adam vs. SGD

Same architecture, 5 epochs, identical data split:

| Optimizer | Best Val Accuracy |
|---|---|
| Adam | 90.06% |
| SGD | 53.79% |

SGD (default learning rate, no momentum) failed to escape a near-random-guessing plateau within 5 epochs, while Adam's adaptive learning rate converged quickly — a concrete illustration of why Adam is the default choice for most NLP/RNN tasks.

### Activation function comparison

Same architecture with an added `Dense(32, activation=X)` hidden layer before the output:

| Activation | Best Val Accuracy |
|---|---|
| ReLU | 91.00% |
| Tanh | 93.80% |
| Sigmoid | 96.58% |

## Setup

```bash
git clone <your-repo-url>
cd <repo-name>
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
```

**Data**: this notebook was built on Kaggle and references the dataset via a Kaggle-internal path (`/kaggle/input/...`). To run it elsewhere:

1. Download the dataset — either via the [Kaggle web page](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) or the Kaggle CLI:
   ```bash
   kaggle datasets download -d clmentbisaillon/fake-and-real-news-dataset -p data --unzip
   ```
2. Update the two `pd.read_csv(...)` paths near the top of the notebook to point at wherever you placed `Fake.csv` and `True.csv` (e.g. `data/Fake.csv`, `data/True.csv`).

## Usage

Open `fake-news-detection.ipynb` in Jupyter or Google Colab and run all cells top to bottom. A GPU speeds up the LSTM training cells considerably but isn't required.

## What this project covers

- Merging and preprocessing multi-source text data with binary labeling
- Custom text-cleaning pipeline: regex-based noise removal, combined multi-library stopword filtering, lemmatization
- Classical NLP baseline (TF-IDF + LinearSVC) vs. deep learning (LSTM) on the same task
- `EarlyStopping` to prevent overfitting during Keras training
- Controlled experiments isolating the effect of optimizer choice and activation function on convergence and final accuracy

## Dataset

[Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) — 23,481 fake articles and 21,417 real articles, sourced from Kaggle.
