# Stock Price Direction Prediction with Random Forest

A machine learning pipeline that predicts whether a stock's closing price will be **higher or lower** the next trading day, using six momentum-based technical indicators and a Random Forest classifier.

---

## Credits & References

This project is based on the methodology documented in:

> **"Predicting the Direction of Stock Prices Using Random Forest in Python"**  
> *Alex Reed, January 4th, 2020*

The indicator definitions, formulas, and model-building approach are sourced directly from that tutorial. Full credit for the original methodology goes to the author.

**Adaptations made in this project:**

- Data fetched via `yfinance` instead of the TD Ameritrade API (no credentials required)
- Tickers updated to: `AAPL`, `JPM`, `IBM`, `MSFT`, `TSLA` — 10 years of daily data
- Deprecated sklearn APIs updated (`plot_roc_curve` → `RocCurveDisplay`, `plot_confusion_matrix` → `ConfusionMatrixDisplay`)
- Markdown explanations added throughout the notebook

---

## Project Structure

```
├── RandomForest.ipynb     # Main notebook — fully annotated
├── requirements.txt       # Python dependencies
└── README.md
```

---

## Pipeline Overview

| Step | Description |
|------|-------------|
| **1. Data Collection** | Download OHLCV data via `yfinance` for 5 tickers |
| **2. Preprocessing** | Sort by ticker & date, fix boundary NaNs, apply optional EWMA smoothing |
| **3. Indicators** | Calculate RSI, Stochastic Oscillator, Williams %R, MACD, Price Rate of Change, On Balance Volume |
| **4. Model** | Train a `RandomForestClassifier` (100 trees, Gini criterion, OOB enabled) |
| **5. Evaluation** | Accuracy, classification report, confusion matrix, feature importance, ROC curve, OOB score |
| **6. Tuning** | Hyperparameter optimisation via `RandomizedSearchCV` |

---

## Technical Indicators Used

All indicators are **momentum-based** — a deliberate choice from the original paper, grounded in the hypothesis that momentum precedes price direction.

| Indicator | Window | Signal |
|-----------|--------|--------|
| RSI | 14 days | >70 overbought / <30 oversold |
| Stochastic Oscillator (K%) | 14 days | Momentum relative to recent range |
| Williams %R | 14 days | > −20 sell / < −80 buy |
| MACD | 12/26/9 EMA | Crossover with signal line |
| Price Rate of Change | 9 days | % change vs. n periods ago |
| On Balance Volume | Cumulative | Volume confirms price direction |

---

## Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the notebook

```bash
jupyter notebook RandomForest.ipynb
```

Data is fetched automatically from Yahoo Finance when you run the notebook — no API keys needed.

---

## Results (example run)

| Metric | Value |
|--------|-------|
| Test Accuracy | ~71–73% |
| AUC (ROC Curve) | ~0.78 |
| OOB Score | ~0.69 |

Results will vary slightly depending on the date the data is fetched and sklearn version.

---

## Considerations

- **Class balance** — Check whether Up Days and Down Days are roughly balanced in your dataset.
- **Stock universe** — The model was trained on large-cap, relatively stable stocks. Performance may differ on small-caps or highly volatile assets.
- **Indicator selection** — All features are momentum-based. Mixing in trend or mean-reversion indicators may improve or alter results.
- **Not financial advice** — Prediction accuracy does not imply trading profitability. Real-world performance must account for transaction costs, slippage, and market microstructure.

---

## License

This project is released for educational purposes. Original methodology © Alex Reed (2020).
