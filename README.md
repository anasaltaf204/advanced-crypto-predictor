# 🚀 Advanced Crypto Predictor

A high-accuracy **cryptocurrency price prediction & trading suggestion system** powered by:
- **Deep Learning**: LSTM-GRU, TCN
- **Machine Learning**: XGBoost, LightGBM, CatBoost, RandomForest, SVR
- **Statistical Models**: ARIMA, Prophet, Holt-Winters
- **Technical Indicators**: 20+ (RSI, MACD, Bollinger Bands, ATR, ADX, MFI, OBV, Fibonacci, etc.)
- **Candlestick Pattern Recognition**
- **Sentiment Analysis** from 3 news APIs
- **Risk Management & Trade Sizing**

Trained on **full historical data** (2017–present) with model caching and sentiment-driven decisions.

> ⚠️ **For educational & simulation purposes only. Not financial advice.**

---

## 🔧 Features

- ✅ Fetches full historical OHLCV data via **Binance API**
- ✅ Auto-caches data and trained models to disk
- ✅ 80+ engineered features per candle
- ✅ Ensemble of 10+ AI models with weighted voting
- ✅ Real-time news sentiment from CryptoPanic, NewsAPI, NewsData.io
- ✅ Dynamic position sizing & risk management
- ✅ Stop-loss / take-profit based on ATR
- ✅ Confidence scoring & risk assessment

---

## ⏱️ Performance

- **First run**: ~10–30 mins (downloads full history + trains models)
- **Subsequent runs**: ~1–2 mins (uses cached data & saved models)

---

## 📦 Requirements

- Python 3.8+
- Required packages: see `requirements.txt`

---

## 🚀 Quick Start

1. **Clone the repo**
   ```bash
   git clone https://github.com/your-username/advanced-crypto-predictor.git
   cd advanced-crypto-predictor