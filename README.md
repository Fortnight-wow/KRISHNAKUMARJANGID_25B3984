# Regime-Shift: Macro-Aware Tactical Asset Allocation Engine

Capstone Project -- HMM-driven regime detection for Indian multi-asset portfolios.

Two notebooks:

| File | What |
|---|---|
| `Project_Guide_Final_solved.ipynb` | Learning guide: NumPy, Pandas, features, yfinance, lookahead bias, walk-forward, HMM/PyTorch |
| `Advanced Project/regime_shift.ipynb` | Full implementation: HMM + cvxpy + walk-forward + transaction costs + benchmarks |

---

## RegimeShift (`Advanced Project/regime_shift_bug_free.ipynb`)

HMM detects Bull/Bear/Crisis, rebalances NIFTYBEES + GOLDBEES + LTGILTBEES.

### Requirements

| Requirement | How |
|---|---|
| Assets | NIFTYBEES.NS (NSE), GOLDBEES.NS (gold), LTGILTBEES.NS (bonds) |
| Tools | hmmlearn, cvxpy, yfinance |
| Walk-forward | Expanding-window folds, HMM re-fit per fold, test scaled on train stats |
| Transaction costs | 7 bps (5-10 range), multiplicative drag: `np.log(1 - cost)` |
| Benchmarks | 60/40 (equity/bond), equal-weight (33% each), same costs |
| Format | Jupyter notebook + README |

### Pipeline

1. Download 3 Indian ETFs via yfinance (2020-2025)
2. Feature engineering: log returns, 21d momentum, 21d vol, z-scored via expanding windows
3. Walk-forward splits (2yr train, 3mo test)
4. HMM per fold, labelled by vol (low=Bull, mid=Bear, high=Crisis)
5. Regime-conditional min-variance via cvxpy (long-only)
6. Daily backtest with monthly rebalance + cost drag
7. 60/40 and equal-weight benchmarks
8. Metrics: CAGR, Sharpe, max DD, Calmar, win rate, regime-conditional stats
9. Plots: equity curves, drawdown, weights, regime distribution

### Tech Stack

| Library | Role |
|---|---|
| numpy, pandas | Data, vectorized math |
| matplotlib | Plots |
| yfinance | Market data |
| hmmlearn | HMM classifier |
| cvxpy | Portfolio optimization |
| scipy | Stats utilities |
| scikit-learn | Optional scaling/metrics |

### Getting Started

```
pip install numpy pandas matplotlib yfinance scipy hmmlearn cvxpy scikit-learn
jupyter notebook Project_Guide_Final.ipynb
jupyter notebook "Advanced Project/regime_shift.ipynb"
```

### Project Layout

```
.
+-- Project_Guide_Final.ipynb
+-- README.md
+-- Advanced Project/
|   +-- regime_shift.ipynb
|   +-- output/
|       +-- results.png
|       +-- momentum_results.png
+-- .freebuff/
```

### Key Design

**Transaction costs**: `new_value = old_value * exp(ret) * (1 - cost)` where `cost = turnover * bps / 10000`.

**Lookahead prevention**: expanding-window z-scoring, HMM re-fit per fold, test scaled on train stats only.

**Regime labelling**: sort HMM states by mean vol -- highest=Crisis, lowest=Bull, middle=Bear.

### Extending

- More NSE ETFs (BANKBEES, ITBEES, JUNIORBEES)
- Max Sharpe, risk parity, Black-Litterman
- Dynamic costs by liquidity
- `covariance_type='full'`, `n_components=4`
- PyTorch classifier alternative
- Weekly live-deployment script

### References

- [hmmlearn](https://hmmlearn.readthedocs.io/)
- [yfinance](https://github.com/ranaroussi/yfinance)
- [cvxpy](https://www.cvxpy.org/)
- [Baum-Welch](https://en.wikipedia.org/wiki/Baum%E2%80%93Welch_algorithm)
- [Viterbi](https://en.wikipedia.org/wiki/Viterbi_algorithm)
