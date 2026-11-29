# Project Proposal
## Regime-Aware Cross-Asset Transformers for Multi-Factor Alpha Discovery

**Domain:** Artificial Intelligence, Machine Learning and Quantitative Finance  
**Project type:** Applied AI research and software engineering  
**Estimated duration:** 8 weeks  
**Programming language:** Python  
**Difficulty:** Advanced  
**Repository name:** `ml-alpha-discovery`

---

## 1. Abstract

This project investigates the application of machine learning and deep learning to cross-sectional equity return prediction and systematic portfolio construction.

The system will analyse historical financial data, extract financial factors and identify nonlinear relationships between stock characteristics and future returns. It will also test whether market-state information can help a model adapt its predictions and attention across changing market conditions.

Traditional statistical models, gradient-boosted decision trees and Transformer-based neural networks will be implemented and compared under a consistent experimental framework.

The project will evaluate whether regime-aware attention mechanisms and ranking-based learning objectives improve the out-of-sample robustness and economic performance of equity return predictions after transaction costs. A controlled comparison with a conventional Transformer will isolate the contribution of regime adaptation.

The main contribution will be the AI/ML research methodology rather than the development of a profitable trading strategy alone.

## 2. Problem statement

Financial markets are characterised by noisy observations, nonlinear relationships, changing market conditions and low signal-to-noise ratios.

Traditional quantitative models often rely on predefined relationships between financial factors and expected returns. Machine learning provides an alternative approach by learning complex relationships directly from historical observations.

However, increasing model complexity does not necessarily improve predictive or financial performance.

This project investigates whether regime-aware deep learning offers measurable advantages over both traditional statistical and machine learning approaches and a conventional Transformer. Regime-dependent feature selection has prior research precedent, so the contribution will be established through controlled experiments rather than the novelty of regime awareness alone.

## 3. Research question

**Can regime-aware attention mechanisms and ranking-based learning objectives improve the out-of-sample robustness and economic performance of equity return predictions?**

### Secondary research questions

- Do nonlinear models outperform linear regression?
- Does temporal attention improve stock return prediction?
- Does cross-asset attention capture useful relationships between stocks?
- Does a ranking-based loss function outperform conventional regression losses?
- Which financial factors contribute most to predictive performance?
- Does regime-aware adaptation improve robustness relative to a conventional Transformer?
- Which regime signals contribute useful information: volatility, market trend, interest-rate direction or cross-asset correlation?
- Does any benefit persist across independently defined regimes and after transaction costs?
- Do predictive improvements translate into financial performance after transaction costs?

## 4. Project objectives

1. Develop a reproducible financial data processing pipeline.
2. Construct a multi-factor dataset for US equities.
3. Implement statistical and machine learning baseline models.
4. Develop a conventional cross-asset Transformer and a regime-aware variant under matched capacity and training conditions.
5. Compare regression and ranking-based learning objectives.
6. Implement a portfolio construction and backtesting engine.
7. Evaluate predictive accuracy, financial performance and robustness across market regimes.
8. Test regime conditioning and regime-dependent feature selection through controlled ablations.
9. Investigate model explainability and feature importance.
10. Publish a documented GitHub repository and research report.

## 5. Initial project scope

| Parameter | Specification |
|---|---|
| Asset class | US equities |
| Prototype universe | 20 stocks |
| Target universe | 100–500 stocks |
| Historical period | 2010–2025 |
| Data frequency | Daily |
| Prediction horizon | 20 trading days |
| Input features | Initially 15–20, expanding towards 50 |
| Historical input window | 60 trading days |
| Portfolio rebalancing | Monthly |
| Primary ML metric | Spearman rank correlation |
| Primary financial metric | Net Sharpe ratio |
| Advanced architecture | Conventional and regime-aware cross-asset Transformers |

The prototype will use daily price and volume data. Company fundamentals, macroeconomic indicators and sentiment data will be introduced in subsequent development phases.

## 6. Data sources

| Source | Purpose |
|---|---|
| Yahoo Finance | Historical prices and trading volume |
| SEC EDGAR | Financial statements and company fundamentals |
| FRED | Macroeconomic indicators |
| Microsoft Qlib | Quantitative finance datasets and benchmarks |
| Kenneth French Data Library | Established financial factors and benchmarks |

### Initial stock universe

AAPL, MSFT, AMZN, GOOGL, NVDA, META, JPM, BAC, XOM, CVX, JNJ, WMT, PG, KO, PEP, AMD, INTC, IBM, CAT and GS.

This initial universe is intended for technical development only. Formal research conclusions require historically accurate universe membership and consideration of delisted securities.

## 7. Feature engineering

### Momentum factors

- 5-day return
- 10-day return
- 20-day return
- 60-day return
- 120-day return
- 252-day return

### Volatility factors

- 20-day realised volatility
- 60-day realised volatility
- Downside volatility
- Rolling maximum drawdown

### Liquidity factors

- Average trading volume
- Relative trading volume
- Dollar trading volume
- Volume variability

### Technical factors

- Relative Strength Index
- MACD
- Moving average ratios
- Bollinger Band position

### Fundamental factors

- Price-to-earnings ratio
- Price-to-book ratio
- Return on equity
- Revenue growth
- Debt-to-equity ratio
- Profit margins

### Macroeconomic factors

- Interest rates
- Inflation
- Market volatility
- Yield curve slope
- Market index returns

All features must be constructed using information available at the time of prediction.

## 8. Mathematical framework

For each stock i at time t, construct a feature vector containing its financial characteristics.

The prediction target is the stock's forward return over the next 20 trading days.

Future return = Adjusted price at t+20 / Adjusted price at t − 1

The model learns a mapping between historical financial characteristics and future returns.

Predicted return = f(features; model parameters)

The predicted returns are subsequently used to rank all eligible stocks.

The project will investigate two principal learning objectives:

**Regression:** Minimise the difference between predicted and realised returns using mean squared error.

**Learning to rank:** Minimise incorrect ordering between stocks based on their realised future performance.

Cross-sectional normalisation and risk-adjusted return targets will also be investigated.

## 9. Machine learning models

| Model | Category | Purpose |
|---|---|---|
| Momentum strategy | Rule-based | Financial benchmark |
| Ridge regression | Statistical learning | Linear baseline |
| Random Forest | Ensemble learning | Nonlinear baseline |
| LightGBM | Gradient boosting | Primary ML benchmark |
| XGBoost Ranker | Learning to rank | Ranking benchmark |
| MLP | Deep learning | Neural network baseline |
| LSTM | Deep learning | Temporal modelling |
| Transformer | Deep learning | Main research contribution |

All models must use comparable datasets, evaluation periods and information availability.

Hyperparameters will be selected exclusively using training and validation data.

## 10. Proposed Transformer architecture

The advanced model will process historical financial characteristics for multiple stocks simultaneously.

### Architecture components

1. Financial feature embeddings.
2. Temporal positional encoding.
3. Temporal multi-head self-attention.
4. Cross-asset attention.
5. Feed-forward neural network layers.
6. Layer normalisation and residual connections.
7. Prediction or ranking output head.

### Model inputs

A tensor containing:

- Batch dimension
- Stock dimension
- Historical time dimension
- Financial feature dimension

### Model outputs

One predicted return or ranking score per eligible stock.

### Initial hyperparameters

| Parameter | Initial value |
|---|---|
| Lookback window | 60 days |
| Embedding dimension | 64 |
| Attention heads | 4 |
| Transformer layers | 2–3 |
| Dropout | 0.1 |
| Optimiser | AdamW |
| Learning rate | 0.0001 |
| Loss function | MSE or pairwise ranking loss |
| Regularisation | Weight decay and early stopping |

These parameters are starting points for experimentation rather than predetermined optimal values.

### Regime adaptation

The regime-aware model will receive regime descriptors available at the prediction timestamp. Candidate descriptors include trailing realised volatility (high/low), market trend (bull/bear), the direction of interest rates (rising/falling) and average cross-asset correlation (high/low). Thresholds and lookback windows must be defined using training data only and held fixed during validation and testing. Continuous descriptors may be retained alongside categorical states to avoid making results depend entirely on arbitrary cutoffs.

The model may use regime embeddings or a gating mechanism to condition attention and/or feature representations. A conventional Transformer with the same inputs and comparable parameter count is the control. Regime-aware feature selection will be evaluated as a separate ablation so its effect is not conflated with regime-conditioned attention.

## 11. System architecture

The system will consist of the following processing stages:

**Data ingestion → Data validation → Feature engineering → Dataset construction → Model training → Stock ranking → Portfolio construction → Backtesting → Evaluation and explainability**

Each component will be implemented as an independent module to support testing, reproducibility and future extensions.

## 12. Training and validation methodology

| Dataset | Period | Purpose |
|---|---|---|
| Training | 2010–2018 | Model training |
| Validation | 2019–2021 | Model selection |
| Testing | 2022–2025 | Final out-of-sample evaluation |

The project will subsequently implement walk-forward validation and periodic retraining. Regime labels and thresholds must use only information available at each prediction date. Regime definitions will be fixed before final testing; any thresholds learned from data will be estimated within each training window.

Observations whose forward return windows overlap evaluation boundaries must be removed from the preceding training period.

### Bias prevention

The implementation must address:

- Look-ahead bias
- Survivorship bias
- Data leakage
- Selection bias
- Overfitting
- Multiple hypothesis testing
- Publication delays in fundamental data
- Historical revisions to macroeconomic data

The final test dataset must remain untouched until the experimental methodology is established.

## 13. Portfolio construction

At each monthly rebalancing date, the trained model will generate a score for every eligible stock.

Stocks will be ranked according to their predicted future performance.

The following portfolios will be evaluated:

- Long-only portfolio containing the top-ranked stocks.
- Long-short portfolio containing top-ranked and bottom-ranked stocks.
- Equal-weight portfolio.
- Risk-adjusted portfolio.
- Market benchmark portfolio.

The backtesting engine must account for transaction costs, turnover, execution timing, short-selling costs where applicable and portfolio risk constraints.

Trades must not assume execution at prices that were unavailable when the prediction was generated.

## 14. Evaluation metrics

### Machine learning metrics

| Metric | Purpose |
|---|---|
| Mean squared error | Prediction error |
| Mean absolute error | Absolute prediction deviation |
| Out-of-sample R² | Performance relative to a baseline |
| Spearman rank correlation | Stock ranking quality |
| Information coefficient | Relationship between predictions and realised returns |
| IC information ratio | Stability of predictive signals |
| Training and inference time | Computational efficiency |

### Financial metrics

| Metric | Purpose |
|---|---|
| Cumulative return | Overall financial performance |
| Annualised return | Annual growth |
| Sharpe ratio | Risk-adjusted return |
| Sortino ratio | Downside risk-adjusted return |
| Maximum drawdown | Largest portfolio decline |
| Portfolio turnover | Trading frequency |
| Market beta | Market exposure |
| Factor-adjusted alpha | Excess performance after controlling for risk factors |
| Net return | Performance after trading costs |

## 15. Research experiments

### Experiment 1: Linear versus nonlinear learning

Compare Ridge regression against Random Forest and LightGBM.

Determine whether nonlinear relationships improve predictive performance.

### Experiment 2: Traditional ML versus deep learning

Compare LightGBM, MLP, LSTM and Transformer models.

Determine whether increased model complexity provides measurable benefits.

### Experiment 3: Attention mechanisms

Compare Transformers with temporal attention only, cross-asset attention only and combined attention.

Evaluate the contribution of each architectural component.

### Experiment 4: Custom loss functions

Compare mean squared error against pairwise ranking loss.

Evaluate whether optimising relative stock performance improves portfolio outcomes.

### Experiment 5: Feature ablation

Remove individual groups of financial factors and measure their effect on predictive performance.

### Experiment 6: Market regime analysis

Evaluate model performance during bull markets, bear markets, high-volatility periods and low-volatility periods.

### Experiment 7: Explainable AI

Use SHAP, permutation importance and ablation studies to investigate which features influence predictions.

Attention weights may be analysed but should not be treated as definitive explanations.

### Experiment 8: Transaction cost sensitivity

Evaluate whether predictive signals remain economically meaningful under different transaction cost assumptions.

## 16. Technology stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical computation |
| pandas / Polars | Data processing |
| PyArrow / Parquet | Data storage |
| DuckDB | Analytical queries |
| yfinance | Prototype data ingestion |
| SciPy | Statistical analysis |
| scikit-learn | Statistical and ML models |
| LightGBM | Gradient boosting |
| XGBoost | Learning to rank |
| PyTorch | Deep learning |
| Optuna | Hyperparameter optimisation |
| SHAP | Explainable AI |
| MLflow | Experiment tracking |
| Matplotlib / Plotly | Visualisation |
| Streamlit | Interactive dashboard |
| pytest | Automated testing |
| Docker | Reproducible deployment |
| GitHub Actions | Continuous integration |

## 17. Repository structure

    ml-alpha-discovery/
    ├── configs/
    │   ├── data.yaml
    │   ├── baseline.yaml
    │   └── transformer.yaml
    ├── data/
    │   ├── raw/
    │   └── processed/
    ├── notebooks/
    │   ├── 01_exploratory_analysis.ipynb
    │   ├── 02_feature_engineering.ipynb
    │   ├── 03_baseline_models.ipynb
    │   └── 04_model_analysis.ipynb
    ├── src/
    │   ├── data/
    │   ├── features/
    │   ├── models/
    │   │   ├── ridge.py
    │   │   ├── lightgbm_model.py
    │   │   ├── lstm.py
    │   │   └── transformer.py
    │   ├── training/
    │   ├── portfolio/
    │   ├── backtesting/
    │   └── evaluation/
    ├── experiments/
    ├── tests/
    ├── dashboard/
    ├── results/
    ├── reports/
    ├── README.md
    ├── requirements.txt
    ├── Dockerfile
    ├── LICENSE
    └── .gitignore

## 18. Implementation roadmap

### Week 1: Data engineering

- Create the repository and Python environment.
- Download historical data for 20 stocks.
- Validate missing values and market data quality.
- Implement a reusable data ingestion pipeline.
- Conduct exploratory data analysis.

**Deliverable:** Clean historical market dataset.

### Week 2: Feature engineering

- Implement momentum, volatility and liquidity factors.
- Calculate forward return targets.
- Implement cross-sectional normalisation.
- Create chronological dataset splits.
- Develop data leakage prevention tests.

**Deliverable:** ML-ready financial dataset.

### Week 3: Baseline models

- Implement a momentum benchmark.
- Train Ridge regression.
- Train LightGBM.
- Evaluate prediction and ranking performance.
- Establish experiment tracking.

**Deliverable:** Baseline performance report.

### Week 4: Deep learning

- Implement PyTorch datasets and data loaders.
- Develop an MLP and LSTM.
- Implement temporal attention.
- Develop the initial Transformer architecture.

**Deliverable:** Working deep learning models.

### Week 5: Advanced AI research

- Implement cross-asset attention.
- Add regime descriptors and a regime-conditioned attention or gating variant.
- Implement a custom ranking loss.
- Conduct hyperparameter optimisation.
- Perform architectural ablation studies.

**Deliverable:** Custom Transformer and comparative results.

### Week 6: Portfolio and backtesting

- Implement portfolio construction.
- Develop the backtesting engine.
- Introduce transaction costs and risk constraints.
- Evaluate financial performance.

**Deliverable:** Reproducible backtesting framework.

### Week 7: Model evaluation

- Implement walk-forward validation.
- Conduct market regime analysis.
- Evaluate model explainability.
- Analyse feature importance and model robustness.

**Deliverable:** Comprehensive research results.

### Week 8: Portfolio presentation

- Develop an interactive Streamlit dashboard.
- Complete automated tests.
- Finalise documentation.
- Write the research paper.
- Publish the GitHub repository.

**Deliverable:** Complete portfolio project.

## 19. Expected deliverables

1. Public GitHub repository.
2. Reproducible financial data pipeline.
3. Multi-factor feature engineering library.
4. Statistical and machine learning baseline models.
5. Conventional and regime-aware PyTorch Transformer architectures.
6. Custom ranking loss implementation and controlled comparison.
7. Portfolio construction and backtesting engine with regime-level reporting.
8. Model comparison and ablation studies.
9. Interactive research dashboard.
10. Research paper of approximately 8–12 pages.

## 20. Success criteria

The project will be considered successful when:

- The complete data and training pipeline is reproducible.
- All models are evaluated under consistent conditions.
- Data leakage prevention is documented and tested.
- The conventional and regime-aware Transformer architectures are implemented and evaluated under controlled conditions.
- Predictive performance is assessed on unseen data.
- Financial results account for trading costs.
- Research findings include positive and negative results.
- Model limitations are clearly documented.

Outperforming the market or the LightGBM baseline is not a mandatory success criterion. A rigorous explanation of why an advanced model fails to outperform simpler alternatives is also a valid research contribution.

## 21. Risks and mitigation

| Risk | Mitigation |
|---|---|
| Insufficient financial data | Start with daily price and volume data |
| Survivorship bias | Obtain historically accurate stock universe data |
| Data leakage | Chronological splits and automated tests |
| Model overfitting | Regularisation and walk-forward validation |
| Limited GPU resources | Start with compact neural networks |
| Weak predictive signals | Focus on ranking and robust statistical analysis |
| Unrealistic backtesting | Introduce execution constraints and trading costs |
| Excessive project scope | Prioritise the minimum viable research pipeline |

## 22. Academic references

1. Gu, S., Kelly, B. and Xiu, D. (2020). Empirical Asset Pricing via Machine Learning.
2. Vaswani, A. et al. (2017). Attention Is All You Need.
3. Ke, G. et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree.
4. Chen, T. and Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System.
5. López de Prado, M. (2018). Advances in Financial Machine Learning.
6. Fama, E. F. and French, K. R. (1993). Common Risk Factors in the Returns on Stocks and Bonds.
7. Lundberg, S. M. and Lee, S. I. (2017). A Unified Approach to Interpreting Model Predictions.

## 23. Future extensions

- Financial news sentiment using FinBERT.
- Graph neural networks for cross-asset relationships.
- Self-supervised financial time-series learning.
- Contrastive learning for stock representations.
- Market regime-aware Transformers.
- Reinforcement learning for portfolio allocation.
- Uncertainty estimation using probabilistic neural networks.
- Transfer learning across financial markets.
- Automated experiment and model monitoring.

## 24. Research positioning

| Research component | Purpose |
|---|---|
| Gu, Kelly & Xiu | Academic foundation in empirical asset pricing with machine learning |
| MASTER | Architectural reference for cross-sectional stock representation and attention |
| Ridge and LightGBM | Statistical and nonlinear baseline models |
| Conventional cross-asset Transformer | Core deep learning control architecture |
| Market regime adaptation | Experimental extension; tested against the conventional Transformer |
| Ranking loss | Learning objective for cross-sectional ordering |
| Backtesting | Economic validation after costs and portfolio constraints |

The contribution is the controlled evaluation of whether regime-conditioned attention and ranking-based learning improve robustness and net economic performance. Regime-dependent feature selection is treated as an established related idea and measured separately. MASTER is an architectural reference, not a result or a claim of novelty; its relevance and implementation details should be reviewed against the original paper before implementation.

## 25. Final portfolio description

Developed an end-to-end quantitative machine learning research platform for cross-sectional equity return prediction. Implemented statistical baselines, gradient-boosting models and conventional and regime-aware Transformer architectures combining temporal and cross-asset attention. Investigated ranking-based learning objectives, regime adaptation, feature importance, model robustness and financial performance through chronological validation and transaction-cost-aware backtesting.

This description should be used once the corresponding components have been completed.