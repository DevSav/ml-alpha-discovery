"""Train simple return-prediction baselines on train and validation periods."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge

# Import the shared split and feature list from sibling modules under src/.
from dataset import chronological_splits
from technical import FEATURE_COLUMNS


def _keep_complete_rows(panel: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Keep rows with all requested inputs and a known target."""
    # Early lookback rows have missing 252-day features; remove them before fitting.
    return panel.dropna(subset=columns).copy().reset_index(drop=True)


def _daily_rank_ic(panel: pd.DataFrame) -> pd.Series:
    """Calculate one cross-sectional Spearman correlation per signal date."""
    daily_values = []

    # Rank predictions against realized returns separately for each date.
    for signal_date, daily_panel in panel.groupby("date", sort=True):
        if len(daily_panel) < 2:
            continue
        if daily_panel["prediction"].nunique() < 2:
            continue
        if daily_panel["target"].nunique() < 2:
            continue

        rank_ic = daily_panel["prediction"].corr(
            daily_panel["target"], method="spearman"
        )
        if pd.notna(rank_ic):
            daily_values.append((signal_date, rank_ic))

    # Keep dates in the index so the report can state the number of observations.
    return pd.Series(
        data=[value for _, value in daily_values],
        index=[date for date, _ in daily_values],
        name="rank_ic",
    )


def _prediction_metrics(
    validation: pd.DataFrame, training_target_mean: float
) -> dict:
    """Summarize forecast error and daily rank quality on validation data."""
    actual = validation["target"].to_numpy()
    predicted = validation["prediction"].to_numpy()

    # Use the training-period target mean as the no-skill regression baseline.
    baseline_error = np.square(actual - training_target_mean).sum()
    model_error = np.square(actual - predicted).sum()
    out_of_sample_r2 = np.nan
    if baseline_error > 0:
        out_of_sample_r2 = 1.0 - model_error / baseline_error

    # Rank IC is computed per day, then summarized over validation dates.
    daily_ic = _daily_rank_ic(validation)
    ic_mean = daily_ic.mean()
    ic_std = daily_ic.std(ddof=1)
    ic_information_ratio = np.nan
    if pd.notna(ic_std) and ic_std > 0:
        ic_information_ratio = ic_mean / ic_std

    return {
        "validation_rows": len(validation),
        "validation_dates": len(daily_ic),
        "mse": np.mean(np.square(actual - predicted)),
        "mae": np.mean(np.abs(actual - predicted)),
        "out_of_sample_r2": out_of_sample_r2,
        "mean_daily_rank_ic": ic_mean,
        "std_daily_rank_ic": ic_std,
        "daily_ic_information_ratio": ic_information_ratio,
    }


def _fit_ridge(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    feature_columns: list,
    target_column: str,
    alpha: float,
) -> tuple:
    """Fit Ridge on training rows and return predictions plus runtimes."""
    # Fit the linear model using only the training period.
    model = Ridge(alpha=alpha)
    start_time = time.perf_counter()
    model.fit(training[feature_columns], training[target_column])
    fit_seconds = time.perf_counter() - start_time

    # Generate validation predictions without refitting on validation labels.
    start_time = time.perf_counter()
    predictions = model.predict(validation[feature_columns])
    prediction_seconds = time.perf_counter() - start_time
    return predictions, fit_seconds, prediction_seconds


def _fit_lightgbm(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    feature_columns: list,
    target_column: str,
    model_settings: dict,
) -> tuple:
    """Fit a small LightGBM regressor and return validation predictions."""
    # Fixed settings keep this first baseline comparison simple and reproducible.
    model = LGBMRegressor(
        n_estimators=int(model_settings["n_estimators"]),
        learning_rate=float(model_settings["learning_rate"]),
        num_leaves=int(model_settings["num_leaves"]),
        min_child_samples=int(model_settings["min_child_samples"]),
        random_state=int(model_settings["random_state"]),
        verbosity=-1,
        n_jobs=-1,
    )

    # Fit only on the training period; the validation period is for evaluation.
    start_time = time.perf_counter()
    model.fit(training[feature_columns], training[target_column])
    fit_seconds = time.perf_counter() - start_time

    # Measure prediction time separately from fitting time.
    start_time = time.perf_counter()
    predictions = model.predict(validation[feature_columns])
    prediction_seconds = time.perf_counter() - start_time
    return predictions, fit_seconds, prediction_seconds


def _write_report(
    report_path: Path,
    results: pd.DataFrame,
    training: pd.DataFrame,
    validation: pd.DataFrame,
) -> None:
    """Write a small Markdown summary of the validation-only results."""
    # Build a small Markdown table directly so no table-formatting dependency is needed.
    metric_columns = [
        "model",
        "validation_rows",
        "mean_daily_rank_ic",
        "std_daily_rank_ic",
        "daily_ic_information_ratio",
        "mse",
        "mae",
        "out_of_sample_r2",
        "fit_seconds",
        "prediction_seconds",
    ]
    table_lines = [
        "| " + " | ".join(metric_columns) + " |",
        "| " + " | ".join(["---"] * len(metric_columns)) + " |",
    ]
    for row in results[metric_columns].to_dict(orient="records"):
        values = []
        for column in metric_columns:
            value = row[column]
            if pd.isna(value):
                values.append("")
            elif isinstance(value, (float, np.floating)):
                values.append("{:.5f}".format(value))
            else:
                values.append(str(value))
        table_lines.append("| " + " | ".join(values) + " |")

    lines = [
        "# Week 3 baseline validation results",
        "",
        "**Status:** Pipeline smoke test on the current 20-stock prototype universe.",
        "**Use:** Engineering check only; not a valid estimate of investable performance.",
        "",
        "## Data periods",
        "",
        "- Training signals: {} to {} ({} rows after feature warm-up).".format(
            training["date"].min().date(), training["date"].max().date(), len(training)
        ),
        "- Validation signals: {} to {} ({} rows).".format(
            validation["date"].min().date(),
            validation["date"].max().date(),
            len(validation),
        ),
        "- The configured 2022–2025 test period was not used for fitting or evaluation.",
        "- Training target mean used for out-of-sample R² baseline: {:.6f}.".format(
            training["target"].mean()
        ),
        "",
        "## Validation metrics",
        "",
        *table_lines,
        "",
        "The daily IC information ratio is the mean daily Spearman rank IC divided by its sample standard deviation; it is not annualized.",
        "",
        "## Limitations",
        "",
        "- The universe is a fixed list of current large companies and has survivorship bias.",
        "- No portfolio construction, transaction costs, or execution simulation is included.",
        "- Model settings are fixed rather than tuned; no validation-driven parameter selection was performed.",
        "- These results are only a pipeline smoke test. Formal comparisons require historical membership and delisted securities.",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run(config_path: str) -> pd.DataFrame:
    """Train momentum, Ridge, and LightGBM baselines; score validation only."""
    # Resolve all configured paths from the repository root.
    baseline_config_path = Path(config_path).resolve()
    repository_root = baseline_config_path.parent.parent
    config = yaml.safe_load(baseline_config_path.read_text(encoding="utf-8"))
    data_config_path = repository_root / config["data_config"]
    data_config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))

    # Load the feature panel but create only train and validation splits.
    panel_path = repository_root / config["panel_path"]
    panel = pd.read_parquet(panel_path)
    split_settings = {
        "train": data_config["splits"]["train"],
        "validation": data_config["splits"]["validation"],
    }
    horizon = int(data_config["target"]["horizon_days"])
    target_column = "forward_return_{}d".format(horizon)
    split_panels = chronological_splits(panel, split_settings, target_column)

    # Use only cross-sectionally normalized features as model inputs.
    feature_columns = [column + "_cs_zscore" for column in FEATURE_COLUMNS]
    required_training_columns = feature_columns + [target_column]
    training = _keep_complete_rows(split_panels["train"], required_training_columns)
    validation = _keep_complete_rows(split_panels["validation"], required_training_columns)

    if training.empty or validation.empty:
        raise ValueError("Training or validation split is empty after removing missing features")

    # Rename target locally to keep evaluation code independent of horizon naming.
    training = training.copy()
    validation = validation.copy()
    training["target"] = training[target_column]
    validation["target"] = validation[target_column]
    training_target_mean = float(training["target"].mean())
    result_rows = []

    # The momentum benchmark uses 20-day trailing return directly as its score.
    momentum_validation = validation[["date", "target", "return_20d"]].dropna().copy()
    momentum_validation = momentum_validation.rename(columns={"return_20d": "prediction"})
    momentum_ic = _daily_rank_ic(momentum_validation)
    momentum_std = momentum_ic.std(ddof=1)
    momentum_ir = np.nan
    if pd.notna(momentum_std) and momentum_std > 0:
        momentum_ir = momentum_ic.mean() / momentum_std
    result_rows.append(
        {
            "model": "Momentum (20-day return)",
            "validation_rows": len(momentum_validation),
            "validation_dates": len(momentum_ic),
            "mse": np.nan,
            "mae": np.nan,
            "out_of_sample_r2": np.nan,
            "mean_daily_rank_ic": momentum_ic.mean(),
            "std_daily_rank_ic": momentum_std,
            "daily_ic_information_ratio": momentum_ir,
            "fit_seconds": 0.0,
            "prediction_seconds": 0.0,
        }
    )

    # Train and evaluate Ridge using the same rows and features as LightGBM.
    model_settings = config["models"]
    ridge_predictions, ridge_fit, ridge_predict = _fit_ridge(
        training,
        validation,
        feature_columns,
        target_column,
        float(model_settings["ridge"]["alpha"]),
    )
    ridge_validation = validation[["date", "target"]].copy()
    ridge_validation["prediction"] = ridge_predictions
    ridge_metrics = _prediction_metrics(ridge_validation, training_target_mean)
    ridge_metrics.update(
        {
            "model": "Ridge",
            "fit_seconds": ridge_fit,
            "prediction_seconds": ridge_predict,
        }
    )
    result_rows.append(ridge_metrics)

    # Train and evaluate LightGBM with the same chronological split.
    lightgbm_predictions, lightgbm_fit, lightgbm_predict = _fit_lightgbm(
        training,
        validation,
        feature_columns,
        target_column,
        model_settings["lightgbm"],
    )
    lightgbm_validation = validation[["date", "target"]].copy()
    lightgbm_validation["prediction"] = lightgbm_predictions
    lightgbm_metrics = _prediction_metrics(lightgbm_validation, training_target_mean)
    lightgbm_metrics.update(
        {
            "model": "LightGBM",
            "fit_seconds": lightgbm_fit,
            "prediction_seconds": lightgbm_predict,
        }
    )
    result_rows.append(lightgbm_metrics)

    # Save metrics locally and write a human-readable report. The output folder
    # is gitignored so generated experiment results are not accidentally committed.
    results = pd.DataFrame(result_rows)
    metrics_path = repository_root / config["metrics_path"]
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(metrics_path, index=False)
    report_path = repository_root / config["validation_report"]
    _write_report(report_path, results, training, validation)

    print("Saved validation metrics:", metrics_path)
    print("Saved validation report:", report_path)
    print(results.to_string(index=False))
    return results


def main() -> None:
    """Run the baseline comparison using a YAML configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.yaml", help="Baseline YAML config")
    arguments = parser.parse_args()
    run(arguments.config)


if __name__ == "__main__":
    main()
