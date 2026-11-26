import argparse
import pandas as pd
from mlforecast import MLForecast

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m", "--model",
        type=str,
        default='lgbm_jelsava_PM10',
        help="Model folder (default: lgbm_jelsava_PM10)",
    )
    parser.add_argument(
        "-H", "--history",
        type=str,
        default='history.csv',
        help="History file name (default: history.csv)",
    )
    parser.add_argument(
        "-f", "--forecasts",
        type=str,
        default='forecasts.csv',
        help="Forecasts file name (default: forecasts.csv)",
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default='output.csv',
        help="Output file name (default: output.csv)",
    )
    parser.add_argument(
        "-l", "--lead-time",
        type=int,
        default=72,
        help="Forecast lead time in hours (default: 72)",
    )
    args = parser.parse_args()

    mlf = MLForecast.load(args.model)

    history = pd.read_csv(args.history)
    forecasts = pd.read_csv(args.forecasts)

    history["ds"] = pd.to_datetime(history["ds"])
    forecasts["ds"] = pd.to_datetime(forecasts["ds"])

    assert len(history) == 24, "History should have 24 rows"
    assert args.lead_time > 0, "Lead time must be positive"
    assert len(forecasts) == args.lead_time, (
        f"Forecasts should have {args.lead_time} rows"
    )

    y_hat = mlf.predict(h=args.lead_time, new_df=history, X_df=forecasts)
    y_hat.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()