from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

import pandas as pd

from . import data, forecast, report, study


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _returns(args) -> pd.DataFrame:
    path = data.download(Path(args.data))
    returns = data.log_returns(data.load_prices(path), start=args.start)
    if args.markets:
        returns = returns[[c for c in returns.columns if c.split()[0] in args.markets or c in args.markets]]
    return returns


def cmd_download(args) -> None:
    path = data.download(Path(args.data))
    _log(f"data at {path} (sha256 {data.sha256(path)[:12]})")


def cmd_aftershocks(args) -> None:
    returns = _returns(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table, curves = study.aftershock_table(returns, data.market_groups(returns.columns), n_boot=args.boot, n_null=args.null, log=_log)
    table.to_csv(out / "aftershocks.csv", index=False)
    curves.to_csv(out / "aftershock_profiles.csv", index=False)
    report.plot_profiles(curves, table, out / "aftershock_profiles.png")
    _log(f"wrote {out / 'aftershocks.csv'}")


def cmd_etas(args) -> None:
    returns = _returns(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = study.etas_table(returns, data.market_groups(returns.columns), log=_log)
    table.to_csv(out / "etas_full_sample.csv", index=False)
    _log(f"wrote {out / 'etas_full_sample.csv'}")


def cmd_forecast(args) -> None:
    returns = _returns(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = forecast.Settings(first_test=args.first_test, refit_years=args.refit_years)
    pred, etas_table = forecast.walk_forward(returns, cfg, log=_log)
    if _has_parquet():
        pred.to_parquet(out / "predictions.parquet", index=False)
    else:
        pred.to_csv(out / "predictions.csv.gz", index=False)
    etas_table.to_csv(out / "etas_fits.csv", index=False)
    scores = forecast.evaluate(pred, data.market_groups(returns.columns), cfg.hac_lags)
    scores.to_csv(out / "forecast_scores.csv", index=False)
    calib = forecast.calibration(pred)
    calib.to_csv(out / "calibration.csv", index=False)
    report.plot_calibration(calib, out / "calibration.png")
    report.plot_etas_path(etas_table, out / "etas_fits.png")
    _log(f"wrote {out / 'forecast_scores.csv'}")


def cmd_summary(args) -> None:
    out = Path(args.out)

    def read(name):
        p = out / name
        return pd.read_csv(p) if p.exists() else None

    path = report.write_summary(out, read("aftershocks.csv"), read("etas_full_sample.csv"), read("etas_fits.csv"), read("forecast_scores.csv"))
    _log(f"wrote {path}")


def _has_parquet() -> bool:
    return importlib.util.find_spec("pyarrow") is not None


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="aftershocks", description="Omori-law aftershocks and ETAS forecasts for commodity futures")
    parser.add_argument("--data", default=str(data.DEFAULT_PATH))
    parser.add_argument("--out", default="results")
    parser.add_argument("--start", default="1970-01-01")
    parser.add_argument("--markets", nargs="*", default=None)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download").set_defaults(func=cmd_download)
    p = sub.add_parser("aftershocks")
    p.add_argument("--boot", type=int, default=300)
    p.add_argument("--null", type=int, default=40)
    p.set_defaults(func=cmd_aftershocks)
    p = sub.add_parser("forecast")
    p.add_argument("--first-test", default="1995-01-01")
    p.add_argument("--refit-years", type=int, default=2)
    p.set_defaults(func=cmd_forecast)
    sub.add_parser("etas").set_defaults(func=cmd_etas)
    sub.add_parser("summary").set_defaults(func=cmd_summary)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
