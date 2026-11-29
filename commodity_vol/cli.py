from __future__ import annotations

import argparse
import importlib.util
import pickle
import time
from pathlib import Path

import pandas as pd

from . import data


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _returns(args) -> pd.DataFrame:
    path = data.download(Path(args.data))
    returns = data.log_returns(data.load_prices(path), start=args.start)
    if args.markets:
        returns = returns[[c for c in returns.columns if c.split()[0] in args.markets or c in args.markets]]
    return returns


def _out(args) -> Path:
    out = Path(args.out) if args.out else Path("results") / args.part
    out.mkdir(parents=True, exist_ok=True)
    return out


def _sectors(columns) -> dict[str, str]:
    return {c: data.MARKETS[c][1] for c in columns}


def _write_predictions(pred: pd.DataFrame, out: Path) -> None:
    if importlib.util.find_spec("pyarrow") is not None:
        pred.to_parquet(out / "predictions.parquet", index=False)
    else:
        pred.to_csv(out / "predictions.csv.gz", index=False)


def _fits(study, out: Path, returns: pd.DataFrame, workers: int) -> dict:
    cache = out / "fits.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            fits = pickle.load(fh)
        if set(fits) == set(returns.columns):
            return fits
    fits = study.fit_all(returns, workers, log=_log)
    with open(cache, "wb") as fh:
        pickle.dump(fits, fh)
    return fits


def cmd_download(args) -> None:
    path = data.download(Path(args.data))
    _log(f"data at {path} (sha256 {data.sha256(path)[:12]})")


# Part 1: Omori aftershocks and ETAS


def cmd_aftershocks_profiles(args) -> None:
    from .aftershocks import report, study

    returns, out = _returns(args), _out(args)
    table, curves = study.aftershock_table(returns, data.market_groups(returns.columns), n_boot=args.boot, n_null=args.null, log=_log)
    table.to_csv(out / "aftershocks.csv", index=False)
    curves.to_csv(out / "aftershock_profiles.csv", index=False)
    report.plot_profiles(curves, table, out / "aftershock_profiles.png")
    _log(f"wrote {out / 'aftershocks.csv'}")


def cmd_aftershocks_etas(args) -> None:
    from .aftershocks import study

    returns, out = _returns(args), _out(args)
    study.etas_table(returns, data.market_groups(returns.columns), log=_log).to_csv(out / "etas_full_sample.csv", index=False)
    _log(f"wrote {out / 'etas_full_sample.csv'}")


def cmd_aftershocks_forecast(args) -> None:
    from .aftershocks import forecast, report

    returns, out = _returns(args), _out(args)
    cfg = forecast.Settings(first_test=args.first_test, refit_years=args.refit_years)
    pred, etas_table = forecast.walk_forward(returns, cfg, log=_log)
    _write_predictions(pred, out)
    etas_table.to_csv(out / "etas_fits.csv", index=False)
    forecast.evaluate(pred, data.market_groups(returns.columns), cfg.hac_lags).to_csv(out / "forecast_scores.csv", index=False)
    calib = forecast.calibration(pred)
    calib.to_csv(out / "calibration.csv", index=False)
    report.plot_calibration(calib, out / "calibration.png")
    report.plot_etas_path(etas_table, out / "etas_fits.png")
    _log(f"wrote {out / 'forecast_scores.csv'}")


def cmd_aftershocks_summary(args) -> None:
    from .aftershocks import report

    out = _out(args)

    def read(name):
        p = out / name
        return pd.read_csv(p) if p.exists() else None

    path = report.write_summary(out, read("aftershocks.csv"), read("etas_full_sample.csv"), read("etas_fits.csv"), read("forecast_scores.csv"))
    _log(f"wrote {path}")


# Part 2: jump GARCH with a separate jump channel


def cmd_jump_fit(args) -> None:
    from .jump import report, study

    returns, out = _returns(args), _out(args)
    fits = _fits(study, out, returns, args.workers)
    table = study.parameter_table(returns, fits, _sectors(returns.columns))
    table.to_csv(out / "parameters.csv", index=False)
    study.group_summary(table, data.market_groups(returns.columns)).to_csv(out / "group_summary.csv", index=False)
    report.plot_impulse(fits, out / "impulse_response.png")
    _log(f"wrote {out / 'parameters.csv'}")


def cmd_jump_aftershocks(args) -> None:
    from .jump import report, study

    returns, out = _returns(args), _out(args)
    fits = _fits(study, out, returns, args.workers)
    comp = study.aftershock_comparison(returns, fits, data.market_groups(returns.columns), n_null=args.null, log=_log)
    comp.to_csv(out / "aftershock_comparison.csv", index=False)
    report.plot_aftershocks(comp, out / "aftershocks.png")
    _log(f"wrote {out / 'aftershock_comparison.csv'}")


def cmd_jump_forecast(args) -> None:
    from .jump import forecast

    returns, out = _returns(args), _out(args)
    cfg = forecast.Settings(first_test=args.first_test, refit_years=args.refit_years, workers=args.workers)
    pred, params = forecast.walk_forward(returns, cfg, log=_log)
    _write_predictions(pred, out)
    params.to_csv(out / "walk_forward_params.csv", index=False)
    forecast.evaluate(pred, data.market_groups(returns.columns), lags=cfg.hac_lags).to_csv(out / "forecast_scores.csv", index=False)
    forecast.after_large_moves(pred).to_csv(out / "after_large_moves.csv", index=False)
    _log(f"wrote {out / 'forecast_scores.csv'}")


def cmd_jump_summary(args) -> None:
    from .jump import report

    _log(f"wrote {report.write_summary(_out(args))}")


# Part 3: self-exciting jump probability (ARJI)


def cmd_arji_fit(args) -> None:
    from .arji import report, study

    returns, out = _returns(args), _out(args)
    fits = _fits(study, out, returns, args.workers)
    table = study.parameter_table(returns, fits, _sectors(returns.columns))
    table.to_csv(out / "parameters.csv", index=False)
    null = study.bootstrap_lr_null(returns, fits, reps=args.boot, workers=args.workers, log=_log)
    null.to_csv(out / "lr_bootstrap_null.csv", index=False)
    study.group_summary(table, data.market_groups(returns.columns), null).to_csv(out / "group_summary.csv", index=False)
    report.plot_intensity(returns, fits, out / "jump_intensity.png")
    _log(f"wrote {out / 'parameters.csv'}")


def cmd_arji_simulate(args) -> None:
    from .arji import report, study

    returns, out = _returns(args), _out(args)
    fits = _fits(study, out, returns, args.workers)
    checks = study.simulation_checks(returns, fits, data.market_groups(returns.columns), n_null=args.null, log=_log)
    checks.to_csv(out / "simulation_checks.csv", index=False)
    report.plot_checks(checks, out / "simulation_checks.png")
    _log(f"wrote {out / 'simulation_checks.csv'}")


def cmd_arji_forecast(args) -> None:
    from .arji import forecast

    returns, out = _returns(args), _out(args)
    cfg = forecast.Settings(first_test=args.first_test, refit_years=args.refit_years, workers=args.workers)
    pred, params = forecast.walk_forward(returns, cfg, log=_log)
    _write_predictions(pred, out)
    params.to_csv(out / "walk_forward_params.csv", index=False)
    forecast.evaluate(pred, data.market_groups(returns.columns), lags=cfg.hac_lags).to_csv(out / "forecast_scores.csv", index=False)
    forecast.after_large_moves(pred).to_csv(out / "after_large_moves.csv", index=False)
    _log(f"wrote {out / 'forecast_scores.csv'}")


def cmd_arji_summary(args) -> None:
    from .arji import report

    _log(f"wrote {report.write_summary(_out(args))}")


def _forecast_args(p) -> None:
    p.add_argument("--first-test", default="1995-01-01")
    p.add_argument("--refit-years", type=int, default=2)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="cvol", description="Aftershocks, jump GARCH and self-exciting jumps in commodity futures")
    parser.add_argument("--data", default=str(data.DEFAULT_PATH))
    parser.add_argument("--out", default=None, help="output folder (default results/<part>)")
    parser.add_argument("--start", default="1970-01-01")
    parser.add_argument("--markets", type=lambda s: [x.strip() for x in s.split(",")], default=None)
    parser.add_argument("--workers", type=int, default=2)
    parts = parser.add_subparsers(dest="part", required=True)
    parts.add_parser("download").set_defaults(func=cmd_download)

    part = parts.add_parser("aftershocks", help="part 1: Omori aftershocks and ETAS forecasts").add_subparsers(dest="command", required=True)
    p = part.add_parser("profiles")
    p.add_argument("--boot", type=int, default=300)
    p.add_argument("--null", type=int, default=200)
    p.set_defaults(func=cmd_aftershocks_profiles)
    part.add_parser("etas").set_defaults(func=cmd_aftershocks_etas)
    p = part.add_parser("forecast")
    _forecast_args(p)
    p.set_defaults(func=cmd_aftershocks_forecast)
    part.add_parser("summary").set_defaults(func=cmd_aftershocks_summary)

    part = parts.add_parser("jump", help="part 2: jump GARCH with a separate jump channel").add_subparsers(dest="command", required=True)
    part.add_parser("fit").set_defaults(func=cmd_jump_fit)
    p = part.add_parser("aftershocks")
    p.add_argument("--null", type=int, default=40)
    p.set_defaults(func=cmd_jump_aftershocks)
    p = part.add_parser("forecast")
    _forecast_args(p)
    p.set_defaults(func=cmd_jump_forecast)
    part.add_parser("summary").set_defaults(func=cmd_jump_summary)

    part = parts.add_parser("arji", help="part 3: self-exciting jump probability").add_subparsers(dest="command", required=True)
    p = part.add_parser("fit")
    p.add_argument("--boot", type=int, default=6, help="bootstrap draws per market for the LR null")
    p.set_defaults(func=cmd_arji_fit)
    p = part.add_parser("simulate")
    p.add_argument("--null", type=int, default=40)
    p.set_defaults(func=cmd_arji_simulate)
    p = part.add_parser("forecast")
    _forecast_args(p)
    p.set_defaults(func=cmd_arji_forecast)
    part.add_parser("summary").set_defaults(func=cmd_arji_summary)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
