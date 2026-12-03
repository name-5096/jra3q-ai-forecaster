
"""JRA-3Q: real-data six-hour temperature forecasting.

NumPy linear residual 3D-convolution model.
This is NOT the existing Conv3D-RDT architecture.
Requires real successive NetCDF weather data.
"""

import argparse
import glob

import numpy as np
import xarray as xr


FIELDS = ("temperature", "humidity", "u", "v")


def files_for(pattern):
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise ValueError(f"No files match: {pattern}")
    return paths


def inspect(path):
    with xr.open_dataset(path) as ds:
        print("File:", path)

        for name, var in ds.data_vars.items():
            units = var.attrs.get("units", "?")
            print(
                f"  {name}: dims={var.dims}, "
                f"shape={var.shape}, units={units}"
            )

        for name, var in ds.coords.items():
            print(
                f"  coordinate {name}: "
                f"shape={var.shape}, "
                f"units={var.attrs.get('units', '?')}"
            )


def load_field(pattern, variable, dims, limit):
    segments = []
    reference = None

    for path in files_for(pattern):
        with xr.open_dataset(path) as ds:
            if variable not in ds:
                raise ValueError(
                    f"{path}: variable {variable!r} not found. "
                    "Use --inspect."
                )

            da = ds[variable]

            if set(da.dims) != set(dims) or len(da.dims) != 4:
                raise ValueError(
                    f"{path}: expected {dims}, got {da.dims}"
                )

            da = da.transpose(*dims)

            da = da.isel({
                dims[i]: slice(0, limit[i - 1])
                for i in range(1, 4)
            })

            coords = tuple(
                np.asarray(da[d].values)
                for d in dims[1:]
            )

            if reference is None:
                reference = coords
            elif any(
                not np.array_equal(a, b)
                for a, b in zip(reference, coords)
            ):
                raise ValueError(
                    f"{path}: grid coordinates differ"
                )

            units = str(
                da.attrs.get("units", "")
            ).lower().replace(" ", "")

            raw = np.asarray(
                da.values, dtype=np.float64
            )

            times = np.asarray(
                da[dims[0]].values
            )

            if not np.issubdtype(
                times.dtype, np.datetime64
            ):
                raise ValueError(
                    f"{path}: unsupported time calendar"
                )

            segments.append((
                times.astype("datetime64[s]"),
                raw,
                units
            ))

    if len({s[2] for s in segments}) != 1:
        raise ValueError(
            f"{variable}: inconsistent units"
        )

    times = np.concatenate([
        s[0] for s in segments
    ])

    values = np.concatenate([
        s[1] for s in segments
    ], axis=0)

    order = np.argsort(times)

    times = times[order]
    values = values[order]

    if np.any(
        np.diff(times)
        .astype("timedelta64[s]")
        .astype("int64") <= 0
    ):
        raise ValueError(
            f"{variable}: duplicate timestamps"
        )

    return (
        times,
        values,
        segments[0][2],
        reference
    )


def normalize_units(field, data, units):
    if field == "temperature":
        if units in ("k", "kelvin"):
            return data

        if units in (
            "c", "degc", "celsius",
            "degree_celsius",
            "degrees_celsius"
        ):
            return data + 273.15

    elif field == "humidity":
        if units in (
            "kg/kg", "kgkg-1",
            "kgkg^-1", "1", ""
        ):
            return data

        if units in (
            "g/kg", "gkg-1", "gkg^-1"
        ):
            return data / 1000.0

    else:
        if units in (
            "m/s", "ms-1", "ms^-1",
            "metersecond-1", "metres-1"
        ):
            return data

    raise ValueError(
        f"{field}: unsupported units {units!r}"
    )


def prepare(args):
    dims = (
        args.time_dim,
        args.level_dim,
        args.lat_dim,
        args.lon_dim
    )

    limit = (
        args.levels,
        args.lats,
        args.lons
    )

    all_values = []
    time_ref = None
    grid_ref = None

    for field in FIELDS:
        pattern = getattr(args, field)
        variable = getattr(
            args, field + "_var"
        )

        times, values, units, grid = load_field(
            pattern, variable, dims, limit
        )

        if time_ref is None:
            time_ref = times
            grid_ref = grid

        elif not np.array_equal(
            times, time_ref
        ):
            raise ValueError(
                f"{field}: timestamp mismatch"
            )

        elif any(
            not np.array_equal(a, b)
            for a, b in zip(grid_ref, grid)
        ):
            raise ValueError(
                f"{field}: grid mismatch"
            )

        values = normalize_units(
            field, values, units
        )

        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"{field}: missing or invalid values"
            )

        all_values.append(values)

    # [time, level, lat, lon, variables]
    x = np.stack(all_values, axis=-1)

    if min(x.shape[1:4]) < 3:
        raise ValueError(
            "Need at least 3 grid points "
            "along each spatial axis"
        )

    temperature = x[..., 0]

    if np.any(
        (temperature < 150) |
        (temperature > 350)
    ):
        raise ValueError(
            "Temperature outside plausible "
            "Kelvin range"
        )

    return time_ref, x, grid_ref


def pair_indices(times, hours=6):
    index = {
        t: i for i, t in enumerate(times)
    }

    step = np.timedelta64(hours, "h")

    pairs = [
        (i, index[t + step])
        for i, t in enumerate(times)
        if t + step in index
    ]

    if len(pairs) < 5:
        raise ValueError(
            f"Only {len(pairs)} valid "
            f"+{hours}h pairs. Need >=5."
        )

    return pairs


def features(x):
    """Extract 3x3x3 stencil over four input variables."""

    z, y, width, channels = x.shape

    padded = np.pad(
        x,
        (
            (1, 1),
            (1, 1),
            (1, 1),
            (0, 0)
        ),
        mode="edge"
    )

    blocks = [
        padded[
            dz:dz + z,
            dy:dy + y,
            dx:dx + width,
            :
        ]
        for dz in range(3)
        for dy in range(3)
        for dx in range(3)
    ]

    return np.concatenate(
        blocks, axis=-1
    ).reshape(-1, 27 * channels)


def fit(
    times, x, pairs,
    seed, max_points, ridge
):
    # Chronological split.
    cut = max(
        2, int(len(pairs) * 0.8)
    )

    test_start = times[
        pairs[cut][0]
    ]

    # Prevent overlap of training targets
    # with the held-out test period.
    train = [
        (i, j)
        for i, j in pairs[:cut]
        if times[j] < test_start
    ]

    test = pairs[cut:]

    if len(train) < 2 or not test:
        raise ValueError(
            "Insufficient train/test pairs"
        )

    print(
        f"Train pairs={len(train)}, "
        f"test pairs={len(test)}"
    )

    print("Test begins:", test_start)

    rng = np.random.default_rng(seed)

    base = np.concatenate([
        x[i].reshape(-1, 4)
        for i, _ in train
    ], axis=0)

    mean = base.mean(axis=0)

    std = np.maximum(
        base.std(axis=0),
        [1.0, 1e-5, 1.0, 1.0]
    )

    # 108 stencil coefficients + bias.
    A = np.zeros(
        (109, 109), dtype=np.float64
    )

    b = np.zeros(
        109, dtype=np.float64
    )

    for i, j in train:
        f = features(
            (x[i] - mean) / std
        )

        # Predict temperature change,
        # not the absolute temperature.
        delta = (
            x[j, ..., 0] -
            x[i, ..., 0]
        ).reshape(-1)

        selected = np.arange(
            len(delta)
        )

        if len(selected) > max_points:
            selected = rng.choice(
                selected,
                max_points,
                replace=False
            )

        f = f[selected]

        f = np.column_stack((
            f,
            np.ones(len(f))
        ))

        d = delta[selected]

        A += f.T @ f
        b += f.T @ d

    reg = np.eye(109) * ridge

    # Do not regularize the bias.
    reg[-1, -1] = 0

    weights = np.linalg.solve(
        A + reg, b
    )

    return (
        mean, std, weights,
        train, test
    )


def forecast(
    frame, mean, std, weights
):
    f = features(
        (frame - mean) / std
    )

    delta = (
        f @ weights[:-1] +
        weights[-1]
    )

    return (
        frame[..., 0] +
        delta.reshape(frame.shape[:-1])
    )


def score(
    x, pairs, mean, std, weights
):
    errors_ai = []
    errors_persistence = []

    for i, j in pairs:
        actual = x[j, ..., 0]

        predicted = forecast(
            x[i], mean, std, weights
        )

        persistence = x[i, ..., 0]

        errors_ai.append(
            (predicted - actual).reshape(-1)
        )

        errors_persistence.append(
            (persistence - actual).reshape(-1)
        )

    ai = np.concatenate(errors_ai)

    baseline = np.concatenate(
        errors_persistence
    )

    return (
        np.sqrt(np.mean(ai ** 2)),
        np.mean(np.abs(ai)),
        np.sqrt(np.mean(baseline ** 2)),
        np.mean(np.abs(baseline))
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument("--inspect")

    defaults = (
        "tmp", "spfh", "ugrd", "vgrd"
    )

    for field, default in zip(
        FIELDS, defaults
    ):
        parser.add_argument(
            "--" + field
        )

        parser.add_argument(
            "--" + field + "-var",
            default=default
        )

    parser.add_argument(
        "--time-dim", default="time"
    )

    parser.add_argument(
        "--level-dim", default="level"
    )

    parser.add_argument(
        "--lat-dim", default="lat"
    )

    parser.add_argument(
        "--lon-dim", default="lon"
    )

    parser.add_argument(
        "--levels", type=int, default=5
    )

    parser.add_argument(
        "--lats", type=int, default=12
    )

    parser.add_argument(
        "--lons", type=int, default=12
    )

    parser.add_argument(
        "--ridge", type=float,
        default=1e-2
    )

    parser.add_argument(
        "--max-points", type=int,
        default=2000
    )

    parser.add_argument(
        "--seed", type=int,
        default=42
    )

    parser.add_argument(
        "--model",
        default="jra3q_6h_temperature.npz"
    )

    parser.add_argument(
        "--predict-only",
        action="store_true"
    )

    parser.add_argument(
        "--output",
        default="temperature_forecast_6h.npy"
    )

    args = parser.parse_args()

    if args.inspect:
        inspect(args.inspect)
        return

    for field in FIELDS:
        if not getattr(args, field):
            parser.error(
                f"--{field} required"
            )

    if (
        args.ridge <= 0 or
        args.max_points < 1
    ):
        parser.error(
            "ridge and max-points must "
            "be positive"
        )

    times, x, grid = prepare(args)

    print(
        "Real NetCDF grid:",
        x.shape
    )

    if args.predict_only:
        saved = np.load(
            args.model,
            allow_pickle=False
        )

        for key, actual in zip(
            (
                "pressure",
                "latitude",
                "longitude"
            ),
            grid
        ):
            if not np.array_equal(
                saved[key], actual
            ):
                raise ValueError(
                    f"Model grid mismatch: {key}"
                )

        if int(
            saved["lead_hours"]
        ) != 6:
            raise ValueError(
                "Unexpected model lead time"
            )

        prediction = forecast(
            x[-1],
            saved["mean"],
            saved["std"],
            saved["weights"]
        )

        np.save(
            args.output, prediction
        )

        print(
            "Forecast time:",
            times[-1] +
            np.timedelta64(6, "h")
        )

        print(
            "Prediction shape:",
            prediction.shape
        )

        print("Saved:", args.output)
        return

    pairs = pair_indices(times)

    (
        mean, std, weights,
        train, test
    ) = fit(
        times,
        x,
        pairs,
        args.seed,
        args.max_points,
        args.ridge
    )

    (
        ai_rmse,
        ai_mae,
        baseline_rmse,
        baseline_mae
    ) = score(
        x, test,
        mean, std, weights
    )

    print(
        f"AI RMSE: {ai_rmse:.4f} K"
    )

    print(
        f"AI MAE: {ai_mae:.4f} K"
    )

    print(
        f"Persistence RMSE: "
        f"{baseline_rmse:.4f} K"
    )

    print(
        f"Persistence MAE: "
        f"{baseline_mae:.4f} K"
    )

    np.savez_compressed(
        args.model,
        mean=mean,
        std=std,
        weights=weights,
        pressure=grid[0],
        latitude=grid[1],
        longitude=grid[2],
        lead_hours=6,
        architecture=(
            "linear_residual_conv3d_3x3x3"
        ),
        variable_order=np.array(FIELDS)
    )

    # Verify model can be loaded.
    loaded = np.load(
        args.model,
        allow_pickle=False
    )

    last_input, last_target = test[-1]

    prediction = forecast(
        x[last_input],
        loaded["mean"],
        loaded["std"],
        loaded["weights"]
    )

    np.save(
        args.output, prediction
    )

    print("Saved model:", args.model)
    print("Saved forecast:", args.output)

    print(
        "Example:",
        times[last_input],
        "->",
        times[last_target]
    )

    print(
        "Prediction shape:",
        prediction.shape
    )

    print(
        "NOTE: Retrospective reanalysis "
        "experiment, not an operational "
        "real-time weather forecast."
    )


if __name__ == "__main__":
    main()
