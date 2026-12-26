"""Persist completed replications and prevent incompatible runs from mixing."""

import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from .ESS import ESS_SUMMARY_KEYS

PARTITIONS = ("ess_nonzero", "ess_zero")


def write_json(path: Path, payload: dict) -> None:
    """Publish a complete JSON document with a same-filesystem rename."""
    data = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete_on_close=False, encoding="utf-8") as f:
        f.write(data)
        f.close()
        Path(f.name).replace(path)


def validate_metrics(record, config):
    """Validate a replication before publishing it or counting it as completed."""
    options = config["hyperparameters"]
    draws = (options["n_iter"] - options["burn_in"]) // options["thin"]
    if record["n_draws"] != draws or record["dtype"] != options["dtype"]:
        raise ValueError("Inconsistent draw count or dtype")
    for name in ("relative_covariance_error", "sampling_sec"):
        if not math.isfinite(record[name]) or record[name] < 0:
            raise ValueError(f"Invalid {name}")
    entries = 0
    for group in PARTITIONS:
        counts = record[group + "_count"]
        total, valid = counts["total"], counts["valid"]
        if not 0 <= valid <= total or counts["undefined"] != total - valid:
            raise ValueError(f"Inconsistent counts in {group}")
        entries += total
        for key in ESS_SUMMARY_KEYS:
            value = record[group][key]
            if (valid and not math.isfinite(value)) or (not valid and value is not None):
                raise ValueError(f"Invalid {group} statistic: {key}")
    if entries != config["p"] * (config["p"] + 1) // 2:
        raise ValueError("Expected all upper-triangular covariance entries")


def load_replications(directory, config):
    """Validate both files, including cached runs beyond the requested prefix."""
    seeds, init_seeds = config["data_seeds"], config.get("init_seeds")
    checkpoint = directory / "checkpoint.json"
    summary = directory / "summary.json"
    completed = {}
    for path in (checkpoint, summary):
        if not path.exists():
            continue
        message = f"Incompatible or incomplete {path}. Choose a different --results-dir."
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ValueError(message) from exc
        if not isinstance(state, dict) or any(state.get(k) != v for k, v in config.items()):
            raise ValueError(message)
        if path == summary:
            # A crash after a checkpoint may leave an older summary. Rebuild
            # from the checkpoint, but never overwrite a more complete result.
            count = state.get("n_replications")
            if not isinstance(count, int) or not 0 < count <= len(completed):
                raise ValueError(message)
            continue
        completed = state.get("replications")
        if not isinstance(completed, dict) or len(completed) > len(seeds):
            raise ValueError(message)
        for i in range(len(completed)):
            record = completed.get(str(i))
            if (
                not isinstance(record, dict)
                or record.get("rep_index") != i
                or record.get("seed") != seeds[i]
                or record.get("init_seed") != (None if init_seeds is None else init_seeds[i])
            ):
                raise ValueError(message)
            try:
                validate_metrics(record, config)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{message} Invalid replication {i + 1}.") from exc
    return completed
