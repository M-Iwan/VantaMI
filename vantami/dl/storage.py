from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import lmdb
import numpy as np
import polars as pl
import torch
from torch_geometric.data import Data


_SCHEMA_VERSION = 2

_META_KEY = b"__meta__"
_RECORD_PREFIX = b"record:"
_RECORD_IDS_KEY = b"meta/record_ids"
_FOLD_PREFIX = b"meta/folds/"


def _record_key(record_id: int) -> bytes:
    """
    Return a fixed-width, lexicographically sortable LMDB key.
    """
    return _RECORD_PREFIX + f"{record_id:020d}".encode("ascii")


def _serialize(value: Any) -> bytes:
    buffer = BytesIO()
    torch.save(value, buffer)
    return buffer.getvalue()


def _as_list(value: str | Sequence[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def _as_tensor(value: Any, *, column: str, record_id: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    Convert a row value into a tensor.
    """
    if value is None:
        raise ValueError(f"Column {column!r} is null for record_id={record_id}.")
    try:
        return torch.as_tensor(value, dtype=dtype)
    except Exception as exc:
        raise TypeError(
            f"Could not convert column {column!r} to a tensor for record_id={record_id}."
        ) from exc


def _load_graph(graph_value: str | Path | Data, record_id: int) -> Data:
    if isinstance(graph_value, Data):
        graph = graph_value
    else:
        graph = torch.load(
            graph_value,
            map_location="cpu",
            weights_only=False,
        )

    if not isinstance(graph, Data):
        raise TypeError(f"Graph for record_id={record_id} is not a PyG Data object.")

    for key, value in graph:
        if isinstance(value, torch.Tensor):
            graph[key] = value.detach().cpu()

    return graph


def _normalise_optional_columns(columns: str | Sequence[str] | None, *, parameter: str) -> list[str]:
    if columns is None:
        return []
    if isinstance(columns, str):
        return [columns]
    if not isinstance(columns, Sequence) or not all(isinstance(column, str) for column in columns):
        raise TypeError(f"{parameter} must be a column name or a sequence of column names.")
    return list(columns)


def _fold_key(fold_schema: str, fold_id: int) -> bytes:
    """
    Example:
        meta/folds/10RandomFold/3
    """
    return f"meta/folds/{fold_schema}/{int(fold_id)}".encode("utf-8")


def write_lmdb(df: pl.DataFrame, lmdb_path: str | Path, *, target_col: str, graph_col: str | None = None,
               record_id: str = "record_id", molecule_id: str = "molecule_id", smiles_col: str = "SMILES",
               weights_col: str | None = None, group_col: str | None = None, fold_cols: str | list[str] | None = None,
               float_tensor_cols: str | Sequence[str] | None = None, long_tensor_cols: str | Sequence[str] | None = None,
               optional_cols: str | Sequence[str] | None = None, map_size: int | None = None, overwrite: bool = False,
               commit_interval: int = 16_384, reject_report_path: str | Path | None = None) -> dict[str, Any]:
    """
    Write samples to one LMDB database.

    Each payload is stored once under its record ID. For every column in `fold_cols`, compact indexes
    are written that map fold IDs to record IDs.

    Example
    -------
    write_lmdb(
        df,
        "dataset.lmdb",
        target_col="targets",
        graph_col="graph_path",
        fold_cols=["10RandomFold", "5ScaffoldFold"],
    )

    This creates keys such as:
        record:00000000000000000001
        meta/folds/10RandomFold/1
        meta/folds/10RandomFold/2
        ...
        meta/folds/5ScaffoldFold/1
        ...
    """
    if not isinstance(df, pl.DataFrame):
        raise TypeError("df must be a polars.DataFrame.")
    if df.height == 0:
        raise ValueError("df must contain at least one row.")
    if commit_interval < 1:
        raise ValueError("commit_interval must be at least 1.")

    fold_cols = _as_list(fold_cols)
    float_tensor_cols = _as_list(float_tensor_cols)
    long_tensor_cols = _as_list(long_tensor_cols)
    optional_cols = _as_list(optional_cols)

    required_columns = [record_id, molecule_id, smiles_col, target_col]
    if graph_col is not None:
        required_columns.append(graph_col)

    provided_columns = list(
        dict.fromkeys(
            required_columns
            + ([weights_col] if weights_col else [])
            + ([group_col] if group_col else [])
            + fold_cols
            + float_tensor_cols
            + long_tensor_cols
            + optional_cols
        )
    )

    missing = sorted(set(provided_columns) - set(df.columns))
    if missing:
        raise KeyError(f"DataFrame does not contain required column(s): {missing}.")

    if df.get_column(record_id).n_unique() != df.height:
        raise ValueError(f"Column {record_id!r} must be unique.")

    destination = Path(lmdb_path)

    if destination.exists():
        if not overwrite:
            raise FileExistsError(f"LMDB destination already exists: {destination}")

        if destination.is_dir():
            import shutil

            shutil.rmtree(destination)
        else:
            destination.unlink()

    destination.parent.mkdir(parents=True, exist_ok=True)

    resolved_map_size = map_size or max(1 << 30, df.height * 256_000)

    env = lmdb.open(
        str(destination),
        map_size=resolved_map_size,
        subdir=True,
        readonly=False,
        lock=True,
        readahead=False,
        meminit=False,
        max_dbs=1,
    )

    rejects: list[dict[str, Any]] = []
    written_record_ids: list[int] = []

    fold_memberships: dict[str, dict[int, list[int]]] = {fold_col: defaultdict(list) for fold_col in fold_cols}

    written = 0
    target_size: int | None = None
    graph_fields: set[str] = set()

    rows = df.select(provided_columns).iter_rows(named=True)

    try:
        txn = env.begin(write=True)

        for row_index, row in enumerate(rows, start=1):
            raw_record_id = row.get(record_id)

            try:
                if raw_record_id is None:
                    raise ValueError("record_id is null.")

                row_record_id = int(raw_record_id)

                graph = _load_graph(row[graph_col], row_record_id) if graph_col is not None else None

                target = _as_tensor(
                    row[target_col], column=target_col, record_id=row_record_id, dtype=torch.float32
                )

                weights = (
                    _as_tensor(row[weights_col], column=weights_col, record_id=row_record_id, dtype=torch.float32)
                    if weights_col is not None else torch.ones_like(target, dtype=torch.float32)
                )

                if target.numel() != weights.numel():
                    raise ValueError(
                        f"Target length ({target.numel()}) and weight length ({weights.numel()}) differ."
                    )

                if target_size is None:
                    target_size = target.numel()
                elif target.numel() != target_size:
                    raise ValueError(
                        f"Target length differs from expected size {target_size}."
                    )

                row_fold_ids = {
                    fold_schema: int(row[fold_schema]) for fold_schema in fold_cols
                }

                payload: dict[str, Any] = {
                    "record_id": row_record_id,
                    "molecule_id": row[molecule_id],
                    "smiles": row[smiles_col],
                    "y_true": target,
                    "y_wgts": weights,
                }

                if graph_col is not None:
                    payload["graph"] = graph

                if group_col is not None:
                    payload["group"] = row[group_col]

                for column in float_tensor_cols:
                    payload[column] = _as_tensor(
                        row[column], column=column, record_id=row_record_id, dtype=torch.float32
                    )

                for column in long_tensor_cols:
                    payload[column] = _as_tensor(
                        row[column], column=column, record_id=row_record_id, dtype=torch.long
                    )

                for column in optional_cols:
                    payload[column] = row[column]

                if not txn.put(
                        _record_key(row_record_id),
                        _serialize(payload),
                        overwrite=False,
                ):
                    raise KeyError(f"Duplicate LMDB key for record_id={row_record_id}.")

                for fold_schema, fold_id in row_fold_ids.items():
                    fold_memberships[fold_schema][fold_id].append(row_record_id)

                written_record_ids.append(row_record_id)
                if graph is not None:
                    graph_fields.update(graph.keys())
                written += 1

                if row_index % commit_interval == 0:
                    txn.commit()
                    txn = env.begin(write=True)

            except Exception as exc:
                rejects.append(
                    {
                        "record_id": raw_record_id,
                        "molecule_id": row.get(molecule_id),
                        "graph_path": row.get(graph_col),
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                )

        record_ids_array = np.asarray(written_record_ids, dtype=np.int64)

        fold_values_by_schema: dict[str, list[int]] = {}

        for fold_schema, memberships in fold_memberships.items():
            fold_values_by_schema[fold_schema] = sorted(memberships)

            for fold_id, fold_record_ids in memberships.items():
                fold_ids_array = np.asarray(fold_record_ids, dtype=np.int64)

                txn.put(
                    _fold_key(fold_schema, fold_id),
                    _serialize(fold_ids_array),
                    overwrite=True,
                )

        metadata = {
            "schema_version": _SCHEMA_VERSION,
            "num_records": written,
            "record_id_index_key": _RECORD_IDS_KEY.decode("ascii"),
            "record_id_index_dtype": "int64",
            "record_id_index_num_records": int(record_ids_array.size),
            "record_id_column": record_id,
            "target_column": target_col,
            "num_targets": target_size,
            "graph_path_column": graph_col,
            "has_explicit_weights": weights_col is not None,
            "has_groups": group_col is not None,
            "float_tensor_cols": float_tensor_cols,
            "long_tensor_cols": long_tensor_cols,
            "optional_cols": optional_cols,
            "fold_schemas": fold_cols,
            "fold_values_by_schema": fold_values_by_schema,
            "num_rejected": len(rejects),
            "graph_required_attributes": ["x", "edge_index", "edge_attr"],
            "graph_attribute_policy": "preserve_all",
            "graph_attributes_observed": sorted(graph_fields),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }

        txn.put(_RECORD_IDS_KEY, _serialize(record_ids_array), overwrite=True)
        txn.put(_META_KEY, _serialize(metadata), overwrite=True)
        txn.commit()

    except Exception:
        txn.abort()
        raise

    finally:
        env.sync()
        env.close()

    if reject_report_path is not None:
        report_path = Path(reject_report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)

        pl.DataFrame(
            rejects,
            schema={
                "record_id": pl.Int64,
                "molecule_id": pl.String,
                "graph_path": pl.String,
                "reason": pl.String,
            },
        ).write_csv(report_path)

    return {
        "lmdb_path": str(destination),
        "num_records": written,
        "num_rejected": len(rejects),
        "num_targets": target_size,
        "fold_schemas": fold_cols,
        "fold_values_by_schema": fold_values_by_schema,
        "reject_report_path": str(reject_report_path) if reject_report_path is not None else None
    }
