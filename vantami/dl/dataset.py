"""
Multimodal PyTorch datasets backed by Polars or lazily read LMDB stores.
"""

from __future__ import annotations

import os
from io import BytesIO
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union, Sequence

import lmdb
import numpy as np
import numpy.typing as npt
import polars as pl

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

from vantami.dl.storage import _fold_key, _record_key


_LMDB_SCHEMA_VERSION = 2

_META_KEY = b"__meta__"
_RECORD_IDS_KEY = b"meta/record_ids"


def _deserialize(value: bytes) -> Any:
    return torch.load(BytesIO(value), map_location="cpu", weights_only=False)


class MMDataset(Dataset, ABC):
    """
    Abstract Base Class for multimodal datasets.
    """

    SUPPORTED_MODALITIES = frozenset({
        "string", "graph", "descriptor", "image", "target", "sample_weight", "group"
    })
    FEATURE_MODALITIES = frozenset({
        "string", "graph", "descriptor", "image"
    })
    _CANONICAL_KEYS = {
        "target": "y_true",
        "sample_weight": "y_wgts",
        "group": "group",
    }

    def __init__(self, config: Dict[str, str]) -> None:
        if not config:
            raise ValueError("< config > must not be empty")

        self.source_config = dict(config)
        self._validate_source_config(self.source_config)

        self.config = {}
        self.source_columns = {}
        self.feature_columns = []
        self.target_column = None
        self.weight_column = None
        self.group_column = None

        for source_name, modality in self.source_config.items():
            batch_key = self._CANONICAL_KEYS.get(modality, source_name)
            self.config[batch_key] = modality
            self.source_columns[batch_key] = source_name
            if modality in self.FEATURE_MODALITIES:
                self.feature_columns.append(source_name)
            elif modality == "target":
                self.target_column = source_name
            elif modality == "sample_weight":
                self.weight_column = source_name
            elif modality == "group":
                self.group_column = source_name

    @classmethod
    def _validate_source_config(cls, config: Dict[str, str]):
        unsupported = set(config.values()).difference(cls.SUPPORTED_MODALITIES)
        if unsupported:
            raise ValueError(f"Unsupported modalities: {sorted(unsupported)}")

        counts = defaultdict(int)
        for modality in config.values():
            counts[modality] += 1
        for modality in ("target", "sample_weight", "group"):
            if counts[modality] > 1:
                raise ValueError(f"Modality < {modality} > can only be assigned to one column")
        if counts["target"] != 1:
            raise ValueError("Exactly one column must have modality < target >")
        if not any(modality in cls.FEATURE_MODALITIES for modality in config.values()):
            raise ValueError("At least one feature modality is required")

    @abstractmethod
    def __len__(self) -> int:
        """
        Number of samples in the dataset.
        """

    @abstractmethod
    def _get_value(self, batch_key: str, idx: int):
        """
        Return one materialized value for < batch_key > and < idx >.
        """

    def __getitem__(self, index: int):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(f"Index < {index} > is out of range for dataset of length {len(self)}")
        return {batch_key: self._get_value(batch_key, index) for batch_key in self.config}

    def get_feature_columns(self):
        return self.feature_columns.copy()

    def get_target_column(self):
        return self.target_column

    def get_group_column(self):
        return self.group_column

    def get_modality_info(self):
        out = defaultdict(list)
        for batch_key, modality in self.config.items():
            out[modality].append(batch_key)
        return dict(out)

    def has_sample_weights(self) -> bool:
        return self.weight_column is not None

    def has_groups(self) -> bool:
        return self.group_column is not None


class PolarsMMDataset(MMDataset):
    """
    In-memory MMDataset over an already prepared Polars DataFrame.
    """

    def __init__(self, df: pl.DataFrame, config: Dict[str, str]) -> None:
        missing = set(config).difference(set(df.columns))
        if missing:
            raise ValueError(f"Columns not found in DataFrame: {sorted(missing)}")
        super().__init__(config)
        self.df = df

    def __len__(self) -> int:
        return self.df.height

    def _get_value(self, batch_key: str, idx: int):
        """
        Materialize Polars nested numeric values as CPU tensors.
        """
        value = self.df[self.source_columns[batch_key]][idx]
        modality = self.config[batch_key]
        if modality in {"descriptor", "image", "target", "sample_weight"}:
            if isinstance(value, pl.Series):
                value = value.to_numpy()
            if isinstance(value, np.ndarray):
                return torch.from_numpy(np.array(value, copy=True))
            if isinstance(value, torch.Tensor):
                return value
            return torch.as_tensor(value)
        return value


class MMBatch:
    """
    Batched sample dictionary with modality-aware convenience methods.
    """

    def __init__(self, data: Dict[str, Any], config: Mapping[str, str]):
        self.data = data
        self.config = dict(config)

    def __getitem__(self, key: str):
        return self.data[key]

    def __contains__(self, key: str):
        return key in self.data

    def get(self, key: str, default=None):
        return self.data.get(key, default)

    def keys(self):
        return self.data.keys()

    def values(self):
        return self.data.values()

    def items(self):
        return self.data.items()

    def get_modality(self, key: str) -> Optional[str]:
        return self.config.get(key)

    def get_by_modality(self, modality: str) -> Dict[str, Any]:
        return {key: self.data[key] for key, mod in self.config.items()
                if mod == modality and key in self.data}

    def to(self, device: Union[str, torch.device], non_blocking: bool = False):
        new_data = {}
        for key, value in self.data.items():
            if isinstance(value, torch.Tensor):
                new_data[key] = value.to(device, non_blocking=non_blocking)
            elif isinstance(value, tuple):
                new_data[key] = tuple(
                    item.to(device, non_blocking=non_blocking) if isinstance(item, torch.Tensor) else item
                    for item in value
                )
            elif hasattr(value, "to"):
                new_data[key] = value.to(device)
            else:
                new_data[key] = value
        return MMBatch(new_data, self.config)

    def __repr__(self) -> str:
        return f"MMBatch({list(self.data.keys())})"


class LMDBBatch(dict[str, Any]):
    """
    Dictionary-compatible batch for non-graph LMDB samples.
    """

    def __init__(self, **data: Any) -> None:
        super().__init__(data)

    def to(self, device: str | torch.device, non_blocking: bool = False) -> "LMDBBatch":
        moved: dict[str, Any] = {}

        for key, value in self.items():
            if isinstance(value, torch.Tensor):
                moved[key] = value.to(device, non_blocking=non_blocking)
            elif hasattr(value, "to"):
                moved[key] = value.to(device, non_blocking=non_blocking)
            else:
                moved[key] = value

        return type(self)(**moved)

    @classmethod
    def collate_fn(cls, samples: Sequence[Mapping[str, Any]]) -> "LMDBBatch":
        if not samples:
            raise ValueError("Cannot collate an empty sequence of samples.")

        sample_keys = set(samples[0].keys())
        result: dict[str, Any] = {}

        for key in sample_keys:
            values = [sample.get(key) for sample in samples]

            if all(isinstance(value, torch.Tensor) for value in values):
                try:
                    result[key] = torch.stack(values, dim=0)
                    continue
                except RuntimeError:
                    pass

            result[key] = values

        return cls(**result)


class LMDBGraphBatch(dict[str, Any]):
    """
    Dictionary-compatible complete batch for graph models.

    Required per-sample fields:
    - graph
    - y_true
    - y_wgts

    Optional per-sample fields with dedicated behavior:
    - y_rel
    """

    def __init__(self, **data: Any) -> None:
        super().__init__(data)

    def to(self, device: str | torch.device, non_blocking: bool = False):
        moved: dict[str, Any] = {}

        for key, value in self.items():
            if isinstance(value, torch.Tensor):
                moved[key] = value.to(device, non_blocking=non_blocking)
            elif hasattr(value, "to"):
                moved[key] = value.to(device, non_blocking=non_blocking)
            else:
                moved[key] = value

        return type(self)(**moved)

    @classmethod
    def collate_fn(cls, samples: Sequence[Mapping[str, Any]]):
        if not samples:
            raise ValueError("Cannot collate an empty sequence of samples.")

        required = {"graph", "y_true", "y_wgts"}
        batch_size = len(samples)

        sample_keys = set(samples[0].keys())
        missing_keys = required - sample_keys
        if missing_keys:
            raise KeyError(
                f"Samples are missing required field(s): {sorted(missing_keys)}."
            )

        result: dict[str, Any] = {
            "graph": Batch.from_data_list([sample["graph"] for sample in samples]),
            "y_true": torch.stack(
                [torch.as_tensor(sample["y_true"], dtype=torch.float32) for sample in samples],
                dim=0,
            ).reshape(batch_size, -1),
            "y_wgts": torch.stack(
                [torch.as_tensor(sample["y_wgts"], dtype=torch.float32) for sample in samples],
                dim=0,
            ).reshape(batch_size, -1),
        }

        remaining_keys = sample_keys.difference(required)

        if "y_rel" in remaining_keys:
            result["y_rel"] = torch.stack(
                [torch.as_tensor(sample["y_rel"], dtype=torch.long) for sample in samples],
                dim=0
            ).reshape(batch_size, -1)
            remaining_keys.remove("y_rel")

        for key in remaining_keys:
            values = [sample.get(key) for sample in samples]

            if all(isinstance(value, torch.Tensor) for value in values):
                try:
                    result[key] = torch.stack(values, dim=0)
                    continue
                except RuntimeError:
                    pass

            result[key] = values

        return cls(**result)


class LMDBDataset(Dataset[dict[str, Any]]):
    """
    Read-only, map-style dataset backed by one LMDB database.

    If neither `fold_schema` nor `folds` is given, the full LMDB is exposed.

    If both are supplied, only records assigned to the requested fold IDs under
    that schema are exposed.

    Example
    -------
    LMDBDataset(
        "dataset.lmdb",
        fold_schema="10RandomFold",
        folds=[1, 2, 3, 4, 5, 6, 7, 8],
    )
    """

    _env_cache: dict[tuple[int, str], lmdb.Environment] = {}

    def __init__(self, lmdb_path: str | Path, *, fold_schema: str | None = None, folds: Sequence[int] | None = None):
        self.lmdb_path = str(Path(lmdb_path).resolve())
        self._env: lmdb.Environment | None = None
        self._env_pid: int | None = None

        env = lmdb.open(
            self.lmdb_path,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
            max_readers=1024,
            subdir=True,
        )

        try:
            self._metadata = self._read_metadata(env)

            if fold_schema is None and folds is None:
                self._record_ids = self._read_index(env, _RECORD_IDS_KEY)

            elif fold_schema is not None and folds is not None:
                self._record_ids = self._read_folds(env, fold_schema=fold_schema, folds=folds)

            else:
                raise ValueError(
                    "Provide both fold_schema and folds, or neither to use all LMDB records."
                )
        finally:
            env.close()

    def _open_env(self) -> lmdb.Environment:
        current_pid = os.getpid()
        cache_key = (current_pid, self.lmdb_path)

        if self._env is not None and self._env_pid == current_pid:
            return self._env

        if cache_key not in self._env_cache:
            self._env_cache[cache_key] = lmdb.open(
                self.lmdb_path,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
                max_readers=2_048,
                subdir=True,
            )

        self._env = self._env_cache[cache_key]
        self._env_pid = current_pid

        return self._env

    @staticmethod
    def _read_metadata(env: lmdb.Environment) -> dict[str, Any]:
        with env.begin(write=False) as txn:
            raw = txn.get(_META_KEY)

        if raw is None:
            raise ValueError("No metadata record found in LMDB.")

        metadata = _deserialize(raw)

        if not isinstance(metadata, dict):
            raise TypeError("LMDB metadata must be a dictionary.")

        if metadata.get("schema_version") != _LMDB_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported LMDB schema version: {metadata.get('schema_version')!r}."
            )

        return metadata

    @staticmethod
    def _read_index(env: lmdb.Environment, key: bytes) -> npt.NDArray[np.int64]:
        with env.begin(write=False) as txn:
            raw = txn.get(key)

        if raw is None:
            raise KeyError(f"Missing LMDB index: {key.decode('utf-8')}")

        record_ids = _deserialize(raw)

        if not isinstance(record_ids, np.ndarray):
            raise TypeError(f"LMDB index {key.decode('utf-8')!r} must be a NumPy array.")

        return record_ids.astype(np.int64, copy=False)

    def _read_folds(self, env: lmdb.Environment, *, fold_schema: str, folds: Sequence[int]) -> npt.NDArray[np.int64]:
        if fold_schema not in self._metadata["fold_schemas"]:
            raise KeyError(
                f"Unknown fold schema {fold_schema!r}. Available schemas: {self._metadata['fold_schemas']}."
            )

        record_ids = [
            self._read_index(env, _fold_key(fold_schema, fold_id)) for fold_id in dict.fromkeys(folds)
        ]

        if not record_ids:
            return np.asarray([], dtype=np.int64)

        return np.concatenate(record_ids).astype(np.int64, copy=False)

    @property
    def metadata(self) -> dict[str, Any]:
        """
        Return a shallow copy of the stored metadata.

        Returns
        -------
        dict[str, Any]
            Stored LMDB metadata.
        """
        return dict(self._metadata)

    @property
    def record_ids(self) -> npt.NDArray[np.int64]:
        """
        Return read-only record IDs selected for this dataset.

        Returns
        -------
        npt.NDArray[np.int64]
            Selected record IDs.
        """
        record_ids = self._record_ids.view()
        record_ids.flags.writeable = False
        return record_ids

    @property
    def available_fold_schemas(self) -> tuple[str, ...]:
        """
        Return the fold schemas written into this LMDB.

        Returns
        -------
        tuple[str, ...]
            Available fold schema names.
        """
        return tuple(self._metadata["fold_schemas"])

    def available_folds(self, fold_schema: str) -> tuple[int, ...]:
        """
        Return available fold IDs for one saved schema.

        Parameters
        ----------
        fold_schema : str
            Name of the saved fold schema.

        Returns
        -------
        tuple[int, ...]
            Available fold IDs.
        """
        return tuple(self._metadata["fold_values_by_schema"][fold_schema])

    def __len__(self) -> int:
        return len(self._record_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self)

        if index < 0 or index >= len(self):
            raise IndexError(f"Dataset index {index} is out of range.")

        record_id = int(self._record_ids[index])

        with self._open_env().begin(write=False) as txn:
            raw = txn.get(_record_key(record_id))

        if raw is None:
            raise KeyError(f"LMDB record disappeared for record_id={record_id}.")

        sample = _deserialize(raw)

        if not isinstance(sample, dict):
            raise TypeError(f"Malformed sample for record_id={record_id}.")

        return sample

    def close(self) -> None:
        """
        Release this dataset instance's reference to its cached environment.
        """
        self._env = None
        self._env_pid = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_env"] = None
        state["_env_pid"] = None
        return state

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
