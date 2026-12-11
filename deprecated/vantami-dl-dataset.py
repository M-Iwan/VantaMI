class GraphBatch(dict):
    """
    Dictionary-compatible complete batch for graph models derived from ``MMUnit``.
    """

    def __init__(self, **data: Any) -> None:
        super().__init__(data)

    def to(self, device: str | torch.device, non_blocking: bool = False) -> "GraphBatch":
        """
        Move tensor-like entries to a device while preserving Python metadata.
        """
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
    def collate_fn(cls, samples: Sequence[Mapping[str, Any]]) -> "GraphBatch":
        """
        Collate graph samples into a model-ready batch.

        Required fields are ``graph``, ``y_true``, and ``y_wgts``.

        All other fields are collated automatically: tensors are stacked where possible;
        non-tensor metadata remains row-aligned in a list.
        """
        if not samples:
            raise ValueError("Cannot collate an empty sequence of samples.")

        required = {"graph", "y_true", "y_wgts"}
        missing = required - set(samples[0])
        if missing:
            raise KeyError(f"First sample is missing required field(s): {sorted(missing)}.")
        for index, sample in enumerate(samples[1:], start=1):
            absent = required - set(sample)
            if absent:
                raise KeyError(f"Sample {index} is missing required field(s): {sorted(absent)}.")

        result: dict[str, Any] = {
            "graph": Batch.from_data_list([sample["graph"] for sample in samples]),
            "y_true": torch.stack([sample["y_true"] for sample in samples], dim=0),
            "y_wgts": torch.stack([sample["y_wgts"] for sample in samples], dim=0),
        }

        optional_keys = set().union(*(sample.keys() for sample in samples)) - required
        for key in optional_keys:
            values = [sample.get(key) for sample in samples]
            if all(isinstance(value, torch.Tensor) for value in values):
                try:
                    result[key] = torch.stack(values, dim=0)
                    continue
                except RuntimeError:
                    pass
            result[key] = values

        return cls(**result)


class LMDBGraphDataset(Dataset[dict[str, Any]]):
    """
    Read-only map-style dataset for records written by `write_graph_lmdb`.
    """

    def __init__(self, lmdb_path: str | Path, *, validate_schema: bool = True) -> None:
        self.lmdb_path = str(Path(lmdb_path))
        self._env: lmdb.Environment | None = None
        self._metadata = self._read_metadata()
        self._record_ids = self._read_record_ids()

        if validate_schema:
            self._validate_metadata()

        self.close()

    def _open_env(self) -> lmdb.Environment:
        if self._env is None:
            self._env = lmdb.open(
                self.lmdb_path,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
                max_readers=2_048,
                subdir=True,
            )
        return self._env

    def _read_metadata(self) -> dict[str, Any]:
        env = self._open_env()
        with env.begin(write=False) as txn:
            raw = txn.get(_META_KEY)
        if raw is None:
            raise ValueError(f"No metadata record found in LMDB: {self.lmdb_path}")
        metadata = _deserialize(raw)
        if not isinstance(metadata, dict):
            raise TypeError("LMDB metadata must be a dictionary.")
        return metadata

    def _read_record_ids(self) -> npt.NDArray:
        """
        Load the compact record-ID index written by write_graph_lmdb.
        """
        env = self._open_env()

        with env.begin(write=False) as txn:
            raw = txn.get(_RECORD_IDS_KEY)

        if raw is None:
            raise ValueError(
                "LMDB does not contain a record-ID index. "
                "Rebuild or migrate the LMDB with the updated writer."
            )

        record_ids = _deserialize(raw)

        if not isinstance(record_ids, np.ndarray):
            raise TypeError("LMDB record-ID index must be a NumPy array.")

        if record_ids.ndim != 1:
            raise ValueError(
                "LMDB record-ID index must be one-dimensional, "
                f"got shape {record_ids.shape}."
            )

        if record_ids.dtype != np.int64:
            raise TypeError(
                "LMDB record-ID index must have dtype int64, "
                f"got {record_ids.dtype}."
            )

        return record_ids

    def _validate_metadata(self) -> None:
        if self._metadata.get("schema_version") != 1:
            raise ValueError(
                f"Unsupported LMDB schema version: {self._metadata.get('schema_version')!r}."
            )
        expected = self._metadata.get("num_records")
        if expected != len(self._record_ids):
            raise ValueError(f"LMDB metadata reports {expected} records but found {len(self._record_ids)}.")

    @property
    def metadata(self) -> dict[str, Any]:
        """Return a shallow copy of immutable dataset provenance metadata."""
        return dict(self._metadata)

    @property
    def record_ids(self) -> npt.NDArray:
        """Return read-only record IDs in deterministic LMDB-key order."""
        record_ids = self._record_ids.view()
        record_ids.flags.writeable = False
        return record_ids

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
        if not isinstance(sample, dict) or not isinstance(sample.get("graph"), Data):
            raise TypeError(f"Malformed sample for record_id={record_id}.")

        sample["y_true"] = torch.as_tensor(sample["y_true"], dtype=torch.float32)
        sample["y_wgts"] = torch.as_tensor(sample["y_wgts"], dtype=torch.float32)
        return sample

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_env"] = None
        return state

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass