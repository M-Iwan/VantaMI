class GraphLoader(DataLoader):
    """
    DataLoader preconfigured with `GraphBatch.collate_fn`.
    """

    def __init__(self, dataset: LMDBGraphDataset, *, batch_size: int = 256, shuffle: bool = False, num_workers: int = 0,
                 pin_memory: bool = True, persistent_workers: bool | None = None, prefetch_factor: int = 1,
                 **kwargs: Any) -> None:
        if not isinstance(dataset, LMDBGraphDataset):
            raise TypeError("dataset must be an LMDBGraphDataset.")

        if persistent_workers is None:
            persistent_workers = num_workers > 0
        if persistent_workers and num_workers == 0:
            raise ValueError("persistent_workers=True requires num_workers > 0.")

        super().__init__(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            collate_fn=GraphBatch.collate_fn,
            prefetch_factor=prefetch_factor,
            **kwargs,
        )