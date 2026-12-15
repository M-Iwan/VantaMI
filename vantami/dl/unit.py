import inspect
import datetime
import warnings
from pathlib import Path
from copy import deepcopy
from functools import reduce
from collections import defaultdict
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, List, Optional, Tuple, Callable

import numpy as np
import numpy.typing as npt
import polars as pl

from sklearn.metrics import (confusion_matrix, roc_auc_score, r2_score, mean_absolute_error, root_mean_squared_error,
                             average_precision_score, brier_score_loss)

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from vantami.io import write_pl
from vantami.ml.score import ece_score
from vantami.stats.utils import round_to_significant as rts

LossSummary = Dict[str, Any]
LossValue = Tuple[Tensor, Tensor]


class Unit(nn.Module, ABC):
    """
    Abstract base class for multitask deep-learning models.

    The class provides reusable training, evaluation, checkpointing, masked weighted-loss,
    and metric-aggregation functionality.
    """

    def __init__(self, device: str = "cpu", num_task: int = 1, model_name: str = "Unit", autocast: bool = False,
                 autocast_dtype: torch.dtype = torch.bfloat16, max_grad_norm: float | None = None, verbose: int = 1,
                 seed: int | None = 42, balance_tasks: bool = False):
        """
        Initialize the Unit.

        Parameters
        ----------
        device: str, default="cpu"
            Device on which model calculations are performed.
        num_task: int, default=1
            Number of prediction tasks.
        model_name: str, default="Unit"
            Model identifier used in checkpoint filenames.
        autocast: bool, default=False
            Flag to enable autocasting of dtypes
        autocast_dtype: torch.dtype, default=torch.bfloat16
            DataType to use when autocasting
        max_grad_norm: float, optional
            Maximum gradient norm used for gradient clipping. Gradient clipping is disabled when this is `None`.
        verbose: int, optional
            Set verbosity level. 0 = no logs, 1 = standard progress, 2 = debugging
        balance_tasks: bool, default=False
            Whether to automatically balance gradient contributions from tasks
        """
        super().__init__()

        self.device = torch.device(device)
        self.num_task = num_task
        self.model_name = model_name
        timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")

        self.model_id = f"{self.model_name}_{timestamp}"
        self.logs = pl.DataFrame(schema={
            "model_name": pl.Utf8,
            "model_id": pl.Utf8,
            "epoch": pl.Int64,
            "phase": pl.Utf8,
            "task": pl.Utf8,
            "metric": pl.Utf8,
            "value": pl.Float64,
        })

        if autocast and autocast_dtype not in {torch.bfloat16, torch.float16}:
            raise ValueError("< autocast_dtype > must be torch.bfloat16 or torch.float16")
        if autocast and self.device.type not in {"cuda", "cpu"}:
            raise ValueError(f"Autocast is unsupported for device type {self.device.type!r}.")
        if autocast and self.device.type == "cpu" and autocast_dtype != torch.bfloat16:
            raise ValueError("CPU autocast requires torch.bfloat16.")

        self.autocast = autocast
        self.autocast_dtype = autocast_dtype
        self.max_grad_norm = max_grad_norm
        self.verbose = verbose
        self.balance_tasks = balance_tasks

        if seed is not None:
            self.set_seed(seed)

        self.loss_fn: nn.Module | None = None
        self.censored_loss: bool = False
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scheduler: Optional[Any] = None

        self.epoch = 1
        self.best_epoch: int | None = None
        self.best_fit_loss: float | None = None
        self.best_val_loss: float | None = None
        self.best_checkpoint_path: Path | None = None
        self.hyperparameters: Dict[str, Any] = {}
        self.numpy_rng_state = None
        self.torch_rng_state = None

    def log(self, msg: str, level: int = 1):
        if self.verbose >= level:
            log_time = str(datetime.datetime.now()).split(".")[0]
            print(f"{log_time}: {msg}")

    @abstractmethod
    def forward(self, batch_data: dict) -> dict[str, Tensor]:
        """
        Generate predictions for one batch.

        Parameters
        ----------
        batch_data : dict
            Mapping containing the model inputs.

        Returns
        -------
        dict[str, torch.Tensor]
        """

    @staticmethod
    @abstractmethod
    def score(y_true: npt.NDArray, y_pred: npt.NDArray, y_wgts: npt.NDArray) -> Dict[str, float]:
        """
        Calculate task-specific metrics from target, prediction, and weight arrays.

        Parameters
        ----------
        y_true: numpy.ndarray
            Target values.
        y_pred: numpy.ndarray
            Predicted values.
        y_wgts: numpy.ndarray
            Observation weights.

        Returns
        -------
        Dict[str, float | np.nan]
        """

    @abstractmethod
    def mw_metrics(self, y_true: Tensor, y_pred: Tensor, y_wgts: Tensor, y_rel: Tensor, per_task: bool = False):
        """
        Calculate overall and task-level weighted metrics for an epoch.
        """

    def grad_norm(self) -> float:
        """
        Calculate the L2 norm across all available parameter gradients.
        """
        squared_norm = 0.0

        for parameter in self.parameters():
            if parameter.grad is not None:
                parameter_norm = parameter.grad.detach().norm(2)
                squared_norm += parameter_norm.item() ** 2

        return squared_norm ** 0.5

    @staticmethod
    def _is_empty_dir(path: Path | str) -> bool:
        """
        Check if a directory exists and is empty
        """
        path = Path(path).expanduser().resolve()
        is_empty = path.is_dir() and not any(path.iterdir())
        return is_empty

    @staticmethod
    def _verify_path_dir(path: Path | str) -> Path:
        """
        Check if a directory exists
        """
        path = Path(path).expanduser().resolve()

        if not path.exists():
            raise FileNotFoundError(f"Directory does not exist: {path}")
        if not path.is_dir():
            raise NotADirectoryError(f"Expected a directory, got: {path}")

        return path

    @staticmethod
    def _verify_path_file(path: Path | str) -> Path:
        """
        Check if a file exists
        """
        path = Path(path).expanduser().resolve()

        if not path.exists():
            raise FileNotFoundError(f"Path does not exist: {path}")
        if not path.is_file():
            raise IsADirectoryError(f"Expected a file, got: {path}")

        return path

    @staticmethod
    def _get_batch_group(batch_data: Any) -> Iterable[Any] | None:
        """
        Retrieve optional group labels from a dict-like batch object.
        """
        if hasattr(batch_data, "get"):
            return batch_data.get("group")

        if isinstance(batch_data, dict):
            return batch_data.get("group")

        return None

    def _batch_to_device(self, batch_data: dict) -> dict:
        """
        Transfer all objects with .to() method to the selected device
        """
        return {
            key: value.to(self.device, non_blocking=True) if hasattr(value, "to") else value
            for key, value in batch_data.items()
        }

    def _autocast_context(self):
        """
        Torch autocast context
        """
        return torch.autocast(
            device_type=self.device.type,
            dtype=self.autocast_dtype,
            enabled=self.autocast
        )

    @staticmethod
    def _normalise_group_tags(group_values: Iterable[Any]) -> List[set[str]]:
        """
        Convert row-wise group annotations into cleaned sets of tag strings.
        """
        if isinstance(group_values, Tensor):
            group_values = group_values.detach().cpu().numpy()

        normalised_tags = []

        for row_value in group_values:
            row_tags = set()

            for value in np.asarray(row_value, dtype=object).ravel():
                if value is None:
                    continue

                tag = str(value).strip()
                if tag and tag.lower() != "nan":
                    row_tags.add(tag)

            normalised_tags.append(row_tags)

        return normalised_tags

    def _summarise_epoch(self, batch_losses: List[LossSummary], epoch_data: Dict[str, List[Tensor]] | None,
                         per_task: bool = False):
        """
        Aggregate losses and metrics accumulated over one epoch.
        """
        if not batch_losses:
            raise ValueError("The dataloader produced no batches.")

        cumulative_loss = reduce(self.combine_loss, batch_losses)
        normalised_loss = self.normalize_loss(cumulative_loss)
        if epoch_data is not None:
            epoch_metrics = self.mw_metrics(**self.pack_epoch_data(epoch_data), per_task=per_task)
        else:
            epoch_metrics = {"Total": {}, "Task": {}}

        return normalised_loss, epoch_metrics

    def _record_epoch_metrics(self, epoch_number: int, phase: str, loss: LossSummary, metrics: Dict[str, Any],
                              per_task: bool = False, per_group: bool = False, append: bool = True,
                              kwargs: dict[str, List[float]] | None = None) -> list[dict]:
        """
        Append epoch-level losses and metrics to the metric log.

        Parameters
        ----------
        epoch_number: int
            Epoch associated with the observations.
        phase: str
            Training phase.
        loss: dict
            Normalized total, task, and optional group losses.
        metrics: dict
            Total and task-level performance metrics.
        per_task: bool
            Whether to save per-task logs
        per_group: bool
            Whether to save per-group logs
        append: bool
            Whether to append the results to self.logs
        kwargs: dict
            Additional per-batch values to record
        """
        records = []

        def add_record(task: str, metric: str, value: Any) -> None:
            if isinstance(value, (int, float, np.number)):
                records.append({
                    "model_name": self.model_name,
                    "model_id": self.model_id,
                    "epoch": epoch_number,
                    "phase": phase,
                    "task": task,
                    "metric": metric,
                    "value": float(value),
                })

        add_record("Total", "loss", loss["Total"])

        for metric, value in metrics.get("Total", {}).items():
            add_record("Total", metric, value)

        if per_task:
            for task_index, task_loss in enumerate(loss["Task"]):
                add_record(f"Task_{task_index}", "loss", task_loss)
            for task, task_metrics in metrics.get("Task", {}).items():
                for metric, value in task_metrics.items():
                    add_record(task, metric, value)

        if per_group:
            for group, group_loss in loss.get("Group", {}).items():
                add_record(f"Group_{group}", "loss", group_loss)

        if kwargs:
            for key, values in kwargs.items():  # str: list[float]
                add_record("Total", f"{key}_mean", np.mean(values))
                add_record("Total", f"{key}_max", np.max(values))
                add_record("Total", f"{key}_min", np.min(values))

        if phase == "optimization" and self.optimizer is not None:
            add_record("Total", "learning_rate", self.optimizer.param_groups[0]["lr"])

        if records and append:
            self.logs = pl.concat(
                (self.logs, pl.DataFrame(records, schema=self.logs.schema)),
                how="vertical",
            )
        return records

    @staticmethod
    def _detach_loss_summary(loss_summary: LossSummary) -> LossSummary:
        """
        Detach total, per-task, and per-group losses
        """
        detached: dict[str, Any] = {
            "Total": tuple(value.detach().cpu() for value in loss_summary["Total"]),
            "Task": tuple(value.detach().cpu() for value in loss_summary["Task"]),
        }

        if "Group" in loss_summary:
            detached["Group"] = {
                tag: tuple(value.detach().cpu() for value in values)
                for tag, values in loss_summary["Group"].items()
            }

        return detached

    @staticmethod
    def _mask_metric_data(y_true: npt.NDArray, y_pred: npt.NDArray, y_wgts: npt.NDArray, y_rel: npt.NDArray):
        """
        Mask infinite, missing, and censored values from metrics calculation
        """
        mask = (
                np.isfinite(y_true)
                & np.isfinite(y_pred)
                & np.isfinite(y_wgts)
                & (y_wgts > 0)
                & (y_rel == 0)
        )

        return y_true[mask], y_pred[mask], y_wgts[mask]

    def _step_scheduler(self, metric: Optional[float] = None) -> None:
        """
        Step the scheduler, if set
        """
        if self.scheduler is None:
            return

        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            if metric is None:
                raise ValueError("ReduceLROnPlateau requires a monitored metric.")
            self.scheduler.step(metric)
        else:
            self.scheduler.step()

    def fit_epoch(self, dataloader: Iterable[dict], full_metrics: bool, per_task: bool = False):
        """
        Train the model for one epoch.

        Parameters
        ----------
        dataloader: iterable
            Iterable yielding batches.
        full_metrics: bool
            Flag to calculate full sklearn-like suite of performance metrics.
        per_task: bool
            Whether to save per-task logs and metrics.

        Returns
        -------
        tuple
            Normalised epoch loss, epoch metrics, and per-batch gradient norms.
        """
        if self.optimizer is None:
            raise RuntimeError("An optimizer must be configured before training.")

        self.train()

        batch_losses: List[LossSummary] = []
        epoch_data = defaultdict(list) if full_metrics else None
        gradient_norms = []

        for batch_index, batch_data in enumerate(dataloader, start=1):
            self.log(f"Iterating over batch: {batch_index}", level=2)
            self.optimizer.zero_grad()
            batch_data = self._batch_to_device(batch_data)

            with self._autocast_context():
                y_pred = self(batch_data)["y_pred"]

            y_true = batch_data["y_true"]
            y_wgts = batch_data["y_wgts"]
            y_rel = batch_data.get("y_rel", torch.zeros_like(y_true, dtype=torch.long))

            self.log(f"[TBatch {batch_index}] y_pred shape={y_pred.shape}, y_true shape={y_true.shape},"
                     f" y_wgts shape={y_wgts.shape}, y_rel shape={y_rel.shape}.", level=2)

            if y_pred.numel() == 0 or y_true.numel() == 0 or y_wgts.numel() == 0:
                self.log("Zero-size batch encountered.", level=1)
                continue

            batch_loss = self.loss(
                y_pred=y_pred.float(),
                y_true=y_true.float(),
                y_wgts=y_wgts.float(),
                y_rel=y_rel,
                group=self._get_batch_group(batch_data),
            )

            total_loss, total_weight = batch_loss["Total"]

            if total_weight.item() <= 0:
                self.log(f"Training batch {batch_index} has no valid targets; skipping", level=1)
                continue

            if full_metrics:
                epoch_data["y_pred"].append(y_pred.detach().float().cpu())
                epoch_data["y_true"].append(y_true.detach().float().cpu())
                epoch_data["y_wgts"].append(y_wgts.detach().float().cpu())
                epoch_data["y_rel"].append(y_rel.detach().cpu())

            loss_value = total_loss / total_weight.clamp_min(torch.finfo(total_weight.dtype).eps)
            loss_value.backward()

            gradient_norm = self.grad_norm()
            gradient_norms.append(gradient_norm)

            self.log(f"[TBatch {batch_index}] loss sum={total_loss.item():.5f}, "
                     f"weight sum={total_weight.item():.5f}, gradient norm={gradient_norm:.5f}.", level=2)

            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.parameters(),
                    max_norm=self.max_grad_norm,
                    error_if_nonfinite=True,
                )

            self.optimizer.step()

            batch_losses.append(self._detach_loss_summary(batch_loss))

        epoch_loss, epoch_metrics = self._summarise_epoch(batch_losses, epoch_data, per_task=per_task)
        return epoch_loss, epoch_metrics, gradient_norms

    def eval_epoch(self, dataloader: Iterable[dict], full_metrics: bool, per_task: bool = False):
        """
        Evaluate the model.

        Parameters
        ----------
        dataloader: iterable
            Iterable yielding batches.
        full_metrics: bool
            Flag to calculate full sklearn-like suite of performance metrics.
        per_task: bool
            Whether to save per-task logs and metrics.

        Returns
        -------
        tuple
            Normalised epoch loss and epoch metrics.
        """
        self.eval()

        batch_losses: List[LossSummary] = []
        epoch_data = defaultdict(list) if full_metrics else None

        with torch.no_grad():
            for batch_index, batch_data in enumerate(dataloader, start=1):
                batch_data = self._batch_to_device(batch_data)

                with self._autocast_context():
                    y_pred = self(batch_data)["y_pred"]

                y_true = batch_data["y_true"]
                y_wgts = batch_data["y_wgts"]
                y_rel = batch_data.get("y_rel", torch.zeros_like(y_true, dtype=torch.long))

                self.log(f"[EBatch {batch_index}] y_pred shape={y_pred.shape}, "
                         f"y_true shape={y_true.shape}, y_wgts shape={y_wgts.shape}, "
                         f"y_rel shape={y_rel.shape}.", level=2)

                if y_pred.numel() == 0 or y_true.numel() == 0 or y_wgts.numel() == 0:
                    self.log("Zero-size batch encountered.", level=1)
                    continue

                batch_loss = self.loss(
                    y_pred=y_pred.float(),
                    y_true=y_true.float(),
                    y_wgts=y_wgts.float(),
                    y_rel=y_rel,
                    group=self._get_batch_group(batch_data),
                )

                total_loss, total_weight = batch_loss["Total"]

                if total_weight.item() <= 0:
                    self.log(f"Evaluation batch {batch_index} has no valid targets; skipping", level=1)
                    continue

                if full_metrics:
                    epoch_data["y_pred"].append(y_pred.detach().float().cpu())
                    epoch_data["y_true"].append(y_true.detach().float().cpu())
                    epoch_data["y_wgts"].append(y_wgts.detach().float().cpu())
                    epoch_data["y_rel"].append(y_rel.detach().cpu())

                self.log(f"[EBatch {batch_index}] loss sum={total_loss.item():.5f}, "
                         f"weight sum={total_weight.item():.5f}.", level=2)

                batch_losses.append(self._detach_loss_summary(batch_loss))

        return self._summarise_epoch(batch_losses, epoch_data, per_task=per_task)

    def fit(self, train_dataloader: Iterable[dict], n_epochs: int = 64, patience: int | None = 8,
            save_freq: int | None = 8, save_dir: Path | str | None = None, full_metrics: bool = False,
            per_task: bool = False, per_group: bool = False, eval_train: bool = False):
        """
        Train the model using training loss for early stopping.

        Parameters
        ----------
        train_dataloader: Iterable[dict]
            Training dataloader yielding batches in form of Dict[str, Tensor-like]
        n_epochs: int
            Number of training epochs
        patience: int
            If not None, number of epochs to train w/o improvement
        save_freq: int
            If not None, how often to save model checkpoints
        save_dir: Path | str | None
            If not None, directory for saving results and checkpoints
        full_metrics: bool
            Whether to calculate full sklearn-like suite of performance metrics.
        per_task: bool
            Whether to calculate per-task metrics
        per_group: bool
            Whether to calculate per-group metrics
        eval_train: bool
            Whether to perform
        """
        if self.loss_fn is None or self.optimizer is None:
            raise ValueError("Set the loss function and optimizer before fitting the model.")

        if n_epochs <= 0:
            raise ValueError("n_epochs must be greater than 0.")

        if patience is not None and patience <= 0:
            raise ValueError("patience must be greater than 0.")

        if save_freq is not None and save_freq <= 0:
            raise ValueError("save_freq must be greater than 0.")

        best_checkpoint_path: Path | None = None
        latest_checkpoint_path: Path | None = None

        if save_dir is not None:
            save_dir = Path(save_dir).expanduser().resolve()
            save_dir.mkdir(parents=True, exist_ok=True)

            if any(save_dir.iterdir()):
                warnings.warn(
                    f"Directory is not empty: {save_dir}. Existing files may be overwritten.", UserWarning, stacklevel=2
                )

            latest_checkpoint_path = save_dir / f"{self.model_name}_latest_checkpoint.pth"

            if self.best_checkpoint_path is None:
                self.best_checkpoint_path = save_dir / f"{self.model_name}_best_checkpoint.pth"

            best_checkpoint_path = self.best_checkpoint_path
            logs_path = save_dir / f"{self.model_name}_metrics.parquet"

        if patience is not None and save_dir is None:
            raise ValueError("< save_dir > must be provided when early stopping is enabled")

        self.log(f"Starting training for up to {n_epochs} epoch(s).", level=1)

        if self.best_fit_loss is None:
            self.best_fit_loss = float("inf")

        start_epoch = self.epoch
        end_epoch = start_epoch + n_epochs
        current_patience = deepcopy(patience) if patience is not None else None
        logs_saved = False

        for epoch_number in range(start_epoch, end_epoch):
            self.log(f"Starting training epoch {epoch_number}/{end_epoch - 1}.", level=1)

            train_loss, train_metrics, train_grad_norms = self.fit_epoch(
                dataloader=train_dataloader, full_metrics=full_metrics, per_task=per_task
            )

            _ = self._record_epoch_metrics(
                epoch_number=epoch_number,
                phase="optimization",
                loss=train_loss,
                metrics=train_metrics,
                per_task=per_task,
                per_group=per_group,
                kwargs={"gradient_norms": train_grad_norms}
            )

            if eval_train:
                train_eval_loss, train_eval_metrics = self.eval_epoch(
                    dataloader=train_dataloader, full_metrics=full_metrics, per_task=per_task
                )

                _ = self._record_epoch_metrics(
                    epoch_number=epoch_number,
                    phase="training",
                    loss=train_eval_loss,
                    metrics=train_eval_metrics,
                    per_task=per_task,
                    per_group=per_group,
                )

            if not eval_train:
                current_loss = train_loss["Total"]
            else:
                current_loss = train_eval_loss["Total"]

            self._step_scheduler(current_loss)

            self.log(f"[Epoch {epoch_number}] optimization loss: {train_loss['Total']:.5f}", level=1)

            if eval_train:
                self.log(f"[Epoch {epoch_number}] train loss: {current_loss:.5f}", level=1)
            self.epoch = epoch_number + 1

            if current_loss < self.best_fit_loss:
                self.best_fit_loss = current_loss
                self.best_epoch = epoch_number

                if patience is not None:
                    current_patience = deepcopy(patience)

                self.log(f"[Epoch {epoch_number}]: new best training loss: {self.best_fit_loss:.5f}.", level=1)

                if best_checkpoint_path is not None:
                    self.save(best_checkpoint_path)
                    self.log(f"Saved best full checkpoint to {best_checkpoint_path}.", level=1)

            elif patience is not None:
                current_patience -= 1
                self.log(f"[Epoch {epoch_number}] patience remaining: {current_patience}.", level=1)

                if current_patience == 0:
                    self.log(f"Early stopping at epoch {epoch_number} with loss {self.best_fit_loss:.5f}.", level=1)

                    if latest_checkpoint_path is not None:
                        self.save(latest_checkpoint_path)
                        self.log(f"Saved latest full checkpoint to {latest_checkpoint_path}.", level=1)

                    if best_checkpoint_path is None:
                        raise RuntimeError(
                            "Early stopping requires a saved best checkpoint, but no best checkpoint path is available."
                        )

                    if not best_checkpoint_path.is_file():
                        raise FileNotFoundError(f"Best checkpoint does not exist: {best_checkpoint_path}")

                    if save_dir is not None:
                        write_pl(self.logs.with_columns(pl.lit(self.best_epoch).alias("best_epoch")), logs_path)
                        logs_saved = True

                    self.load(best_checkpoint_path)
                    self.log(f"Restored full best state from epoch {self.epoch}.", level=1)

                    break

            if save_freq is not None and save_dir is not None and epoch_number % save_freq == 0:
                checkpoint_path = save_dir / f"{self.model_name}_epoch_{epoch_number}_checkpoint.pth"
                self.save(checkpoint_path)
                self.log(f"Saved periodic full checkpoint to {checkpoint_path}.", level=1)

        if save_dir is not None and not logs_saved:
            write_pl(self.logs.with_columns(pl.lit(self.best_epoch).alias("best_epoch")), logs_path)

        self.log("Training completed.", level=1)

    def fit_eval(self, train_dataloader: Iterable[dict], eval_dataloader: Iterable[dict], n_epochs: int = 64,
                 patience: int | None = 8, save_freq: int | None = 8, save_dir: Path | str | None = None,
                 train_full_metrics: bool = False, eval_full_metrics: bool = True, per_task: bool = False,
                 per_group: bool = False, eval_train: bool = False):
        """
        Train and evaluate the model, using evaluation loss for early stopping.

        Parameters
        ----------
        train_dataloader: Iterable[dict]
            Training dataloader yielding batches in form of Dict[str, Tensor-like]
        eval_dataloader: Iterable[dict]
            Evaluation dataloader yielding batches in form of Dict[str, Tensor-like]
        n_epochs: int
            Number of training epochs
        patience: int
            If not None, number of epochs to train w/o improvement
        save_freq: int
            If not None, how often to save model checkpoints
        save_dir: Path | str | None
            If not None, directory for saving results and checkpoints
        train_full_metrics: bool
            Whether to calculate full sklearn-like suite of performance metrics for training data
        eval_full_metrics: bool
            Whether to calculate full sklearn-like suite of performance metrics for evaluation data
        per_task: bool
            Whether to calculate per-task metrics
        per_group: bool
            Whether to calculate per-group metrics
        eval_train: bool
            Whether to re-evaluate train loss in eval() mode after an epoch finishes
        """
        if self.loss_fn is None or self.optimizer is None:
            raise ValueError("Set the loss function and optimizer before fitting the model.")

        if n_epochs <= 0:
            raise ValueError("n_epochs must be greater than 0.")

        if patience is not None and patience <= 0:
            raise ValueError("patience must be greater than 0.")

        if save_freq is not None and save_freq <= 0:
            raise ValueError("save_freq must be greater than 0.")

        if patience is not None and save_dir is None:
            raise ValueError("< save_dir > must be provided when early stopping is enabled")

        best_checkpoint_path: Path | None = None
        latest_checkpoint_path: Path | None = None

        if save_dir is not None:
            save_dir = Path(save_dir).expanduser().resolve()
            save_dir.mkdir(parents=True, exist_ok=True)

            if any(save_dir.iterdir()):
                warnings.warn(
                    f"Directory is not empty: {save_dir}. Existing files may be overwritten.", UserWarning, stacklevel=2
                )

            latest_checkpoint_path = save_dir / f"{self.model_name}_latest_checkpoint.pth"

            if self.best_checkpoint_path is None:
                self.best_checkpoint_path = save_dir / f"{self.model_name}_best_checkpoint.pth"

            best_checkpoint_path = self.best_checkpoint_path
            logs_path = save_dir / f"{self.model_name}_metrics.parquet"

        self.log(f"Starting training for up to {n_epochs} epoch(s).", level=1)

        if self.best_val_loss is None:
            self.best_val_loss = float("inf")

        start_epoch = self.epoch
        end_epoch = start_epoch + n_epochs
        current_patience = deepcopy(patience) if patience is not None else None
        logs_saved = False

        for epoch_number in range(start_epoch, end_epoch):
            self.log(f"Starting training and evaluation epoch {epoch_number}/{end_epoch - 1}.", level=1)

            train_loss, train_metrics, train_grad_norms = self.fit_epoch(
                train_dataloader, full_metrics=train_full_metrics, per_task=per_task
            )
            _ = self._record_epoch_metrics(
                epoch_number=epoch_number,
                phase="optimization",
                loss=train_loss,
                metrics=train_metrics,
                per_task=per_task,
                per_group=per_group,
                kwargs={"gradient_norms": train_grad_norms}
            )

            if eval_train:
                train_eval_loss, train_eval_metrics = self.eval_epoch(
                    dataloader=train_dataloader, full_metrics=eval_full_metrics, per_task=per_task
                )
                _ = self._record_epoch_metrics(
                    epoch_number=epoch_number,
                    phase="training",
                    loss=train_eval_loss,
                    metrics=train_eval_metrics,
                    per_task=per_task,
                    per_group=per_group,
                )

            eval_loss, eval_metrics = self.eval_epoch(
                eval_dataloader, full_metrics=eval_full_metrics, per_task=per_task
            )
            _ = self._record_epoch_metrics(
                epoch_number=epoch_number,
                phase="validation",
                loss=eval_loss,
                metrics=eval_metrics,
                per_task=per_task,
                per_group=per_group,
            )

            current_loss = eval_loss["Total"]
            self._step_scheduler(current_loss)

            self.log(f"[Epoch {epoch_number}] optimization loss: {train_loss['Total']:.5f}", level=1)
            if eval_train:
                self.log(f"[Epoch {epoch_number}] train loss: {train_eval_loss['Total']:.5f}", level=1)
            self.log(f"[Epoch {epoch_number}] evaluation loss: {current_loss:.5f}", level=1)
            self.epoch = epoch_number + 1

            if current_loss < self.best_val_loss:
                self.best_val_loss = current_loss
                self.best_epoch = epoch_number

                if patience is not None:
                    current_patience = deepcopy(patience)

                self.log(f"[Epoch {epoch_number}] new best evaluation loss: {self.best_val_loss:.5f}.", level=1)

                if best_checkpoint_path is not None:
                    self.save(best_checkpoint_path)
                    self.log(f"Saved best full checkpoint to {best_checkpoint_path}.", level=1)

            elif patience is not None:
                current_patience -= 1

                self.log(f"[Epoch {epoch_number}] patience remaining: {current_patience}.", level=1)

                if current_patience == 0:
                    self.log(f"Early stopping at epoch {epoch_number} with loss {self.best_val_loss:.5f}.", level=1)

                    if latest_checkpoint_path is not None:
                        self.save(latest_checkpoint_path)

                        self.log(f"Saved latest full checkpoint to {latest_checkpoint_path}.", level=1)

                    if best_checkpoint_path is None:
                        raise RuntimeError("No best-checkpoint path is available for restoration.")

                    if not best_checkpoint_path.is_file():
                        raise FileNotFoundError(f"Best checkpoint does not exist: {best_checkpoint_path}")

                    if save_dir is not None:
                        write_pl(self.logs.with_columns(pl.lit(self.best_epoch).alias("best_epoch")), logs_path)
                        logs_saved = True

                    self.load(best_checkpoint_path)
                    self.log(f"Restored full best state from epoch {self.epoch}.", level=1)

                    break

            if save_freq is not None and save_dir is not None and epoch_number % save_freq == 0:
                checkpoint_path = save_dir / f"{self.model_name}_epoch_{epoch_number}_checkpoint.pth"
                self.save(checkpoint_path)
                self.log(f"Saved periodic full checkpoint to {checkpoint_path}.", level=1)

        if save_dir is not None and not logs_saved:
            write_pl(self.logs.with_columns(pl.lit(self.best_epoch).alias("best_epoch")), logs_path)
        self.log("Training and evaluation completed.", level=1)

    def evaluate(self, dataloader: Iterable[dict], full_metrics: bool = False, per_task: bool = False,
                 per_group: bool = False):
        """
        Evaluate the model on new data.

        Parameters
        ----------  
        dataloader: Iterable[dict]
            Evaluation dataloader yielding batches in form of Dict[str, Tensor-like]
        full_metrics: bool
            Whether to calculate full sklearn-like suite of performance metrics
        per_task: bool
            Whether to calculate per-task metrics
        per_group: bool
            Whether to calculate per-group metrics

        """
        if self.loss_fn is None or self.optimizer is None:
            raise ValueError("Set the loss function and optimizer before evaluating with the model.")

        eval_loss, eval_metrics = self.eval_epoch(
            dataloader, full_metrics=full_metrics, per_task=per_task
        )

        records = self._record_epoch_metrics(
            epoch_number=self.epoch,
            phase="evaluation",
            loss=eval_loss,
            metrics=eval_metrics,
            per_task=per_task,
            per_group=per_group,
            append=False
        )

        record_df = pl.DataFrame(records, schema=self.logs.schema)
        return record_df

    def predict(self, dataloader: Iterable[dict]) -> npt.NDArray:
        """
        Generate predictions for all batches in a dataloader.
        """
        self.eval()
        predictions = []

        with torch.no_grad():
            for batch_data in dataloader:
                batch_data = self._batch_to_device(batch_data)
                with self._autocast_context():
                    y_pred = self(batch_data)["y_pred"]
                predictions.append(y_pred.to(dtype=torch.float32))

        if not predictions:
            raise ValueError("The dataloader produced no batches.")

        return torch.cat(predictions, dim=0).detach().cpu().numpy()

    def loss(self, y_pred: Tensor, y_true: Tensor, y_wgts: Tensor, y_rel: Tensor,
             group: Iterable[Any] | None = None) -> LossSummary:
        """
        Calculate a masked and weighted (censored) element-wise loss.

        Missing targets are identified by `NaN` values and excluded from all loss calculations.
        Relation codes are evaluated only at finite target values. Group losses are optionally calculated for every
        group tag assigned to one or more rows in the batch.

        Parameters
        ----------
        y_pred: torch.Tensor
            Model predictions.
        y_true: torch.Tensor
            Target values, where missing observations are represented by NaN.
        y_wgts: torch.Tensor
            Per-observation loss weights.
        y_rel: torch.Tensor
            Per-target censoring relation encoding. `-1` denotes smaller than, `0` denotes exact, and `1` denotes
            greater than.
        group: iterable, optional
            Row-aligned group annotations. Each row may contain one or more tags.

        Returns
        -------
        dict
            `Total` and `Task` entries contain `(loss_sum, weight_sum)`. When group annotations are supplied,
            `Group` maps each tag to the same tuple structure.
        """
        if self.loss_fn is None:
            raise RuntimeError("Set a loss function before calculating loss.")

        if y_pred.ndim != 2 or y_pred.shape[1] != self.num_task:
            raise ValueError(
                f"Expected y_pred with shape (batch_size, {self.num_task}), received {y_pred.shape}."
            )

        if y_true.ndim != 2 or y_true.shape[1] != self.num_task:
            raise ValueError(
                f"Expected y_true with shape (batch_size, {self.num_task}), received {y_true.shape}."
            )

        if y_wgts.ndim != 2 or y_wgts.shape[1] != self.num_task:
            raise ValueError(
                f"Expected y_wgts with shape (batch_size, {self.num_task}), received {y_wgts.shape}."
            )

        if y_rel.ndim != 2 or y_rel.shape[1] != self.num_task:
            raise ValueError(
                f"Expected y_rel with shape (batch_size, {self.num_task}), received {y_rel.shape}."
            )

        if y_pred.shape[0] != y_true.shape[0] or y_pred.shape[0] != y_wgts.shape[0]:
            raise ValueError(
                f"Batch-size mismatch: y_pred={y_pred.shape}, y_true={y_true.shape}, y_wgts={y_wgts.shape}."
            )

        if y_rel.shape[0] != y_true.shape[0]:
            raise ValueError(
                f"Batch-size mismatch: y_rel={y_rel.shape}, y_true={y_true.shape}."
            )

        if y_rel.dtype != torch.long:
            raise TypeError("< y_rel > must have dtype torch.long.")

        if not y_wgts.is_floating_point():
            y_wgts = y_wgts.float()

        valid_target_mask = torch.isfinite(y_true)
        valid_relation_codes = torch.tensor([-1, 0, 1], device=y_rel.device, dtype=y_rel.dtype)

        if not torch.isin(y_rel[valid_target_mask], valid_relation_codes).all():
            raise ValueError("y_rel must use relation codes {-1, 0, 1} at finite targets.")

        if torch.any(~torch.isfinite(y_wgts[valid_target_mask])):
            raise ValueError("y_wgts must contain only finite values.")

        if torch.any(y_wgts[valid_target_mask] < 0):
            raise ValueError("y_wgts must be non-negative.")

        invalid_prediction_mask = valid_target_mask & ~torch.isfinite(y_pred)

        if torch.any(invalid_prediction_mask):
            invalid_count = invalid_prediction_mask.sum().item()
            raise FloatingPointError(
                f"< y_pred > contains {invalid_count} non-finite value(s) where y_true is finite"
            )

        safe_y_true = torch.nan_to_num(
            y_true,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        if self.censored_loss:
            elementwise_loss = self.loss_fn(y_pred, safe_y_true, y_rel=y_rel)
        else:
            elementwise_loss = self.loss_fn(y_pred, safe_y_true)

        if elementwise_loss.shape != y_pred.shape:
            raise ValueError(
                f"Loss must return one value per prediction. Expected shape {y_pred.shape}, got {elementwise_loss.shape}."
            )

        if not torch.all(torch.isfinite(elementwise_loss[valid_target_mask])):
            invalid_loss_count = (~torch.isfinite(elementwise_loss[valid_target_mask])).sum().item()
            raise FloatingPointError(
                f"Loss produced {invalid_loss_count} non-finite element-wise loss value(s) where y_true is finite."
            )

        masked_weights = torch.where(
            valid_target_mask,
            y_wgts,
            torch.zeros_like(y_wgts)
        )
        weighted_loss = torch.where(
            valid_target_mask,
            elementwise_loss * masked_weights,
            torch.zeros_like(elementwise_loss),
        )

        task_loss = weighted_loss.sum(dim=0)
        task_weight = masked_weights.sum(dim=0)

        if self.balance_tasks:
            active_tasks = task_weight > 0

            if torch.any(active_tasks):
                task_mean_loss = task_loss[active_tasks] / task_weight[active_tasks].clamp_min(
                    torch.finfo(task_weight.dtype).eps
                )
                total_loss = task_mean_loss.sum()
                total_weight = active_tasks.sum().to(dtype=task_weight.dtype)
            else:
                total_loss = torch.zeros((), device=weighted_loss.device, dtype=weighted_loss.dtype)
                total_weight = torch.zeros((), device=masked_weights.device, dtype=masked_weights.dtype)

        else:
            total_loss = weighted_loss.sum()
            total_weight = masked_weights.sum()

        batch_loss: LossSummary = {
            "Total": (total_loss, total_weight),
            "Task": (task_loss, task_weight),
        }

        if group is None:
            return batch_loss

        group_tags = self._normalise_group_tags(group)
        if len(group_tags) != y_pred.shape[0]:
            return batch_loss

        unique_tags = set().union(*group_tags)
        if not unique_tags:
            return batch_loss

        group_losses: Dict[str, LossValue] = {}
        row_axes = (1,) * max(0, weighted_loss.ndim - 1)

        for tag in unique_tags:
            row_mask = torch.tensor(
                [tag in row_tags for row_tags in group_tags],
                device=y_pred.device,
                dtype=weighted_loss.dtype,
            ).view(y_pred.shape[0], *row_axes)

            group_weight = (masked_weights * row_mask).sum()
            if group_weight.item() > 0.0:
                group_losses[tag] = (
                    (weighted_loss * row_mask).sum(),
                    group_weight,
                )

        if group_losses:
            batch_loss["Group"] = group_losses

        return batch_loss

    @staticmethod
    def combine_loss(accumulated_loss: LossSummary, batch_loss: LossSummary) -> LossSummary:
        """
        Combine loss totals from two batches or partial epochs.
        """
        total_loss = accumulated_loss["Total"][0] + batch_loss["Total"][0]
        total_weight = accumulated_loss["Total"][1] + batch_loss["Total"][1]

        task_loss = accumulated_loss["Task"][0] + batch_loss["Task"][0]
        task_weight = accumulated_loss["Task"][1] + batch_loss["Task"][1]

        combined_loss: LossSummary = {
            "Total": (total_loss, total_weight),
            "Task": (task_loss, task_weight),
        }

        accumulated_groups = accumulated_loss.get("Group") or {}
        batch_groups = batch_loss.get("Group") or {}

        if accumulated_groups or batch_groups:
            group_losses: Dict[str, LossValue] = {}

            for tag in set(accumulated_groups) | set(batch_groups):
                loss_sum = torch.zeros((), device=total_loss.device, dtype=total_loss.dtype)
                weight_sum = torch.zeros((), device=total_weight.device, dtype=total_weight.dtype)

                if tag in accumulated_groups:
                    loss_sum += accumulated_groups[tag][0]
                    weight_sum += accumulated_groups[tag][1]

                if tag in batch_groups:
                    loss_sum += batch_groups[tag][0]
                    weight_sum += batch_groups[tag][1]

                group_losses[tag] = (loss_sum, weight_sum)

            combined_loss["Group"] = group_losses

        return combined_loss

    @staticmethod
    def normalize_loss(weighted_loss: LossSummary) -> LossSummary:
        """
        Convert weighted loss totals into normalized loss values.
        """
        total_loss, total_weight = weighted_loss["Total"]
        task_loss, task_weight = weighted_loss["Task"]

        normalized_total = (
            total_loss / total_weight if total_weight.item() > 0.0
            else torch.zeros((), device=total_loss.device, dtype=total_loss.dtype)
        )

        normalized_task = torch.where(
            task_weight > 0,
            task_loss / task_weight.clamp_min(torch.finfo(task_weight.dtype).eps),
            torch.zeros_like(task_loss),
        )

        normalized_loss: LossSummary = {
            "Total": normalized_total.item(),
            "Task": normalized_task.detach().cpu().numpy()
        }

        group_losses = weighted_loss.get("Group")
        if group_losses:
            normalized_loss["Group"] = {
                tag: loss_sum.div(weight_sum).item() if weight_sum.item() > 0.0 else 0.0
                for tag, (loss_sum, weight_sum) in group_losses.items()
            }

        return normalized_loss

    @staticmethod
    def pack_epoch_data(epoch_data: Dict[str, List[Tensor]]) -> Dict[str, Tensor]:
        """
        Concatenate batch-level tensors collected during one epoch.
        """
        return {
            key: torch.cat(values, dim=0)
            for key, values in epoch_data.items()
        }

    def set_loss_function(self, loss_fn: nn.Module) -> None:
        """
        Register and validate an element-wise loss function.

        The loss function must expose `reduction == "none"`. Censored losses
        must accept a `y_rel` argument in their `forward` method.

        Parameters
        ----------
        loss_fn: torch.nn.Module
            Instantiated loss module returning one loss value per prediction.
        """
        if not isinstance(loss_fn, nn.Module):
            raise TypeError("< loss_fn > must be an instantiated torch.nn.Module.")

        if getattr(loss_fn, "reduction", None) != "none":
            raise ValueError("< loss_fn > must use reduction='none'.")

        if not callable(loss_fn):
            raise ValueError("< loss_fn > must be callable.")

        forward_parameters = inspect.signature(loss_fn.forward).parameters

        self.loss_fn = loss_fn
        self.censored_loss = "y_rel" in forward_parameters

    def set_optimizer(self, optimizer: torch.optim.Optimizer) -> None:
        """
        Register and validate an optimizer.

        Parameters
        ----------
        optimizer: torch.optim.Optimizer
            Instantiated optimizer configured for this model.
        """
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError(
                "< optimizer > must be an instantiated torch.optim.Optimizer."
            )

        model_parameter_ids = {id(parameter) for parameter in self.parameters()}

        optimizer_parameters = [
            parameter for parameter_group in optimizer.param_groups
            for parameter in parameter_group["params"]
        ]

        if not optimizer_parameters:
            raise ValueError("< optimizer > has no parameters.")

        foreign_parameters = [
            parameter for parameter in optimizer_parameters
            if id(parameter) not in model_parameter_ids
        ]

        if foreign_parameters:
            raise ValueError(
                "< optimizer > contains parameter(s) that do not belong to this model."
            )

        self.optimizer = optimizer

    def set_scheduler(self, scheduler: Any) -> None:
        """
        Register and validate an learning-rate scheduler.

        Parameters
        ----------
        scheduler:
            Instantiated PyTorch learning-rate scheduler.
        """
        if self.optimizer is None:
            raise ValueError("Set the optimizer before configuring a scheduler.")

        scheduler_types = (
            torch.optim.lr_scheduler.LRScheduler,
            torch.optim.lr_scheduler.ReduceLROnPlateau,
        )

        if not isinstance(scheduler, scheduler_types):
            raise TypeError(
                "< scheduler > must be an instantiated PyTorch learning-rate scheduler."
            )

        if scheduler.optimizer is not self.optimizer:
            raise ValueError(
                "< scheduler > must be constructed with this model's configured optimizer."
            )

        if not callable(getattr(scheduler, "step", None)):
            raise ValueError("< scheduler > must provide a callable step() method.")

        self.scheduler = scheduler

    @staticmethod
    def get_hyperparameters() -> Dict[str, Any]:
        """
        Capture constructor-local values when called from a subclass initializer.
        """
        frame = inspect.currentframe()
        try:
            _, _, _, local_variables = inspect.getargvalues(frame.f_back)
            return {
                name: value for name, value in local_variables.items()
                if name != "self"
            }
        finally:
            del frame

    def save(self, path: Path | str) -> None:
        """
        Save a full training state. Includes model, optimizer, scheduler, logs, and RNG states.

        Parameters
        ----------
        path: Path | str
            Path for saving the model
        """
        path = Path(path).expanduser().resolve()

        if path.suffix.lower() not in {".pt", ".pth"}:
            raise ValueError(f"Unsupported file extension: {path.suffix}")

        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "checkpoint_type": "full_training_state",
            "model_state_dict": self.state_dict(),
            "optimizer_state_dict": (
                self.optimizer.state_dict() if self.optimizer is not None else None
            ),
            "scheduler_state_dict": (
                self.scheduler.state_dict() if self.scheduler is not None else None
            ),
            "hyperparameters": self.hyperparameters,
            "epoch": self.epoch,
            "best_epoch": self.best_epoch,
            "best_fit_loss": self.best_fit_loss,
            "best_val_loss": self.best_val_loss,
            "best_checkpoint_path": (
                str(self.best_checkpoint_path) if self.best_checkpoint_path is not None else None
            ),
            "logs": self.logs,
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            )
        }

        torch.save(checkpoint, path)

    def load(self, path: Path | str) -> None:
        """
        Load a full training state from a checkpoint.

        Parameters
        ----------
        path: Path | str
            Path for loading the model
        """
        path = self._verify_path_file(path)

        if path.suffix.lower() not in {".pt", ".pth"}:
            raise ValueError(f"Unsupported file extension: {path.suffix}")

        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        if checkpoint.get("checkpoint_type", "full_training_state") != "full_training_state":
            raise ValueError(f"Unsupported checkpoint type in: {path}")

        self.load_state_dict(checkpoint["model_state_dict"])

        optimizer_state = checkpoint.get("optimizer_state_dict")
        if self.optimizer is not None and optimizer_state is not None:
            self.optimizer.load_state_dict(optimizer_state)

        scheduler_state = checkpoint.get("scheduler_state_dict")
        if self.scheduler is not None and scheduler_state is not None:
            self.scheduler.load_state_dict(scheduler_state)

        self.hyperparameters = checkpoint.get("hyperparameters", {})
        self.epoch = checkpoint["epoch"]
        self.best_epoch = checkpoint.get("best_epoch")
        self.best_fit_loss = checkpoint.get("best_fit_loss")
        self.best_val_loss = checkpoint.get("best_val_loss")

        default_logs = pl.DataFrame(schema={
            "model_name": pl.Utf8,
            "model_id": pl.Utf8,
            "epoch": pl.Int64,
            "phase": pl.Utf8,
            "task": pl.Utf8,
            "metric": pl.Utf8,
            "value": pl.Float64,
        })

        self.logs = checkpoint.get("logs", default_logs)

        best_checkpoint_path = checkpoint.get("best_checkpoint_path")
        self.best_checkpoint_path = (
            Path(best_checkpoint_path).expanduser().resolve() if best_checkpoint_path is not None else None
        )

        numpy_rng_state = checkpoint.get("numpy_rng_state")
        if numpy_rng_state is not None:
            np.random.set_state(numpy_rng_state)

        torch_rng_state = checkpoint.get("torch_rng_state")
        if torch_rng_state is not None:
            torch.set_rng_state(torch_rng_state.cpu())

        cuda_rng_state_all = checkpoint.get("cuda_rng_state_all")
        if cuda_rng_state_all is not None and torch.cuda.is_available():
            cuda_rng_state_all = [
                rng_state.detach().cpu().to(dtype=torch.uint8)
                for rng_state in cuda_rng_state_all[:torch.cuda.device_count()]
            ]

            if cuda_rng_state_all:
                torch.cuda.set_rng_state_all(cuda_rng_state_all)

    def set_seed(self, seed: int = 42) -> None:
        """
        Set NumPy and PyTorch random seeds.
        """
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        self.numpy_rng_state = np.random.get_state()
        self.torch_rng_state = torch.get_rng_state()


class ClassificationUnit(Unit):
    """
    Class for binary classification multitask deep-learning models.
    """

    def __init__(self, device: str = "cpu", num_task: int = 1, model_name: str = "ClassUnit", autocast: bool = False,
                 autocast_dtype: torch.dtype = torch.bfloat16, max_grad_norm: float | None = None, verbose: int = 1,
                 seed: int | None = 42, balance_tasks: bool = False) -> None:

        """
        Initialize the ClassificationUnit.

        Parameters
        ----------
        device: str, default="cpu"
            Device on which model calculations are performed.
        num_task: int, default=1
            Number of prediction tasks.
        model_name: str, default="Unit"
            Model identifier used in checkpoint filenames.
        autocast: bool, default=False
            Flag to enable autocasting of dtypes
        autocast_dtype: torch.dtype, default=torch.bfloat16
            DataType to use when autocasting
        max_grad_norm: float, optional
            Maximum gradient norm used for gradient clipping. Gradient clipping is disabled when this is `None`.
        verbose: int, optional
            Set verbosity level. 0 = no logs, 1 = standard progress, 2 = debugging
        balance_tasks: bool, default=False
            Whether to automatically balance gradient contributions from tasks
        """

        super().__init__(device=device, num_task=num_task, model_name=model_name, autocast=autocast,
                         autocast_dtype=autocast_dtype, max_grad_norm=max_grad_norm, verbose=verbose,
                         seed=seed, balance_tasks=balance_tasks)

    def _score_slice(self, y_true: npt.NDArray, logits: npt.NDArray, y_wgts: npt.NDArray, y_rel: npt.NDArray):
        y_true, logits, y_wgts = self._mask_metric_data(
            y_true=y_true.ravel(),
            y_pred=logits.ravel(),
            y_wgts=y_wgts.ravel(),
            y_rel=y_rel.ravel()
        )

        if y_true.size == 0:
            return {}

        y_score = 1.0 / (1.0 + np.exp(-logits))
        y_pred = (y_score >= 0.5).astype(np.int64)

        return self.score(y_true=y_true, y_pred=y_pred, y_wgts=y_wgts, y_score=y_score)

    def mw_metrics(self, y_true: Tensor, y_pred: Tensor, y_wgts: Tensor, y_rel: Tensor, per_task: bool = False):
        y_true_array = y_true.detach().cpu().numpy()
        logits = y_pred.detach().cpu().numpy()
        y_weight_array = y_wgts.detach().cpu().numpy()
        y_rel_array = y_rel.detach().cpu().numpy()

        total_metrics = self._score_slice(y_true=y_true_array, logits=logits, y_wgts=y_weight_array, y_rel=y_rel_array)

        if per_task:
            task_metrics = {
                f"Task_{task_index}": self._score_slice(
                    y_true=y_true_array[:, task_index],
                    logits=logits[:, task_index],
                    y_wgts=y_weight_array[:, task_index],
                    y_rel=y_rel_array[:, task_index]
                )
                for task_index in range(self.num_task)
            }
        else:
            task_metrics = {}

        return {"Total": total_metrics, "Task": task_metrics}

    @staticmethod
    def score(y_true: npt.NDArray, y_pred: npt.NDArray, y_wgts: npt.NDArray | None = None, y_score: npt.NDArray | None = None):
        """
        Calculate classification performance metrics from known labels and predictions.

        Parameters
        ----------
        y_true: npt.NDArray
            One-dimensional array containing true binary target labels.
        y_pred: npt.NDArray
            One-dimensional array containing predicted binary target labels.
        y_wgts: Optional[npt.NDArray]
            One-dimensional array of non-negative sample weights.
        y_score: npt.NDArray or None
            One-dimensional array containing positive-class probabilities or scores.

        Returns
        -------
        Dict[str, float]
        """

        if len(np.unique(y_true)) != 2:
            warnings.warn(f"Found batch with with num_classes != 2", UserWarning)

        def safe_div(numerator, denominator, default_=0.0):
            return numerator / denominator if denominator != 0 else default_

        conf_mat = confusion_matrix(y_true, y_pred, sample_weight=y_wgts, labels=[0, 1])

        TN, FP, FN, TP = conf_mat.ravel()

        rec = safe_div(TP, TP + FN)
        spec = safe_div(TN, TN + FP)

        metrics = {
            "TP": TP,
            "FP": FP,
            "FN": FN,
            "TN": TN,
            "Accuracy": rts(safe_div(TP + TN, TP + TN + FP + FN), n=5),
            "Recall": rts(rec, n=5),
            "Specificity": rts(spec, n=5),
            "Precision": rts(safe_div(TP, TP + FP), n=5),
            "Balanced Accuracy": rts((rec + spec) / 2, n=5),
            "GeomRS": rts(np.sqrt(rec * spec), n=5),
            "HarmRS": rts(safe_div(2 * rec * spec, rec + spec), n=5),
            "F1 Score": rts(safe_div(2 * TP, 2 * TP + FP + FN), n=5),
            "MCC": rts(safe_div((TP * TN) - (FP * FN), np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))), n=5),
        }

        if y_score is not None and np.unique(y_true).size == 2:
            metrics.update({
                "ROC AUC": rts(roc_auc_score(y_true, y_score, sample_weight=y_wgts), n=5),
                "PRC AUC": rts(average_precision_score(y_true=y_true, y_score=y_score, sample_weight=y_wgts), n=5),
                "Brier": rts(brier_score_loss(y_true=y_true, y_proba=y_score, sample_weight=y_wgts), n=5),
                "ECE": rts(ece_score(y_true=y_true, y_score=y_score, sample_weight=y_wgts), n=5)
            })
        else:
            metrics.update({
                "ROC AUC": np.nan,
                "PRC AUC": np.nan,
                "Brier": np.nan,
                "ECE": np.nan,
            })

        return metrics


class RegressionUnit(Unit):
    """
    Class for regression multitask deep-learning models.
    """

    def __init__(self, device: str = "cpu", num_task: int = 1, model_name: str = "ClassReg", autocast: bool = False,
                 autocast_dtype: torch.dtype = torch.bfloat16, max_grad_norm: float | None = None, verbose: int = 1,
                 seed: int | None = 42, balance_tasks: bool = False) -> None:
        """
        Initialize the RegressionUnit.

        Parameters
        ----------
        device: str, default="cpu"
            Device on which model calculations are performed.
        num_task: int, default=1
            Number of prediction tasks.
        model_name: str, default="Unit"
            Model identifier used in checkpoint filenames.
        autocast: bool, default=False
            Flag to enable autocasting of dtypes
        autocast_dtype: torch.dtype, default=torch.bfloat16
            DataType to use when autocasting
        max_grad_norm: float, optional
            Maximum gradient norm used for gradient clipping. Gradient clipping is disabled when this is `None`.
        verbose: int, optional
            Set verbosity level. 0 = no logs, 1 = standard progress, 2 = debugging
        balance_tasks: bool, default=False
            Whether to automatically balance gradient contributions from tasks
        """

        super().__init__(device=device, num_task=num_task, model_name=model_name, autocast=autocast,
                         autocast_dtype=autocast_dtype, max_grad_norm=max_grad_norm, verbose=verbose,
                         seed=seed, balance_tasks=balance_tasks)

    def _score_slice(self, y_true: npt.NDArray, y_pred: npt.NDArray, y_wgts: npt.NDArray, y_rel: npt.NDArray):
        y_true, y_pred, y_wgts = self._mask_metric_data(
            y_true=y_true.ravel(),
            y_pred=y_pred.ravel(),
            y_wgts=y_wgts.ravel(),
            y_rel=y_rel.ravel()
        )

        if y_true.size == 0:
            return {}

        return self.score(y_true=y_true, y_pred=y_pred, y_wgts=y_wgts)

    def mw_metrics(self, y_true: Tensor, y_pred: Tensor, y_wgts: Tensor, y_rel: Tensor, per_task: bool = False):
        y_true_array = y_true.detach().cpu().numpy()
        y_pred_array = y_pred.detach().cpu().numpy()
        y_weight_array = y_wgts.detach().cpu().numpy()
        y_rel_array = y_rel.detach().cpu().numpy()

        total_metrics = self._score_slice(
            y_true=y_true_array,
            y_pred=y_pred_array,
            y_wgts=y_weight_array,
            y_rel=y_rel_array,
        )

        if per_task:
            task_metrics = {
                f"Task_{task_index}": self._score_slice(
                    y_true=y_true_array[:, task_index],
                    y_pred=y_pred_array[:, task_index],
                    y_wgts=y_weight_array[:, task_index],
                    y_rel=y_rel_array[:, task_index]
                )
                for task_index in range(self.num_task)
            }
        else:
            task_metrics = {}

        return {"Total": total_metrics, "Task": task_metrics}

    @staticmethod
    def score(y_true: npt.NDArray, y_pred: npt.NDArray, y_wgts: npt.NDArray):
        """
        Calculate regression performance metrics from known and predicted target values.

        Parameters
        ----------
        y_true: npt.NDArray
            One-dimensional array containing true target values.
        y_pred: npt.NDArray
            One-dimensional array containing predicted target values.
        y_wgts: npt.NDArray
            One-dimensional array of non-negative sample weights.

        Returns
        -------
        Dict[str, float]
        """

        metrics = {
            "R2": rts(r2_score(y_true=y_true, y_pred=y_pred, sample_weight=y_wgts), n=5),
            "MAE": rts(mean_absolute_error(y_true=y_true, y_pred=y_pred, sample_weight=y_wgts), n=5),
            "RMSE": rts(root_mean_squared_error(y_true=y_true, y_pred=y_pred, sample_weight=y_wgts), n=5)
        }

        return metrics


class UncertainRegressionUnit(RegressionUnit):
    """
    Class for uncertainty-aware censored multitask regression models.
    """

    def __init__(self, device: str = "cpu", num_task: int = 1, model_name: str = "UncertainReg",
                 autocast: bool = False, autocast_dtype: torch.dtype = torch.bfloat16,
                 max_grad_norm: float | None = None, verbose: int = 1, seed: int | None = 42,
                 balance_tasks: bool = False, min_scale: float = 1e-4) -> None:
        """
        Initialize the UncertainRegressionUnit.

        Parameters
        ----------
        device: str, default="cpu"
            Device on which model calculations are performed.
        num_task: int, default=1
            Number of prediction tasks.
        model_name: str, default="UncertainReg"
            Model identifier used in checkpoint filenames.
        autocast: bool, default=False
            Flag to enable autocasting of dtypes.
        autocast_dtype: torch.dtype, default=torch.bfloat16
            DataType to use when autocasting.
        max_grad_norm: float, optional
            Maximum gradient norm used for gradient clipping. Gradient clipping is disabled when this is `None`.
        verbose: int, optional
            Set verbosity level. 0 = no logs, 1 = standard progress, 2 = debugging.
        seed: int, optional
            Random seed.
        balance_tasks: bool, default=False
            Whether to automatically balance gradient contributions from tasks
        min_scale: float, default=1e-4
            Minimum predicted standard deviation.
        """
        super().__init__(device=device, num_task=num_task, model_name=model_name, autocast=autocast,
                         autocast_dtype=autocast_dtype, max_grad_norm=max_grad_norm, verbose=verbose,
                         seed=seed, balance_tasks=balance_tasks)

        if min_scale <= 0:
            raise ValueError("< min_scale > must be greater than 0.")

        self.min_scale = min_scale
        self.uncertainty_df = pl.DataFrame(schema={
            "Phase": pl.String,
            "Epoch": pl.Int64,
            "Batch": pl.Int64,
            "Mean Scale": pl.Float64
        })

    def _validate_output(self, output: dict[str, Tensor]) -> Tuple[Tensor, Tensor]:
        """
        Extract and validate predicted means and standard deviations.

        Parameters
        ----------
        output: dict[str, torch.Tensor]
            Model output containing `y_mean` and `y_scale`.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
        """
        if not isinstance(output, dict):
            raise TypeError("UncertainRegressionUnit forward() must return a dictionary.")

        required_keys = {"y_mean", "y_scale"}
        missing_keys = required_keys - output.keys()

        if missing_keys:
            raise KeyError(
                f"UncertainRegressionUnit model output is missing required key(s): {sorted(missing_keys)}."
            )

        y_mean, y_scale = output["y_mean"], output["y_scale"]

        if not isinstance(y_mean, Tensor):
            raise TypeError("< y_mean > must be a torch.Tensor.")

        if not isinstance(y_scale, Tensor):
            raise TypeError("< y_scale > must be a torch.Tensor.")

        expected_shape = (y_mean.shape[0], self.num_task)

        if y_mean.ndim != 2 or y_mean.shape[1] != self.num_task:
            raise ValueError(
                f"Expected y_mean with shape (batch_size, {self.num_task}), received {y_mean.shape}."
            )

        if y_scale.shape != expected_shape:
            raise ValueError(
                f"Expected y_scale with shape {expected_shape}, received {y_scale.shape}."
            )

        return y_mean, y_scale

    def fit_epoch(self, dataloader: Iterable[dict], full_metrics: bool, per_task: bool = False):
        """
        Train the model for one epoch.

        Parameters
        ----------
        dataloader: iterable
            Iterable yielding batches.
        full_metrics: bool
            Flag to calculate full sklearn-like suite of performance metrics.
        per_task: bool
            Whether to save per-task logs and metrics.

        Returns
        -------
        tuple
            Normalised epoch loss, epoch metrics, and per-batch gradient norms.
        """
        if self.optimizer is None:
            raise RuntimeError("An optimizer must be configured before training.")

        self.train()

        batch_losses: List[Dict[str, Any]] = []
        epoch_data = defaultdict(list) if full_metrics else None
        gradient_norms = []
        uncertainties = []

        for batch_index, batch_data in enumerate(dataloader, start=1):
            self.log(f"Iterating over batch: {batch_index}", level=2)
            self.optimizer.zero_grad()
            batch_data = self._batch_to_device(batch_data)

            with self._autocast_context():
                y_out = self(batch_data)

            y_mean, y_scale = self._validate_output(y_out)
            y_true = batch_data["y_true"]
            y_wgts = batch_data["y_wgts"]
            y_rel = batch_data["y_rel"]

            self.log(f"[TBatch {batch_index}] y_mean shape={y_mean.shape}, y_scale shape={y_scale.shape},"
                     f"y_true shape={y_true.shape}, y_wgts shape={y_wgts.shape}, y_rel shape={y_rel.shape}.", level=2)

            if y_mean.numel() == 0 or y_true.numel() == 0 or y_wgts.numel() == 0:
                self.log("Zero-size batch encountered.", level=1)
                continue

            batch_loss = self.loss(
                y_mean=y_mean.float(),
                y_scale=y_scale.float(),
                y_true=y_true.float(),
                y_wgts=y_wgts.float(),
                y_rel=y_rel,
                group=self._get_batch_group(batch_data),
            )

            total_loss, total_weight = batch_loss["Total"]

            if total_weight.item() <= 0:
                self.log(f"Training batch {batch_index} has no valid targets; skipping", level=1)
                continue

            if full_metrics:
                epoch_data["y_pred"].append(y_mean.detach().float().cpu())
                epoch_data["y_true"].append(y_true.detach().float().cpu())
                epoch_data["y_wgts"].append(y_wgts.detach().float().cpu())
                epoch_data["y_rel"].append(y_rel.detach().cpu())

            loss_value = total_loss / total_weight.clamp_min(torch.finfo(total_weight.dtype).eps)
            loss_value.backward()

            gradient_norm = self.grad_norm()
            gradient_norms.append(gradient_norm)

            uncertainties.append(y_scale.detach().float().mean().item())

            self.log(f"[TBatch {batch_index}] loss sum={total_loss.item():.5f}, "
                     f"weight sum={total_weight.item():.5f}, gradient norm={gradient_norm:.5f}.", level=2)

            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.parameters(),
                    max_norm=self.max_grad_norm,
                    error_if_nonfinite=True,
                )

            self.optimizer.step()

            batch_losses.append(self._detach_loss_summary(batch_loss))

        epoch_loss, epoch_metrics = self._summarise_epoch(batch_losses, epoch_data, per_task=per_task)

        return epoch_loss, epoch_metrics, gradient_norms, uncertainties

    def eval_epoch(self, dataloader: Iterable[dict], full_metrics: bool, per_task: bool = False):
        """
        Evaluate the model.

        Parameters
        ----------
        dataloader: iterable
            Iterable yielding batches.
        full_metrics: bool
            Flag to calculate full sklearn-like suite of performance metrics.
        per_task: bool
            Whether to save per-task logs and metrics.

        Returns
        -------
        tuple
            Normalised epoch loss and epoch metrics.
        """
        self.eval()

        batch_losses: List[Dict[str, Any]] = []
        epoch_data = defaultdict(list) if full_metrics else None
        uncertainties: List[float] = []

        with torch.no_grad():
            for batch_index, batch_data in enumerate(dataloader, start=1):
                batch_data = self._batch_to_device(batch_data)

                with self._autocast_context():
                    y_out = self(batch_data)

                y_mean, y_scale = self._validate_output(y_out)
                y_true = batch_data["y_true"]
                y_wgts = batch_data["y_wgts"]
                y_rel = batch_data["y_rel"]

                self.log(f"[EBatch {batch_index}] y_mean shape={y_mean.shape}, y_scale shape={y_scale.shape}, "
                         f"y_true shape={y_true.shape}, y_wgts shape={y_wgts.shape}, y_rel shape={y_rel.shape}.", level=2)

                if y_mean.numel() == 0 or y_true.numel() == 0 or y_wgts.numel() == 0:
                    self.log("Zero-size batch encountered.", level=1)
                    continue

                batch_loss = self.loss(
                    y_mean=y_mean.float(),
                    y_scale=y_scale.float(),
                    y_true=y_true.float(),
                    y_wgts=y_wgts.float(),
                    y_rel=y_rel,
                    group=self._get_batch_group(batch_data),
                )

                total_loss, total_weight = batch_loss["Total"]

                if total_weight.item() <= 0:
                    self.log(f"Evaluation batch {batch_index} has no valid targets; skipping", level=1)
                    continue

                if full_metrics:
                    epoch_data["y_pred"].append(y_mean.detach().float().cpu())
                    epoch_data["y_true"].append(y_true.detach().float().cpu())
                    epoch_data["y_wgts"].append(y_wgts.detach().float().cpu())
                    epoch_data["y_rel"].append(y_rel.detach().cpu())

                uncertainties.append(y_scale.detach().float().mean().item())

                self.log(f"[EBatch {batch_index}] loss sum={total_loss.item():.5f}, "
                         f"weight sum={total_weight.item():.5f}.", level=2)

                batch_losses.append(self._detach_loss_summary(batch_loss))

        epoch_loss, epoch_metrics = self._summarise_epoch(batch_losses, epoch_data, per_task=per_task)

        return epoch_loss, epoch_metrics, uncertainties

    def predict(self, dataloader: Iterable[dict]) -> npt.NDArray:
        """
        Generate predicted means for all batches in a dataloader.
        """
        y_mean, _ = self.predict_with_uncertainty(dataloader)
        return y_mean

    def predict_with_uncertainty(self, dataloader: Iterable[dict]) -> Tuple[npt.NDArray, npt.NDArray]:
        """
        Generate predicted means and standard deviations for all batches in a dataloader.

        Returns
        -------
        tuple
            Predicted means and standard deviations with shape `(n_samples, num_task)`.
        """
        self.eval()
        means = []
        scales = []

        with torch.no_grad():
            for batch_data in dataloader:
                batch_data = self._batch_to_device(batch_data)

                with self._autocast_context():
                    y_out = self(batch_data)

                y_mean, y_scale = self._validate_output(y_out)
                means.append(y_mean.to(dtype=torch.float32))
                scales.append(y_scale.to(dtype=torch.float32))

        if not means:
            raise ValueError("The dataloader produced no batches.")

        return (
            torch.cat(means, dim=0).detach().cpu().numpy(),
            torch.cat(scales, dim=0).detach().cpu().numpy(),
        )

    def loss(self, y_mean: Tensor, y_scale: Tensor, y_true: Tensor, y_wgts: Tensor, y_rel: Tensor,
             group: Iterable[Any] | None = None) -> LossSummary:
        """
        Calculate a masked and weighted censored loss.

        Parameters
        ----------
        y_mean: torch.Tensor
            Predicted means
        y_scale: torch.Tensor
            Predicted standard deviations
        y_true: torch.Tensor
            Target values, where missing observations are represented by NaN.
        y_wgts: torch.Tensor
            Per-observation loss weights.
        y_rel: torch.Tensor
            Per-target censoring relation encoding. `-1` denotes smaller than, `0` denotes exact, and `1` denotes
            greater than.
        group: iterable, optional
            Row-aligned group annotations. Each row may contain one or more tags.

        Returns
        -------
        dict
            `Total` and `Task` entries contain `(loss_sum, weight_sum)`. When group annotations are supplied,
            `Group` maps each tag to the same tuple structure.
        """
        if self.loss_fn is None:
            raise RuntimeError("Set a loss function before calculating loss.")

        if y_mean.ndim != 2 or y_mean.shape[1] != self.num_task:
            raise ValueError(
                f"Expected y_mean with shape (batch_size, {self.num_task}), received {y_mean.shape}."
            )

        if y_scale.shape != y_mean.shape:
            raise ValueError(
                f"Expected y_scale with shape {y_mean.shape}, received {y_scale.shape}."
            )

        if y_true.ndim != 2 or y_true.shape[1] != self.num_task:
            raise ValueError(
                f"Expected y_true with shape (batch_size, {self.num_task}), received {y_true.shape}."
            )

        if y_wgts.ndim != 2 or y_wgts.shape[1] != self.num_task:
            raise ValueError(
                f"Expected y_wgts with shape (batch_size, {self.num_task}), received {y_wgts.shape}."
            )

        if y_rel.ndim != 2 or y_rel.shape[1] != self.num_task:
            raise ValueError(
                f"Expected y_rel with shape (batch_size, {self.num_task}), received {y_rel.shape}."
            )

        if y_mean.shape[0] != y_true.shape[0] or y_mean.shape[0] != y_wgts.shape[0]:
            raise ValueError(
                f"Batch-size mismatch: y_mean={y_pred.shape}, y_true={y_true.shape}, y_wgts={y_wgts.shape}."
            )

        if y_rel.shape[0] != y_true.shape[0]:
            raise ValueError(
                f"Batch-size mismatch: y_rel={y_rel.shape}, y_true={y_true.shape}."
            )

        if y_rel.dtype != torch.long:
            raise TypeError("< y_rel > must have dtype torch.long.")

        if not y_wgts.is_floating_point():
            y_wgts = y_wgts.float()

        valid_target_mask = torch.isfinite(y_true)
        valid_relation_codes = torch.tensor([-1, 0, 1], device=y_rel.device, dtype=y_rel.dtype)

        if not torch.isin(y_rel[valid_target_mask], valid_relation_codes).all():
            raise ValueError("y_rel must use relation codes {-1, 0, 1} at finite targets.")

        if torch.any(~torch.isfinite(y_wgts[valid_target_mask])):
            raise ValueError("y_wgts must contain only finite values.")

        if torch.any(y_wgts[valid_target_mask] < 0):
            raise ValueError("y_wgts must be non-negative.")

        invalid_prediction_mask = valid_target_mask & ~torch.isfinite(y_mean)
        invalid_scale_mask = valid_target_mask & (~torch.isfinite(y_scale) | (y_scale <= 0))

        if torch.any(invalid_prediction_mask):
            invalid_count = invalid_prediction_mask.sum().item()
            raise FloatingPointError(
                f"< y_mean > contains {invalid_count} non-finite value(s) where y_true is finite"
            )

        if torch.any(invalid_scale_mask):
            invalid_count = invalid_scale_mask.sum().item()
            raise FloatingPointError(
                f"< y_scale > contains {invalid_count} invalid value(s) where y_true is finite"
            )

        safe_y_true = torch.nan_to_num(
            y_true,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        elementwise_loss = self.loss_fn(
            y_mean.float(),
            y_scale.float(),
            safe_y_true.float(),
            y_rel=y_rel
        )

        if elementwise_loss.shape != y_mean.shape:
            raise ValueError(
                f"Loss must return one value per prediction. Expected shape {y_mean.shape}, got {elementwise_loss.shape}."
            )

        if not torch.all(torch.isfinite(elementwise_loss[valid_target_mask])):
            invalid_loss_count = (~torch.isfinite(elementwise_loss[valid_target_mask])).sum().item()
            raise FloatingPointError(
                f"Loss produced {invalid_loss_count} non-finite element-wise loss value(s) where y_true is finite."
            )

        masked_weights = torch.where(
            valid_target_mask,
            y_wgts,
            torch.zeros_like(y_wgts, dtype=torch.float32)
        )
        weighted_loss = torch.where(
            valid_target_mask,
            elementwise_loss * masked_weights,
            torch.zeros_like(elementwise_loss),
        )

        task_loss = weighted_loss.sum(dim=0)
        task_weight = masked_weights.sum(dim=0)

        if self.balance_tasks:
            active_tasks = task_weight > 0

            if torch.any(active_tasks):
                task_mean_loss = task_loss[active_tasks] / task_weight[active_tasks].clamp_min(
                    torch.finfo(task_weight.dtype).eps
                )
                total_loss = task_mean_loss.sum()
                total_weight = active_tasks.sum().to(dtype=task_weight.dtype)
            else:
                total_loss = torch.zeros((), device=weighted_loss.device, dtype=weighted_loss.dtype)
                total_weight = torch.zeros((), device=masked_weights.device, dtype=masked_weights.dtype)

        else:
            total_loss = weighted_loss.sum()
            total_weight = masked_weights.sum()

        batch_loss: Dict[str, Any] = {
            "Total": (total_loss, total_weight),
            "Task": (task_loss, task_weight),
        }

        if group is None:
            return batch_loss

        group_tags = self._normalise_group_tags(group)
        if len(group_tags) != y_mean.shape[0]:
            return batch_loss

        unique_tags = set().union(*group_tags)
        if not unique_tags:
            return batch_loss

        group_losses = {}
        row_axes = (1,) * max(0, weighted_loss.ndim - 1)

        for tag in unique_tags:
            row_mask = torch.tensor(
                [tag in row_tags for row_tags in group_tags],
                device=y_mean.device,
                dtype=weighted_loss.dtype,
            ).view(y_mean.shape[0], *row_axes)

            group_weight = (masked_weights * row_mask).sum()
            if group_weight.item() > 0.0:
                group_losses[tag] = (
                    (weighted_loss * row_mask).sum(), group_weight,
                )

        if group_losses:
            batch_loss["Group"] = group_losses

        return batch_loss

    def fit(self, train_dataloader: Iterable[dict], n_epochs: int = 64, patience: int | None = 8,
            save_freq: int | None = 8, save_dir: Path | str | None = None, full_metrics: bool = False,
            per_task: bool = False, per_group: bool = False, eval_train: bool = False):
        """
        Train the model using training loss for early stopping.

        Parameters
        ----------
        train_dataloader: Iterable[dict]
            Training dataloader yielding batches in form of Dict[str, Tensor-like]
        n_epochs: int
            Number of training epochs
        patience: int
            If not None, number of epochs to train w/o improvement
        save_freq: int
            If not None, how often to save model checkpoints
        save_dir: Path | str | None
            If not None, directory for saving results and checkpoints
        full_metrics: bool
            Whether to calculate full sklearn-like suite of performance metrics.
        per_task: bool
            Whether to calculate per-task metrics
        per_group: bool
            Whether to calculate per-group metrics
        eval_train: bool
            Whether to re-evaluate train loss in eval() mode after an epoch finishes
        """
        if self.loss_fn is None or self.optimizer is None:
            raise ValueError("Set the loss function and optimizer before fitting the model.")

        if n_epochs <= 0:
            raise ValueError("n_epochs must be greater than 0.")

        if patience is not None and patience <= 0:
            raise ValueError("patience must be greater than 0.")

        if save_freq is not None and save_freq <= 0:
            raise ValueError("save_freq must be greater than 0.")

        best_checkpoint_path: Path | None = None
        latest_checkpoint_path: Path | None = None

        if save_dir is not None:
            save_dir = Path(save_dir).expanduser().resolve()
            save_dir.mkdir(parents=True, exist_ok=True)

            if any(save_dir.iterdir()):
                warnings.warn(
                    f"Directory is not empty: {save_dir}. Existing files may be overwritten.", UserWarning, stacklevel=2
                )

            latest_checkpoint_path = save_dir / f"{self.model_name}_latest_checkpoint.pth"

            if self.best_checkpoint_path is None:
                self.best_checkpoint_path = save_dir / f"{self.model_name}_best_checkpoint.pth"

            best_checkpoint_path = self.best_checkpoint_path
            logs_path = save_dir / f"{self_model_name}_metrics.parquet"

        if patience is not None and save_dir is None:
            raise ValueError("< save_dir > must be provided when early stopping is enabled")

        self.log(f"Starting training for up to {n_epochs} epoch(s).", level=1)

        if self.best_fit_loss is None:
            self.best_fit_loss = float("inf")

        start_epoch = self.epoch
        end_epoch = start_epoch + n_epochs
        current_patience = deepcopy(patience) if patience is not None else None
        logs_saved = False

        for epoch_number in range(start_epoch, end_epoch):
            self.log(f"Starting training epoch {epoch_number}/{end_epoch - 1}.", level=1)

            train_loss, train_metrics, train_grad_norms, train_scales = self.fit_epoch(
                dataloader=train_dataloader, full_metrics=full_metrics, per_task=per_task
            )
            _ = self._record_epoch_metrics(
                epoch_number=epoch_number,
                phase="optimization",
                loss=train_loss,
                metrics=train_metrics,
                per_task=per_task,
                per_group=per_group,
                kwargs={
                    "gradient_norms": train_grad_norms,
                    "scales": train_scales
                }
            )

            if eval_train:
                train_eval_loss, train_eval_metrics, train_eval_scales = self.eval_epoch(
                    dataloader=train_dataloader, full_metrics=full_metrics, per_task=per_task
                )

                _ = self._record_epoch_metrics(
                    epoch_number=epoch_number,
                    phase="training",
                    loss=train_eval_loss,
                    metrics=train_eval_metrics,
                    per_task=per_task,
                    per_group=per_group,
                    kwargs={"scales": train_eval_scales}
                )

            if not eval_train:
                current_loss = train_loss["Total"]
            else:
                current_loss = train_eval_loss["Total"]
            self._step_scheduler(current_loss)

            self.log(f"[Epoch {epoch_number}] optimization loss: {train_loss['Total']:.5f}", level=1)
            if eval_train:
                self.log(f"[Epoch {epoch_number}] train loss: {current_loss:.5f}", level=1)
            self.epoch = epoch_number + 1

            if current_loss < self.best_fit_loss:
                self.best_fit_loss = current_loss
                self.best_epoch = epoch_number

                if patience is not None:
                    current_patience = deepcopy(patience)

                self.log(f"[Epoch {epoch_number}] new best training loss: {self.best_fit_loss:.5f}.", level=1)

                if best_checkpoint_path is not None:
                    self.save(best_checkpoint_path)
                    self.log(f"Saved best full checkpoint to {best_checkpoint_path}.", level=1)

            elif patience is not None:
                current_patience -= 1
                self.log(f"[Epoch {epoch_number}] patience remaining: {current_patience}.", level=1)

                if current_patience == 0:
                    self.log(f"Early stopping at epoch {epoch_number} with minimum loss {self.best_fit_loss:.5f}.", level=1)

                    if latest_checkpoint_path is not None:
                        self.save(latest_checkpoint_path)
                        self.log(f"Saved latest full checkpoint to {latest_checkpoint_path}.", level=1)

                    if best_checkpoint_path is None:
                        raise RuntimeError(
                            "Early stopping requires a saved best checkpoint, but no best checkpoint path is available."
                        )

                    if not best_checkpoint_path.is_file():
                        raise FileNotFoundError(f"Best checkpoint does not exist: {best_checkpoint_path}")

                    if save_dir is not None:
                        write_pl(self.logs.with_columns(pl.lit(self.best_epoch).alias("best_epoch")), logs_path)
                        logs_saved = True

                    self.load(best_checkpoint_path)
                    self.log(f"Restored full best state from epoch {self.epoch}.", level=1)

                    break

            if save_freq is not None and save_dir is not None and epoch_number % save_freq == 0:
                checkpoint_path = save_dir / f"{self.model_name}_epoch_{epoch_number}_checkpoint.pth"
                self.save(checkpoint_path)

                self.log(f"Saved periodic full checkpoint to {checkpoint_path}.", level=1)

        if save_dir is not None and not logs_saved:
            write_pl(self.logs.with_columns(pl.lit(self.best_epoch).alias("best_epoch")), logs_path)

        self.log("Training completed.", level=1)

    def fit_eval(self, train_dataloader: Iterable[dict], eval_dataloader: Iterable[dict], n_epochs: int = 64,
                 patience: int | None = 8, save_freq: int | None = 8, save_dir: Path | str | None = None,
                 train_full_metrics: bool = False, eval_full_metrics: bool = True, per_task: bool = False,
                 per_group: bool = False, eval_train: bool = False):
        """
        Train and evaluate the model, using evaluation loss for early stopping.

        Parameters
        ----------
        train_dataloader: Iterable[dict]
            Training dataloader yielding batches in form of Dict[str, Tensor-like]
        eval_dataloader: Iterable[dict]
            Evaluation dataloader yielding batches in form of Dict[str, Tensor-like]
        n_epochs: int
            Number of training epochs
        patience: int
            If not None, number of epochs to train w/o improvement
        save_freq: int
            If not None, how often to save model checkpoints
        save_dir: Path | str | None
            If not None, directory for saving results and checkpoints
        train_full_metrics: bool
            Whether to calculate full sklearn-like suite of performance metrics for training data
        eval_full_metrics: bool
            Whether to calculate full sklearn-like suite of performance metrics for evaluation data
        per_task: bool
            Whether to calculate per-task metrics
        per_group: bool
            Whether to calculate per-group metrics
        eval_train: bool
            Whether to re-evaluate train loss in eval() mode after an epoch finishes
        """
        if self.loss_fn is None or self.optimizer is None:
            raise ValueError("Set the loss function and optimizer before fitting the model.")

        if n_epochs <= 0:
            raise ValueError("n_epochs must be greater than 0.")

        if patience is not None and patience <= 0:
            raise ValueError("patience must be greater than 0.")

        if save_freq is not None and save_freq <= 0:
            raise ValueError("save_freq must be greater than 0.")

        if patience is not None and save_dir is None:
            raise ValueError("< save_dir > must be provided when early stopping is enabled")

        best_checkpoint_path: Path | None = None
        latest_checkpoint_path: Path | None = None

        if save_dir is not None:
            save_dir = Path(save_dir).expanduser().resolve()
            save_dir.mkdir(parents=True, exist_ok=True)

            if any(save_dir.iterdir()):
                warnings.warn(
                    f"Directory is not empty: {save_dir}. Existing files may be overwritten.", UserWarning, stacklevel=2
                )

            latest_checkpoint_path = save_dir / f"{self.model_name}_latest_checkpoint.pth"

            if self.best_checkpoint_path is None:
                self.best_checkpoint_path = save_dir / f"{self.model_name}_best_checkpoint.pth"

            best_checkpoint_path = self.best_checkpoint_path
            logs_path = save_dir / f"{self.model_name}_logs.parquet"

        self.log(f"Starting training for up to {n_epochs} epoch(s).", level=1)

        if self.best_val_loss is None:
            self.best_val_loss = float("inf")

        start_epoch = self.epoch
        end_epoch = start_epoch + n_epochs
        current_patience = deepcopy(patience) if patience is not None else None
        logs_saved = False

        for epoch_number in range(start_epoch, end_epoch):
            self.log(f"Starting training and evaluation epoch {epoch_number}/{end_epoch - 1}.", level=1)

            train_loss, train_metrics, train_grad_norms, train_scales = self.fit_epoch(
                train_dataloader, full_metrics=train_full_metrics, per_task=per_task
            )
            _ = self._record_epoch_metrics(
                epoch_number=epoch_number,
                phase="optimization",
                loss=train_loss,
                metrics=train_metrics,
                per_task=per_task,
                per_group=per_group,
                kwargs={
                    "gradient_norms": train_grad_norms,
                    "scales": train_scales
                }
            )

            if eval_train:
                train_eval_loss, train_eval_metrics, train_eval_scales = self.eval_epoch(
                    dataloader=train_dataloader, full_metrics=eval_full_metrics, per_task=per_task
                )
                _ = self._record_epoch_metrics(
                    epoch_number=epoch_number,
                    phase="training",
                    loss=train_eval_loss,
                    metrics=train_eval_metrics,
                    per_task=per_task,
                    per_group=per_group,
                    kwargs={
                        "scales": train_eval_scales
                    }
                )

            eval_loss, eval_metrics, eval_scales = self.eval_epoch(
                eval_dataloader, full_metrics=eval_full_metrics, per_task=per_task
            )
            _ = self._record_epoch_metrics(
                epoch_number=epoch_number,
                phase="validation",
                loss=eval_loss,
                metrics=eval_metrics,
                per_task=per_task,
                per_group=per_group,
                kwargs={
                    "scales": eval_scales
                }
            )

            current_loss = eval_loss["Total"]
            self._step_scheduler(current_loss)

            self.log(f"[Epoch {epoch_number}] optimization loss: {train_loss['Total']:.5f}", level=1)
            if eval_train:
                self.log(f"[Epoch {epoch_number}] train loss: {train_eval_loss['Total']:.5f}", level=1)
            self.log(f"[Epoch {epoch_number}] evaluation loss: {current_loss:.5f}", level=1)
            self.epoch = epoch_number + 1

            if current_loss < self.best_val_loss:
                self.best_val_loss = current_loss
                self.best_epoch = epoch_number

                if patience is not None:
                    current_patience = deepcopy(patience)

                self.log(f"[Epoch {epoch_number}] new best evaluation loss: {self.best_val_loss:.5f}.", level=1)

                if best_checkpoint_path is not None:
                    self.save(best_checkpoint_path)
                    self.log(f"Saved best full checkpoint to {best_checkpoint_path}.", level=1)

            elif patience is not None:
                current_patience -= 1

                self.log(f"[Epoch {epoch_number}] patience remaining: {current_patience}.", level=1)

                if current_patience == 0:
                    self.log(f"Early stopping at epoch {epoch_number} with loss {self.best_val_loss:.5f}.", level=1)

                    if latest_checkpoint_path is not None:
                        self.save(latest_checkpoint_path)

                        self.log(f"Saved latest full checkpoint to {latest_checkpoint_path}.", level=1)

                    if best_checkpoint_path is None:
                        raise RuntimeError("No best-checkpoint path is available for restoration.")

                    if not best_checkpoint_path.is_file():
                        raise FileNotFoundError(f"Best checkpoint does not exist: {best_checkpoint_path}")

                    if save_dir is not None:
                        logs_path = save_dir / f"{self.model_name}_full_logs.parquet"
                        write_pl(self.logs, logs_path)

                    if save_dir is not None:
                        write_pl(self.logs.with_columns(pl.lit(self.best_epoch).alias("best_epoch")), logs_path)
                        logs_saved = True

                    self.load(best_checkpoint_path)
                    self.log(f"Restored full best state from epoch {self.epoch}.", level=1)

                    break

            if save_freq is not None and save_dir is not None and epoch_number % save_freq == 0:
                checkpoint_path = save_dir / f"{self.model_name}_epoch_{epoch_number}_checkpoint.pth"
                self.save(checkpoint_path)
                self.log(f"Saved periodic full checkpoint to {checkpoint_path}.", level=1)

        if save_dir is not None and not logs_saved:
            write_pl(self.logs.with_columns(pl.lit(self.best_epoch).alias("best_epoch")), logs_path)
        self.log("Training and evaluation completed.", level=1)

    def set_loss_function(self, loss_fn: nn.Module) -> None:
        """
        Register and validate an element-wise loss function.

        The loss function must expose `reduction == "none"`.
        Censored losses must accept `y_rel` in their `forward` method.
        Uncertainty losses must accept `y_scale` parameter.

        Parameters
        ----------
        loss_fn: torch.nn.Module
            Instantiated loss module returning one loss value per prediction.
        """
        if not isinstance(loss_fn, nn.Module):
            raise TypeError("< loss_fn > must be an instantiated torch.nn.Module.")

        if getattr(loss_fn, "reduction", None) != "none":
            raise ValueError("< loss_fn > must use reduction='none'.")

        if not callable(loss_fn):
            raise ValueError("< loss_fn > must be callable.")

        forward_parameters = inspect.signature(loss_fn.forward).parameters

        if "y_scale" not in forward_parameters:
            raise ValueError("UncertainRegressionUnit requires a loss function with a `y_scale` parameter.")

        self.loss_fn = loss_fn
        self.censored_loss = "y_rel" in forward_parameters

    def evaluate(self, dataloader: Iterable[dict], full_metrics: bool = False, per_task: bool = False,
                 per_group: bool = False):
        """
        Evaluate the model on new data.
        """
        if self.loss_fn is None or self.optimizer is None:
            raise ValueError("Set the loss function and optimizer before evaluating with the model.")

        eval_loss, eval_metrics, eval_scales = self.eval_epoch(
            dataloader, full_metrics=full_metrics, per_task=per_task
        )

        records = self._record_epoch_metrics(
            epoch_number=self.epoch,
            phase="evaluation",
            loss=eval_loss,
            metrics=eval_metrics,
            per_task=per_task,
            per_group=per_group,
            append=False,
            kwargs={"scales": eval_scales}
        )

        return pl.DataFrame(records, schema=self.logs.schema)
