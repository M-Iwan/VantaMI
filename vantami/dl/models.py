from copy import copy
from pathlib import Path
from typing import Dict, Tuple, Any, Iterable, List, Mapping

import torch
from torch import Tensor, nn
from torch_geometric.nn import global_mean_pool
import torch.nn.functional as F

from vantami.dl.unit import RegressionUnit, UncertainRegressionUnit
from vantami.dl.modules import build_graph_layers, build_linear_layers


LossSummary = Dict[str, Any]
LossValue = Tuple[Tensor, Tensor]


class SingleGNN(RegressionUnit):
    """
    Single channel covalent graph neural network.
    """

    def __init__(self, device: str, node_input_size: int, cov_gnn_params: dict, lin_params: dict, num_task: int,
                 autocast: bool = False, autocast_dtype: torch.dtype = torch.bfloat16, max_grad_norm: float = 1.0,
                 verbose: int = 1, seed: int | None = 42, model_name: str = "SingleGNN", balance_tasks: bool = False):

        """
        Initialize SingleGNN class

        Parameters
        ----------
        device: str
            Device to use. Default is cpu.
        node_input_size: int
            Node encoding size.
        cov_gnn_params: dict
            Dictionary of GNN parameters for covalent channel
        lin_params: dict
            Dictionary for build_linear_layers
        num_task: int, optional
            Number of regression outputs
        autocast: bool, default=False
            Flag to enable autocasting of dtypes
        autocast_dtype: torch.dtype, default=torch.bfloat16
            DataType to use when autocasting
        max_grad_norm: float
            Gradient clipping max norm in fit_epoch. Default is 1.0.
        verbose: int, optional
            Set verbosity level. 0 = no logs, 1 = standard progress, 2 = debugging
        model_name: str, optional
            Name of the model
        balance_tasks: bool, default=False
            Whether to automatically balance gradient contributions from tasks
        """

        super().__init__(device=device, num_task=num_task, model_name=model_name, autocast=autocast,
                         autocast_dtype=autocast_dtype, max_grad_norm=max_grad_norm, verbose=verbose,
                         seed=seed, balance_tasks=balance_tasks)

        self.node_input_size = node_input_size
        self.cov_input_size = cov_gnn_params["input_dim"]

        self.cov_gnn_params = cov_gnn_params
        self.lin_params = dict(lin_params)

        self.adaptation_layer = nn.Sequential(
            nn.Linear(self.node_input_size, self.cov_input_size),
            nn.SiLU()
        )

        self.cov_gnn_layer, self.cov_gnn_out_size = build_graph_layers(self.cov_gnn_params)

        self.lin_params["sizes"] = [self.cov_gnn_out_size] + self.lin_params["sizes"]
        self.lin_layers, self.lin_out_size = build_linear_layers(**self.lin_params)

        self.prediction_heads = nn.Linear(self.lin_out_size, self.num_task)
        self.to(self.device)

    def forward(self, batch_data: dict) -> dict[str, Tensor]:
        """
        Parameters
        ----------
        batch_data: dict

        Returns
        -------
        x_out: torch.Tensor
            Shape (batch, num_task).
        """
        graph_batch = copy(batch_data["graph"])

        graph_batch.x = self.adaptation_layer(graph_batch.x)

        for layer in self.cov_gnn_layer:
            residual = graph_batch.x
            x = layer(graph_batch)
            graph_batch.x = residual + x

        x = global_mean_pool(x=graph_batch.x, batch=graph_batch.batch)

        for layer in self.lin_layers:
            x = layer(x)

        return {
            "y_pred": self.prediction_heads(x)
        }


class DualGNN(RegressionUnit):
    """
    Dual channel covalent/spatial graph neural network.
    """

    def __init__(self, device: str, node_input_size: int, cov_gnn_params: dict, spatial_gnn_params: dict,
                 lin_params: dict, num_task: int, autocast: bool = False, autocast_dtype: torch.dtype = torch.bfloat16,
                 max_grad_norm: float = 1.0, verbose: int = 1, seed: int | None = 42, model_name: str = "DualGNN",
                 balance_tasks: bool = False):

        """
        Initialize DualGNN class

        Parameters
        ----------
        device: str
            Device to use. Default is cpu.
        node_input_size: int
            Node encoding size.
        cov_gnn_params: dict
            Dictionary of GNN parameters for covalent channel
        spatial_gnn_params: dict
            Dictionary of GNN parameters for spatial channel
        lin_params: dict
            Dictionary for build_linear_layers
        num_task: int, optional
            Number of regression outputs
        autocast: bool, default=False
            Flag to enable autocasting of dtypes
        autocast_dtype: torch.dtype, default=torch.bfloat16
            DataType to use when autocasting
        max_grad_norm: float
            Gradient clipping max norm in fit_epoch. Default is 1.0.
        verbose: int, optional
            Set verbosity level. 0 = no logs, 1 = standard progress, 2 = debugging
        model_name: str, optional
            Name of the model
        balance_tasks: bool, default=False
            Whether to automatically balance gradient contributions from tasks
        """

        super().__init__(device=device, num_task=num_task, model_name=model_name, autocast=autocast,
                         autocast_dtype=autocast_dtype, max_grad_norm=max_grad_norm, verbose=verbose,
                         seed=seed, balance_tasks=balance_tasks)

        self.node_input_size = node_input_size
        self.cov_input_size = cov_gnn_params["input_dim"]

        self.cov_gnn_params = cov_gnn_params
        self.spatial_gnn_params = spatial_gnn_params
        self.lin_params = dict(lin_params)

        self.adaptation_layer = nn.Sequential(
            nn.Linear(self.node_input_size, self.cov_input_size),
            nn.SiLU()
        )

        self.cov_gnn_layer, self.cov_gnn_out_size = build_graph_layers(self.cov_gnn_params)
        self.spatial_gnn_layer, self.spatial_gnn_out_size = build_graph_layers(self.spatial_gnn_params)
        self.gnn_out_size = self.spatial_gnn_out_size + self.cov_gnn_out_size

        self.lin_params["sizes"] = [self.gnn_out_size] + self.lin_params.get("sizes", [])
        self.lin_layers, self.lin_out_size = build_linear_layers(**self.lin_params)

        self.prediction_heads = nn.Linear(self.lin_out_size, self.num_task)
        self.to(self.device)

    def forward(self, batch_data: dict) -> dict[str, Tensor]:
        """
        Parameters
        ----------
        batch_data: dict

        Returns
        -------
        x_out: torch.Tensor
            Shape (batch, num_task).
        """
        graph_batch = batch_data["graph"]

        adapted_x = self.adaptation_layer(graph_batch.x)

        cov_graph = copy(graph_batch)
        spatial_graph = copy(graph_batch)

        cov_graph.x = adapted_x
        spatial_graph.x = adapted_x

        for layer in self.cov_gnn_layer:
            residual = cov_graph.x
            x = layer(cov_graph)
            cov_graph.x = x + residual

        for layer in self.spatial_gnn_layer:
            residual = spatial_graph.x
            x = layer(spatial_graph)
            spatial_graph.x = x + residual

        cov_pool = global_mean_pool(x=cov_graph.x, batch=cov_graph.batch)
        spatial_pool = global_mean_pool(x=spatial_graph.x, batch=spatial_graph.batch)

        x = torch.cat(tensors=(cov_pool, spatial_pool), dim=-1)

        for layer in self.lin_layers:
            x = layer(x)

        return {
            "y_pred": self.prediction_heads(x)
        }


class AngularGNN(RegressionUnit):
    """
    Dual channel covalent/spatial graph neural network with added Angle ACSF.
    """

    def __init__(self, device: str, node_input_size: int, abf_input_size: int, cov_gnn_params: dict,
                 spatial_gnn_params: dict, lin_params: dict, num_task: int, autocast: bool = False,
                 autocast_dtype: torch.dtype = torch.bfloat16, max_grad_norm: float = 1.0, verbose: int = 1,
                 seed: int | None = 42, model_name: str = "AngularGNN", balance_tasks: bool = False):

        """
        Initialize AngularGNN class

        Parameters
        ----------
        device: str
            Device to use. Default is cpu.
        node_input_size: int
            Node encoding size.
        cov_gnn_params: dict
            Dictionary of GNN parameters for covalent channel
        spatial_gnn_params: dict
            Dictionary of GNN parameters for spatial channel
        lin_params: dict
            Dictionary for build_linear_layers
        num_task: int, optional
            Number of regression outputs
        autocast: bool, default=False
            Flag to enable autocasting of dtypes
        autocast_dtype: torch.dtype, default=torch.bfloat16
            DataType to use when autocasting
        max_grad_norm: float
            Gradient clipping max norm in fit_epoch. Default is 1.0.
        verbose: int, optional
            Set verbosity level. 0 = no logs, 1 = standard progress, 2 = debugging
        model_name: str, optional
            Name of the model
        balance_tasks: bool, default=False
            Whether to automatically balance gradient contributions from tasks
        """

        super().__init__(device=device, num_task=num_task, model_name=model_name, autocast=autocast,
                         autocast_dtype=autocast_dtype, max_grad_norm=max_grad_norm, verbose=verbose,
                         seed=seed, balance_tasks=balance_tasks)

        self.node_input_size = node_input_size
        self.abf_input_size = abf_input_size
        self.spatial_node_input_size = self.node_input_size + self.abf_input_size
        self.cov_input_size = cov_gnn_params["input_dim"]
        self.spatial_input_size = spatial_gnn_params["input_dim"]

        self.cov_gnn_params = cov_gnn_params
        self.spatial_gnn_params = spatial_gnn_params
        self.lin_params = dict(lin_params)

        self.cov_adaptation_layer = nn.Sequential(
            nn.Linear(self.node_input_size, self.cov_input_size),
            nn.SiLU()
        )
        self.spatial_adaptation_layer = nn.Sequential(
            nn.Linear(self.spatial_node_input_size, self.spatial_input_size),
            nn.SiLU()
        )

        self.cov_gnn_layer, self.cov_gnn_out_size = build_graph_layers(self.cov_gnn_params)
        self.spatial_gnn_layer, self.spatial_gnn_out_size = build_graph_layers(self.spatial_gnn_params)
        self.gnn_out_size = self.spatial_gnn_out_size + self.cov_gnn_out_size

        self.lin_params["sizes"] = [self.gnn_out_size] + self.lin_params.get("sizes", [])
        self.lin_layers, self.lin_out_size = build_linear_layers(**self.lin_params)

        self.prediction_heads = nn.Linear(self.lin_out_size, self.num_task)
        self.to(self.device)

    def forward(self, batch_data: dict) -> dict[str, Tensor]:
        """
        Parameters
        ----------
        batch_data: dict

        Returns
        -------
        x_out: torch.Tensor
            Shape (batch, num_task).
        """
        graph_batch = batch_data["graph"]

        spatial_x = torch.cat(tensors=(graph_batch["x"], graph_batch["atom_angular_basis"]), dim=-1)

        cov_graph = copy(graph_batch)
        spatial_graph = copy(graph_batch)

        cov_graph.x = self.cov_adaptation_layer(graph_batch.x)
        spatial_graph.x = self.spatial_adaptation_layer(spatial_x)

        for layer in self.cov_gnn_layer:
            residual = cov_graph.x
            x = layer(cov_graph)
            cov_graph.x = x + residual

        for layer in self.spatial_gnn_layer:
            residual = spatial_graph.x
            x = layer(spatial_graph)
            spatial_graph.x = x + residual

        cov_pool = global_mean_pool(x=cov_graph.x, batch=cov_graph.batch)
        spatial_pool = global_mean_pool(x=spatial_graph.x, batch=spatial_graph.batch)

        x = torch.cat(tensors=(cov_pool, spatial_pool), dim=-1)

        for layer in self.lin_layers:
            x = layer(x)

        return {
            "y_pred": self.prediction_heads(x)
        }


class _AssayFusion:
    graph_state_prefixes: tuple[str, ...] = ()
    uncertainty = False

    @staticmethod
    def _init_projection(layer: nn.Linear) -> None:
        """
        Initialize a fusion projection linear layer.
        """
        nn.init.xavier_normal_(layer.weight)

        if layer.bias is not None:
            nn.init.normal_(layer.bias, mean=0.1, std=0.025)

    def _init_fusion(self, descriptor_key: str | None, descriptor_input_size: int | None,
                     assay_key: str | None, assay_input_size: int | None, fusion: str, fusion_size: int,
                     attention_heads: int, attention_dropout: float, lin_params: dict,
                     modality_hidden_size: int | None = None, modality_lin_params: dict | None = None):
        if fusion not in {"concat", "attention"}:
            raise ValueError("< fusion > must be 'concat' or 'attention'.")

        if fusion == "attention" and assay_key is None:
            raise ValueError("Attention fusion requires an assay embedding.")

        if descriptor_key is None and descriptor_input_size is not None:
            raise ValueError("< descriptor_input_size > requires < descriptor_key >.")

        if descriptor_key is not None and (descriptor_input_size is None or descriptor_input_size <= 0):
            raise ValueError("< descriptor_input_size > must be greater than 0 when a descriptor key is provided.")

        if assay_key is None and assay_input_size is not None:
            raise ValueError("< assay_input_size > requires < assay_key >.")

        if assay_key is not None and (assay_input_size is None or assay_input_size <= 0):
            raise ValueError("< assay_input_size > must be greater than 0 when an assay key is provided.")

        if fusion_size <= 0:
            raise ValueError("< fusion_size > must be greater than 0.")

        if modality_hidden_size is None:
            modality_hidden_size = fusion_size

        if modality_hidden_size <= 0:
            raise ValueError("< modality_hidden_size > must be greater than 0.")

        if fusion == "attention" and fusion_size % attention_heads != 0:
            raise ValueError("fusion_size must be divisible by attention_heads.")

        self.descriptor_key = descriptor_key
        self.descriptor_input_size = descriptor_input_size

        self.assay_key = assay_key
        self.assay_input_size = assay_input_size

        self.fusion = fusion
        self.fusion_size = fusion_size
        self.modality_hidden_size = modality_hidden_size

        self.modality_lin_params = {
            "batch_norm": True,
            "activation": "silu",
            "dropout": 0.1,
            **(modality_lin_params or {})
        }

        self.graph_layers, self.graph_out_size = build_linear_layers(
            sizes=[self.gnn_out_size, self.modality_hidden_size],
            **self.modality_lin_params
        )
        self.graph_projection = nn.Linear(self.graph_out_size, self.fusion_size)
        self._init_projection(self.graph_projection)

        if self.descriptor_key is not None:
            self.descriptor_layers, self.descriptor_out_size = build_linear_layers(
                sizes=[self.descriptor_input_size, self.modality_hidden_size],
                **self.modality_lin_params
            )
            self.descriptor_projection = nn.Linear(self.descriptor_out_size, self.fusion_size)
            self._init_projection(self.descriptor_projection)

        if self.assay_key is not None:
            self.assay_layers, self.assay_out_size = build_linear_layers(
                sizes=[self.assay_input_size, self.modality_hidden_size],
                **self.modality_lin_params
            )
            self.assay_projection = nn.Linear(self.assay_out_size, self.fusion_size)
            self._init_projection(self.assay_projection)

        if self.fusion == "attention":
            self.attention_layer = nn.MultiheadAttention(
                embed_dim=self.fusion_size,
                num_heads=attention_heads,
                dropout=attention_dropout,
                batch_first=True,
            )
            self.attention_norm = nn.LayerNorm(self.fusion_size)
            head_input_size = self.fusion_size
        else:
            head_input_size = self.fusion_size

            if self.descriptor_key is not None:
                head_input_size += self.fusion_size
            if self.assay_key is not None:
                head_input_size += self.fusion_size

        head_params = dict(lin_params)
        head_params["sizes"] = [head_input_size] + head_params.get("sizes", [])
        self.lin_layers, self.lin_out_size = build_linear_layers(**head_params)

        output_size = 2 * self.num_task if self.uncertainty else self.num_task
        self.prediction_heads = nn.Linear(self.lin_out_size, output_size)
        self._init_projection(self.prediction_heads)

    def _fuse_embeddings(self, graph_embedding: Tensor, batch_data: dict) -> Tensor:
        graph_embedding = self.graph_layers(graph_embedding)
        embeddings = [self.graph_projection(graph_embedding)]

        if self.descriptor_key is not None:
            descriptor_embedding = batch_data[self.descriptor_key]
            descriptor_embedding = self.descriptor_layers(descriptor_embedding)
            embeddings.append(self.descriptor_projection(descriptor_embedding))

        if self.assay_key is not None:
            assay_embedding = batch_data[self.assay_key]
            assay_embedding = self.assay_layers(assay_embedding)
            assay_embedding = self.assay_projection(assay_embedding)

        if self.fusion == "concat":
            if self.assay_key is not None:
                embeddings.append(assay_embedding)
            return torch.cat(embeddings, dim=-1)

        descriptor_tokens = torch.stack(embeddings, dim=1)
        assay_query = assay_embedding.unsqueeze(1)
        attended_embedding, _ = self.attention_layer(
            query=assay_query,
            key=descriptor_tokens,
            value=descriptor_tokens,
            need_weights=False,
        )

        return self.attention_norm(attended_embedding.squeeze(1) + assay_embedding)


class _UncertainOutput:
    """
    Mixin for models with a Gaussian predictive mean and standard-deviation head.
    """

    def _uncertain_output(self, x: Tensor) -> dict[str, Tensor]:
        """
        Apply the uncertainty prediction head and return predictive parameters.

        Parameters
        ----------
        x: torch.Tensor
            Final model representation with shape `(batch_size, head_input_size)`.

        Returns
        -------
        dict[str, torch.Tensor]
            Contains predictive means and strictly positive standard deviations, each with shape `(batch_size, num_task)`.
        """

        if x.ndim != 2 or x.shape[1] != 2 * self.num_task:
            raise ValueError(
                f"Prediction head must return (batch_size, {2 * self.num_task}), received {x.shape}."
            )

        y_mean, raw_scale = x.chunk(chunks=2, dim=1)
        y_scale = F.softplus(raw_scale) + self.min_scale

        return {
            "y_mean": y_mean,
            "y_scale": y_scale,
        }



class SingleAssayGNN(_AssayFusion, SingleGNN):
    """
    Covalent graph neural network with optional descriptor and assay embeddings.
    """

    graph_state_prefixes = ("adaptation_layer.", "cov_gnn_layer.")

    def __init__(self, device: str, node_input_size: int, cov_gnn_params: dict, lin_params: dict, num_task: int,
                 descriptor_key: str | None = None, descriptor_input_size: int | None = None,
                 assay_key: str | None = None, assay_input_size: int | None = None, fusion: str = "concat",
                 fusion_size: int = 512, attention_heads: int = 8, attention_dropout: float = 0.1,
                 autocast: bool = False, autocast_dtype: torch.dtype = torch.bfloat16,
                 max_grad_norm: float = 1.0, verbose: int = 1, seed: int | None = 42,
                 model_name: str = "SingleAssayGNN", balance_tasks: bool = False) -> None:
        super().__init__(device=device, node_input_size=node_input_size, cov_gnn_params=cov_gnn_params,
                         lin_params=lin_params, num_task=num_task, autocast=autocast,
                         autocast_dtype=autocast_dtype, max_grad_norm=max_grad_norm, verbose=verbose,
                         seed=seed, model_name=model_name, balance_tasks=balance_tasks)

        self.gnn_out_size = self.cov_gnn_out_size
        self._init_fusion(descriptor_key=descriptor_key, descriptor_input_size=descriptor_input_size,
                          assay_key=assay_key, assay_input_size=assay_input_size, fusion=fusion,
                          fusion_size=fusion_size, attention_heads=attention_heads,
                          attention_dropout=attention_dropout, lin_params=lin_params)
        self.to(self.device)

    def forward(self, batch_data: dict) -> dict[str, Tensor]:
        """
        Generate predictions for one batch.

        Parameters
        ----------
        batch_data: dict
            Mapping containing a graph and optional descriptor or assay embeddings.

        Returns
        -------
        torch.Tensor
            Model predictions.
        """
        graph_batch = copy(batch_data["graph"])
        graph_batch.x = self.adaptation_layer(graph_batch.x)

        for layer in self.cov_gnn_layer:
            residual = graph_batch.x
            graph_batch.x = residual + layer(graph_batch)

        graph_embedding = global_mean_pool(x=graph_batch.x, batch=graph_batch.batch)
        x = self._fuse_embeddings(graph_embedding, batch_data)

        for layer in self.lin_layers:
            x = layer(x)

        return {
            "y_pred": self.prediction_heads(x)
        }


class UncertainSingleAssayGNN(_AssayFusion, _UncertainOutput, UncertainRegressionUnit):
    """
    Covalent graph neural network with optional embeddings and predictive uncertainty.
    """

    graph_state_prefixes = ("adaptation_layer.", "cov_gnn_layer.")
    uncertainty = True

    def __init__(self, device: str, node_input_size: int, cov_gnn_params: dict, lin_params: dict, num_task: int,
                 descriptor_key: str | None = None, descriptor_input_size: int | None = None,
                 assay_key: str | None = None, assay_input_size: int | None = None, fusion: str = "concat",
                 fusion_size: int = 512, attention_heads: int = 8, attention_dropout: float = 0.1,
                 autocast: bool = False, autocast_dtype: torch.dtype = torch.bfloat16,
                 max_grad_norm: float = 1.0, verbose: int = 1, seed: int | None = 42,
                 min_scale: float = 1e-4, model_name: str = "UncertainSingleAssayGNN",
                 balance_tasks: bool = False) -> None:
        super().__init__(device=device, num_task=num_task, model_name=model_name, autocast=autocast,
                         autocast_dtype=autocast_dtype, max_grad_norm=max_grad_norm, verbose=verbose,
                         seed=seed, min_scale=min_scale, balance_tasks=balance_tasks)

        self.node_input_size = node_input_size
        self.cov_input_size = cov_gnn_params["input_dim"]
        self.cov_gnn_params = cov_gnn_params

        self.lin_params = dict(lin_params)
        self.adaptation_layer = nn.Sequential(nn.Linear(self.node_input_size, self.cov_input_size), nn.SiLU())

        self.cov_gnn_layer, self.cov_gnn_out_size = build_graph_layers(self.cov_gnn_params)
        self.gnn_out_size = self.cov_gnn_out_size

        self._init_fusion(descriptor_key=descriptor_key, descriptor_input_size=descriptor_input_size,
                          assay_key=assay_key, assay_input_size=assay_input_size, fusion=fusion,
                          fusion_size=fusion_size, attention_heads=attention_heads,
                          attention_dropout=attention_dropout, lin_params=lin_params)
        self.to(self.device)

    def forward(self, batch_data: dict) -> dict[str, Tensor]:
        graph_batch = copy(batch_data["graph"])
        graph_batch.x = self.adaptation_layer(graph_batch.x)

        for layer in self.cov_gnn_layer:
            residual = graph_batch.x
            graph_batch.x = residual + layer(graph_batch)

        graph_embedding = global_mean_pool(x=graph_batch.x, batch=graph_batch.batch)
        x = self._fuse_embeddings(graph_embedding, batch_data)

        for layer in self.lin_layers:
            x = layer(x)

        x = self.prediction_heads(x)
        return self._uncertain_output(x)


class DualAssayGNN(_AssayFusion, DualGNN):
    """
    Covalent and spatial graph neural network with optional descriptor and assay embeddings.
    """

    graph_state_prefixes = ("adaptation_layer.", "cov_gnn_layer.", "spatial_gnn_layer.")

    def __init__(self, device: str, node_input_size: int, cov_gnn_params: dict, spatial_gnn_params: dict,
                 lin_params: dict, num_task: int, descriptor_key: str | None = None,
                 descriptor_input_size: int | None = None, assay_key: str | None = None,
                 assay_input_size: int | None = None, fusion: str = "concat", fusion_size: int = 512,
                 attention_heads: int = 8, attention_dropout: float = 0.1, autocast: bool = False,
                 autocast_dtype: torch.dtype = torch.bfloat16, max_grad_norm: float = 1.0, verbose: int = 1,
                 seed: int | None = 42, model_name: str = "DualAssayGNN", balance_tasks: bool = False) -> None:
        super().__init__(device=device, node_input_size=node_input_size, cov_gnn_params=cov_gnn_params,
                         spatial_gnn_params=spatial_gnn_params, lin_params=lin_params, num_task=num_task,
                         autocast=autocast, autocast_dtype=autocast_dtype, max_grad_norm=max_grad_norm,
                         verbose=verbose, seed=seed, model_name=model_name, balance_tasks=balance_tasks)

        self._init_fusion(descriptor_key=descriptor_key, descriptor_input_size=descriptor_input_size,
                          assay_key=assay_key, assay_input_size=assay_input_size, fusion=fusion,
                          fusion_size=fusion_size, attention_heads=attention_heads,
                          attention_dropout=attention_dropout, lin_params=lin_params)
        self.to(self.device)

    def forward(self, batch_data: dict) -> dict[str, Tensor]:
        graph_batch = batch_data["graph"]
        adapted_x = self.adaptation_layer(graph_batch.x)

        cov_graph = copy(graph_batch)
        spatial_graph = copy(graph_batch)

        cov_graph.x = adapted_x
        spatial_graph.x = adapted_x

        for layer in self.cov_gnn_layer:
            residual = cov_graph.x
            cov_graph.x = residual + layer(cov_graph)

        for layer in self.spatial_gnn_layer:
            residual = spatial_graph.x
            spatial_graph.x = residual + layer(spatial_graph)

        graph_embedding = torch.cat((global_mean_pool(cov_graph.x, cov_graph.batch),
                                     global_mean_pool(spatial_graph.x, spatial_graph.batch)), dim=-1)
        x = self._fuse_embeddings(graph_embedding, batch_data)

        for layer in self.lin_layers:
            x = layer(x)

        return {
            "y_pred": self.prediction_heads(x)
        }


class UncertainDualAssayGNN(_AssayFusion, _UncertainOutput, UncertainRegressionUnit):
    """
    Covalent and spatial graph neural network with optional embeddings and predictive uncertainty.
    """

    graph_state_prefixes = ("adaptation_layer.", "cov_gnn_layer.", "spatial_gnn_layer.")
    uncertainty = True

    def __init__(self, device: str, node_input_size: int, cov_gnn_params: dict, spatial_gnn_params: dict,
                 lin_params: dict, num_task: int, descriptor_key: str | None = None,
                 descriptor_input_size: int | None = None, assay_key: str | None = None,
                 assay_input_size: int | None = None, fusion: str = "concat", fusion_size: int = 512,
                 attention_heads: int = 8, attention_dropout: float = 0.1, autocast: bool = False,
                 autocast_dtype: torch.dtype = torch.bfloat16, max_grad_norm: float = 1.0, verbose: int = 1,
                 seed: int | None = 42, min_scale: float = 1e-4,
                 model_name: str = "UncertainDualAssayGNN", balance_tasks: bool = False) -> None:
        super().__init__(device=device, num_task=num_task, model_name=model_name, autocast=autocast,
                         autocast_dtype=autocast_dtype, max_grad_norm=max_grad_norm, verbose=verbose,
                         seed=seed, min_scale=min_scale, balance_tasks=balance_tasks)

        self.node_input_size = node_input_size
        self.cov_input_size = cov_gnn_params["input_dim"]

        self.cov_gnn_params = cov_gnn_params
        self.spatial_gnn_params = spatial_gnn_params

        self.lin_params = dict(lin_params)
        self.adaptation_layer = nn.Sequential(nn.Linear(self.node_input_size, self.cov_input_size), nn.SiLU())

        self.cov_gnn_layer, self.cov_gnn_out_size = build_graph_layers(self.cov_gnn_params)
        self.spatial_gnn_layer, self.spatial_gnn_out_size = build_graph_layers(self.spatial_gnn_params)

        self.gnn_out_size = self.cov_gnn_out_size + self.spatial_gnn_out_size

        self._init_fusion(descriptor_key=descriptor_key, descriptor_input_size=descriptor_input_size,
                          assay_key=assay_key, assay_input_size=assay_input_size, fusion=fusion,
                          fusion_size=fusion_size, attention_heads=attention_heads,
                          attention_dropout=attention_dropout, lin_params=lin_params)
        self.to(self.device)

    def forward(self, batch_data: dict) -> dict[str, Tensor]:
        graph_batch = batch_data["graph"]
        adapted_x = self.adaptation_layer(graph_batch.x)

        cov_graph = copy(graph_batch)
        spatial_graph = copy(graph_batch)

        cov_graph.x = adapted_x
        spatial_graph.x = adapted_x

        for layer in self.cov_gnn_layer:
            residual = cov_graph.x
            cov_graph.x = residual + layer(cov_graph)

        for layer in self.spatial_gnn_layer:
            residual = spatial_graph.x
            spatial_graph.x = residual + layer(spatial_graph)

        graph_embedding = torch.cat((global_mean_pool(cov_graph.x, cov_graph.batch),
                                     global_mean_pool(spatial_graph.x, spatial_graph.batch)), dim=-1)
        x = self._fuse_embeddings(graph_embedding, batch_data)

        for layer in self.lin_layers:
            x = layer(x)

        x = self.prediction_heads(x)
        return self._uncertain_output(x)


class AngularAssayGNN(_AssayFusion, AngularGNN):
    """
    Angular covalent and spatial graph neural network with optional descriptor and assay embeddings.
    """

    graph_state_prefixes = ("cov_adaptation_layer.", "spatial_adaptation_layer.", "cov_gnn_layer.",
                            "spatial_gnn_layer.")

    def __init__(self, device: str, node_input_size: int, abf_input_size: int, cov_gnn_params: dict,
                 spatial_gnn_params: dict, lin_params: dict, num_task: int, descriptor_key: str | None = None,
                 descriptor_input_size: int | None = None, assay_key: str | None = None,
                 assay_input_size: int | None = None, fusion: str = "concat", fusion_size: int = 512,
                 attention_heads: int = 8, attention_dropout: float = 0.1, autocast: bool = False,
                 autocast_dtype: torch.dtype = torch.bfloat16, max_grad_norm: float = 1.0, verbose: int = 1,
                 seed: int | None = 42, model_name: str = "AngularAssayGNN", balance_tasks: bool = False) -> None:
        super().__init__(device=device, node_input_size=node_input_size, abf_input_size=abf_input_size,
                         cov_gnn_params=cov_gnn_params, spatial_gnn_params=spatial_gnn_params,
                         lin_params=lin_params, num_task=num_task, autocast=autocast,
                         autocast_dtype=autocast_dtype, max_grad_norm=max_grad_norm, verbose=verbose,
                         seed=seed, model_name=model_name, balance_tasks=balance_tasks)

        self._init_fusion(descriptor_key=descriptor_key, descriptor_input_size=descriptor_input_size,
                          assay_key=assay_key, assay_input_size=assay_input_size, fusion=fusion,
                          fusion_size=fusion_size, attention_heads=attention_heads,
                          attention_dropout=attention_dropout, lin_params=lin_params)
        self.to(self.device)

    def forward(self, batch_data: dict) -> dict[str, Tensor]:
        graph_batch = batch_data["graph"]
        spatial_x = torch.cat((graph_batch.x, graph_batch.atom_angular_basis), dim=-1)

        cov_graph = copy(graph_batch)
        spatial_graph = copy(graph_batch)

        cov_graph.x = self.cov_adaptation_layer(graph_batch.x)
        spatial_graph.x = self.spatial_adaptation_layer(spatial_x)

        for layer in self.cov_gnn_layer:
            residual = cov_graph.x
            cov_graph.x = residual + layer(cov_graph)

        for layer in self.spatial_gnn_layer:
            residual = spatial_graph.x
            spatial_graph.x = residual + layer(spatial_graph)

        graph_embedding = torch.cat((global_mean_pool(cov_graph.x, cov_graph.batch),
                                     global_mean_pool(spatial_graph.x, spatial_graph.batch)), dim=-1)
        x = self._fuse_embeddings(graph_embedding, batch_data)

        for layer in self.lin_layers:
            x = layer(x)

        return {
            "y_pred": self.prediction_heads(x)
        }


class UncertainAngularAssayGNN(_AssayFusion, _UncertainOutput, UncertainRegressionUnit):
    """
    Angular covalent and spatial graph neural network with optional embeddings and predictive uncertainty.
    """

    graph_state_prefixes = ("cov_adaptation_layer.", "spatial_adaptation_layer.", "cov_gnn_layer.",
                            "spatial_gnn_layer.")
    uncertainty = True

    def __init__(self, device: str, node_input_size: int, abf_input_size: int, cov_gnn_params: dict,
                 spatial_gnn_params: dict, lin_params: dict, num_task: int, descriptor_key: str | None = None,
                 descriptor_input_size: int | None = None, assay_key: str | None = None,
                 assay_input_size: int | None = None, fusion: str = "concat", fusion_size: int = 512,
                 attention_heads: int = 8, attention_dropout: float = 0.1, autocast: bool = False,
                 autocast_dtype: torch.dtype = torch.bfloat16, max_grad_norm: float = 1.0, verbose: int = 1,
                 seed: int | None = 42, min_scale: float = 1e-4,
                 model_name: str = "UncertainAngularAssayGNN", balance_tasks: bool = False) -> None:
        super().__init__(device=device, num_task=num_task, model_name=model_name, autocast=autocast,
                         autocast_dtype=autocast_dtype, max_grad_norm=max_grad_norm, verbose=verbose,
                         seed=seed, min_scale=min_scale, balance_tasks=balance_tasks)

        self.node_input_size = node_input_size
        self.abf_input_size = abf_input_size
        self.spatial_node_input_size = self.node_input_size + self.abf_input_size

        self.cov_input_size = cov_gnn_params["input_dim"]
        self.spatial_input_size = spatial_gnn_params["input_dim"]

        self.cov_gnn_params = cov_gnn_params
        self.spatial_gnn_params = spatial_gnn_params

        self.lin_params = dict(lin_params)

        self.cov_adaptation_layer = nn.Sequential(nn.Linear(self.node_input_size, self.cov_input_size), nn.SiLU())
        self.spatial_adaptation_layer = nn.Sequential(
            nn.Linear(self.spatial_node_input_size, self.spatial_input_size), nn.SiLU()
        )

        self.cov_gnn_layer, self.cov_gnn_out_size = build_graph_layers(self.cov_gnn_params)
        self.spatial_gnn_layer, self.spatial_gnn_out_size = build_graph_layers(self.spatial_gnn_params)

        self.gnn_out_size = self.cov_gnn_out_size + self.spatial_gnn_out_size

        self._init_fusion(descriptor_key=descriptor_key, descriptor_input_size=descriptor_input_size,
                          assay_key=assay_key, assay_input_size=assay_input_size, fusion=fusion,
                          fusion_size=fusion_size, attention_heads=attention_heads,
                          attention_dropout=attention_dropout, lin_params=lin_params)

        self.to(self.device)

    def forward(self, batch_data: dict) -> dict[str, Tensor]:
        graph_batch = batch_data["graph"]
        spatial_x = torch.cat((graph_batch.x, graph_batch.atom_angular_basis), dim=-1)

        cov_graph = copy(graph_batch)
        spatial_graph = copy(graph_batch)

        cov_graph.x = self.cov_adaptation_layer(graph_batch.x)
        spatial_graph.x = self.spatial_adaptation_layer(spatial_x)

        for layer in self.cov_gnn_layer:
            residual = cov_graph.x
            cov_graph.x = residual + layer(cov_graph)

        for layer in self.spatial_gnn_layer:
            residual = spatial_graph.x
            spatial_graph.x = residual + layer(spatial_graph)

        graph_embedding = torch.cat((global_mean_pool(cov_graph.x, cov_graph.batch),
                                     global_mean_pool(spatial_graph.x, spatial_graph.batch)), dim=-1)
        x = self._fuse_embeddings(graph_embedding, batch_data)

        for layer in self.lin_layers:
            x = layer(x)

        x = self.prediction_heads(x)
        return self._uncertain_output(x)
