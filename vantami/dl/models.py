import torch
import torch.nn.functional as F
from torch import Tensor, nn

from vantami.dl.modules import build_graph_layers, build_linear_layers
from vantami.dl.unit import RegressionUnit, UncertainRegressionUnit
from vantami.dl.mixin import _AssayFusion, _UncertainOutput, _GraphEncoder


class GNN(_GraphEncoder, RegressionUnit):
    """
    Configurable covalent and spatial graph neural network.
    """

    def __init__(self, device: str, node_input_size: int, lin_params: dict, num_task: int,
                 cov_gnn_params: dict | None = None, spatial_gnn_params: dict | None = None,
                 rbf_input_size: int | None = None, abf_input_size: int | None = None,
                 cov_use_rbf: bool = False, spatial_use_rbf: bool = True,
                 cov_use_abf: bool = False, spatial_use_abf: bool = True,
                 autocast: bool = False, autocast_dtype: torch.dtype = torch.bfloat16,
                 max_grad_norm: float = 1.0, verbose: int = 1, seed: int | None = 42,
                 model_name: str = "GNN", balance_tasks: bool = False) -> None:
        """
        Initialize the graph neural network.

        Parameters
        ----------
        device: str
            Device used for model execution.
        node_input_size: int
            Size of the atom feature representation.
        lin_params: dict
            Parameters passed to `build_linear_layers`.
        num_task: int
            Number of regression outputs.
        cov_gnn_params: dict, optional
            Parameters for the covalent graph route.
        spatial_gnn_params: dict, optional
            Parameters for the spatial graph route.
        rbf_input_size: int, optional
            Size of `atom_radial_basis`.
        abf_input_size: int, optional
            Size of `atom_angular_basis`.
        cov_use_rbf: bool, default=False
            Whether the covalent route includes radial basis features.
        spatial_use_rbf: bool, default=True
            Whether the spatial route includes radial basis features.
        cov_use_abf: bool, default=False
            Whether the covalent route includes angular basis features.
        spatial_use_abf: bool, default=True
            Whether the spatial route includes angular basis features.
        autocast: bool, default=False
            Whether to enable automatic mixed precision.
        autocast_dtype: torch.dtype, default=torch.bfloat16
            Data type used by automatic mixed precision.
        max_grad_norm: float, default=1.0
            Maximum gradient norm used during training.
        verbose: int, default=1
            Verbosity level.
        seed: int, optional
            Random seed.
        model_name: str, default="GNN"
            Model name.
        balance_tasks: bool, default=False
            Whether to balance task-specific gradient contributions.
        """
        super().__init__(
            device=device,
            num_task=num_task,
            model_name=model_name,
            autocast=autocast,
            autocast_dtype=autocast_dtype,
            max_grad_norm=max_grad_norm,
            verbose=verbose,
            seed=seed,
            balance_tasks=balance_tasks,
        )

        self.lin_params = dict(lin_params)
        self._init_graph_encoder(
            node_input_size=node_input_size,
            cov_gnn_params=cov_gnn_params,
            spatial_gnn_params=spatial_gnn_params,
            rbf_input_size=rbf_input_size,
            abf_input_size=abf_input_size,
            cov_use_rbf=cov_use_rbf,
            spatial_use_rbf=spatial_use_rbf,
            cov_use_abf=cov_use_abf,
            spatial_use_abf=spatial_use_abf,
        )

        self.lin_params["sizes"] = [self.gnn_out_size] + self.lin_params.get("sizes", [])
        self.lin_layers, self.lin_out_size = build_linear_layers(**self.lin_params)

        self.prediction_heads = nn.Linear(self.lin_out_size, self.num_task)
        self.to(self.device)

    def forward(self, batch_data: dict) -> dict[str, Tensor]:
        """
        Generate predictions for one graph batch.

        Parameters
        ----------
        batch_data: dict
            Mapping containing the graph batch under `graph`.

        Returns
        -------
        dict[str, torch.Tensor]
        """
        x = self._graph_embedding(batch_data)

        for layer in self.lin_layers:
            x = layer(x)

        return {
            "y_pred": self.prediction_heads(x)
        }


class AssayGNN(_AssayFusion, _GraphEncoder, RegressionUnit):
    """
    Configurable graph neural network with optional descriptor and assay embeddings.
    """

    def __init__(self, device: str, node_input_size: int, lin_params: dict, num_task: int,
                 cov_gnn_params: dict | None = None, spatial_gnn_params: dict | None = None,
                 rbf_input_size: int | None = None, abf_input_size: int | None = None,
                 cov_use_rbf: bool = False, spatial_use_rbf: bool = True,
                 cov_use_abf: bool = False, spatial_use_abf: bool = True,
                 descriptor_key: str | None = None, descriptor_input_size: int | None = None,
                 assay_key: str | None = None, assay_input_size: int | None = None,
                 fusion: str = "concat", fusion_size: int = 512, attention_heads: int = 8,
                 attention_dropout: float = 0.1, autocast: bool = False,
                 autocast_dtype: torch.dtype = torch.bfloat16, max_grad_norm: float = 1.0,
                 verbose: int = 1, seed: int | None = 42, model_name: str = "AssayGNN",
                 balance_tasks: bool = False) -> None:
        """
        Initialize the graph neural network with optional assay fusion.

        Parameters
        ----------
        device: str
            Device used for model execution.
        node_input_size: int
            Size of the atom feature representation.
        lin_params: dict
            Parameters passed to `build_linear_layers`.
        num_task: int
            Number of regression outputs.
        cov_gnn_params: dict, optional
            Parameters for the covalent graph route.
        spatial_gnn_params: dict, optional
            Parameters for the spatial graph route.
        rbf_input_size: int, optional
            Size of `atom_radial_basis`.
        abf_input_size: int, optional
            Size of `atom_angular_basis`.
        cov_use_rbf: bool, default=False
            Whether the covalent route includes radial basis features.
        spatial_use_rbf: bool, default=True
            Whether the spatial route includes radial basis features.
        cov_use_abf: bool, default=False
            Whether the covalent route includes angular basis features.
        spatial_use_abf: bool, default=True
            Whether the spatial route includes angular basis features.
        descriptor_key: str, optional
            Batch-data key containing molecular descriptors.
        descriptor_input_size: int, optional
            Size of molecular descriptor embeddings.
        assay_key: str, optional
            Batch-data key containing assay embeddings.
        assay_input_size: int, optional
            Size of assay embeddings.
        fusion: {"concat", "attention"}, default="concat"
            Embedding fusion strategy.
        fusion_size: int, default=512
            Shared embedding size before fusion.
        attention_heads: int, default=8
            Number of attention heads.
        attention_dropout: float, default=0.1
            Attention dropout probability.
        autocast: bool, default=False
            Whether to enable automatic mixed precision.
        autocast_dtype: torch.dtype, default=torch.bfloat16
            Data type used by automatic mixed precision.
        max_grad_norm: float, default=1.0
            Maximum gradient norm used during training.
        verbose: int, default=1
            Verbosity level.
        seed: int, optional
            Random seed.
        model_name: str, default="AssayGNN"
            Model name.
        balance_tasks: bool, default=False
            Whether to balance task-specific gradient contributions.
        """
        super().__init__(
            device=device,
            num_task=num_task,
            model_name=model_name,
            autocast=autocast,
            autocast_dtype=autocast_dtype,
            max_grad_norm=max_grad_norm,
            verbose=verbose,
            seed=seed,
            balance_tasks=balance_tasks,
        )

        self.lin_params = dict(lin_params)
        self._init_graph_encoder(
            node_input_size=node_input_size,
            cov_gnn_params=cov_gnn_params,
            spatial_gnn_params=spatial_gnn_params,
            rbf_input_size=rbf_input_size,
            abf_input_size=abf_input_size,
            cov_use_rbf=cov_use_rbf,
            spatial_use_rbf=spatial_use_rbf,
            cov_use_abf=cov_use_abf,
            spatial_use_abf=spatial_use_abf,
        )
        self._init_fusion(
            descriptor_key=descriptor_key,
            descriptor_input_size=descriptor_input_size,
            assay_key=assay_key,
            assay_input_size=assay_input_size,
            fusion=fusion,
            fusion_size=fusion_size,
            attention_heads=attention_heads,
            attention_dropout=attention_dropout,
            lin_params=lin_params,
        )
        self.to(self.device)

    def forward(self, batch_data: dict) -> dict[str, Tensor]:
        """
        Generate predictions for one graph and embedding batch.

        Parameters
        ----------
        batch_data: dict
            Mapping containing a graph batch and optional descriptor or assay
            embeddings.

        Returns
        -------
        dict[str, torch.Tensor]
        """
        graph_embedding = self._graph_embedding(batch_data)
        x = self._fuse_embeddings(graph_embedding, batch_data)

        for layer in self.lin_layers:
            x = layer(x)

        return {
            "y_pred": self.prediction_heads(x)
        }


class UncertainAssayGNN(_AssayFusion, _GraphEncoder, _UncertainOutput, UncertainRegressionUnit):
    """
    Configurable graph neural network with optional embeddings and predictive uncertainty.
    """

    uncertainty = True

    def __init__(self, device: str, node_input_size: int, lin_params: dict, num_task: int,
                 cov_gnn_params: dict | None = None, spatial_gnn_params: dict | None = None,
                 rbf_input_size: int | None = None, abf_input_size: int | None = None,
                 cov_use_rbf: bool = False, spatial_use_rbf: bool = True,
                 cov_use_abf: bool = False, spatial_use_abf: bool = True,
                 descriptor_key: str | None = None, descriptor_input_size: int | None = None,
                 assay_key: str | None = None, assay_input_size: int | None = None,
                 fusion: str = "concat", fusion_size: int = 512, attention_heads: int = 8,
                 attention_dropout: float = 0.1, autocast: bool = False,
                 autocast_dtype: torch.dtype = torch.bfloat16, max_grad_norm: float = 1.0,
                 verbose: int = 1, seed: int | None = 42, min_scale: float = 1e-2,
                 model_name: str = "UncertainAssayGNN", balance_tasks: bool = False) -> None:
        """
        Initialize the uncertain graph neural network with optional assay fusion.

        Parameters
        ----------
        device: str
            Device used for model execution.
        node_input_size: int
            Size of the atom feature representation.
        lin_params: dict
            Parameters passed to `build_linear_layers`.
        num_task: int
            Number of regression outputs.
        cov_gnn_params: dict, optional
            Parameters for the covalent graph route.
        spatial_gnn_params: dict, optional
            Parameters for the spatial graph route.
        rbf_input_size: int, optional
            Size of `atom_radial_basis`.
        abf_input_size: int, optional
            Size of `atom_angular_basis`.
        cov_use_rbf: bool, default=False
            Whether the covalent route includes radial basis features.
        spatial_use_rbf: bool, default=True
            Whether the spatial route includes radial basis features.
        cov_use_abf: bool, default=False
            Whether the covalent route includes angular basis features.
        spatial_use_abf: bool, default=True
            Whether the spatial route includes angular basis features.
        descriptor_key: str, optional
            Batch-data key containing molecular descriptors.
        descriptor_input_size: int, optional
            Size of molecular descriptor embeddings.
        assay_key: str, optional
            Batch-data key containing assay embeddings.
        assay_input_size: int, optional
            Size of assay embeddings.
        fusion: {"concat", "attention"}, default="concat"
            Embedding fusion strategy.
        fusion_size: int, default=512
            Shared embedding size before fusion.
        attention_heads: int, default=8
            Number of attention heads.
        attention_dropout: float, default=0.1
            Attention dropout probability.
        autocast: bool, default=False
            Whether to enable automatic mixed precision.
        autocast_dtype: torch.dtype, default=torch.bfloat16
            Data type used by automatic mixed precision.
        max_grad_norm: float, default=1.0
            Maximum gradient norm used during training.
        verbose: int, default=1
            Verbosity level.
        seed: int, optional
            Random seed.
        min_scale: float, default=1e-2
            Minimum predicted standard deviation.
        model_name: str, default="UncertainAssayGNN"
            Model name.
        balance_tasks: bool, default=False
            Whether to balance task-specific gradient contributions.
        """
        super().__init__(
            device=device,
            num_task=num_task,
            model_name=model_name,
            autocast=autocast,
            autocast_dtype=autocast_dtype,
            max_grad_norm=max_grad_norm,
            verbose=verbose,
            seed=seed,
            min_scale=min_scale,
            balance_tasks=balance_tasks,
        )

        self.lin_params = dict(lin_params)
        self._init_graph_encoder(
            node_input_size=node_input_size,
            cov_gnn_params=cov_gnn_params,
            spatial_gnn_params=spatial_gnn_params,
            rbf_input_size=rbf_input_size,
            abf_input_size=abf_input_size,
            cov_use_rbf=cov_use_rbf,
            spatial_use_rbf=spatial_use_rbf,
            cov_use_abf=cov_use_abf,
            spatial_use_abf=spatial_use_abf,
        )
        self._init_fusion(
            descriptor_key=descriptor_key,
            descriptor_input_size=descriptor_input_size,
            assay_key=assay_key,
            assay_input_size=assay_input_size,
            fusion=fusion,
            fusion_size=fusion_size,
            attention_heads=attention_heads,
            attention_dropout=attention_dropout,
            lin_params=lin_params,
        )
        self.to(self.device)

    def forward(self, batch_data: dict) -> dict[str, Tensor]:
        """
        Generate Gaussian predictive parameters for one graph and embedding batch.

        Parameters
        ----------
        batch_data: dict
            Mapping containing a graph batch and optional descriptor or assay
            embeddings.

        Returns
        -------
        dict[str, torch.Tensor]
        """
        graph_embedding = self._graph_embedding(batch_data)
        x = self._fuse_embeddings(graph_embedding, batch_data)

        for layer in self.lin_layers:
            x = layer(x)

        return self._uncertain_output(self.prediction_heads(x))
