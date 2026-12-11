from copy import copy

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool

from vantami.dl.modules import build_linear_layers, build_graph_layers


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

    def _init_fusion(self, descriptor_key: str | None, descriptor_input_size: int | None, assay_key: str | None,
                     assay_input_size: int | None, fusion: str, fusion_size: int, attention_heads: int,
                     attention_dropout: float, lin_params: dict, modality_hidden_size: int | None = None,
                     modality_lin_params: dict | None = None):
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


class _GraphEncoder:
    """
    Mixin implementing configurable covalent and spatial graph routes.
    """

    graph_state_prefixes: tuple[str, ...] = ()

    def _init_graph_encoder(self, node_input_size: int, cov_gnn_params: dict | None, spatial_gnn_params: dict | None,
                            rbf_input_size: int | None, abf_input_size: int | None, cov_use_rbf: bool,
                            spatial_use_rbf: bool, cov_use_abf: bool, spatial_use_abf: bool):

        if cov_gnn_params is None and spatial_gnn_params is None:
            raise ValueError("At least one of < cov_gnn_params > or < spatial_gnn_params > must be provided.")

        if rbf_input_size is not None and rbf_input_size <= 0:
            raise ValueError("< rbf_input_size > must be greater than 0 when provided.")

        if abf_input_size is not None and abf_input_size <= 0:
            raise ValueError("< abf_input_size > must be greater than 0 when provided.")

        self.node_input_size = node_input_size
        self.rbf_input_size = rbf_input_size
        self.abf_input_size = abf_input_size

        self.cov_use_rbf = cov_use_rbf
        self.spatial_use_rbf = spatial_use_rbf
        self.cov_use_abf = cov_use_abf
        self.spatial_use_abf = spatial_use_abf

        self.cov_gnn_params = cov_gnn_params
        self.spatial_gnn_params = spatial_gnn_params
        self.graph_state_prefixes = ()

        if self.cov_gnn_params is not None:
            self.cov_input_size = self.node_input_size

            if self.cov_use_rbf and self.rbf_input_size is not None:
                self.cov_input_size += self.rbf_input_size

            if self.cov_use_abf and self.abf_input_size is not None:
                self.cov_input_size += self.abf_input_size

            self.cov_adaptation_layer = nn.Sequential(
                nn.Linear(self.cov_input_size, self.cov_gnn_params["input_dim"]),
                nn.SiLU()
            )
            self.cov_gnn_layer, self.cov_gnn_out_size = build_graph_layers(self.cov_gnn_params)
            self.graph_state_prefixes += ("cov_adaptation_layer.", "cov_gnn_layer.")

        if self.spatial_gnn_params is not None:
            self.spatial_input_size = self.node_input_size

            if self.spatial_use_rbf and self.rbf_input_size is not None:
                self.spatial_input_size += self.rbf_input_size

            if self.spatial_use_abf and self.abf_input_size is not None:
                self.spatial_input_size += self.abf_input_size

            self.spatial_adaptation_layer = nn.Sequential(
                nn.Linear(self.spatial_input_size, self.spatial_gnn_params["input_dim"]),
                nn.SiLU()
            )
            self.spatial_gnn_layer, self.spatial_gnn_out_size = build_graph_layers(self.spatial_gnn_params)
            self.graph_state_prefixes += ("spatial_adaptation_layer.", "spatial_gnn_layer.")

        self.gnn_out_size = sum(
            output_size
            for output_size in (
                getattr(self, "cov_gnn_out_size", None),
                getattr(self, "spatial_gnn_out_size", None),
            )
            if output_size is not None
        )

    def _route_features(self, graph_batch, use_rbf: bool, use_abf: bool) -> Tensor:
        """
        Build the atom representation for a graph route.

        Parameters
        ----------
        graph_batch
            PyTorch Geometric graph batch.
        use_rbf: bool
            Whether to include radial basis features.
        use_abf: bool
            Whether to include angular basis features.

        Returns
        -------
        torch.Tensor
            Route-specific node representation.
        """
        features = [graph_batch.x]

        if use_rbf and self.rbf_input_size is not None:
            features.append(graph_batch.atom_radial_basis)

        if use_abf and self.abf_input_size is not None:
            features.append(graph_batch.atom_angular_basis)

        if len(features) == 1:
            return features[0]

        return torch.cat(features, dim=-1)

    def _graph_embedding(self, batch_data: dict) -> Tensor:
        """
        Encode enabled graph routes and return their pooled representation.

        Parameters
        ----------
        batch_data: dict
            Mapping containing a PyTorch Geometric graph batch under `graph`.

        Returns
        -------
        torch.Tensor
            Pooled graph embedding, concatenated in covalent-then-spatial order when both routes are enabled.
        """
        graph_batch = batch_data["graph"]
        embeddings = []

        if self.cov_gnn_params is not None:
            cov_graph = copy(graph_batch)
            cov_features = self._route_features(
                graph_batch=graph_batch,
                use_rbf=self.cov_use_rbf,
                use_abf=self.cov_use_abf,
            )
            cov_graph.x = self.cov_adaptation_layer(cov_features)

            for layer in self.cov_gnn_layer:
                residual = cov_graph.x
                cov_graph.x = residual + layer(cov_graph)

            embeddings.append(global_mean_pool(x=cov_graph.x, batch=cov_graph.batch))

        if self.spatial_gnn_params is not None:
            spatial_graph = copy(graph_batch)
            spatial_features = self._route_features(
                graph_batch=graph_batch,
                use_rbf=self.spatial_use_rbf,
                use_abf=self.spatial_use_abf,
            )
            spatial_graph.x = self.spatial_adaptation_layer(spatial_features)

            for layer in self.spatial_gnn_layer:
                residual = spatial_graph.x
                spatial_graph.x = residual + layer(spatial_graph)

            embeddings.append(global_mean_pool(x=spatial_graph.x, batch=spatial_graph.batch))

        if len(embeddings) == 1:
            return embeddings[0]

        return torch.cat(embeddings, dim=-1)