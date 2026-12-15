# [0.6.3]: XX-01-2027

[Changed]

- changed `LMDBLoader` to operate w/o Graphs; the old functionality is retained by `LMDBGraphLoader`
- changed `BatchNorm1d` to `GraphNorm` for graph layers

[Fixed]

- fixed an issue where training logs would be cut by loading previous checkpoint when patience was enabled

# [0.6.2]: 11-12-2026

[Added]

- added `evaluate` method to `Unit` as a convenience option for obtaining performance metrics directly
- added `vantami.dl.loss` with implementations of `CensoredMSELoss`, `CensoredHuberLoss`, and `CensoredGaussianNLLLoss`
- expanded `write_graph_lmdb` functionality permitting to save arbitrary float/long tensors
- added support for censored predictions to `Unit`
- added new model type for predicting mean + uncertainty in NLL style
- added more custom model implementations for the `IonFlow` project
- added `vantami.dl.mixin` for inheritance classes shared by models
- added automated per-batch task loss balancing
- added `get_*_ids` to `KFoldManager` and `TTManager`
- added new LMDB-backed storage which allows for arbitrary fold access
- added additional (small) MLPs before modalities fusion in `_AssayFusion`
- added new bugs (fruit flies this time!)

[Changed]

- changed the behavior of embedding casting in `vantami.data.distance`. Now all type checks and (potential)
  conversion to ExplicitBitVector are performed in parallel using the same `n_jobs` and `batch_size` args
- changed `.logs` attribute of all deep learning models in favor of dataframe-based logs storage
- changed the contact point for `.forward()` method of all DL Unit from `torch.Tensor` to `dict[str, Tensor]`

[Fixed]

- fixed a bug in `vantami.data.partition.batch_data` where empty data return statement size didn't match the full one
- fixed a bug in `vantami.visualize.ecdf` that was caused by new `distance_matrix` behavior

[Removed]

- removed old version of LMDB-backed classes in `dl.loader`, `dl.dataset`, and `dl.storage`
- removed `train_eval_dataloader` argument from all `.fit()` and `.fit_eval()` methods in `dl.unit`

# [0.6.1]: 24-11-2026

[Added]

- Added `one_of_k_encoding` and `one_hot_encode_df` functions to data.transform
- Added option for `Unit` for calculating full sklearn-based performance metrics via `full_metrics` parameter
- Added more logging options fro `Unit`
- More checks for datatype and shape correctness to `Unit`

[Changed]

- Removed `decimals` parameter from all descriptor-calculation related functions
- Exposed `record_ids` within LMDB for faster initialization
- Optimized model checkpointing for `Unit`: no more double state saves!
- `Unit` now stores best model on disk, instead of GPU VRAM (incredible)

[Removed]

- Removed `decimals` parameter from all descriptor-calculation related functions (`data.descriptors`, `nlp.embedding`)
- Removed `log_config` from `Unit`

[Fixed]

- Fixed early stopping logic for `Unit`
- Fixed modules incorrectly importing `vantami.cache` instead of `vantami.paths`

# [0.6.0]: 16-11-2026

[Added]

- Conformer generation script
- Automated directory building to IO functions
- LMDB-backed datasets for Deep Learning
- New module (`vantami.dl.storage`) for serializing supported modalities to LMDB
- Parallel graph construction for `GraphVectorizer`
- Parallel string tokenization for `StringVectorizer`
- Spatial encoding for `GraphVectorizer`
- Support for Mixed Precision training for `Unit` and derived classes
- DL model architectures
- Bugs (but most of them should have been addressed in rc1-7!)

[Updated]

- Cleaned, added docstrings, and generally updated both vantami.dl.modules and vantami.dl.models/unit
- Merged `Molecule` and `DeepMolecule` to a more clean part
- Dedicated methods for 3D Mordred descriptors
- General formatting, efficiency, docstrings and related updates for most modules

[Changed]

- Updated Uni-pKa scripts to a final working version
- Split `vantami.dl.models` into `vantami.dl.unit`, which hosts the ABC, and `vantami.dl.models` for implemented models

[Fixed]

- Incorrect argument parsing in brier_score_loss (`vantami.ml.models:ClassifierUnit`)
- joblib and pickle IO for pandas

# [0.5.2]: 02-11-2026

[Added]

- Support for Mordred descriptors using community maintained Mordred package
- Parameters for RandomSearch
- Setup files for Uni-pKa allowing for calculating (the most likely) protonation states at a given pH
- `vantami.data.distance` group_distance for calculating distributions of pairwise distances between groups
- `DeepMolecule` class (`vantami.chem.molecule`) with convenient API for conformer search and Deep Learning
- Support for compression via `vantami.io.files` functions
- Manager for conformational searches using DeepMolecules

[Changed]

- Split Graph and String Vectorizers to separate files

[Renamed]

- `vantami.cache` to `vantami.paths`
- `vantami.deep` to `vantami.dl`
- `vantami.chemistry` to `to vantami.chem`

# [0.5.1]: 16-10-2026

[Added]

- XTB calculations support for Molecule in vantami.chemistry.molecule

[Changed]

- All `Embedders` limit the n_components to `max(n_components, n_samples)`

[Fixed]

- Fixed all (probably) bugs introduced in the previous version

# [0.5.0]: 14-10-2026

[Added]

- Extended `Unit` and `Ensemble` functionality for multi-modal modeling
- Support for multiple feature groups passed as `Dict[str, npt.NDArray]`
- Support for sequential transformations within a feature group, such as `DataTransformer` followed by PCA or UMAP
- Support for varied transformations across feature groups
- New `Embedder` base class
- New `PCAEmbedder` and `UMAPEmbedder` classes
- Default parameter helpers for PCA and UMAP embedders
- Optuna parameter samplers for `LGBMClassifier` and `CatBoostClassifier`

[Changed]

- Updated `KFoldManager` and `TTManager` to store feature arrays as Dict[str, npt.NDArray]
- Updated training, ensemble, and Optuna utilities for the multi-modal Unit API
- Extended `DataTransformer` with improved feature-count tracking, input-shape validation, reset support, and additional
  preprocessing checks
- Added reset/refit support for `Unit` transformation pipelines
- Improved reproducibility of Optuna searches through an explicit sampler
- Updated dataframe PCA and UMAP utilities to transform an optional second dataframe using the fitted embedding model

[Removed]

- All already deprecated code in /deprecated
- old functions from `vantami.ml.optimize` - Optuna is currently the main supported framework
- most of the code from `vantami.ml.score module` - long superseded by Unit/Ensemble code

[Broke]

- Probably something broke along the way, these will be addressed in sub-updates to version 0.5.0

# [0.4.6]: 08-10-2026

[Added]

- Modeling configurations for new descriptors
- Array concatenation in dataframes with automated data type detection

[Changed]

- Embedding functions (like `dataframe_2_pca`) now accept 2nd dataframe to also transform it
- Return schema for NLP and Molecular descriptors to polars Arrays

[Fixed]

- missing imports in `vantami.ml.utils`

# [0.4.5]: 07-10-202

[Added]

- Molecular Embedding using `MolEncoder` from Fabian
- Sentence Embedding using `MiniLM` and `Qwen3`
- Cache support for all above models
- OHE wrappers and helper functions
- UMAP, PCA, and t-SNE embeddings

[Changed]

- Extended LMM summaries (R module)

# [0.4.4]: 16-09-2026

[Added]

- Efficient implementation of pairwise-distance calculations, with automated backend selection (RDKit/SciPy)
- Support for dense distance matrices, thresholded neighborhood matrices, and sparse distance graphs
- New clustering methods:
    * `DBSCAN`
    * `HDBSCAN`
    * `Agglomerative`
    * `Spectral`
    * `OPTICS`
    * `KMeans`
- Random- and fixed-effects checks for Linear Mixed Models

[Changed]

- Standardized and cleaned up public APIs for descriptor calculations
- Moved `bin_data` from `data.manipulation` to `data.partition`
- Updated the Butina Clustering implementation

[Removed]

- `data.manipulate` module in lieu of automated embedding conversions

# [0.4.3]: 03-09-2026

[Added]

- PyPI release
- Renamed to `VantaMI` as `NovaMI` was taken on PyPI

# [0.4.2]: 21-08-2026

[Added]

- R-based repository called `novami-r` with code for Linear Mixed Models analyses
- More functions for flagging and filtering compounds
- New module: `novami.stats`; so far with Mann-Whitney U-test
- New function for string distances

[Changed]

- `tokenize_documents` supports various filters (alpha, alnum, ascii)

# [0.4.1]: 11-08-2026

[Added]

- Full update of the standardize module:
    * moved from pandas to polars
    * added support for parallel processing
    * added additional normalization step and reionize/unionize step
- Added function for deduplication of mixed censored/exact data (mad_censored_duplicates)
- Added more filtering options

# [0.4.0]: 22-04-2026

[Added]

- Finished cleaning up the novami.deep module; all classes, functions, and DL templates *should* work well with each other
- Partially missing documentation in the `novami.deep.vectorizer` and utils
- Unit test suite for molecular descriptors, distance calculations, partition, and data loading of deep module

[Fixed]

- Fixed the swapped `GetFingerprintAsNumpy` and `GetCountFingerprintAsNumpy` calls in `smiles_2_*` when a single SMILES
  string was passed
- Non-compatible Float32 assignment in outlier filter. Now uses Float64

[Removed]

- The remaining old code from the `novami.deep` module

# [0.3.5]: 01-04-2026

[Added]

- Extend functionality of `group_k_neighbors_distance`
- Add W.I.P. Winsorization to DataTransformer
- (Partially) clean the deep module
- `MMDataset` / `MMBatch`, `MMLoader`, and `MMTUnit` as the primary deep stack
- Calculations for Precision-Recall Curve AUC, Expected Calibration Error, Brier Score
- New QCG template for KFold-like calculations

[Fixed]

- The MAD deduplication procedure is now used

[Removed]

- A lot of old code from the vantami.deep module
- `novami/deep/model.py` (`MMMTGNN` and backbones)


# [0.3.4]: 25-02-2026

[Added]

- Added support for calculating distance distribution to self in `data.distance.k_neighbors_distance`
- Added wrapper around k_neighbors_distance that calculates them over groups: `data.distance.group_k_neighbors_distance`

[Fixed]

- Functions in `data.descriptors` now correctly parse provided < smiles_col > argument instead of setting it to "SMILES"

# [0.3.3]: 19-02-2026

[Added]

- Added support for parallel calculation of all available descriptors (except CDDD and Mordred)
- Added `AtomPairs` descriptors
- Added support for Count-variants of `ECFP`, `Daylight` and `AtomPair` fingerprints

[Changed]

- Slightly modified `ml.augood` module - the data are now transformed before clustering so that metrics like cosine work

## [0.3.2]: 18-02-2026

[Added]

- Completed the `good_curve` function in the `ml.augood` module
- Support for Daylight path-based FPs and MAPC fingerprints
- Files needed for `dataframe_2_klek` are (well, should be) now automatically included!
- New manager for Train-Test splits (`TTManager`, `data.manager`)
- New method for `KFoldManager`: .get_non_test_data()
- New module: `novami.utils` for small and often used functions

[Changed]

- Files for `data.descriptors` now use .joblib instead of .pkl for better compatibility
- `DatasetManager` renamed to `KFoldManager` to differentiate from `TTManager`
- Exposed `read_pl` and `write_pl` in `novami.io` module for easier imports
- Functions `kf_evaluate` and `tt_evaluate` in `ml.evaluate` now integrated with the rest of the code

[Removed]

- Old code in `ml.evaluate`

[Fixed]

- Missing parameter in `RegressorAnalyzer`

## [0.3.1]: 04-02-2026

[Added]

- `ml.augood`: good_curve (Generalization Out Of Distribution) curve using KFold evaluation

[Changed]

- Renamed `data.similarity` to `data.distance` (as all functions there were based on distance metrics anyway)
- Minor corrections and bug-fixes (missing imports, optional imports for some functions)

[Removed]

- Removed `deprecated.visualizeecdf.py`
- Removed `projects.drid` (now available as separate repository at https://github.com/M-Iwan/CARBIDE)
- Removed `data.process` in favor of `data.manipulate`

## [0.3.0]: 29-01-2026

Public Release!
