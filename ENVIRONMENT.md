## Environment setup

Currently, the development uses **miniforge** with **Python 3.13.18**.

```bash
conda create -n <environment-name> python=3.13.18
conda activate <environment-name>

conda install arrow fastparquet ipython ipywidgets jupyter levenshtein \
  matplotlib seaborn networkx notebook numpy optuna pandas polars pillow \
  pubchempy pyarrow pytorch pytorch_geometric rapidfuzz rdkit safetensors \
  sentence-transformers scikit-learn scipy statsmodels tqdm transformers \
  xgboost xtb xtb-python
  
conda activate <environment-name>
pip install lmdb vantami
```
