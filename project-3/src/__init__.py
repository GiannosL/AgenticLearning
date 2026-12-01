import pathlib
import pandas as pd

DATA_DIR = pathlib.Path("data/").expanduser()
# Internal Python storage (because ollama cannot handle unfamiliar data types)
DATASET_REGISTRY: dict[str, pd.DataFrame] = dict()
