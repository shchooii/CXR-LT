import os
from typing import Dict, Sequence, Union

import pandas as pd
import lightning.pytorch as pl
from torch.utils.data import DataLoader
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from dataset.cxr_dataset import CxrDataset, CxrStudyIdDataset
from dataset.vin_dataset import VinDataset
from dataset.nih_dataset import NihDataset
from dataset.chexpert_dataset import ChexpertDataset
from dataset.transforms import get_transforms


DataLoaderArg = Union[int, float, bool, str, None]


def split_train_validation_by_group(
    df: pd.DataFrame,
    classes: Sequence[str],
    *,
    group_column: str,
    val_split: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a deterministic multilabel split without patient leakage.

    Stratification happens on one row per group using the union of that
    group's labels.  Every image belonging to a selected group is then moved
    together into either train or validation.
    """
    if not isinstance(group_column, str) or not group_column:
        raise ValueError("split_group must be a non-empty column name")
    required = [group_column, *classes]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"training dataframe is missing split columns: {missing}")
    if df.empty:
        raise ValueError("training dataframe must not be empty")
    if df[group_column].isna().any():
        raise ValueError(f"split group column {group_column!r} contains null values")
    if not isinstance(val_split, (int, float)) or isinstance(val_split, bool):
        raise ValueError("val_split must be a number strictly between 0 and 1")
    val_split = float(val_split)
    if not 0.0 < val_split < 1.0:
        raise ValueError("val_split must be strictly between 0 and 1")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("split seed must be a non-negative integer")

    labels = df[list(classes)]
    if labels.isna().any().any() or not labels.isin([0, 1]).all().all():
        raise ValueError("split labels must contain only binary 0/1 values")
    group_labels = (
        df.groupby(group_column, sort=True, dropna=False)[list(classes)]
        .max()
    )
    if len(group_labels) < 2:
        raise ValueError("at least two distinct split groups are required")

    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=val_split,
        random_state=seed,
    )
    train_group_idx, val_group_idx = next(
        splitter.split(group_labels.index.to_numpy(), group_labels.to_numpy())
    )
    train_groups = group_labels.index.take(train_group_idx)
    val_groups = group_labels.index.take(val_group_idx)
    if len(train_groups.intersection(val_groups)):
        raise RuntimeError("group-aware split produced overlapping groups")

    is_validation = df[group_column].isin(val_groups)
    train_df = df.loc[~is_validation].copy()
    val_df = df.loc[is_validation].copy()
    if train_df.empty or val_df.empty:
        raise ValueError("group-aware split produced an empty partition")
    return train_df, val_df


def ensure_disjoint_groups(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    group_column: str,
) -> None:
    """Reject explicit validation files that overlap the training patients."""
    for name, frame in (("training", train_df), ("validation", val_df)):
        if group_column not in frame.columns:
            raise ValueError(
                f"{name} dataframe is missing split group column {group_column!r}"
            )
        if frame[group_column].isna().any():
            raise ValueError(
                f"{name} split group column {group_column!r} contains null values"
            )
    overlap = pd.Index(train_df[group_column].unique()).intersection(
        pd.Index(val_df[group_column].unique())
    )
    if len(overlap):
        raise ValueError(
            f"training and validation overlap on {len(overlap)} "
            f"{group_column!r} groups"
        )


class CxrDataModule(pl.LightningDataModule):
    def __init__(
        self,
        datamodule_cfg: dict,
        dataloader_init_args: Dict[str, DataLoaderArg],
    ):
        super(CxrDataModule, self).__init__()
        self.cfg = datamodule_cfg
        if self.cfg.get("use_pseudo_label", False):
            raise NotImplementedError(
                "official-v2 does not support pseudo-label training; set "
                "data.datamodule_cfg.use_pseudo_label=false. External pseudo-label "
                "rows invalidate the fixed patient-disjoint split and audited class "
                "counts used by the loss comparisons."
            )
        self.df = pd.read_csv(self.cfg["train_df_path"])
        self.train_df_path = self.cfg["train_df_path"]
        self.val_df_path = self.cfg.get("val_df_path", None)
        self.test_df_path = self.cfg.get("test_df_path", None)
        self.pred_df_path = self.cfg.get("pred_df_path", None)
        self.dataloader_init_args = dataloader_init_args

    def setup(self, stage):
        data_dir = self.cfg.get("data_dir")
        if not data_dir or not os.path.isdir(data_dir):
            raise FileNotFoundError(
                "data.datamodule_cfg.data_dir must be an existing image root; "
                "set CXR_DATA_DIR when using the project launcher"
            )
        transforms_train, transforms_val = get_transforms(self.cfg["size"])
        train_df = self.df.copy()
        if stage in ('fit', 'validate'):
            split_group = self.cfg.get("split_group", "subject_id")
            if self.val_df_path is not None and os.path.exists(self.val_df_path):
                val_df = pd.read_csv(self.val_df_path)
                ensure_disjoint_groups(train_df, val_df, split_group)
            else:
                train_df, val_df = split_train_validation_by_group(
                    train_df,
                    self.cfg["classes"],
                    group_column=split_group,
                    val_split=self.cfg.get("val_split", 0.1),
                    seed=self.cfg["seed"],
                )

            self.train_instance_num = len(train_df)
            self.train_class_counts = [
                int(train_df[class_name].sum())
                for class_name in self.cfg["classes"]
            ]
            self.train_group_count = int(train_df[split_group].nunique())
            self.val_group_count = int(val_df[split_group].nunique())

            # self.train_dataset = CxrStudyIdDataset(self.cfg, train_df, transforms_train)
            # self.val_dataset = CxrStudyIdDataset(self.cfg, val_df, transforms_val)
            self.train_dataset = CxrDataset(self.cfg, train_df, transforms_train)
            self.val_dataset   = CxrDataset(self.cfg, val_df,   transforms_val)

            print(f"train len: {len(self.train_dataset)}")
            print(f"val len: {len(self.val_dataset)}")
            print(
                f"{split_group} groups: train={self.train_group_count}, "
                f"val={self.val_group_count}"
            )

        # ───────────────── test ─────────────────
        if stage == "test" or stage is None:
            if self.test_df_path is not None and os.path.exists(self.test_df_path):
                test_df = pd.read_csv(self.test_df_path)
                # self.test_dataset = CxrStudyIdDataset(self.cfg, test_df, transforms_val)
                self.test_dataset = CxrDataset(self.cfg, test_df, transforms_val)
            else:
                self.test_dataset = None  # test 생략

        if stage == 'predict':
            if self.cfg["predict_pseudo_label"] == "vinbig":
                print("predicting with vinbig dataset")
                pred_df = pd.read_csv(self.cfg["vinbig_train_df_path"])
                self.pred_dataset = VinDataset(self.cfg, pred_df, transforms_val)
            elif self.cfg["predict_pseudo_label"] == "nih":
                print("predicting with nih dataset")
                pred_df = pd.read_csv(self.cfg["nih_train_df_path"])
                self.pred_dataset = NihDataset(self.cfg, pred_df, transforms_val)
            elif self.cfg["predict_pseudo_label"] == "chexpert":
                print("predicting with chexpert dataset")
                pred_df = pd.read_csv(self.cfg["chexpert_train_df_path"])
                self.pred_dataset = ChexpertDataset(self.cfg, pred_df, transforms_val)
            else:
                pred_df = pd.read_csv(self.cfg["pred_df_path"])
                self.pred_dataset = CxrStudyIdDataset(self.cfg, pred_df, transforms_val)
    
    def train_dataloader(self):
        return DataLoader(self.train_dataset, **self.dataloader_init_args, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, **self.dataloader_init_args, shuffle=False)

    def predict_dataloader(self):
        return DataLoader(self.pred_dataset, **self.dataloader_init_args, shuffle=False)
    
    def test_dataloader(self):
        return DataLoader(self.test_dataset, **self.dataloader_init_args, shuffle=False)
