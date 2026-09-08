import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import yaml

from dataset.cxr_datamodule import (
    CxrDataModule,
    ensure_disjoint_groups,
    split_train_validation_by_group,
)


class PatientGroupedSplitTests(unittest.TestCase):
    @staticmethod
    def _frame():
        rows = []
        for subject_id in range(60):
            labels = {
                "common": int(subject_id % 2 == 0),
                "medium": int(subject_id % 5 == 0),
                "rare": int(subject_id % 13 == 0),
            }
            for image_index in range(1 + subject_id % 3):
                rows.append(
                    {
                        "row_id": f"{subject_id}-{image_index}",
                        "subject_id": subject_id,
                        "study_id": subject_id * 10 + image_index // 2,
                        **labels,
                    }
                )
        return pd.DataFrame(rows)

    def test_split_is_deterministic_complete_and_patient_disjoint(self):
        frame = self._frame()
        kwargs = {
            "classes": ["common", "medium", "rare"],
            "group_column": "subject_id",
            "val_split": 0.2,
            "seed": 42,
        }
        first_train, first_val = split_train_validation_by_group(frame, **kwargs)
        second_train, second_val = split_train_validation_by_group(frame, **kwargs)

        self.assertEqual(first_train["row_id"].tolist(), second_train["row_id"].tolist())
        self.assertEqual(first_val["row_id"].tolist(), second_val["row_id"].tolist())
        self.assertFalse(
            set(first_train["subject_id"]) & set(first_val["subject_id"])
        )
        self.assertFalse(set(first_train["study_id"]) & set(first_val["study_id"]))
        self.assertEqual(len(first_train) + len(first_val), len(frame))
        self.assertEqual(set(first_train["row_id"]) | set(first_val["row_id"]), set(frame["row_id"]))

    def test_invalid_group_or_labels_are_rejected(self):
        frame = self._frame()
        kwargs = {
            "classes": ["common", "medium", "rare"],
            "group_column": "subject_id",
            "val_split": 0.2,
            "seed": 42,
        }
        with self.assertRaises(ValueError):
            split_train_validation_by_group(
                frame.drop(columns="subject_id"), **kwargs
            )
        invalid = frame.copy()
        invalid.loc[0, "rare"] = -1
        with self.assertRaises(ValueError):
            split_train_validation_by_group(invalid, **kwargs)

    def test_explicit_validation_groups_must_be_disjoint(self):
        frame = self._frame()
        train = frame[frame["subject_id"] < 40]
        validation = frame[frame["subject_id"] >= 40]
        ensure_disjoint_groups(train, validation, "subject_id")
        with self.assertRaisesRegex(ValueError, "overlap"):
            ensure_disjoint_groups(train, frame[frame["subject_id"] == 1], "subject_id")

    def test_official_v2_rejects_pseudo_labels_before_loading_csv(self):
        with mock.patch("dataset.cxr_datamodule.pd.read_csv") as read_csv:
            with self.assertRaisesRegex(
                NotImplementedError,
                "official-v2 does not support pseudo-label training",
            ):
                CxrDataModule({"use_pseudo_label": True}, {})
        read_csv.assert_not_called()

    def test_official_config_counts_match_patient_disjoint_csv_split(self):
        repository_root = Path(__file__).resolve().parents[1]
        config = yaml.safe_load(
            (repository_root / "config.yaml").read_text(encoding="utf-8")
        )
        data_config = config["data"]["datamodule_cfg"]
        frame = pd.read_csv(repository_root / data_config["train_df_path"])
        train, validation = split_train_validation_by_group(
            frame,
            data_config["classes"],
            group_column=data_config["split_group"],
            val_split=data_config["val_split"],
            seed=data_config["seed"],
        )

        expected = config["model"]["loss_init_args"]
        self.assertEqual(len(train), expected["total_instance_num"])
        self.assertEqual(
            train[data_config["classes"]].sum().astype(int).tolist(),
            expected["class_instance_nums"],
        )
        self.assertEqual(train["subject_id"].nunique(), 41189)
        self.assertEqual(validation["subject_id"].nunique(), 4577)
        self.assertFalse(set(train["subject_id"]) & set(validation["subject_id"]))


if __name__ == "__main__":
    unittest.main()
