import json
import unittest

import torch

from model.loss import (
    AsymmetricLoss,
    AsymmetricPolynomialLoss,
    BinaryCrossEntropyLoss,
    ClassBalancedLoss,
    DistributionBalancedLoss,
    DistributionallyRobustLoss,
    FocalLoss,
    HeadTailBalancerLoss,
    HillLoss,
    MultiGrainedFocalLoss,
    ProbabilityGuidedLoss,
    RobustAsymmetricLoss,
    get_loss,
)


CLASS_COUNTS = [40, 20, 8, 2]
TOTAL_INSTANCES = 100
TARGETS = torch.tensor(
    [
        [1.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 1.0, 0.0],
    ]
)
LOGITS = torch.tensor(
    [
        [-2.0, -1.0, 0.0, 1.0],
        [-1.5, -0.5, 0.5, 1.5],
        [-1.0, 0.0, 1.0, 2.0],
        [-0.25, 0.25, 0.75, -0.75],
    ]
)


class LossFiniteTest(unittest.TestCase):
    def test_all_registered_losses_have_finite_cpu_forward_and_backward(self):
        for loss_type in (
            "bce", "focal", "hill", "asl", "apl", "ral",
            "mfm", "cb", "db", "pgl", "dr",
        ):
            with self.subTest(loss_type=loss_type):
                logits = LOGITS.clone().requires_grad_(True)
                criterion = get_loss(
                    type=loss_type,
                    class_instance_nums=CLASS_COUNTS,
                    total_instance_num=TOTAL_INSTANCES,
                )
                loss = criterion(logits, TARGETS)

                self.assertEqual(loss.device.type, "cpu")
                self.assertTrue(torch.isfinite(loss).all().item())
                loss.sum().backward()
                self.assertIsNotNone(logits.grad)
                self.assertTrue(torch.isfinite(logits.grad).all().item())

    def test_head_tail_balancer_has_finite_cpu_forward_and_backward(self):
        criterion = get_loss(
            type="mfm",
            class_instance_nums=CLASS_COUNTS,
            reduction="none",
        )
        htb = HeadTailBalancerLoss(criterion, gamma=2.0)
        head = (LOGITS - 0.5).clone().requires_grad_(True)
        tail = (LOGITS + 0.5).clone().requires_grad_(True)
        balanced = LOGITS.clone().requires_grad_(True)

        loss = htb(head, tail, balanced, TARGETS)

        self.assertEqual(loss.device.type, "cpu")
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for name, logits in (
            ("head", head), ("tail", tail), ("balanced", balanced),
        ):
            with self.subTest(logits=name):
                self.assertIsNotNone(logits.grad)
                self.assertTrue(torch.isfinite(logits.grad).all().item())


class LossValidationTest(unittest.TestCase):
    def assert_invalid(self, constructor, **kwargs):
        with self.assertRaises(ValueError):
            constructor(**kwargs)

    def test_bce_rejects_invalid_reduction(self):
        self.assert_invalid(BinaryCrossEntropyLoss, reduction="median")
        self.assert_invalid(BinaryCrossEntropyLoss, reduction=None)

    def test_focal_rejects_invalid_ranges(self):
        self.assert_invalid(FocalLoss, gamma=-0.1)
        self.assert_invalid(FocalLoss, gamma=float("nan"))
        self.assert_invalid(FocalLoss, alpha=-0.1)
        self.assert_invalid(FocalLoss, alpha=1.1)

    def test_hill_rejects_invalid_ranges(self):
        self.assert_invalid(HillLoss, lamb=0.99)
        self.assert_invalid(HillLoss, margin=-0.1)
        self.assert_invalid(HillLoss, gamma=-0.1)
        self.assert_invalid(HillLoss, eps=0.0)
        self.assert_invalid(HillLoss, eps=1.0)

    def test_asl_rejects_invalid_ranges(self):
        self.assert_invalid(AsymmetricLoss, gamma_neg=-0.1)
        self.assert_invalid(AsymmetricLoss, gamma_pos=-0.1)
        self.assert_invalid(AsymmetricLoss, clip=-0.1)
        self.assert_invalid(AsymmetricLoss, clip=1.0)
        self.assert_invalid(AsymmetricLoss, eps=float("inf"))

    def test_apl_rejects_invalid_ranges(self):
        self.assert_invalid(AsymmetricPolynomialLoss, gamma_neg=-0.1)
        self.assert_invalid(AsymmetricPolynomialLoss, clip=1.0)
        self.assert_invalid(AsymmetricPolynomialLoss, eps=0.0)
        self.assert_invalid(
            AsymmetricPolynomialLoss, epsilon_pos_pow=float("nan")
        )

    def test_ral_rejects_invalid_ranges(self):
        self.assert_invalid(RobustAsymmetricLoss, lamb=0.5)
        self.assert_invalid(RobustAsymmetricLoss, gamma_pos=-0.1)
        self.assert_invalid(RobustAsymmetricLoss, epsilon_neg=float("inf"))

    def test_mfm_rejects_invalid_counts_and_ranges(self):
        self.assert_invalid(MultiGrainedFocalLoss, class_instance_nums=[])
        self.assert_invalid(
            MultiGrainedFocalLoss, class_instance_nums=[4, 0, 1]
        )
        self.assert_invalid(
            MultiGrainedFocalLoss,
            class_instance_nums=[4, float("nan"), 1],
        )
        self.assert_invalid(
            MultiGrainedFocalLoss,
            class_instance_nums=CLASS_COUNTS,
            gamma_neg=-0.1,
        )

    def test_cb_rejects_invalid_counts_and_ranges(self):
        self.assert_invalid(ClassBalancedLoss, class_instance_nums=[[4, 2]])
        self.assert_invalid(
            ClassBalancedLoss, class_instance_nums=CLASS_COUNTS, beta=-0.1
        )
        self.assert_invalid(
            ClassBalancedLoss, class_instance_nums=CLASS_COUNTS, beta=1.0
        )
        self.assert_invalid(
            ClassBalancedLoss, class_instance_nums=CLASS_COUNTS, eps=0.0
        )

    def test_db_rejects_invalid_counts_and_ranges(self):
        base = {
            "class_instance_nums": CLASS_COUNTS,
            "total_instance_num": TOTAL_INSTANCES,
        }
        for name, value in (
            ("map_alpha", -0.1),
            ("map_beta", 0.0),
            ("map_gamma", -0.1),
            ("focal_gamma", -0.1),
            ("balance_param", 0.0),
            ("neg_scale", 0.0),
            ("init_bias", -0.1),
            ("eps", 1.0),
        ):
            with self.subTest(parameter=name):
                self.assert_invalid(
                    DistributionBalancedLoss, **base, **{name: value}
                )
        self.assert_invalid(
            DistributionBalancedLoss,
            class_instance_nums=CLASS_COUNTS,
            total_instance_num=max(CLASS_COUNTS),
        )
        self.assert_invalid(
            DistributionBalancedLoss,
            class_instance_nums=CLASS_COUNTS,
            total_instance_num=float("nan"),
        )

    def test_pgl_rejects_invalid_ranges_and_too_few_groups(self):
        base = {
            "class_instance_nums": CLASS_COUNTS,
            "total_instance_num": TOTAL_INSTANCES,
        }
        for name, value in (
            ("positive_logit_scale", 0.0),
            ("negative_logit_scale", -1.0),
            ("positive_weight_scale", 0.0),
            ("negative_weight_scale", float("inf")),
            ("adaptive_min", 0.0),
            ("adaptive_max", 0.0),
            ("group_fraction", 0.0),
            ("group_fraction", 0.5),
        ):
            with self.subTest(parameter=name, value=value):
                self.assert_invalid(ProbabilityGuidedLoss, **base, **{name: value})
        self.assert_invalid(
            ProbabilityGuidedLoss, **base, adaptive_min=2.0, adaptive_max=1.0
        )
        self.assert_invalid(
            ProbabilityGuidedLoss,
            class_instance_nums=[4, 2],
            total_instance_num=10,
        )

    def test_dr_rejects_invalid_ranges(self):
        self.assert_invalid(DistributionallyRobustLoss, gamma1=0.0)
        self.assert_invalid(DistributionallyRobustLoss, gamma2=-1.0)
        self.assert_invalid(DistributionallyRobustLoss, gamma2=float("nan"))

    def test_htb_rejects_invalid_ranges(self):
        criterion = BinaryCrossEntropyLoss(reduction="none")
        self.assert_invalid(HeadTailBalancerLoss, criterion=criterion, gamma=-0.1)
        self.assert_invalid(HeadTailBalancerLoss, criterion=criterion, eps=0.0)
        self.assert_invalid(HeadTailBalancerLoss, criterion=criterion, eps=0.5)
        self.assert_invalid(HeadTailBalancerLoss, criterion=object())


class ResolvedConfigTest(unittest.TestCase):
    _EXPECTED_FIELDS = {
        "bce": {"reduction"},
        "focal": {"gamma", "alpha", "reduction"},
        "hill": {"lamb", "margin", "gamma", "eps", "reduction"},
        "asl": {"gamma_neg", "gamma_pos", "clip", "eps", "reduction"},
        "apl": {
            "gamma_neg", "gamma_pos", "clip", "eps", "epsilon_pos",
            "epsilon_neg", "epsilon_pos_pow", "reduction",
        },
        "ral": {
            "lamb", "gamma_neg", "gamma_pos", "clip", "eps",
            "epsilon_pos", "epsilon_neg", "epsilon_pos_pow", "reduction",
        },
        "mfm": {
            "class_instance_nums", "gamma_neg", "gamma_pos", "clip", "eps",
            "reduction",
        },
        "cb": {"class_instance_nums", "beta", "reduction", "eps"},
        "db": {
            "class_instance_nums", "total_instance_num", "map_alpha",
            "map_beta", "map_gamma", "focal_gamma", "balance_param",
            "neg_scale", "init_bias", "reduction", "eps",
        },
        "pgl": {
            "class_instance_nums", "total_instance_num", "map_alpha",
            "map_beta", "map_gamma", "focal_gamma", "balance_param",
            "neg_scale", "init_bias", "positive_logit_scale",
            "negative_logit_scale", "positive_weight_scale",
            "negative_weight_scale", "adaptive_min", "adaptive_max",
            "group_fraction", "reduction", "eps",
        },
        "dr": {"gamma1", "gamma2", "reduction"},
    }

    def build(self, loss_type, counts=CLASS_COUNTS, total=TOTAL_INSTANCES, **kwargs):
        return get_loss(
            type=loss_type,
            class_instance_nums=counts,
            total_instance_num=total,
            **kwargs,
        )

    def test_every_constructor_setting_is_serialized_as_plain_python(self):
        for loss_type, expected_fields in self._EXPECTED_FIELDS.items():
            with self.subTest(loss_type=loss_type):
                config = self.build(loss_type).resolved_config
                self.assertEqual(
                    set(config), expected_fields | {"type", "class"}
                )
                self.assertEqual(config["type"], loss_type)
                json.dumps(config)

    def test_frequency_losses_record_source_counts_not_derived_buffers(self):
        alternate_counts = [39, 19, 7, 1]
        for loss_type in ("mfm", "cb", "db", "pgl"):
            with self.subTest(loss_type=loss_type):
                first = self.build(loss_type).resolved_config
                second = self.build(
                    loss_type, counts=torch.tensor(alternate_counts)
                ).resolved_config
                self.assertEqual(first["class_instance_nums"], CLASS_COUNTS)
                self.assertEqual(
                    second["class_instance_nums"], alternate_counts
                )
                self.assertNotEqual(first, second)
                for derived_name in (
                    "class_weight", "frequency", "frequency_inverse",
                    "prior_bias",
                ):
                    self.assertNotIn(derived_name, first)

    def test_source_count_config_is_not_rounded_to_buffer_precision(self):
        counts = [16_777_217, 8_388_609, 3, 1]
        config = self.build(
            "mfm", counts=torch.tensor(counts, dtype=torch.int64)
        ).resolved_config
        self.assertEqual(config["class_instance_nums"], counts)

    def test_total_instance_count_is_checkpoint_visible_for_db_and_pgl(self):
        for loss_type in ("db", "pgl"):
            with self.subTest(loss_type=loss_type):
                first = self.build(loss_type, total=100).resolved_config
                second = self.build(loss_type, total=101).resolved_config
                self.assertEqual(first["total_instance_num"], 100.0)
                self.assertEqual(second["total_instance_num"], 101.0)
                self.assertNotEqual(first, second)

    def test_custom_hyperparameters_are_checkpoint_visible(self):
        focal = self.build("focal", gamma=1.25, alpha=0.3, reduction="sum")
        self.assertEqual(
            focal.resolved_config,
            {
                "type": "focal",
                "class": "FocalLoss",
                "gamma": 1.25,
                "alpha": 0.3,
                "reduction": "sum",
            },
        )
        pgl = self.build(
            "pgl",
            map_alpha=0.2,
            positive_logit_scale=1.5,
            group_fraction=0.2,
        )
        self.assertEqual(pgl.resolved_config["map_alpha"], 0.2)
        self.assertEqual(pgl.resolved_config["positive_logit_scale"], 1.5)
        self.assertEqual(pgl.resolved_config["group_fraction"], 0.2)


if __name__ == "__main__":
    unittest.main()
