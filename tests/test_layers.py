import unittest

import torch
from positional_encodings.torch_encodings import PositionalEncoding2D, Summer

from model.layers import _apply_2d_positional_encoding


class PositionalEncodingLayoutTests(unittest.TestCase):
    def test_nchw_helper_matches_channels_last_api_shape_and_values(self):
        features = torch.arange(2 * 8 * 3 * 5, dtype=torch.float32).reshape(
            2, 8, 3, 5
        )
        positional_encoding = Summer(PositionalEncoding2D(features.size(1)))

        expected = positional_encoding(features.permute(0, 2, 3, 1))
        expected = expected.permute(0, 3, 1, 2).contiguous()
        actual = _apply_2d_positional_encoding(features, positional_encoding)

        self.assertEqual(actual.shape, features.shape)
        self.assertTrue(actual.is_contiguous())
        torch.testing.assert_close(actual, expected)

    def test_encoding_changes_values_along_both_spatial_axes(self):
        features = torch.zeros(1, 8, 3, 5)
        positional_encoding = Summer(PositionalEncoding2D(features.size(1)))

        encoded = _apply_2d_positional_encoding(features, positional_encoding)

        self.assertFalse(torch.equal(encoded[:, :, 0, 0], encoded[:, :, 1, 0]))
        self.assertFalse(torch.equal(encoded[:, :, 0, 0], encoded[:, :, 0, 1]))


if __name__ == "__main__":
    unittest.main()
