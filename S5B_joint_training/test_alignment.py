import unittest

import numpy as np

from train_s5b import affine_b2


class AlignmentTest(unittest.TestCase):
    def test_b2_returns_two_output_coordinates(self):
        anchors = np.array([[0., 0.], [1., -1.], [1., 2.], [-1., 3.]])
        raw = np.array([[4., 2.], [2., 4.]])
        matrix = np.array([[.8, -.6], [.6, .8]])
        offset = np.array([3., -2.])
        fitted, _ = affine_b2(raw, anchors, anchors @ matrix + offset)
        self.assertEqual(fitted.shape, (2, 2))
        np.testing.assert_allclose(fitted, raw @ matrix + offset, atol=1e-12)


if __name__=='__main__':
    unittest.main()
