import unittest

import numpy as np
import torch

from direction import DirectionLoss, quality_weights


class DirectionTests(unittest.TestCase):
    def setUp(self):
        self.geometry = DirectionLoss(
            [[0, 0, 1.94], [1, 0, 1.94]],
            [[[1, 0, 0], [0, 0, 1]]] * 2,
            [[np.pi, np.pi]] * 2,
            .94,
        )
        self.xy = torch.tensor([[1., 0.], [2., 1.]], requires_grad=True)

    def test_projection_and_coordinate_gradient(self):
        y = self.geometry.project(self.xy)
        np.testing.assert_allclose(y[0].detach(), [[2**-.5, -2**-.5], [0, -1]], atol=1e-7)
        self.assertTrue(torch.isfinite(torch.autograd.grad(y.sum(), self.xy)[0]).all())

    def test_zero_and_independent_axes(self):
        shape = (2, 2, 2)
        for phase in (True, False):
            weights = torch.zeros(shape)
            result = self.geometry(self.xy, torch.full(shape, torch.nan), weights, phase=phase)
            torch.testing.assert_close(result, torch.zeros(2))
            torch.testing.assert_close(torch.autograd.grad(result.sum(), self.xy)[0], torch.zeros_like(self.xy))
            weights[0, 0, 1] = 1
            t = torch.where(weights > 0, torch.zeros(shape), torch.nan)
            h, v = self.geometry(self.xy, t, weights, phase=phase)
            self.assertEqual(h.item(), 0)
            self.assertGreater(v.item(), 0)
            self.assertTrue(torch.isfinite(torch.autograd.grad(v, self.xy)[0]).all())

    def test_weights_normalization_and_phase_wrap(self):
        weights = torch.arange(1, 9, dtype=torch.float32).reshape(2, 2, 2)
        target = self.geometry.project(self.xy).detach() * np.pi
        wrapped = target + 2 * np.pi * torch.tensor([[-1], [1]])
        torch.testing.assert_close(self.geometry(self.xy, wrapped, weights, phase=True), torch.zeros(2))
        target += .23
        torch.testing.assert_close(
            self.geometry(self.xy, target, weights, phase=True),
            self.geometry(self.xy, target, weights * .13, phase=True),
        )

    def test_quality_weights(self):
        obs = dict(h_quality=np.array([[.98, .98]]), v_quality=np.array([[.95, .94]]),
                   h_r_pair=np.array([[.97, .85]]), v_r_pair=np.array([[.90, .97]]),
                   ap_snr=np.array([[20, 0]]), v_snr=np.array([[18, -4]]),
                   h_pass=np.array([[True, False]]), v_pass=np.array([[True, False]]))
        weights = quality_weights(obs, dict(r_sub_center=.9, r_sub_scale=.05, r_pair_center=.8, r_pair_scale=.08,
                                            snr_center_db=10, snr_scale_db=5))
        self.assertTrue((weights['Q0'] == 1).all())
        self.assertTrue((weights['Q4'][:, 1] == 0).all())
        self.assertTrue((weights['Q5'][:, 0] > weights['Q5'][:, 1]).all())
        self.assertTrue((weights['Q5'] >= 0).all() and (weights['Q5'] <= 1).all())


if __name__ == '__main__':
    unittest.main()
