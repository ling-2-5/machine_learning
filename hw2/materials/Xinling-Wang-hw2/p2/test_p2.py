"""Public local checks. Run: python -m unittest discover -s p2 -v

These tiny checks are available in both editions. They do not contain the
complete instructor implementation or the reference dataset results.
"""

import unittest

import numpy as np

import algorithms as alg


class CoreChecks(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[1., -1., 1.], [2., .5, 1.], [-1., 2., 1.], [.5, .2, 1.]])
        self.Y = np.eye(3)[[0, 1, 2, 1]]
        self.theta = np.array([[.1, -.2, .05], [.3, -.1, .2], [.02, .1, -.1]])

    def test_softmax_stability_and_shift_invariance(self):
        # check that softmax is numerically stable and invariant to constant shifts in the logits
        logits = np.array([[1000., 1001., 999.], [-1000., -1001., -999.]])
        probabilities = alg.softmax(logits)
        self.assertTrue(np.isfinite(probabilities).all()) # check that softmax does not produce NaN or Inf
        np.testing.assert_allclose(probabilities.sum(axis=1), 1., atol=1e-14) # check that softmax sums to 1
        np.testing.assert_allclose(probabilities, alg.softmax(logits + 17.), atol=1e-14) # softmax（z+c）=softmax(z)

    def test_loss_at_zero_and_extreme_wrong_prediction(self):
        self.assertAlmostEqual(alg.cross_entropy(np.zeros((4, 3)), self.Y), np.log(3), places=13) # check that cross-entropy loss at zero logits is log(K) for K classes
        # place=13 means that the loss is correct to at least 13 decimal places, which is sufficient for this check
        loss = alg.cross_entropy(np.array([[1000., -1000.]]), np.array([[0., 1.]]))
        # p0=e1000/(e1000+e-1000)~~1, p1=e-1000/(e1000+e-1000)~=0, so the loss is -log(p1)=-log(0)=Inf, but we want to check that the implementation does not produce NaN or Inf
        self.assertAlmostEqual(loss, 2000., places=10)
        # loss=-(y0logp0+y1logp1)=-(0*logp0+1*logp1)=-logp1=-log(e-1000/(e1000+e-1000))=-log(e-1000/(e1000*(1+e-2000)))=-log(e-1000/e1000)+log(1+e-2000)=-log(e-2000)+log(1+e-2000)=2000+log(1+e-2000)~~2000

    def test_analytic_gradient_against_finite_differences(self):
        epsilon = 1e-6
        numerical = np.zeros_like(self.theta) # gradient has the same shape as theta
        for index in np.ndindex(self.theta.shape):
            plus, minus = self.theta.copy(), self.theta.copy()
            plus[index] += epsilon
            minus[index] -= epsilon
            # gradient of loss
            numerical[index] = (alg.cross_entropy(self.X @ plus, self.Y)
                                - alg.cross_entropy(self.X @ minus, self.Y)) / (2 * epsilon)
        analytic = alg.gradient(self.theta, self.X, self.Y)
        self.assertEqual(analytic.shape, self.theta.shape)
        np.testing.assert_allclose(analytic, numerical, rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(analytic.sum(axis=1), 0., atol=1e-14)

    def test_gd_update_and_no_in_place_change(self):
        before = self.theta.copy()
        actual = alg.gd_step(self.theta, .05, lambda t: 2 * t) # mu=0.05, gradient=2*theta
        np.testing.assert_allclose(actual, .90 * before, atol=1e-14)
        np.testing.assert_array_equal(self.theta, before)

    def test_momentum_gradient_location_and_update(self):
        before, previous = self.theta.copy(), self.theta.copy() - .02
        calls = []
        # theta t: before, theta_new, theta t-1：previous
        def grad(point): # G(A)=2A
            calls.append(point.copy()) # calls should be made with the current theta, not the previous theta
            return 2 * point
        # momentum: theta_new = theta - mu * (2theta) + 0.9 * (theta - previous) = theta - 0.1theta + 0.9 * 0.02 = 0.9theta + 0.018 
        actual = alg.momentum_step(self.theta, previous, .05, .9, grad)
        self.assertEqual(len(calls), 1) # grad only called once
        np.testing.assert_array_equal(calls[0], before)
        np.testing.assert_allclose(actual, .9 * before + .018, atol=1e-14)
        np.testing.assert_array_equal(self.theta, before)
        np.testing.assert_allclose(previous, before - .02, atol=1e-14)

    def test_nesterov_nonzero_extrapolation_and_update(self):
        # check whether nesterov step works correctly with nonzero extrapolation and calculate gradient at extrapolated point
        before, previous = self.theta.copy(), self.theta.copy() - .02
        # before: theta t, previous: theta t-1
        calls = []
        def grad(point): # check where nesterov is called to calculate gradient
            calls.append(point.copy())
            return 2 * point
        actual = alg.nesterov_step(self.theta, previous, .05, 3, grad)
        self.assertEqual(len(calls), 1)
        # At k=3, (k-1)/(k+2)=2/5. The point is NOT current theta.
        # Nesterov: w = theta + (3-1)/(3+2) * (theta - previous) = theta + 0.4 * 0.02 = theta + 0.008, then theta_new = w - mu * (2w) = w - 0.05 * 2w = w - 0.1w = 0.9w = 0.9(theta + 0.008) = 0.9theta + 0.0072
        np.testing.assert_allclose(calls[0], before + .008, atol=1e-14) # calculate gradient at w=theta + 0.4*0.02= theta + 0.08
        np.testing.assert_allclose(actual, .9 * (before + .008), atol=1e-14)
        np.testing.assert_array_equal(self.theta, before)
        np.testing.assert_allclose(previous, before - .02, atol=1e-14)

    def test_first_updates_coincide(self):
        # check first update, momentum and nesterov equals GD?
        previous = self.theta.copy()
        grad = lambda t: alg.gradient(t, self.X, self.Y)
        expected = alg.gd_step(self.theta, .05, grad)
        np.testing.assert_allclose(alg.momentum_step(self.theta, previous, .05, .9, grad), expected)
        np.testing.assert_allclose(alg.nesterov_step(self.theta, previous, .05, 1, grad), expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
