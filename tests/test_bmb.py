import unittest

import numpy as np

from nbody_uldm.bmb import sphere_moments


class BMBTests(unittest.TestCase):
    def test_transparent_sphere_and_angular_basis(self):
        s = 0.6
        result = sphere_moments(1.3, 1.7, boundary="finite", U=0, sigma_ratio=s)
        mu = np.array([-1., -0.3, 0., 1.])
        total = result.at_mu(mu)
        np.testing.assert_array_equal(total["field"], np.ones_like(mu))
        for component in total["gradient"].values():
            np.testing.assert_array_equal(component, np.zeros_like(mu))
        for families in (result.wind.scattered, result.tensor.scattered):
            for coefficients in families.values():
                np.testing.assert_array_equal(coefficients, np.zeros_like(coefficients))
        np.testing.assert_allclose(total["tensor"]["rr"], s*s + mu*mu)
        np.testing.assert_allclose(total["tensor"]["rtheta"], -mu*np.sqrt(1-mu*mu))
        np.testing.assert_allclose(total["tensor"]["thetatheta"], s*s+1-mu*mu)
        np.testing.assert_allclose(total["tensor"]["phiphi"], s*s)
        wind = result.wind.vacuum["r"][1]
        np.testing.assert_allclose(total["wind"]["theta"], -wind*np.sqrt(1-mu*mu))

    def test_selected_observables_chunking_and_replay(self):
        options = dict(boundary="finite", U=0.7, observables="gradient", nk=31)
        result = sphere_moments(1., 1.15, **options, chunk_size=7)
        self.assertIsNone(result.field)
        self.assertIsNone(result.wind)
        self.assertIsNone(result.tensor)
        self.assertEqual(set(result.at_mu(0.37)), {"gradient"})
        self.assertEqual(result.metadata["calculations"]["gradient"]["chunk_size"], 7)
        ref = sphere_moments(1., 1.15, **options)
        for component in result.gradient:
            np.testing.assert_allclose(result.gradient[component], ref.gradient[component], atol=3e-15)
        for method in ("matched", "archive"):
            with self.subTest(method=method):
                mono = sphere_moments(0.5, 1.15, boundary="dirichlet", L_max=0, method=method)
                self.assertEqual(mono.field.total.shape, (1,))
                self.assertEqual(mono.at_mu(0.3)["gradient"]["theta"], 0.)
                self.assertEqual(mono.metadata["method"], method)

    def test_rejects_ambiguous_inputs(self):
        invalid = [
            dict(boundary="finite"), dict(boundary="finite", U=-1),
            dict(boundary="finite", U=float("inf")), dict(boundary="dirichlet", U=1),
            dict(boundary="finite", U=1, method="archive"),
            dict(boundary="dirichlet", ell_max="archive"),
            dict(boundary="dirichlet", observables=["force"]),
            dict(boundary="dirichlet", L_max=6),
        ]
        for options in invalid:
            with self.subTest(options=options), self.assertRaises(ValueError):
                sphere_moments(1., 1.2, **options)
        with self.assertRaises(ValueError):
            sphere_moments(1., 1., boundary="dirichlet")
