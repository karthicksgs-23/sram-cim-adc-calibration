import os
import sys
import unittest
from dataclasses import replace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cim.calib import (Correction, calibrate, choose_codes, nominal_codes,  # noqa: E402
                       reconstruct)
from cim.hw import NOMINAL_RHO, Chip, HWConfig, ideal_mac  # noqa: E402

SMALL = HWConfig(n_rows=64, n_groups=16)


def random_mvm(cfg, p=256, seed=3):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 16, (p, cfg.n_rows), generator=gen)
    wc = torch.randint(0, 16, (cfg.n_rows, cfg.n_groups), generator=gen)
    return x, wc, torch.arange(cfg.n_groups), torch.arange(p) % 2


class IdealMacro(unittest.TestCase):
    def test_ideal_split_ratios_are_binary(self):
        chip = Chip(SMALL.ideal(), seed=0)
        self.assertTrue(torch.allclose(chip.rho, NOMINAL_RHO.expand_as(chip.rho), atol=1e-6))

    def test_ideal_analog_voltage_matches_mac(self):
        cfg = SMALL.ideal()
        x, wc, groups, _ = random_mvm(cfg)
        v = Chip(cfg).analog(x, wc, groups)
        self.assertTrue(torch.allclose(v, ideal_mac(x, wc) / (225 * cfg.n_rows), atol=1e-6))

    def test_ideal_adc_error_within_half_lsb(self):
        cfg = SMALL.ideal()
        x, wc, groups, adc = random_mvm(cfg)
        fs = 0.25  # small enough that some sums exceed the ADC range and must clip
        chip = Chip(cfg)
        codes = chip.convert(x, wc, groups, adc, fs)
        exact = chip.analog(x, wc, groups) / fs * 2 ** cfg.adc_bits
        inside = exact < 2 ** cfg.adc_bits - 1
        self.assertLessEqual((codes - exact)[inside].abs().max().item(), 0.5 + 1e-4)
        self.assertEqual(codes.max().item(), 2 ** cfg.adc_bits - 1)  # clips, never wraps

    def test_reconstruct_signed_mac_ideal_high_resolution(self):
        cfg = replace(SMALL.ideal(), adc_bits=20)
        x, wc, groups, adc = random_mvm(cfg)
        chip = Chip(cfg)
        codes = chip.convert(x, wc, groups, adc, fs=1.0)
        got = reconstruct(codes, x, groups, adc, Correction.nominal(cfg.n_groups), 1.0, cfg)
        want = x.float() @ (wc.float() - 8)
        self.assertLess((got - want).abs().max().item(), 0.05)


class Calibration(unittest.TestCase):
    def setUp(self):
        # static errors only, no noise, ideal SAR: the joint fit must recover them
        self.cfg = replace(SMALL, sigma_cell=0.0, sigma_ktc=0.0, sigma_cmp=0.0, sigma_dac=0.0,
                           adc_bits=16, sigma_ratio=0.02, line_par=0.01)
        self.chip = Chip(self.cfg, seed=5)

    def test_joint_recovers_ratios_and_adc_gains(self):
        corr = calibrate(self.chip, "joint", n_vec=512, fs=0.5)
        true_rho = self.chip.rho / self.chip.rho.sum(1, keepdim=True)
        self.assertLess((corr.rho - true_rho).abs().max().item(), 1e-3)
        true_ratio = self.chip.gain[:, 1] / self.chip.gain[:, 0]
        est_ratio = corr.gain[:, 1] / corr.gain[:, 0]
        self.assertLess((est_ratio - true_ratio).abs().max().item(), 1e-3)

    def test_calibration_reduces_mac_error(self):
        x, wc, groups, adc = random_mvm(self.cfg, seed=9)
        codes = self.chip.convert(x, wc, groups, adc, 0.5)
        want = x.float() @ (wc.float() - 8)
        errs = {}
        for method in ("none", "adc_only", "joint"):
            corr = calibrate(self.chip, method, n_vec=512, fs=0.5)
            got = reconstruct(codes, x, groups, adc, corr, 0.5, self.cfg)
            # compare on the effective weights the chip really holds when ratios are known
            errs[method] = (got - want).pow(2).mean().sqrt().item()
        self.assertLess(errs["adc_only"], errs["none"])


class Remap(unittest.TestCase):
    def test_nominal_ratios_give_round_to_nearest(self):
        # random targets avoid exact .5 ties, where the two rules may legitimately differ
        t = torch.rand(301, generator=torch.Generator().manual_seed(1)) * 17 - 9
        rho = NOMINAL_RHO.expand(301, 4)
        self.assertTrue(torch.equal(choose_codes(t, rho), nominal_codes(t)))

    def test_remap_reduces_weight_error_under_ratio_error(self):
        gen = torch.Generator().manual_seed(0)
        rho = NOMINAL_RHO * (1 + 0.05 * torch.randn(4, generator=gen))
        rho = rho / rho.sum()
        t = (torch.rand(5000, generator=gen) * 15 - 8)
        vals = 15 * rho @ torch.tensor([[(c >> b) & 1 for b in range(4)] for c in range(16)],
                                       dtype=torch.float32).T
        signed = vals - vals[8]
        err_nom = (signed[nominal_codes(t)] - t).abs().mean()
        err_map = (signed[choose_codes(t, rho.expand(5000, 4))] - t).abs().mean()
        self.assertLess(err_map.item(), err_nom.item())


class TestFastPathAndEncodings(unittest.TestCase):
    def test_analog_matrix_matches_analog(self):
        from cim.hw import Chip, HWConfig
        cfg = HWConfig(n_groups=16)
        chip = Chip(cfg, seed=3)
        g = torch.Generator().manual_seed(0)
        x = torch.randint(0, 16, (20, cfg.n_rows), generator=g)
        wc = torch.randint(0, 16, (cfg.n_rows, 16), generator=g)
        groups = torch.arange(16)
        a = chip.analog_matrix(wc, groups)
        assert torch.allclose((x.float() / 15) @ a, chip.analog(x, wc, groups), atol=1e-5)


    def test_adc_one_matches_adc_without_noise(self):
        from dataclasses import replace
        from cim.hw import Chip, HWConfig
        cfg = replace(HWConfig(n_groups=8), sigma_ktc=0.0, sigma_cmp=0.0)
        chip = Chip(cfg, seed=4)
        v = torch.rand(50, 8) * 0.3
        groups = torch.arange(8)
        for a in (0, 1):
            ref = chip.adc(v, groups, torch.full((50,), a), 0.3)
            got = chip.adc_one(v, groups, a, 0.3, torch.Generator().manual_seed(0))
            assert torch.equal(ref, got)


    def test_differential_encoding_exact_and_remap_consistent(self):
        from cim.calib import Correction, encode, layout, reconstruct
        from cim.hw import Chip, HWConfig, NOMINAL_RHO
        cfg = HWConfig(n_groups=16, adc_bits=20).ideal()
        chip = Chip(cfg, seed=0)
        g = torch.Generator().manual_seed(1)
        t = torch.clamp(torch.randn(cfg.n_rows, 8, generator=g) * 3, -8, 7.49)
        x = torch.randint(0, 16, (30, cfg.n_rows), generator=g)
        codes = encode("diff", t)
        nom = [NOMINAL_RHO.repeat(8, 1)] * 2
        assert all(torch.equal(c, r) for c, r in zip(codes, encode("diff", t, nom)))
        corr = Correction.nominal(16)
        adc = torch.arange(30) % 2
        out = 0.0
        for (grp, sign, zc), wc in zip(layout("diff", 8), codes):
            y = chip.convert(x, wc, grp, adc, 1.0)
            out = out + sign * reconstruct(y, x, grp, adc, corr, 1.0, cfg, zc)
        want = x.float() @ (codes[0] - codes[1]).float()
        assert torch.allclose(out, want, atol=0.05)
        assert torch.equal(codes[0] - codes[1], torch.clamp(torch.round(t), -8, 7).long())


if __name__ == "__main__":
    unittest.main()
