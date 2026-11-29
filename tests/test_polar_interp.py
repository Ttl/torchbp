#!/usr/bin/env python
import math
import torch
from torch.testing._internal.common_utils import TestCase
from torch.testing._internal.optests import opcheck
import torchbp
from torch import Tensor
import torch.nn.functional as F
from random import uniform
from conftest import requires_cuda


class TestPolarInterpLinear(TestCase):
    def sample_inputs(self, device, *, requires_grad=False, dtype=torch.float32):
        def make_tensor(size, dtype=dtype):
            x = torch.randn(
                size, device=device, requires_grad=requires_grad, dtype=dtype
            )
            return x

        def make_nondiff_tensor(size, dtype=dtype):
            return torch.randn(size, device=device, requires_grad=False, dtype=dtype)

        complex_dtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        nbatch = 2
        grid_polar = {"r": (10, 20), "theta": (-1, 1), "nr": 2, "ntheta": 2}
        grid_polar_new = {"r": (12, 18), "theta": (-0.8, 0.8), "nr": 3, "ntheta": 3}
        dorigin = 0.1 * make_tensor((nbatch, 3), dtype=dtype)
        args = {
            "img": make_tensor(
                (nbatch, grid_polar["nr"], grid_polar["ntheta"]), dtype=complex_dtype
            ),
            "dorigin": dorigin,
            "grid_polar": grid_polar,
            "fc": 6e9,
            "rotation": 0.3,
            "grid_polar_new": grid_polar_new,
            "z0": 2,
            "alias_fmod": uniform(0, 2 * torch.pi),
        }
        return [args]

    @requires_cuda
    def test_cpu_and_gpu_grad(self):
        samples = self.sample_inputs("cuda", requires_grad=True)
        for sample in samples:
            sample_cpu = {
                k: sample[k].detach().cpu()
                if isinstance(sample[k], torch.Tensor)
                else sample[k]
                for k in sample.keys()
            }
            for k in sample.keys():
                if isinstance(sample[k], torch.Tensor) and sample[k].requires_grad:
                    sample_cpu[k].requires_grad = True

            res_gpu = torchbp.ops.polar_interp_linear(**sample)
            loss_gpu = torch.mean(torch.abs(res_gpu))
            loss_gpu.backward()
            grads_gpu = [
                sample[k].cpu()
                for k in sample.keys()
                if isinstance(sample[k], torch.Tensor) and sample[k].requires_grad
            ]

            res_cpu = torchbp.ops.polar_interp_linear(**sample_cpu)
            loss_cpu = torch.mean(torch.abs(res_cpu))
            loss_cpu.backward()
            grads_cpu = [
                sample_cpu[k]
                for k in sample_cpu.keys()
                if isinstance(sample_cpu[k], torch.Tensor)
                and sample_cpu[k].requires_grad
            ]
            torch.testing.assert_close(grads_cpu, grads_gpu, atol=1e-3, rtol=1e-2)

    @requires_cuda
    def test_cpu_and_gpu(self):
        samples = self.sample_inputs("cuda")
        for sample in samples:
            res_gpu = torchbp.ops.polar_interp_linear(**sample).cpu()
            sample_cpu = {
                k: sample[k].cpu() if isinstance(sample[k], torch.Tensor) else sample[k]
                for k in sample.keys()
            }
            res_cpu = torchbp.ops.polar_interp_linear(**sample_cpu)
            torch.testing.assert_close(res_cpu, res_gpu, rtol=5e-4, atol=5e-4)

    def _test_gradients(self, device, dtype=torch.float32):
        samples = self.sample_inputs(device, requires_grad=True, dtype=dtype)
        eps = 1e-3 if dtype == torch.float32 else 1e-4
        rtol = 0.15 if dtype == torch.float32 else 0.05
        for args in samples:
            torch.autograd.gradcheck(
                torchbp.ops.polar_interp_linear,
                list(args.values()),
                eps=eps,  # This test is very sensitive to eps
                rtol=rtol,  # Also to rtol
            )

    def test_gradients_cpu(self):
        self._test_gradients("cpu")
        self._test_gradients("cpu", dtype=torch.float64)

    @requires_cuda
    def test_gradients_cuda(self):
        self._test_gradients("cuda")

    def _opcheck(self, device):
        from torchbp.ops.polar_interp import _prepare_polar_interp_linear_args

        samples = self.sample_inputs(device, requires_grad=True)
        samples.extend(self.sample_inputs(device, requires_grad=False))
        for args in samples:
            cpp_args = _prepare_polar_interp_linear_args(**args)
            opcheck(
                torch.ops.torchbp.polar_interp_linear,
                cpp_args,
                test_utils=["test_schema", "test_autograd_registration", "test_faketensor"]
            )

    def test_opcheck_cpu(self):
        self._opcheck("cpu")

    @requires_cuda
    def test_opcheck_cuda(self):
        self._opcheck("cuda")


class TestPolarToCartLinear(TestCase):
    def sample_inputs(self, device, *, requires_grad=False, dtype=torch.float32):
        def make_tensor(size, dtype=dtype):
            x = torch.randn(
                size, device=device, requires_grad=requires_grad, dtype=dtype
            )
            return x

        def make_nondiff_tensor(size, dtype=dtype):
            return torch.randn(size, device=device, requires_grad=False, dtype=dtype)

        complex_dtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        nbatch = 2
        grid_polar = {"r": (10, 20), "theta": (-1, 1), "nr": 2, "ntheta": 2}
        grid_cart = {"x": (12, 18), "y": (-5, 5), "nx": 3, "ny": 3}
        origin = 0.1 * make_tensor((nbatch, 3), dtype=dtype)
        origin[:, 2] += 4  # Offset height
        args = {
            "img": make_tensor(
                (nbatch, grid_polar["nr"], grid_polar["ntheta"]), dtype=complex_dtype
            ),
            "origin": origin,
            "grid_polar": grid_polar,
            "grid_cart": grid_cart,
            "fc": 6e9,
            "rotation": 0.1,
            "alias_fmod": uniform(0, 2 * torch.pi),
        }
        return [args]

    @requires_cuda
    def test_cpu_and_gpu_grad(self):
        samples = self.sample_inputs("cuda", requires_grad=True)
        for sample in samples:
            sample_cpu = {
                k: sample[k].detach().cpu()
                if isinstance(sample[k], torch.Tensor)
                else sample[k]
                for k in sample.keys()
            }
            for k in sample.keys():
                if isinstance(sample[k], torch.Tensor) and sample[k].requires_grad:
                    sample_cpu[k].requires_grad = True

            res_gpu = torchbp.ops.polar_to_cart_linear(**sample)
            loss_gpu = torch.mean(torch.abs(res_gpu))
            loss_gpu.backward()
            grads_gpu = [
                sample[k].cpu()
                for k in sample.keys()
                if isinstance(sample[k], torch.Tensor) and sample[k].requires_grad
            ]

            res_cpu = torchbp.ops.polar_to_cart_linear(**sample_cpu)
            loss_cpu = torch.mean(torch.abs(res_cpu))
            loss_cpu.backward()
            grads_cpu = [
                sample_cpu[k]
                for k in sample_cpu.keys()
                if isinstance(sample_cpu[k], torch.Tensor)
                and sample_cpu[k].requires_grad
            ]
            torch.testing.assert_close(grads_cpu, grads_gpu, atol=1e-3, rtol=1e-2)

    @requires_cuda
    def test_cpu_and_gpu(self):
        samples = self.sample_inputs("cuda")
        for sample in samples:
            res_gpu = torchbp.ops.polar_to_cart_linear(**sample).cpu()
            sample_cpu = {
                k: sample[k].cpu() if isinstance(sample[k], torch.Tensor) else sample[k]
                for k in sample.keys()
            }
            res_cpu = torchbp.ops.polar_to_cart_linear(**sample_cpu)
            torch.testing.assert_close(res_cpu, res_gpu, rtol=5e-4, atol=5e-4)

    def _test_gradients(self, device, dtype=torch.float32):
        samples = self.sample_inputs(device, requires_grad=True, dtype=dtype)
        eps = 5e-4 if dtype == torch.float32 else 1e-4
        rtol = 0.15 if dtype == torch.float32 else 0.05
        for args in samples:
            torch.autograd.gradcheck(
                torchbp.ops.polar_to_cart_linear,
                list(args.values()),
                eps=eps,  # This test is very sensitive to eps
                rtol=rtol,  # Also to rtol
            )

    def test_gradients_cpu(self):
        # float64 not tested: CPU forward supports only complex64/float32
        self._test_gradients("cpu")

    @requires_cuda
    def test_gradients_cuda(self):
        self._test_gradients("cuda")

    def _opcheck(self, device):
        from torchbp.ops.polar_interp import _prepare_polar_to_cart_linear_args

        samples = self.sample_inputs(device, requires_grad=True)
        samples.extend(self.sample_inputs(device, requires_grad=False))
        for args in samples:
            cpp_args = _prepare_polar_to_cart_linear_args(**args)
            opcheck(
                torch.ops.torchbp.polar_to_cart_linear,
                cpp_args,
                test_utils=["test_schema", "test_autograd_registration", "test_faketensor"]
            )

    def test_opcheck_cpu(self):
        self._opcheck("cpu")

    @requires_cuda
    def test_opcheck_cuda(self):
        self._opcheck("cuda")


class TestCartToPolarLinear(TestCase):
    def sample_inputs(self, device, *, requires_grad=False, dtype=torch.float32):
        def make_tensor(size, dtype=dtype):
            x = torch.randn(
                size, device=device, requires_grad=requires_grad, dtype=dtype
            )
            return x

        def make_nondiff_tensor(size, dtype=dtype):
            return torch.randn(size, device=device, requires_grad=False, dtype=dtype)

        complex_dtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        nbatch = 2
        grid_cart = {"x": (12, 18), "y": (-5, 5), "nx": 3, "ny": 3}
        grid_polar = {"r": (10, 20), "theta": (-1, 1), "nr": 2, "ntheta": 2}
        origin = 0.1 * make_tensor((nbatch, 3), dtype=dtype)
        origin[:, 2] += 4  # Offset height
        args = {
            "img": make_tensor(
                (nbatch, grid_cart["nx"], grid_cart["ny"]), dtype=complex_dtype
            ),
            "origin": origin,
            "grid_cart": grid_cart,
            "grid_polar": grid_polar,
            "fc": 6e9,
            "rotation": 0.1,
            "alias_fmod": uniform(0, 2 * torch.pi),
        }
        return [args]

    @requires_cuda
    def test_cpu_and_gpu_grad(self):
        samples = self.sample_inputs("cuda", requires_grad=True)
        for sample in samples:
            sample_cpu = {
                k: sample[k].detach().cpu()
                if isinstance(sample[k], torch.Tensor)
                else sample[k]
                for k in sample.keys()
            }
            for k in sample.keys():
                if isinstance(sample[k], torch.Tensor) and sample[k].requires_grad:
                    sample_cpu[k].requires_grad = True

            res_gpu = torchbp.ops.cart_to_polar_linear(**sample)
            loss_gpu = torch.mean(torch.abs(res_gpu))
            loss_gpu.backward()
            grads_gpu = [
                sample[k].cpu()
                for k in sample.keys()
                if isinstance(sample[k], torch.Tensor) and sample[k].requires_grad
            ]

            res_cpu = torchbp.ops.cart_to_polar_linear(**sample_cpu)
            loss_cpu = torch.mean(torch.abs(res_cpu))
            loss_cpu.backward()
            grads_cpu = [
                sample_cpu[k]
                for k in sample_cpu.keys()
                if isinstance(sample_cpu[k], torch.Tensor)
                and sample_cpu[k].requires_grad
            ]
            torch.testing.assert_close(grads_cpu, grads_gpu, atol=1e-3, rtol=1e-2)

    @requires_cuda
    def test_cpu_and_gpu(self):
        samples = self.sample_inputs("cuda")
        for sample in samples:
            res_gpu = torchbp.ops.cart_to_polar_linear(**sample).cpu()
            sample_cpu = {
                k: sample[k].cpu() if isinstance(sample[k], torch.Tensor) else sample[k]
                for k in sample.keys()
            }
            res_cpu = torchbp.ops.cart_to_polar_linear(**sample_cpu)
            torch.testing.assert_close(res_cpu, res_gpu, rtol=5e-4, atol=5e-4)

    def test_inverse_of_polar_to_cart(self):
        # polar -> cart -> polar round trip on a smooth image recovers the
        # input away from the grid edges.
        device = "cpu"
        grid_polar = {"r": (50.0, 100.0), "theta": (-0.5, 0.5), "nr": 128, "ntheta": 128}
        grid_cart = {"x": (60.0, 90.0), "y": (-25.0, 25.0), "nx": 512, "ny": 512}
        fc = 6e9

        # Bandlimited smooth complex image on the polar grid
        img = torch.randn(16, 16, dtype=torch.complex64, device=device)
        img = torch.fft.ifft2(F.pad(torch.fft.fft2(img), (0, 112, 0, 112)))
        img = img / img.abs().max()

        origin = torch.tensor([0.0, 0.0, 30.0], device=device)
        cart = torchbp.ops.polar_to_cart(img, origin, grid_polar, grid_cart, fc)
        back = torchbp.ops.cart_to_polar(cart[0], origin, grid_cart, grid_polar, fc)

        r = torch.linspace(*grid_polar["r"], grid_polar["nr"] + 1)[:-1]
        t = torch.linspace(*grid_polar["theta"], grid_polar["ntheta"] + 1)[:-1]
        rg, tg = torch.meshgrid(r, t, indexing="ij")
        x = rg * torch.sqrt(1 - tg**2)
        y = rg * tg
        mask = (x > 62) & (x < 88) & (y > -23) & (y < 23)
        err = (back[0] - img).abs()[mask].max().item()
        self.assertLess(err, 0.05)

    def _test_gradients(self, device, dtype=torch.float32):
        samples = self.sample_inputs(device, requires_grad=True, dtype=dtype)
        eps = 5e-4 if dtype == torch.float32 else 1e-4
        rtol = 0.15 if dtype == torch.float32 else 0.05
        for args in samples:
            torch.autograd.gradcheck(
                torchbp.ops.cart_to_polar_linear,
                list(args.values()),
                eps=eps,  # This test is very sensitive to eps
                rtol=rtol,  # Also to rtol
            )

    def test_gradients_cpu(self):
        # float64 not tested: CPU forward supports only complex64/float32
        self._test_gradients("cpu")

    @requires_cuda
    def test_gradients_cuda(self):
        self._test_gradients("cuda")

    def _opcheck(self, device):
        from torchbp.ops.polar_interp import _prepare_cart_to_polar_linear_args

        samples = self.sample_inputs(device, requires_grad=True)
        samples.extend(self.sample_inputs(device, requires_grad=False))
        for args in samples:
            cpp_args = _prepare_cart_to_polar_linear_args(**args)
            opcheck(
                torch.ops.torchbp.cart_to_polar_linear,
                cpp_args,
                test_utils=["test_schema", "test_autograd_registration", "test_faketensor"]
            )

    def test_opcheck_cpu(self):
        self._opcheck("cpu")

    @requires_cuda
    def test_opcheck_cuda(self):
        self._opcheck("cuda")


class TestDivMul2DInterpLinear(TestCase):
    def sample_inputs_div(self, device, *, requires_grad=False, dtype=torch.complex64):
        def make_tensor(size, dtype=dtype):
            x = torch.randn(
                size, device=device, requires_grad=requires_grad, dtype=dtype
            )
            return x

        args = {
            "img1": make_tensor((2, 5, 5), dtype=dtype),
            "img2": make_tensor((2, 3, 3), dtype=dtype),
        }
        return [args]

    def sample_inputs_mul(self, device, *, requires_grad=False, dtype=torch.complex64):
        def make_tensor(size, dtype=dtype):
            x = torch.randn(
                size, device=device, requires_grad=requires_grad, dtype=dtype
            )
            return x

        args = {
            "img1": make_tensor((2, 5, 5), dtype=dtype),
            "img2": make_tensor((2, 3, 3), dtype=dtype),
        }
        return [args]

    def _opcheck_div(self, device):
        samples = self.sample_inputs_div(device, requires_grad=False)
        for args in samples:
            img1 = args["img1"]
            img2 = args["img2"]
            nbatch = 1 if img1.dim() == 2 else img1.shape[0]
            na0, na1 = img1.shape[-2], img1.shape[-1]
            nb0, nb1 = img2.shape[-2], img2.shape[-1]

            # Only test schema - no gradient support for this op
            opcheck(
                torch.ops.torchbp.div_2d_interp_linear,
                (img1, img2, nbatch, na0, na1, nb0, nb1),
                test_utils=["test_schema"]
            )

    def _opcheck_mul(self, device):
        samples = self.sample_inputs_mul(device, requires_grad=False)
        for args in samples:
            img1 = args["img1"]
            img2 = args["img2"]
            nbatch = 1 if img1.dim() == 2 else img1.shape[0]
            na0, na1 = img1.shape[-2], img1.shape[-1]
            nb0, nb1 = img2.shape[-2], img2.shape[-1]

            # Only test schema - no gradient support for this op
            opcheck(
                torch.ops.torchbp.mul_2d_interp_linear,
                (img1, img2, nbatch, na0, na1, nb0, nb1),
                test_utils=["test_schema"]
            )

    def test_opcheck_div_cpu(self):
        self._opcheck_div("cpu")

    @requires_cuda
    def test_opcheck_div_cuda(self):
        self._opcheck_div("cuda")

    def test_opcheck_mul_cpu(self):
        self._opcheck_mul("cpu")

    @requires_cuda
    def test_opcheck_mul_cuda(self):
        self._opcheck_mul("cuda")

    def test_cpu_matching_shape(self):
        """With matching shapes the op reduces to plain elementwise mul/div.

        The interpolation maps output index i to b[i*(N-1)/(N-1)] = b[i], so
        interior pixels match exactly. The last row/col differ because the CUDA
        kernel clamps the source index to N-2 (replicated on the CPU side), so
        compare only the interior.
        """
        for b_dtype in (torch.complex64, torch.float32):
            a = torch.randn(2, 8, 8, dtype=torch.complex64)
            b = torch.randn(2, 8, 8, dtype=b_dtype)
            mul = torchbp.ops.mul_2d_interp_linear(a, b)
            torch.testing.assert_close(mul[:, :-1, :-1], (a * b)[:, :-1, :-1])
            div = torchbp.ops.div_2d_interp_linear(a, b)
            torch.testing.assert_close(div[:, :-1, :-1], (a / b)[:, :-1, :-1])

    @requires_cuda
    def test_cpu_cuda_div(self):
        for args in self.sample_inputs_div("cpu"):
            img1, img2 = args["img1"], args["img2"]
            out_cpu = torchbp.ops.div_2d_interp_linear(img1, img2)
            out_gpu = torchbp.ops.div_2d_interp_linear(img1.cuda(), img2.cuda()).cpu()
            torch.testing.assert_close(out_cpu, out_gpu, rtol=1e-4, atol=1e-5)

    @requires_cuda
    def test_cpu_cuda_mul(self):
        for args in self.sample_inputs_mul("cpu"):
            img1, img2 = args["img1"], args["img2"]
            out_cpu = torchbp.ops.mul_2d_interp_linear(img1, img2)
            out_gpu = torchbp.ops.mul_2d_interp_linear(img1.cuda(), img2.cuda()).cpu()
            torch.testing.assert_close(out_cpu, out_gpu, rtol=1e-4, atol=1e-5)

    @requires_cuda
    def test_cpu_cuda_mul_mixed_dtype(self):
        """Complex image times a real weight map (the polarimetry calibration path)."""
        a = torch.randn(2, 5, 5, dtype=torch.complex64)
        b = torch.randn(2, 3, 3, dtype=torch.float32)
        out_cpu = torchbp.ops.mul_2d_interp_linear(a, b)
        out_gpu = torchbp.ops.mul_2d_interp_linear(a.cuda(), b.cuda()).cpu()
        torch.testing.assert_close(out_cpu, out_gpu, rtol=1e-4, atol=1e-5)


class TestFFBPMerge2Poly(TestCase):
    """Test polynomial approximation version against reference Knab implementation."""

    def sample_inputs(self, device, *, dtype=torch.float32):
        def make_tensor(size, dtype=dtype):
            return torch.randn(size, device=device, dtype=dtype)

        complex_dtype = torch.complex64 if dtype == torch.float32 else torch.complex128

        # Create two polar grid images with slightly different grids
        grid_polar0 = {"r": (100, 200), "theta": (-0.8, 0.8), "nr": 50, "ntheta": 40}
        grid_polar1 = {"r": (105, 195), "theta": (-0.75, 0.75), "nr": 48, "ntheta": 38}
        grid_polar_new = {"r": (100, 200), "theta": (-0.8, 0.8), "nr": 60, "ntheta": 50}

        img0 = make_tensor((grid_polar0["nr"], grid_polar0["ntheta"]), dtype=complex_dtype)
        img1 = make_tensor((grid_polar1["nr"], grid_polar1["ntheta"]), dtype=complex_dtype)
        dorigin0 = 0.1 * make_tensor((3,), dtype=dtype)
        dorigin1 = 0.1 * make_tensor((3,), dtype=dtype)

        args = {
            "img0": img0,
            "img1": img1,
            "dorigin0": dorigin0,
            "dorigin1": dorigin1,
            "grid_polars": [grid_polar0, grid_polar1],
            "fc": 10e9,
            "grid_polar_new": grid_polar_new,
            "z0": 1.0,
            "order": 6,
            "oversample": 1.5,
            "alias": False,
            "alias_fmod": 0.0,
            "output_alias": True,
        }
        return [args]

    def _poly_vs_knab_reference(self, device):
        """Compare polynomial approximation against reference Knab implementation."""
        samples = self.sample_inputs(device)

        for args in samples:
            # Run reference Knab implementation
            result_knab = torchbp.ops.ffbp_merge2_knab(**args)

            # Run polynomial approximation version
            result_poly = torchbp.ops.ffbp_merge2_poly(**args)

            # They should be reasonably close (polynomial is an approximation)
            # The polynomial trades accuracy for speed
            # Allow for moderate differences due to approximation
            torch.testing.assert_close(
                result_poly,
                result_knab,
                rtol=0.05,
                atol=1e-3
            )

    def test_poly_vs_knab_reference_cpu(self):
        self._poly_vs_knab_reference("cpu")

    @requires_cuda
    def test_poly_vs_knab_reference(self):
        self._poly_vs_knab_reference("cuda")

    @requires_cuda
    def test_poly_with_precomputed_coefs(self):
        """Test that precomputed polynomial coefficients give same result."""
        samples = self.sample_inputs("cuda")

        for args in samples:
            # Compute polynomial coefficients once
            from torchbp.ops.polar_interp import compute_knab_poly_coefs_full
            poly_coefs = compute_knab_poly_coefs_full(args["order"], args["oversample"])

            # Run with automatic coefficient computation
            result_auto = torchbp.ops.ffbp_merge2_poly(**args)

            # Run with precomputed coefficients
            result_precomp = torchbp.ops.ffbp_merge2_poly(**args, poly_coefs=poly_coefs)

            # Should be identical
            torch.testing.assert_close(result_precomp, result_auto)

    @requires_cuda
    def test_different_orders(self):
        """Test polynomial approximation with different interpolation orders."""
        samples = self.sample_inputs("cuda")

        for args in samples:
            for order in [4, 6, 8]:
                args_order = args.copy()
                args_order["order"] = order

                # Should not raise an error
                result = torchbp.ops.ffbp_merge2_poly(**args_order)

                # Check output shape
                expected_shape = (
                    args["grid_polar_new"]["nr"],
                    args["grid_polar_new"]["ntheta"]
                )
                self.assertEqual(result.shape, expected_shape)


class TestFFBPMerge2PolyWeighted(TestCase):
    """Test antenna-pattern-weighted polynomial FFBP merge (ffbp_merge2_poly_weighted op)."""

    def _make_inputs(self, device):
        from torchbp.ops import compute_subaperture_illumination

        torch.manual_seed(0)
        nsweeps = 8
        g = torch.ones(16, 16, device=device, dtype=torch.float32)
        g_extent = [-0.5, -1.0, 0.5, 1.0]
        grid0 = {"r": (100, 200), "theta": (-0.8, 0.8), "nr": 50, "ntheta": 40}
        grid1 = {"r": (105, 195), "theta": (-0.75, 0.75), "nr": 48, "ntheta": 38}
        grid_new = {"r": (100, 200), "theta": (-0.8, 0.8), "nr": 60, "ntheta": 50}

        def illum(grid):
            pos = torch.randn(nsweeps, 3, device=device, dtype=torch.float32)
            att = torch.zeros(nsweeps, 3, device=device, dtype=torch.float32)
            return compute_subaperture_illumination(
                pos, att, g, g_extent, grid, decimation=1
            )

        w1_0, w2_0 = illum(grid0)
        w1_1, w2_1 = illum(grid1)
        img0 = torch.randn(grid0["nr"], grid0["ntheta"], device=device, dtype=torch.complex64)
        img1 = torch.randn(grid1["nr"], grid1["ntheta"], device=device, dtype=torch.complex64)
        dorigin0 = 0.1 * torch.randn(3, device=device, dtype=torch.float32)
        dorigin1 = 0.1 * torch.randn(3, device=device, dtype=torch.float32)
        return dict(
            img0=img0, img1=img1, dorigin0=dorigin0, dorigin1=dorigin1,
            grid_polars=[grid0, grid1], fc=10e9, grid_polar_new=grid_new,
            z0=1.0, order=6, oversample=1.5,
            w1_map0=w1_0, w2_map0=w2_0, weight_grid0=grid0,
            w1_map1=w1_1, w2_map1=w2_1, weight_grid1=grid1,
            output_weight_map=False,
        ), grid_new

    def _test_basic(self, device):
        from torchbp.ops import ffbp_merge2_poly_weighted

        args, grid_new = self._make_inputs(device)
        merged, w1_out, w2_out, weight_grid = ffbp_merge2_poly_weighted(**args)
        self.assertEqual(tuple(merged.shape), (grid_new["nr"], grid_new["ntheta"]))
        self.assertFalse(torch.isnan(merged).any())
        self.assertFalse(torch.isinf(merged).any())
        # No weight map requested
        self.assertIsNone(w1_out)
        self.assertIsNone(w2_out)

    def test_basic_cpu(self):
        self._test_basic("cpu")

    @requires_cuda
    def test_basic_cuda(self):
        self._test_basic("cuda")

    @requires_cuda
    def test_cpu_and_gpu(self):
        from torchbp.ops import ffbp_merge2_poly_weighted

        args_gpu, _ = self._make_inputs("cuda")
        merged_gpu, *_ = ffbp_merge2_poly_weighted(**args_gpu)

        def to_cpu(v):
            return v.cpu() if isinstance(v, torch.Tensor) else v

        args_cpu = {k: to_cpu(v) for k, v in args_gpu.items()}
        merged_cpu, *_ = ffbp_merge2_poly_weighted(**args_cpu)
        # The polynomial-Knab kernel is an approximation, and CPU (plain float
        # Horner) vs CUDA (__fmaf_rn + --use_fast_math) diverge at the ULP level
        # per term. Compounded over the kernel taps and amplified by the
        # weighted-merge normalization, a handful of low-magnitude pixels reach
        # ~0.02 absolute difference. Use an atol matching that approximation
        # envelope (cf. the atol=1e-3, rtol=0.05 poly-vs-knab tolerance above).
        torch.testing.assert_close(merged_cpu, merged_gpu.cpu(), atol=3e-2, rtol=5e-2)


class TestPolarInterpLanczos(TestCase):
    def sample_inputs(self, device, *, requires_grad=False):
        def make_tensor(size, dtype=torch.float32):
            x = torch.randn(
                size, device=device, requires_grad=False, dtype=dtype
            )
            return x

        grid = {"r": (1, 10), "theta": (-0.9, 0.9), "nr": 8, "ntheta": 8}
        grid_new = {"r": (1, 10), "theta": (-0.9, 0.9), "nr": 16, "ntheta": 16}
        args = {
            "img": make_tensor((8, 8), dtype=torch.complex64),
            "dorigin": make_tensor((3,), dtype=torch.float32) * 0.1,
            "grid_polar": grid,
            "fc": 6e9,
            "rotation": 0.0,
            "grid_polar_new": grid_new,
            "z0": 0.0,
            "order": 6,
            "alias_fmod": 0.0,
        }
        return [args]

    def _opcheck(self, device):
        samples = self.sample_inputs(device, requires_grad=False)
        for args in samples:
            # Prepare C++ operator arguments
            img = args["img"]
            dorigin = args["dorigin"]
            fc = args["fc"]
            rotation = args["rotation"]
            z0 = args["z0"]
            order = args["order"]
            alias_fmod = args["alias_fmod"]

            grid = args["grid_polar"]
            r1_0, r1_1 = grid["r"]
            theta1_0, theta1_1 = grid["theta"]
            ntheta1 = grid["ntheta"]
            nr1 = grid["nr"]
            dtheta1 = (theta1_1 - theta1_0) / ntheta1
            dr1 = (r1_1 - r1_0) / nr1

            grid_new = args["grid_polar_new"]
            r3_0, r3_1 = grid_new["r"]
            theta3_0, theta3_1 = grid_new["theta"]
            ntheta3 = grid_new["ntheta"]
            nr3 = grid_new["nr"]
            dtheta3 = (theta3_1 - theta3_0) / ntheta3
            dr3 = (r3_1 - r3_0) / nr3

            nbatch = 1

            cpp_args = (img, dorigin, nbatch, rotation, fc,
                       r1_0, dr1, theta1_0, dtheta1, nr1, ntheta1,
                       r3_0, dr3, theta3_0, dtheta3, nr3, ntheta3,
                       z0, order, alias_fmod)

            opcheck(
                torch.ops.torchbp.polar_interp_lanczos,
                cpp_args,
                test_utils=["test_schema"]
            )

    def test_opcheck_cpu(self):
        self._opcheck("cpu")

    @requires_cuda
    def test_opcheck_cuda(self):
        self._opcheck("cuda")


class TestPolarToCartLanczos(TestCase):
    def sample_inputs(self, device, *, requires_grad=False):
        def make_tensor(size, dtype=torch.float32):
            x = torch.randn(
                size, device=device, requires_grad=False, dtype=dtype
            )
            return x

        grid_polar = {"r": (1, 10), "theta": (-0.9, 0.9), "nr": 8, "ntheta": 8}
        grid_cart = {"x": (-5, 5), "y": (-5, 5), "nx": 16, "ny": 16}
        args = {
            "img": make_tensor((8, 8), dtype=torch.complex64),
            "origin": make_tensor((3,), dtype=torch.float32) * 0.1,
            "grid_polar": grid_polar,
            "grid_cart": grid_cart,
            "fc": 6e9,
            "rotation": 0.0,
            "alias_fmod": 0.0,
            "order": 6,
        }
        return [args]

    def _opcheck(self, device):
        samples = self.sample_inputs(device, requires_grad=False)
        for args in samples:
            # Prepare C++ operator arguments
            img = args["img"]
            origin = args["origin"]
            fc = args["fc"]
            rotation = args["rotation"]
            alias_fmod = args["alias_fmod"]
            order = args["order"]

            grid_polar = args["grid_polar"]
            r0, r1 = grid_polar["r"]
            theta0, theta1 = grid_polar["theta"]
            ntheta = grid_polar["ntheta"]
            nr = grid_polar["nr"]
            dtheta = (theta1 - theta0) / ntheta
            dr = (r1 - r0) / nr

            grid_cart = args["grid_cart"]
            x0, x1 = grid_cart["x"]
            y0, y1 = grid_cart["y"]
            nx = grid_cart["nx"]
            ny = grid_cart["ny"]
            dx = (x1 - x0) / nx
            dy = (y1 - y0) / ny

            nbatch = 1

            cpp_args = (img, origin, nbatch, rotation, fc,
                       r0, dr, theta0, dtheta, nr, ntheta,
                       x0, y0, dx, dy, nx, ny, alias_fmod, order)

            opcheck(
                torch.ops.torchbp.polar_to_cart_lanczos,
                cpp_args,
                test_utils=["test_schema"]
            )

    def test_opcheck_cpu(self):
        self._opcheck("cpu")

    @requires_cuda
    def test_opcheck_cuda(self):
        self._opcheck("cuda")


class TestCartToPolarLanczos(TestCase):
    """
    Covers the schema, CPU/CUDA equivalence, and the two properties: it must
    invert ``polar_to_cart_lanczos`` and it must agree with the linear variant
    on a well-oversampled smooth image.
    """

    def sample_inputs(self, device):
        def make_tensor(size, dtype=torch.float32):
            return torch.randn(size, device=device, dtype=dtype)

        nbatch = 2
        grid_cart = {"x": (12, 18), "y": (-5, 5), "nx": 24, "ny": 24}
        grid_polar = {"r": (10, 20), "theta": (-0.5, 0.5), "nr": 12,
                      "ntheta": 12}
        origin = 0.1 * make_tensor((nbatch, 3))
        origin[:, 2] += 4  # Offset height
        args = {
            "img": make_tensor(
                (nbatch, grid_cart["nx"], grid_cart["ny"]),
                dtype=torch.complex64),
            "origin": origin,
            "grid_cart": grid_cart,
            "grid_polar": grid_polar,
            "fc": 6e9,
            "rotation": 0.1,
            "alias_fmod": uniform(0, 2 * torch.pi),
            "order": 6,
        }
        return [args]

    def _opcheck(self, device):
        for args in self.sample_inputs(device):
            grid_cart = args["grid_cart"]
            x0, x1 = grid_cart["x"]
            y0, y1 = grid_cart["y"]
            nx, ny = grid_cart["nx"], grid_cart["ny"]
            dx = (x1 - x0) / nx
            dy = (y1 - y0) / ny

            grid_polar = args["grid_polar"]
            r0, r1 = grid_polar["r"]
            theta0, theta1 = grid_polar["theta"]
            nr, ntheta = grid_polar["nr"], grid_polar["ntheta"]
            dr = (r1 - r0) / nr
            dtheta = (theta1 - theta0) / ntheta

            cpp_args = (args["img"], args["origin"], 2, args["rotation"],
                        args["fc"], x0, y0, dx, dy, nx, ny,
                        r0, dr, theta0, dtheta, nr, ntheta,
                        args["alias_fmod"], args["order"])
            # test_schema only: like every other lanczos op in this file,
            # cart_to_polar_lanczos has no register_fake kernel (only the
            # *_linear ops do), so test_faketensor cannot pass.
            opcheck(
                torch.ops.torchbp.cart_to_polar_lanczos,
                cpp_args,
                test_utils=["test_schema"],
            )

    def test_opcheck_cpu(self):
        self._opcheck("cpu")

    @requires_cuda
    def test_opcheck_cuda(self):
        self._opcheck("cuda")

    def _shape_and_finite(self, device):
        for args in self.sample_inputs(device):
            out = torchbp.ops.cart_to_polar_lanczos(**args)
            self.assertEqual(
                tuple(out.shape),
                (args["img"].shape[0], args["grid_polar"]["nr"],
                 args["grid_polar"]["ntheta"]))
            self.assertTrue(torch.isfinite(out).all())

    def test_shape_cpu(self):
        self._shape_and_finite("cpu")

    @requires_cuda
    def test_shape_cuda(self):
        self._shape_and_finite("cuda")

    @requires_cuda
    def test_cpu_and_gpu(self):
        for sample in self.sample_inputs("cuda"):
            res_gpu = torchbp.ops.cart_to_polar_lanczos(**sample).cpu()
            sample_cpu = {
                k: v.cpu() if isinstance(v, Tensor) else v
                for k, v in sample.items()
            }
            res_cpu = torchbp.ops.cart_to_polar_lanczos(**sample_cpu)
            torch.testing.assert_close(res_cpu, res_gpu, rtol=5e-4, atol=5e-4)

    def _round_trip(self, device):
        # polar -> cart -> polar on a smooth bandlimited image recovers the
        # input away from the grid edges, as for the linear variant.
        grid_polar = {"r": (50.0, 100.0), "theta": (-0.5, 0.5), "nr": 128,
                      "ntheta": 128}
        grid_cart = {"x": (60.0, 90.0), "y": (-25.0, 25.0), "nx": 512,
                     "ny": 512}
        fc = 6e9

        torch.manual_seed(0)
        img = torch.randn(16, 16, dtype=torch.complex64).to(device)
        img = torch.fft.ifft2(F.pad(torch.fft.fft2(img), (0, 112, 0, 112)))
        img = img / img.abs().max()

        origin = torch.tensor([0.0, 0.0, 30.0], device=device)
        cart = torchbp.ops.polar_to_cart_lanczos(
            img, origin, grid_polar, grid_cart, fc)
        back = torchbp.ops.cart_to_polar_lanczos(
            cart[0], origin, grid_cart, grid_polar, fc)

        r = torch.linspace(*grid_polar["r"], grid_polar["nr"] + 1)[:-1]
        t = torch.linspace(
            *grid_polar["theta"], grid_polar["ntheta"] + 1)[:-1]
        rg, tg = torch.meshgrid(r, t, indexing="ij")
        x = rg * torch.sqrt(1 - tg**2)
        y = rg * tg
        mask = ((x > 62) & (x < 88) & (y > -23) & (y < 23)).to(device)
        err = (back[0] - img).abs()[mask].max().item()
        self.assertLess(err, 0.05)

    def test_inverse_of_polar_to_cart_cpu(self):
        self._round_trip("cpu")

    @requires_cuda
    def test_inverse_of_polar_to_cart_cuda(self):
        self._round_trip("cuda")

    def _matches_linear(self, device):
        # Both kernels must recover the same polar image from a Cartesian
        # image that actually carries the range carrier they demodulate
        # (a carrier-free image is not a valid input: the taps are
        # demodulated before summing, so they cancel by position).
        # Note lanczos is not the more
        # accurate of the two here (~1e-2 vs ~3e-3): the Cartesian grid is
        # 4x oversampled relative to the polar one, where linear is already
        # near-exact, while the wider 6-tap kernel reaches into cells over
        # which the demodulated signal is no longer flat.
        grid_polar = {"r": (50.0, 100.0), "theta": (-0.5, 0.5), "nr": 128,
                      "ntheta": 128}
        grid_cart = {"x": (60.0, 90.0), "y": (-25.0, 25.0), "nx": 512,
                     "ny": 512}
        fc = 6e9

        torch.manual_seed(0)
        img = torch.randn(16, 16, dtype=torch.complex64).to(device)
        img = torch.fft.ifft2(F.pad(torch.fft.fft2(img), (0, 112, 0, 112)))
        img = img / img.abs().max()
        origin = torch.tensor([0.0, 0.0, 30.0], device=device)

        cart = torchbp.ops.polar_to_cart_lanczos(
            img, origin, grid_polar, grid_cart, fc)[0]

        r = torch.linspace(*grid_polar["r"], grid_polar["nr"] + 1)[:-1]
        t = torch.linspace(
            *grid_polar["theta"], grid_polar["ntheta"] + 1)[:-1]
        rg, tg = torch.meshgrid(r, t, indexing="ij")
        x = rg * torch.sqrt(1 - tg**2)
        y = rg * tg
        mask = ((x > 62) & (x < 88) & (y > -23) & (y < 23)).to(device)

        def recover(fn):
            return fn(cart, origin, grid_cart, grid_polar, fc)[0]

        lan = recover(torchbp.ops.cart_to_polar_lanczos)
        lin = recover(torchbp.ops.cart_to_polar_linear)
        e_lan = (lan - img).abs()[mask].max().item()
        e_lin = (lin - img).abs()[mask].max().item()
        self.assertLess(e_lan, 0.05, f"lanczos round-trip err {e_lan:.3e}")
        self.assertLess(e_lin, 0.05, f"linear round-trip err {e_lin:.3e}")
        # The two must land on the same image, not merely both be small:
        # a wrong origin, rotation or carrier sign in the lanczos kernel
        # separates them well beyond their individual errors.
        diff = (lan - lin).abs()[mask].max().item()
        self.assertLess(diff, 0.02,
                        f"lanczos vs linear differ by {diff:.3e}")

    def test_matches_linear_cpu(self):
        self._matches_linear("cpu")

    @requires_cuda
    def test_matches_linear_cuda(self):
        self._matches_linear("cuda")


class TestFFBPMerge2Lanczos(TestCase):
    def sample_inputs(self, device, *, requires_grad=False):
        def make_tensor(size, dtype=torch.float32):
            x = torch.randn(
                size, device=device, requires_grad=False, dtype=dtype
            )
            return x

        grid0 = {"r": (1, 10), "theta": (-0.9, 0.9), "nr": 8, "ntheta": 8}
        grid1 = {"r": (1, 10), "theta": (-0.9, 0.9), "nr": 8, "ntheta": 8}
        grid_new = {"r": (1, 10), "theta": (-0.9, 0.9), "nr": 16, "ntheta": 16}
        args = {
            "img0": make_tensor((8, 8), dtype=torch.complex64),
            "img1": make_tensor((8, 8), dtype=torch.complex64),
            "dorigin0": make_tensor((3,), dtype=torch.float32) * 0.1,
            "dorigin1": make_tensor((3,), dtype=torch.float32) * 0.1,
            "grid_polars": [grid0, grid1],
            "fc": 6e9,
            "grid_polar_new": grid_new,
            "z0": 0.0,
            "order": 6,
            "alias": False,
            "alias_fmod": 0.0,
            "output_alias": True,
        }
        return [args]

    def _opcheck(self, device):
        samples = self.sample_inputs(device, requires_grad=False)
        for args in samples:
            # Prepare C++ operator arguments
            img0 = args["img0"]
            img1 = args["img1"]
            dorigin0 = args["dorigin0"]
            dorigin1 = args["dorigin1"]
            fc = args["fc"]
            z0 = args["z0"]
            order = args["order"]
            alias = args["alias"]
            alias_fmod = args["alias_fmod"]
            output_alias = args["output_alias"]

            nimages = 2
            r0 = torch.zeros(nimages, dtype=torch.float32, device=device)
            dr0 = torch.zeros(nimages, dtype=torch.float32, device=device)
            theta0 = torch.zeros(nimages, dtype=torch.float32, device=device)
            dtheta0 = torch.zeros(nimages, dtype=torch.float32, device=device)
            Nr0 = torch.zeros(nimages, dtype=torch.int32, device=device)
            Ntheta0 = torch.zeros(nimages, dtype=torch.int32, device=device)

            for i, grid in enumerate(args["grid_polars"]):
                r1_0, r1_1 = grid["r"]
                theta1_0, theta1_1 = grid["theta"]
                ntheta1 = grid["ntheta"]
                nr1 = grid["nr"]
                dtheta1 = (theta1_1 - theta1_0) / ntheta1
                dr1 = (r1_1 - r1_0) / nr1
                r0[i] = r1_0
                dr0[i] = dr1
                theta0[i] = theta1_0
                dtheta0[i] = dtheta1
                Nr0[i] = nr1
                Ntheta0[i] = ntheta1

            grid_new = args["grid_polar_new"]
            r3_0, r3_1 = grid_new["r"]
            theta3_0, theta3_1 = grid_new["theta"]
            ntheta3 = grid_new["ntheta"]
            nr3 = grid_new["nr"]
            dtheta3 = (theta3_1 - theta3_0) / ntheta3
            dr3 = (r3_1 - r3_0) / nr3

            dorigin = torch.stack((dorigin0, dorigin1), dim=0)

            alias_mode = 0
            if alias:
                if not output_alias:
                    alias_mode = 1
                else:
                    alias_mode = 2
            elif not output_alias:
                alias_mode = 3

            cpp_args = (img0, img1, dorigin, fc,
                       r0, dr0, theta0, dtheta0, Nr0, Ntheta0,
                       r3_0, dr3, theta3_0, dtheta3, nr3, ntheta3,
                       z0, order, alias_mode, alias_fmod, None)

            opcheck(
                torch.ops.torchbp.ffbp_merge2_lanczos,
                cpp_args,
                test_utils=["test_schema"]
            )

    def test_opcheck_cpu(self):
        self._opcheck("cpu")

    @requires_cuda
    def test_opcheck_cuda(self):
        self._opcheck("cuda")




class TestCarrierPhasePrecision(TestCase):
    """The origin-change carrier exp(j*k*(rpz - dz)) must not carry the fp32
    rounding of the two km-scale distances: at 1.2-1.5 km and 6 GHz the
    direct subtraction of the square roots is ~18 mrad rms off, applied once
    per source image so it does not average out through the FFBP tree."""

    fc = 6e9
    z1 = 150.0
    grid_in = {"r": (1100.0, 1600.0), "theta": (-0.7, 0.7), "nr": 128, "ntheta": 128}
    grid_out = {"r": (1200.0, 1500.0), "theta": (-0.5, 0.5), "nr": 96, "ntheta": 96}

    def _reference_phase(self, dorigin):
        # fp64 carrier phase on the fp32 output grid coordinates.
        g = self.grid_out
        f32 = torch.float32
        r0, r1 = g["r"]
        t0, t1 = g["theta"]
        d = (torch.tensor(r0, dtype=f32)
             + torch.tensor((r1 - r0) / g["nr"], dtype=f32)
             * torch.arange(g["nr"], dtype=f32)).double()[:, None]
        t = (torch.tensor(t0, dtype=f32)
             + torch.tensor((t1 - t0) / g["ntheta"], dtype=f32)
             * torch.arange(g["ntheta"], dtype=f32)).double()[None, :]
        o = dorigin.double()
        rp2 = d * d + o[0] ** 2 + o[1] ** 2 + 2 * d * (
            o[0] * torch.sqrt(1 - t * t) + o[1] * t)
        rpz = torch.sqrt((self.z1 + o[2]) ** 2 + rp2)
        dz = torch.sqrt(self.z1 ** 2 + d * d)
        return 4 * math.pi * self.fc / 299792458.0 * (rpz - dz)

    def _phase_rms_mrad(self, out, phi):
        out = out.cpu().to(torch.complex128)
        self.assertTrue(bool((out.abs() > 0.5).all()))
        e = torch.angle(out * torch.exp(-1j * phi))
        return 1e3 * e.pow(2).mean().sqrt().item()

    def _run(self, device):
        gi, go = self.grid_in, self.grid_out
        one = torch.ones(gi["nr"], gi["ntheta"], dtype=torch.complex64,
                         device=device)
        zero = torch.zeros_like(one)
        for dy in (20.0, 150.0):
            o = torch.tensor([0.4, dy, 0.7], dtype=torch.float32, device=device)
            phi = self._reference_phase(o.cpu())
            merged = torchbp.ops.ffbp_merge2(
                one, zero, o, o, [gi, gi], self.fc, go, z0=self.z1,
                alias=False, alias_fmod=0.0, output_alias=True)
            interp = torchbp.ops.polar_interp_linear(
                one, o, gi, self.fc, 0, go, self.z1, 0.0)
            self.assertLess(self._phase_rms_mrad(merged, phi), 3.0)
            self.assertLess(self._phase_rms_mrad(interp, phi), 3.0)

    def test_cpu(self):
        self._run("cpu")

    @requires_cuda
    def test_cuda(self):
        self._run("cuda")


class TestGridCarrierPhasePrecision(TestCase):
    """Range carriers applied per pixel by the grid conversions and by the
    merge output (alias=True): the phase of a km-scale distance, which in
    fp32 is tens of mrad off (radians at 100 km). They are evaluated in
    extended precision and must match fp64."""

    fc = 6e9
    c0 = 299792458.0

    def _phase_rms_mrad(self, a, ref):
        a = a.reshape(ref.shape).to(torch.complex128)
        m = ref.abs() > 0.5 * ref.abs().median()
        return 1e3 * torch.angle(a * ref.conj())[m].pow(2).mean().sqrt().item()

    def _run_polar_to_cart(self, device):
        k = 4 * math.pi * self.fc / self.c0
        af = -2.3
        for R, oz in ((1200.0, 150.75), (100000.0, 8000.75)):
            gp = {"r": (R, R + 256.0), "theta": (-0.25, 0.25), "nr": 512, "ntheta": 512}
            gc = {"x": (R + 100.0, R + 116.0), "y": (-8.0, 8.0), "nx": 64, "ny": 64}
            origin = torch.tensor([-3.7, 12.3, oz], device=device)
            o = origin.double()
            x = (gc["x"][0] + 0.25 * torch.arange(64, dtype=torch.float64, device=device))[:, None]
            y = (gc["y"][0] + 0.25 * torch.arange(64, dtype=torch.float64, device=device))[None, :]
            d = torch.sqrt((x - o[0]) ** 2 + (y - o[1]) ** 2)
            dz = torch.sqrt(d * d + o[2] ** 2)
            ref = torch.exp(1j * (k * dz - af * (d - gp["r"][0]) / 0.5))
            # A constant image interpolates to itself: the output is the carrier.
            ones = torch.ones(512, 512, dtype=torch.complex64, device=device)
            for method in ("linear", ("lanczos", 6)):
                out = torchbp.ops.polar_to_cart(
                    ones, origin, gp, gc, self.fc, alias_fmod=af, method=method)
                self.assertLess(self._phase_rms_mrad(out, ref), 0.05)

    def _run_cart_to_polar(self, device):
        k = 4 * math.pi * self.fc / self.c0
        af = -2.3
        R = 1200.0
        gc = {"x": (R + 90.0, R + 154.0), "y": (-32.0, 32.0), "nx": 256, "ny": 256}
        gp = {"r": (R + 110.0, R + 126.0), "theta": (-0.0078125, 0.0078125),
              "nr": 32, "ntheta": 32}
        origin = torch.tensor([-3.7, 12.3, 150.75], device=device)
        o = origin.double()
        ones = torch.ones(256, 256, dtype=torch.complex64, device=device)
        out = torchbp.ops.cart_to_polar(ones, origin, gc, gp, self.fc,
                                        alias_fmod=af, method="linear")
        # fp64 evaluation of the same demodulate-then-interpolate 4 tap sum.
        r = (gp["r"][0] + 0.5 * torch.arange(32, dtype=torch.float64, device=device))[:, None]
        t = (gp["theta"][0] + (2 * 0.0078125 / 32)
             * torch.arange(32, dtype=torch.float64, device=device))[None, :]
        xi = (o[0] + r * torch.sqrt(1 - t * t) - gc["x"][0]) / 0.25
        yi = (o[1] + r * t - gc["y"][0]) / 0.25
        xi0, yi0 = xi.floor(), yi.floor()
        ref = torch.zeros(32, 32, dtype=torch.complex128, device=device)
        for a in (0, 1):
            for b in (0, 1):
                xk = gc["x"][0] + 0.25 * (xi0 + a)
                yk = gc["y"][0] + 0.25 * (yi0 + b)
                dk = torch.sqrt((xk - o[0]) ** 2 + (yk - o[1]) ** 2)
                dzk = torch.sqrt(dk * dk + o[2] ** 2)
                w = ((xi - xi0) if a else 1 - (xi - xi0)) * ((yi - yi0) if b else 1 - (yi - yi0))
                ref += w * torch.exp(-1j * (k * dzk - af * (dk - gp["r"][0]) / 0.5))
        self.assertLess(self._phase_rms_mrad(out, ref), 0.5)

    def _run_merge_output_carrier(self, device):
        k = 4 * math.pi * self.fc / self.c0
        z0 = 150.75
        g = torch.Generator().manual_seed(0)
        grid = {"r": (1200.0, 1264.0), "theta": (-0.25, 0.25), "nr": 64, "ntheta": 64}
        imgs = [torch.randn(64, 64, dtype=torch.complex64, generator=g).to(device)
                for _ in range(2)]
        do0 = torch.tensor([0.0, -2.0, 0.0], device=device)
        do1 = torch.tensor([0.0, 2.0, 0.0], device=device)
        r = (grid["r"][0] + torch.arange(64, dtype=torch.float64, device=device))[:, None]
        carrier = torch.exp(1j * k * torch.sqrt(r * r + z0 * z0)).expand(64, 64)
        for merge in (torchbp.ops.ffbp_merge2_lanczos, torchbp.ops.ffbp_merge2_knab,
                      torchbp.ops.ffbp_merge2_poly):
            kw = dict(grid_polar_new=grid, z0=z0, alias_fmod=0.4)
            plain = merge(imgs[0], imgs[1], do0, do1, [grid, grid], self.fc,
                          alias=False, output_alias=True, **kw)
            aliased = merge(imgs[0], imgs[1], do0, do1, [grid, grid], self.fc,
                            alias=True, output_alias=True, **kw)
            ratio = (aliased.to(torch.complex128) * plain.to(torch.complex128).conj())
            m = plain.abs() > 0.5 * plain.abs().median()
            err = torch.angle(ratio * carrier.conj())[m.reshape(64, 64)]
            self.assertLess(1e3 * err.pow(2).mean().sqrt().item(), 0.05)

    def test_polar_to_cart_cpu(self):
        self._run_polar_to_cart("cpu")

    @requires_cuda
    def test_polar_to_cart_cuda(self):
        self._run_polar_to_cart("cuda")

    def test_cart_to_polar_cpu(self):
        self._run_cart_to_polar("cpu")

    @requires_cuda
    def test_cart_to_polar_cuda(self):
        self._run_cart_to_polar("cuda")

    def test_merge_output_carrier_cpu(self):
        self._run_merge_output_carrier("cpu")

    @requires_cuda
    def test_merge_output_carrier_cuda(self):
        self._run_merge_output_carrier("cuda")
