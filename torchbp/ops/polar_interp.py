import torch
from torch import Tensor
import numpy as np
from typing import TYPE_CHECKING
from ._utils import (
    unpack_polar_grid,
    unpack_cartesian_grid,
    get_batch_dims_img,
    check_polar_grid_matches_img,
    check_cartesian_grid_matches_img,
    parse_interp_method,
)

__all__ = [
    "polar_interp_linear_args",
    "polar_to_cart_linear_args",
    "cart_to_polar_linear_args",
    "select_knab_poly_degree",
    "compute_knab_poly_coefs_full",
    "polar_interp",
    "polar_interp_linear",
    "polar_interp_lanczos",
    "ffbp_merge2_lanczos",
    "ffbp_merge2_knab",
    "ffbp_merge2_poly",
    "ffbp_merge2_poly_weighted",
    "ffbp_merge2",
    "ffbp_tx_power_merge2",
    "polar_to_cart",
    "polar_to_cart_linear",
    "polar_to_cart_lanczos",
    "cart_to_polar",
    "cart_to_polar_linear",
    "cart_to_polar_lanczos",
    "div_2d_interp_linear",
    "mul_2d_interp_linear",
]

if TYPE_CHECKING:
    from ..grid import PolarGrid, CartesianGrid

polar_interp_linear_args = 19
polar_to_cart_linear_args = 18
cart_to_polar_linear_args = 18

def select_knab_poly_degree(oversample: float, order: int) -> int:
    """
    Select minimum polynomial degree for full Knab kernel polynomial approximation.

    Based on empirical testing with MSE threshold = 0.1 dB.

    Parameters
    ----------
    oversample : float
        Oversampling ratio.
    order : int
        Kernel order (number of samples used in interpolation).

    Returns
    -------
    int
        Polynomial degree.
    """
    if order <= 2:
        return 6
    elif order <= 4:
        return 6
    elif order <= 6:
        if oversample < 1.29:
            return 6
        elif oversample < 1.98:
            return 8
        else:
            return 10
    else:  # order >= 8
        if oversample < 1.25:
            return 8
        elif oversample < 1.66:
            return 10
        elif oversample < 2.76:
            return 12
        else:
            return 14


def compute_knab_poly_coefs_full(order, oversample, poly_degree=None):
    if poly_degree is None:
        poly_degree = select_knab_poly_degree(oversample, order)

    a = order / 2.0
    v = 1.0 - 1.0 / oversample

    # Chebyshev nodes in t ∈ [0, 1]
    n = max(3 * order, 3 * poly_degree)
    k = np.arange(n)
    t = 0.5 * (1 + np.cos((2*k + 1) * np.pi / (2*n)))

    # x from t
    x = a * np.sqrt(t)

    # True kernel
    cosh_num = np.cosh(np.pi * v * a * np.sqrt(1 - t))
    cosh_den = np.cosh(np.pi * v * a)
    y = np.sinc(x) * (cosh_num / cosh_den)

    # Build Vandermonde for w(t) = 1 + c1 t + c2 t^2 + ...
    y_target = y - 1.0
    A = t[:, None] ** np.arange(1, poly_degree + 1)

    # Enforce w(1) = 0 as hard constraint
    row = np.ones((1, poly_degree))
    A = np.vstack([A, row])
    y_target = np.concatenate([y_target, [-1.0]])

    coefs, *_ = np.linalg.lstsq(A, y_target, rcond=None)
    return torch.from_numpy(coefs).float()


def polar_interp(
    img: Tensor,
    origin_old: Tensor,
    origin_new: Tensor,
    grid_polar: "PolarGrid | dict",
    fc: float,
    rotation: float = 0,
    grid_polar_new: "PolarGrid | dict" = None,
    method: str | tuple = "linear",
    alias_fmod : float = 0
) -> Tensor:
    """
    Interpolate pseudo-polar radar image to new grid and change origin position by `dorigin`.
    Allows choosing the interpolation method.

    Gradient calculation is only supported with "linear" method.

    Parameters
    ----------
    img : Tensor
        2D radar image in [range, angle] format. Dimensions should match with grid_polar grid.
        [nbatch, range, angle] if interpolating multiple images at the same time.
    origin_old : Tensor
        Origin of the img. Units in meters. [nbatch, 3] if img shape is 3D.
    origin_new: Tensor
        Origin after interpolation.
    grid_polar : PolarGrid or dict
        Polar grid definition. Can be:

        - PolarGrid object: ``PolarGrid(r_range=(r0, r1), theta_range=(theta0, theta1), nr=nr, ntheta=ntheta)``
        - dict: ``{"r": (r0, r1), "theta": (theta0, theta1), "nr": nr, "ntheta": ntheta}``

        where ``theta`` represents sin of angle (-1, 1 for 180 degree view)
    fc : float
        Phase reference frequency in Hz that the image was formed with, the
        same ``fc`` that was passed to backprojection.
    rotation : float
        Angle rotation to apply in radians.
    grid_polar_new : dict, optional
        Grid definition of the new image.
        If None uses the same grid as input, but with double the angle points.
    method : str or tuple
        Interpolation method. Valid choices are:
        - "linear": Linear interpolation.
        - ("lanczos", n): Lanczos resampling. `n` is the half of kernel length.
    alias_fmod : float
        Range modulation frequency applied to input.

    Returns
    -------
    out : Tensor
        Interpolated radar image.
    """
    method_spec = parse_interp_method(
        method, allowed=("linear", "lanczos"), name="method")
    method = method_spec[0]

    dorigin = origin_new - origin_old
    if origin_new.dim() == 2:
        z0 = origin_new[0,2].item()
    else:
        z0 = origin_new[2].item()
    if not torch.all(origin_new[...,2] == z0):
        raise ValueError("Batched interpolation with different output heights not supported")
    if dorigin.dim() == 1 and img.dim() == 3:
        dorigin = torch.tile(dorigin[None,:], (img.shape[0],1))
    if method == "linear":
        return polar_interp_linear(
            img, dorigin, grid_polar, fc, rotation, grid_polar_new, z0, alias_fmod
        )
    elif method == "lanczos":
        return polar_interp_lanczos(
            img,
            dorigin,
            grid_polar,
            fc,
            rotation,
            grid_polar_new,
            z0,
            order=method_spec[1],
            alias_fmod=alias_fmod
        )


def _prepare_polar_interp_linear_args(
    img: Tensor,
    dorigin: Tensor,
    grid_polar: "PolarGrid | dict",
    fc: float,
    rotation: float = 0,
    grid_polar_new: "PolarGrid | dict" = None,
    z0: float = 0,
    alias_fmod: float = 0,
) -> tuple:
    """Prepare arguments for C++ polar_interp_linear operator.

    Returns tuple of arguments matching C++ operator signature.
    Used internally by polar_interp_linear and for testing.
    """
    nbatch = get_batch_dims_img(img, dorigin)
    r1_0, r1_1, theta1_0, theta1_1, nr1, ntheta1, dr1, dtheta1 = unpack_polar_grid(grid_polar)

    if grid_polar_new is None:
        r3_0, r3_1 = r1_0, r1_1
        theta3_0, theta3_1 = theta1_0, theta1_1
        nr3 = nr1
        ntheta3 = 2 * ntheta1
        dr3 = dr1
        dtheta3 = dtheta1 / 2
    else:
        r3_0, r3_1, theta3_0, theta3_1, nr3, ntheta3, dr3, dtheta3 = unpack_polar_grid(grid_polar_new)

    return (img, dorigin, nbatch, rotation, fc, r1_0, dr1, theta1_0, dtheta1,
            nr1, ntheta1, r3_0, dr3, theta3_0, dtheta3, nr3, ntheta3, z0, alias_fmod)


def polar_interp_linear(
    img: Tensor,
    dorigin: Tensor,
    grid_polar: "PolarGrid | dict",
    fc: float,
    rotation: float = 0,
    grid_polar_new: "PolarGrid | dict" = None,
    z0: float = 0,
    alias_fmod: float = 0,
) -> Tensor:
    """
    Interpolate pseudo-polar radar image to new grid and change origin position by `dorigin`.

    Gradient can be calculated with respect to img and dorigin.

    Parameters
    ----------
    img : Tensor
        2D radar image in [range, angle] format. Dimensions should match with grid_polar grid.
        [nbatch, range, angle] if interpolating multiple images at the same time.
    dorigin : Tensor
        Difference between the origin of the old image to the new image. Units in meters
        [nbatch, 3] if img shape is 3D.
    grid_polar : PolarGrid or dict
        Polar grid definition. Can be:

        - PolarGrid object: ``PolarGrid(r_range=(r0, r1), theta_range=(theta0, theta1), nr=nr, ntheta=ntheta)``
        - dict: ``{"r": (r0, r1), "theta": (theta0, theta1), "nr": nr, "ntheta": ntheta}``

        where ``theta`` represents sin of angle (-1, 1 for 180 degree view)
    fc : float
        Phase reference frequency in Hz that the image was formed with, the
        same ``fc`` that was passed to backprojection.
    rotation : float
        Angle rotation to apply in radians.
    grid_polar_new : dict, optional
        Grid definition of the new image.
        If None uses the same grid as input, but with double the angle points.
    z0 : float
        Height of the antenna phase center in the new image.
    alias_fmod : float
        Range modulation frequency applied to input.

    Returns
    -------
    out : Tensor
        Interpolated radar image.
    """
    cpp_args = _prepare_polar_interp_linear_args(
        img, dorigin, grid_polar, fc, rotation, grid_polar_new, z0, alias_fmod
    )
    return torch.ops.torchbp.polar_interp_linear.default(*cpp_args)


def polar_interp_lanczos(
    img: Tensor,
    dorigin: Tensor,
    grid_polar: "PolarGrid | dict",
    fc: float,
    rotation: float = 0,
    grid_polar_new: "PolarGrid | dict" = None,
    z0: float = 0,
    order: int = 6,
    alias_fmod : float = 0
) -> Tensor:
    """
    Interpolate pseudo-polar radar image to new grid and change origin position by `dorigin`.

    Gradient not supported.

    Parameters
    ----------
    img : Tensor
        2D radar image in [range, angle] format. Dimensions should match with grid_polar grid.
        [nbatch, range, angle] if interpolating multiple images at the same time.
    dorigin : Tensor
        Difference between the origin of the old image to the new image. Units in meters
        [nbatch, 3] if img shape is 3D.
    grid_polar : PolarGrid or dict
        Polar grid definition. Can be:

        - PolarGrid object: ``PolarGrid(r_range=(r0, r1), theta_range=(theta0, theta1), nr=nr, ntheta=ntheta)``
        - dict: ``{"r": (r0, r1), "theta": (theta0, theta1), "nr": nr, "ntheta": ntheta}``

        where ``theta`` represents sin of angle (-1, 1 for 180 degree view)
    fc : float
        Phase reference frequency in Hz that the image was formed with, the
        same ``fc`` that was passed to backprojection.
    rotation : float
        Angle rotation to apply in radians.
    grid_polar_new : dict, optional
        Grid definition of the new image.
        If None uses the same grid as input, but with double the angle points.
    z0 : float
        Height of the antenna phase center in the new image.
    order : int
        Number of nearby samples to use for interpolation of one new sample.
    alias_fmod : float
        Range modulation frequency applied to input.

    Returns
    -------
    out : Tensor
        Interpolated radar image.
    """

    if img.dim() == 3:
        nbatch = img.shape[0]
        assert dorigin.shape == (nbatch, 3)
    else:
        nbatch = 1
        assert dorigin.shape == (3,)

    r1_0, r1_1 = grid_polar["r"]
    theta1_0, theta1_1 = grid_polar["theta"]
    ntheta1 = grid_polar["ntheta"]
    nr1 = grid_polar["nr"]
    dtheta1 = (theta1_1 - theta1_0) / ntheta1
    dr1 = (r1_1 - r1_0) / nr1

    if grid_polar_new is None:
        r3_0 = r1_0
        r3_1 = r1_1
        theta3_0 = theta1_0
        theta3_1 = theta1_1
        nr3 = nr1
        ntheta3 = 2 * ntheta1
    else:
        r3_0, r3_1 = grid_polar_new["r"]
        theta3_0, theta3_1 = grid_polar_new["theta"]
        ntheta3 = grid_polar_new["ntheta"]
        nr3 = grid_polar_new["nr"]
    dtheta3 = (theta3_1 - theta3_0) / ntheta3
    dr3 = (r3_1 - r3_0) / nr3

    return torch.ops.torchbp.polar_interp_lanczos.default(
        img,
        dorigin,
        nbatch,
        rotation,
        fc,
        r1_0,
        dr1,
        theta1_0,
        dtheta1,
        nr1,
        ntheta1,
        r3_0,
        dr3,
        theta3_0,
        dtheta3,
        nr3,
        ntheta3,
        z0,
        order,
        alias_fmod
    )


def _alias_mode(alias: bool, output_alias: bool) -> int:
    """Encode the (input aliased, output aliased) pair the merge ops take."""
    if alias:
        return 1 if not output_alias else 2
    return 3 if not output_alias else 0


def _split_output_carrier(alias: bool, output_alias: bool) -> tuple[int, bool]:
    """Merge op alias mode with the range carrier of the output left out.

    Returns the mode for the op and whether the carrier is to be applied
    afterwards with :func:`_apply_output_carrier`. The merge kernels evaluate
    that carrier in fp32, which at km ranges is tens of mrad off; the
    ``polar_range_dealias`` op evaluates the same carrier in extended
    precision. ``alias_fmod`` handling (a small phase) stays in the kernel.
    """
    if alias:
        return (0 if output_alias else 3), True
    return _alias_mode(alias, output_alias), False


def _apply_output_carrier(img: Tensor, fc: float, r0, dr, theta0, dtheta,
                          nr, ntheta, z0, dem) -> Tensor:
    """Multiply a merged image on the given output grid by
    exp(+j*4*pi*fc/c*R), R the distance from (0, 0, z0) to the pixel (on the
    DEM if given)."""
    if img.dtype != torch.complex64:
        raise ValueError("alias=True needs a complex64 merge output")
    out = torch.ops.torchbp.polar_range_dealias(
        img, dem, 1, nr, ntheta, -fc, r0, dr, theta0, dtheta,
        0.0, 0.0, float(z0), 0.0
    )
    return out.reshape(img.shape)


def _pack_merge_grids(
    grid_polars,
    grid_polar_new,
    device,
    nvalid: int = 2,
    step_fill: float = 0.0,
):
    """Flatten the per-child polar grids into the tensors the merge ops take.

    Parameters
    ----------
    grid_polars : sequence of dict
        Source (child) polar grids, one per merge input.
    grid_polar_new : dict or None
        Output grid. None means the extents of the last child at twice its
        angular sampling, which is the default ffbp merge output grid.
    device : torch.device
        Device to allocate the parameter tensors on.
    nvalid : int
        Number of leading child slots actually populated. Trailing slots keep
        their initial value; used by the tx_power merge, where the second
        input is optional.
    step_fill : float
        Initial value of the ``dr0``/``dtheta0`` slots. Pass a nonzero value
        when unpopulated slots must not carry a zero step.

    Returns
    -------
    tuple
        ``(r0, dr0, theta0, dtheta0, Nr0, Ntheta0, r3_0, dr3, theta3_0,
        dtheta3, nr3, ntheta3)``: six per-child tensors followed by the
        output grid's scalar parameters.
    """
    nimages = 2
    r0 = torch.zeros(nimages, dtype=torch.float32, device=device)
    theta0 = torch.zeros(nimages, dtype=torch.float32, device=device)
    Nr0 = torch.zeros(nimages, dtype=torch.int32, device=device)
    Ntheta0 = torch.zeros(nimages, dtype=torch.int32, device=device)
    dr0 = torch.full((nimages,), step_fill, dtype=torch.float32, device=device)
    dtheta0 = torch.full((nimages,), step_fill, dtype=torch.float32, device=device)
    for i in range(nvalid):
        r1_0, r1_1 = grid_polars[i]["r"]
        theta1_0, theta1_1 = grid_polars[i]["theta"]
        ntheta1 = grid_polars[i]["ntheta"]
        nr1 = grid_polars[i]["nr"]
        r0[i] = r1_0
        dr0[i] = (r1_1 - r1_0) / nr1
        theta0[i] = theta1_0
        dtheta0[i] = (theta1_1 - theta1_0) / ntheta1
        Nr0[i] = nr1
        Ntheta0[i] = ntheta1

    if grid_polar_new is None:
        # Falls back to the extents of the last child visited above.
        r3_0, r3_1 = r1_0, r1_1
        theta3_0, theta3_1 = theta1_0, theta1_1
        nr3 = nr1
        ntheta3 = 2 * ntheta1
    else:
        r3_0, r3_1 = grid_polar_new["r"]
        theta3_0, theta3_1 = grid_polar_new["theta"]
        ntheta3 = grid_polar_new["ntheta"]
        nr3 = grid_polar_new["nr"]
    dtheta3 = (theta3_1 - theta3_0) / ntheta3
    dr3 = (r3_1 - r3_0) / nr3
    return (r0, dr0, theta0, dtheta0, Nr0, Ntheta0,
            r3_0, dr3, theta3_0, dtheta3, nr3, ntheta3)


def ffbp_merge2_lanczos(
    img0: Tensor,
    img1: Tensor,
    dorigin0: Tensor,
    dorigin1: Tensor,
    grid_polars: list["PolarGrid | dict"],
    fc: float,
    grid_polar_new: "PolarGrid | dict" = None,
    z0: float = 0,
    order: int = 6,
    alias: bool = False,
    alias_fmod: float = 0,
    output_alias: bool = True,
    dem: Tensor | None = None
) -> Tensor:
    """
    Interpolate two pseudo-polar radar images to new grid and change origin
    position by `dorigin`.

    Gradient not supported.

    Parameters
    ----------
    img0 : Tensor
        2D radar image in [range, angle] format. Dimensions should
        match with grid_polars grid. Image dimension can be different for each
        element in the list.
    img1 : Tensor
        Same format as img0.
    dorigin0 : Tensor
        Difference between the origin of the old image to the new image. Units in meters.
        Shape: [3].
    dorigin1 : Tensor
        Same format as dorigin0.
    grid_polar : list of PolarGrid or dict
        List of polar grid definitions for each input image. Each element can be:

        - PolarGrid object: ``PolarGrid(r_range=(r0, r1), theta_range=(theta0, theta1), nr=nr, ntheta=ntheta)``
        - dict: ``{"r": (r0, r1), "theta": (theta0, theta1), "nr": nr, "ntheta": ntheta}``

        where ``theta`` represents sin of angle (-1, 1 for 180 degree view)
    fc : float
        Phase reference frequency in Hz that the image was formed with, the
        same ``fc`` that was passed to backprojection.
    grid_polar_new : dict, optional
        Grid definition of the new image.
        If None uses the same grid as input, but with double the angle points.
    z0 : float
        Height of the antenna phase center in the new image.
    order : int
        Number of nearby samples to use for interpolation of one new sample.
    alias : bool
        Add back range dependent phase. Inverse of `util.bp_polar_range_dealias`.
    alias_fmod : float
        Range modulation frequency applied to input.
    output_alias : bool
        If True and `alias` is True apply `alias_fmod` to output.
    dem : Tensor or None
        Digital elevation model sampled on the output polar grid
        (``grid_polar_new``), shape [dem_nr, dem_ntheta] covering the same r
        and theta extent; may be coarser. The merge carriers then reference
        the 3D distance from the origins to the pixel at the DEM height.
        Input images must be dealiased with the matching DEM-referenced
        carrier (``backprojection_polar_2d`` with ``dealias=True`` and the
        same DEM).

    Returns
    -------
    out : Tensor
        Interpolated radar image.
    """

    device = img0.device

    (r0, dr0, theta0, dtheta0, Nr0, Ntheta0,
     r3_0, dr3, theta3_0, dtheta3, nr3, ntheta3) = _pack_merge_grids(
        grid_polars, grid_polar_new, device)

    assert dorigin0.shape == (3,)
    assert dorigin1.shape == (3,)
    dorigin = torch.stack((dorigin0, dorigin1), dim=0)

    alias_mode, carrier = _split_output_carrier(alias, output_alias)

    out = torch.ops.torchbp.ffbp_merge2_lanczos.default(
        img0,
        img1,
        dorigin,
        fc,
        r0,
        dr0,
        theta0,
        dtheta0,
        Nr0,
        Ntheta0,
        r3_0,
        dr3,
        theta3_0,
        dtheta3,
        nr3,
        ntheta3,
        z0,
        order,
        alias_mode,
        alias_fmod,
        dem,
    )
    if carrier:
        out = _apply_output_carrier(
            out, fc, r3_0, dr3, theta3_0, dtheta3, nr3, ntheta3, z0, dem)
    return out


def ffbp_merge2_knab(
    img0: Tensor,
    img1: Tensor,
    dorigin0: Tensor,
    dorigin1: Tensor,
    grid_polars: list["PolarGrid | dict"],
    fc: float,
    grid_polar_new: "PolarGrid | dict" = None,
    z0: float = 0,
    order: int = 6,
    oversample: float = 1.5,
    alias: bool = False,
    alias_fmod: float = 0,
    output_alias: bool = True,
    dem: Tensor | None = None,
    m2_0: float = 0.0,
    m2_1: float = 0.0,
) -> Tensor:
    """
    Interpolate two pseudo-polar radar images to new grid and change origin
    position by `dorigin`. Uses truncated sinc with Knab pulse for interpolation [1]_.

    Gradient not supported.

    Parameters
    ----------
    img0 : Tensor
        2D radar image in [range, angle] format. Dimensions should
        match with grid_polars grid. Image dimension can be different for each
        element in the list.
    img1 : Tensor
        Same format as img0.
    dorigin0 : Tensor
        Difference between the origin of the old image to the new image. Units in meters.
        Shape: [3].
    dorigin1 : Tensor
        Same format as dorigin0.
    grid_polar : list of PolarGrid or dict
        List of polar grid definitions for each input image. Each element can be:

        - PolarGrid object: ``PolarGrid(r_range=(r0, r1), theta_range=(theta0, theta1), nr=nr, ntheta=ntheta)``
        - dict: ``{"r": (r0, r1), "theta": (theta0, theta1), "nr": nr, "ntheta": ntheta}``

        where ``theta`` represents sin of angle (-1, 1 for 180 degree view)
    fc : float
        Phase reference frequency in Hz that the image was formed with, the
        same ``fc`` that was passed to backprojection.
    grid_polar_new : dict, optional
        Grid definition of the new image.
        If None uses the same grid as input, but with double the angle points.
    z0 : float
        Height of the antenna phase center in the new image.
    order : int
        Number of nearby samples to use for interpolation of one new sample.
        Even number is preferred.
    oversample : float
        Oversampling factor in the input data.
    alias : bool
        Add back range dependent phase. Inverse of `util.bp_polar_range_dealias`.
    alias_fmod : float
        Range modulation frequency applied to input.
    output_alias : bool
        If True and `alias` is True apply `alias_fmod` to output.
    dem : Tensor or None
        Digital elevation model sampled on the output polar grid
        (``grid_polar_new``), shape [dem_nr, dem_ntheta] covering the same r
        and theta extent; may be coarser. The merge carriers then reference
        the 3D distance from the origins to the pixel at the DEM height.
        Input images must be dealiased with the matching DEM-referenced
        carrier (``backprojection_polar_2d`` with ``dealias=True`` and the
        same DEM).

    References
    ----------
    .. [1] J. Knab, "The sampling window," in IEEE Transactions on Information
        Theory, vol. 29, no. 1, pp. 157-159, January 1983.

    Returns
    -------
    out : Tensor
        Interpolated radar image.
    """

    device = img0.device

    (r0, dr0, theta0, dtheta0, Nr0, Ntheta0,
     r3_0, dr3, theta3_0, dtheta3, nr3, ntheta3) = _pack_merge_grids(
        grid_polars, grid_polar_new, device)

    assert dorigin0.shape == (3,)
    assert dorigin1.shape == (3,)
    dorigin = torch.stack((dorigin0, dorigin1), dim=0)

    alias_mode, carrier = _split_output_carrier(alias, output_alias)

    out = torch.ops.torchbp.ffbp_merge2_knab.default(
        img0,
        img1,
        dorigin,
        fc,
        r0,
        dr0,
        theta0,
        dtheta0,
        Nr0,
        Ntheta0,
        r3_0,
        dr3,
        theta3_0,
        dtheta3,
        nr3,
        ntheta3,
        z0,
        order,
        oversample,
        alias_mode,
        alias_fmod,
        dem,
        m2_0,
        m2_1,
    )
    if carrier:
        out = _apply_output_carrier(
            out, fc, r3_0, dr3, theta3_0, dtheta3, nr3, ntheta3, z0, dem)
    return out


def ffbp_merge2_poly(
    img0: Tensor,
    img1: Tensor,
    dorigin0: Tensor,
    dorigin1: Tensor,
    grid_polars: list["PolarGrid | dict"],
    fc: float,
    grid_polar_new: "PolarGrid | dict" = None,
    z0: float = 0,
    order: int = 6,
    oversample: float = 1.5,
    alias: bool = False,
    alias_fmod: float = 0,
    output_alias: bool = True,
    poly_degree: int = None,
    poly_coefs: Tensor = None,
    dem: Tensor | None = None,
    m2_0: float = 0.0,
    m2_1: float = 0.0,
    out_dtype: "torch.dtype | None" = None,
) -> Tensor:
    """
    Interpolate two pseudo-polar radar images to new grid and change origin
    position by `dorigin`. Uses polynomial approximation for interpolation.

    This function uses polynomial approximation of the Knab kernel,
    avoiding expensive exp and sqrt operations.

    Gradient not supported.

    Parameters
    ----------
    img0 : Tensor
        2D radar image in [range, angle] format. Dimensions should
        match with grid_polars grid. Image dimension can be different for each
        element in the list.
    img1 : Tensor
        Same format as img0.
    dorigin0 : Tensor
        Difference between the origin of the old image to the new image. Units in meters.
        Shape: [3].
    dorigin1 : Tensor
        Same format as dorigin0.
    grid_polar : list of PolarGrid or dict
        List of polar grid definitions for each input image. Each element can be:

        - PolarGrid object: ``PolarGrid(r_range=(r0, r1), theta_range=(theta0, theta1), nr=nr, ntheta=ntheta)``
        - dict: ``{"r": (r0, r1), "theta": (theta0, theta1), "nr": nr, "ntheta": ntheta}``

        where ``theta`` represents sin of angle (-1, 1 for 180 degree view)
    fc : float
        Phase reference frequency in Hz that the image was formed with, the
        same ``fc`` that was passed to backprojection.
    grid_polar_new : dict, optional
        Grid definition of the new image.
        If None uses the same grid as input, but with double the angle points.
    z0 : float
        Height of the antenna phase center in the new image.
    order : int
        Number of nearby samples to use for interpolation of one new sample.
        Even number is preferred. Must be in [2, 8].
    oversample : float
        Oversampling factor in the input data.
    alias : bool
        Add back range dependent phase. Inverse of `util.bp_polar_range_dealias`.
    alias_fmod : float
        Range modulation frequency applied to input.
    output_alias : bool
        If True and `alias` is True apply `alias_fmod` to output.
    poly_degree : int, optional
        Degree of polynomial approximation for the full Knab kernel.
        The polynomial approximates sinc(x)*window(x) as a single polynomial in x²,
        eliminating expensive sinpif and division operations.
        If None (default), automatically selected based on oversample:
        - oversample < 1.5: degree 10
        - oversample >= 1.5: degree 12
    poly_coefs : Tensor, optional
        Precomputed polynomial coefficients. If provided, poly_degree is ignored.
        Use compute_knab_poly_coefs_full() to compute these coefficients.
        Precomputing is useful when calling this function multiple times with
        the same order and oversample parameters.
    dem : Tensor or None
        Digital elevation model sampled on the output polar grid
        (``grid_polar_new``), shape [dem_nr, dem_ntheta] covering the same r
        and theta extent; may be coarser. The merge carriers then reference
        the 3D distance from the origins to the pixel at the DEM height.
        Input images must be dealiased with the matching DEM-referenced
        carrier (``backprojection_polar_2d`` with ``dealias=True`` and the
        same DEM).
    out_dtype : torch.dtype or None
        Output image dtype: ``torch.complex64`` or ``torch.complex32``.
        None (default) matches the input image dtype. Inputs may be
        complex64 or complex32 (both the same dtype); interpolation taps
        are converted to fp32 on load, so compute precision is fp32 for
        either storage.

    Returns
    -------
    out : Tensor
        Interpolated radar image.
    """

    device = img0.device

    if order > 8:
        raise ValueError(f"Polynomial interpolation knab order must be <= 8, got {order}")

    # Use precomputed coefficients if provided, otherwise compute them
    if poly_coefs is None:
        # Auto-select polynomial degree if not specified
        if poly_degree is None:
            poly_degree = select_knab_poly_degree(oversample, order)

        # Compute polynomial coefficients for full Knab kernel (sinc * window as single polynomial)
        # This eliminates sinpif and division from the CUDA kernel
        poly_coefs = compute_knab_poly_coefs_full(order, oversample, poly_degree).to(device)
    else:
        poly_coefs = poly_coefs.to(device)

    (r0, dr0, theta0, dtheta0, Nr0, Ntheta0,
     r3_0, dr3, theta3_0, dtheta3, nr3, ntheta3) = _pack_merge_grids(
        grid_polars, grid_polar_new, device)

    assert dorigin0.shape == (3,)
    assert dorigin1.shape == (3,)
    dorigin = torch.stack((dorigin0, dorigin1), dim=0)

    alias_mode, carrier = _split_output_carrier(alias, output_alias)

    out = torch.ops.torchbp.ffbp_merge2_poly.default(
        img0,
        img1,
        dorigin,
        fc,
        r0,
        dr0,
        theta0,
        dtheta0,
        Nr0,
        Ntheta0,
        r3_0,
        dr3,
        theta3_0,
        dtheta3,
        nr3,
        ntheta3,
        z0,
        order,
        poly_coefs,
        alias_mode,
        alias_fmod,
        dem,
        m2_0,
        m2_1,
        out_dtype,
    )
    if carrier:
        out = _apply_output_carrier(
            out, fc, r3_0, dr3, theta3_0, dtheta3, nr3, ntheta3, z0, dem)
    return out


def ffbp_merge2_poly_weighted(
    img0: Tensor,
    img1: Tensor,
    dorigin0: Tensor,
    dorigin1: Tensor,
    grid_polars: list["PolarGrid | dict"],
    fc: float,
    grid_polar_new: "PolarGrid | dict" = None,
    z0: float = 0,
    order: int = 6,
    oversample: float = 1.5,
    alias: bool = False,
    alias_fmod: float = 0,
    output_alias: bool = True,
    poly_coefs: Tensor = None,
    w1_map0: Tensor = None,
    w2_map0: Tensor = None,
    weight_grid0: "PolarGrid | dict" = None,
    w1_map1: Tensor = None,
    w2_map1: Tensor = None,
    weight_grid1: "PolarGrid | dict" = None,
    output_weight_map: bool = False,
    output_weight_decimation: int = 1,
    dem: Tensor | None = None,
    m2_0: float = 0.0,
    m2_1: float = 0.0,
    out_dtype: "torch.dtype | None" = None,
) -> tuple[Tensor, Tensor | None, Tensor | None, "dict | None"]:
    """
    Interpolate two pseudo-polar radar images to new grid with antenna pattern weighting.

    This is the weighted version of ffbp_merge2_poly used with antenna pattern
    weighting. The input images are unnormalized gain-weighted accumulations
    (leaves are formed with normalize=False). The merge interpolates and sums
    the accumulations::

        merged = A0 + A1

    and likewise sums the interpolated illumination moment maps
    W1 (sum of gains) and W2 (sum of squared gains). The regularized
    normalization ``img = A * W1 / (W2 + lambda)`` is applied once at the top
    level in ``ffbp``.

    Gradient not supported.

    Parameters
    ----------
    img0 : Tensor
        2D radar image in [range, angle] format.
    img1 : Tensor
        Same format as img0.
    dorigin0 : Tensor
        Origin offset for img0. Shape: [3].
    dorigin1 : Tensor
        Origin offset for img1. Shape: [3].
    grid_polars : list of PolarGrid or dict
        List of polar grid definitions for each input image.
    fc : float
        Phase reference frequency in Hz that the image was formed with, the
        same ``fc`` that was passed to backprojection.
    grid_polar_new : PolarGrid or dict, optional
        Grid definition of the output image.
    z0 : float
        Height of the antenna phase center in the new image.
    order : int
        Interpolation order. Must be in [2, 8].
    oversample : float
        Oversampling factor in the input data.
    alias : bool
        Add back range dependent phase.
    alias_fmod : float
        Range modulation frequency applied to input.
    output_alias : bool
        If True and alias is True, apply alias_fmod to output.
    poly_coefs : Tensor, optional
        Precomputed polynomial coefficients.
    w1_map0 : Tensor, optional
        W1 weight map (sum of gains) for img0. Shape: [w_nr0, w_ntheta0].
    w2_map0 : Tensor, optional
        W2 weight map (sum of squared gains) for img0. Shape: [w_nr0, w_ntheta0].
    weight_grid0 : PolarGrid or dict, optional
        Grid definition for weight maps of img0.
    w1_map1 : Tensor, optional
        W1 weight map (sum of gains) for img1. Shape: [w_nr1, w_ntheta1].
    w2_map1 : Tensor, optional
        W2 weight map (sum of squared gains) for img1. Shape: [w_nr1, w_ntheta1].
    weight_grid1 : PolarGrid or dict, optional
        Grid definition for weight maps of img1.
    output_weight_map : bool
        If True, return merged weight maps for propagation through hierarchy.
    output_weight_decimation : int
        Decimation factor for output weight maps (1 = no decimation, 4 = 1/16 size).
        Higher values reduce VRAM usage but may reduce weight accuracy.
    out_dtype : torch.dtype or None
        Output image dtype: ``torch.complex64`` or ``torch.complex32``.
        None (default) matches the input image dtype. Inputs may be
        complex64 or complex32 (both the same dtype); compute stays fp32
        and the W1/W2 maps stay float32 for either storage.

    Returns
    -------
    out : Tensor
        Interpolated radar image.
    w1_out : Tensor or None
        Merged W1 weight map if output_weight_map is True, else None.
        Shape is [nr // decimation, ntheta // decimation].
    w2_out : Tensor or None
        Merged W2 weight map if output_weight_map is True, else None.
        Shape is [nr // decimation, ntheta // decimation].
    merged_weight_grid : dict or None
        Grid definition for the output weight maps if output_weight_map is True, else None.
    """
    device = img0.device

    if order > 8:
        raise ValueError(f"Polynomial interpolation knab order must be <= 8, got {order}")

    # Use precomputed coefficients if provided, otherwise compute them
    if poly_coefs is None:
        poly_degree = select_knab_poly_degree(oversample, order)
        poly_coefs = compute_knab_poly_coefs_full(order, oversample, poly_degree).to(device)
    else:
        poly_coefs = poly_coefs.to(device)

    (r0, dr0_t, theta0_t, dtheta0_t, Nr0, Ntheta0,
     r3_0, dr3, theta3_0, dtheta3, nr3, ntheta3) = _pack_merge_grids(
        grid_polars, grid_polar_new, device)

    assert dorigin0.shape == (3,)
    assert dorigin1.shape == (3,)
    dorigin = torch.stack((dorigin0, dorigin1), dim=0)

    alias_mode, carrier = _split_output_carrier(alias, output_alias)

    # Prepare weight map parameters
    def get_weight_grid_params(w1_map, w2_map, wgrid):
        if w1_map is None or w2_map is None or wgrid is None:
            empty = torch.empty(0, device=device)
            return empty, empty, 0.0, 1.0, 0.0, 1.0, 0, 0
        w_r0, w_r1 = wgrid["r"]
        w_theta0, w_theta1 = wgrid["theta"]
        w_nr = wgrid["nr"]
        w_ntheta = wgrid["ntheta"]
        w_dr = (w_r1 - w_r0) / w_nr
        w_dtheta = (w_theta1 - w_theta0) / w_ntheta
        return w1_map, w2_map, w_r0, w_dr, w_theta0, w_dtheta, w_nr, w_ntheta

    w1m0, w2m0, w_r0_0, w_dr0, w_theta0_0, w_dtheta0, w_nr0, w_ntheta0 = get_weight_grid_params(w1_map0, w2_map0, weight_grid0)
    w1m1, w2m1, w_r0_1, w_dr1, w_theta0_1, w_dtheta1, w_nr1, w_ntheta1 = get_weight_grid_params(w1_map1, w2_map1, weight_grid1)

    result = torch.ops.torchbp.ffbp_merge2_poly_weighted.default(
        img0,
        img1,
        dorigin,
        fc,
        r0,
        dr0_t,
        theta0_t,
        dtheta0_t,
        Nr0,
        Ntheta0,
        r3_0,
        dr3,
        theta3_0,
        dtheta3,
        nr3,
        ntheta3,
        z0,
        order,
        poly_coefs,
        alias_mode,
        alias_fmod,
        w1m0,
        w2m0,
        w_r0_0,
        w_dr0,
        w_theta0_0,
        w_dtheta0,
        w_nr0,
        w_ntheta0,
        w1m1,
        w2m1,
        w_r0_1,
        w_dr1,
        w_theta0_1,
        w_dtheta1,
        w_nr1,
        w_ntheta1,
        1 if output_weight_map else 0,
        output_weight_decimation,
        dem,
        m2_0,
        m2_1,
        out_dtype,
    )
    img_out = result[0]
    if carrier:
        img_out = _apply_output_carrier(
            img_out, fc, r3_0, dr3, theta3_0, dtheta3, nr3, ntheta3, z0, dem)

    if output_weight_map:
        # Compute decimated grid parameters for the output weight maps
        dec = output_weight_decimation
        out_nr_dec = (nr3 + dec - 1) // dec
        out_ntheta_dec = (ntheta3 + dec - 1) // dec
        out_dr_dec = dr3 * dec
        out_dtheta_dec = dtheta3 * dec
        merged_weight_grid = {
            "r": (r3_0, r3_0 + out_dr_dec * out_nr_dec),
            "theta": (theta3_0, theta3_0 + out_dtheta_dec * out_ntheta_dec),
            "nr": out_nr_dec,
            "ntheta": out_ntheta_dec,
        }
        return img_out, result[1], result[2], merged_weight_grid
    return img_out, None, None, None


def ffbp_merge2(
    img0: Tensor,
    img1: Tensor,
    dorigin0: Tensor,
    dorigin1: Tensor,
    grid_polars: list["PolarGrid | dict"],
    fc: float,
    grid_polar_new: "PolarGrid | dict" = None,
    z0: float = 0,
    method : tuple = ('knab', 6, 1.5),
    alias: bool = False,
    alias_fmod: float = 0,
    output_alias: bool = True,
    use_poly: bool = True,
    poly_coefs: Tensor = None,
    dem: Tensor | None = None,
    m2_0: float = 0.0,
    m2_1: float = 0.0,
    out_dtype: "torch.dtype | None" = None,
) -> Tensor:
    """
    Interpolate two pseudo-polar radar images to new grid and change origin
    position by `dorigin`.

    Gradient not supported.

    Parameters
    ----------
    img0 : Tensor
        2D radar image in [range, angle] format. Dimensions should
        match with grid_polars grid. Image dimension can be different for each
        element in the list.
    img1 : Tensor
        Same format as img0.
    dorigin0 : Tensor
        Difference between the origin of the old image to the new image. Units in meters.
        Shape: [3].
    dorigin1 : Tensor
        Same format as dorigin0.
    grid_polar : list of PolarGrid or dict
        List of polar grid definitions for each input image. Each element can be:

        - PolarGrid object: ``PolarGrid(r_range=(r0, r1), theta_range=(theta0, theta1), nr=nr, ntheta=ntheta)``
        - dict: ``{"r": (r0, r1), "theta": (theta0, theta1), "nr": nr, "ntheta": ntheta}``

        where ``theta`` represents sin of angle (-1, 1 for 180 degree view)
    fc : float
        Phase reference frequency in Hz that the image was formed with, the
        same ``fc`` that was passed to backprojection.
    grid_polar_new : dict, optional
        Grid definition of the new image.
        If None uses the same grid as input, but with double the angle points.
    z0 : float
        Height of the antenna phase center in the new image.
    method : tuple
        Interpolation method: ("knab", n, v) where n is the number of samples used
        and v is the oversampling factor in the data.
    alias : bool
        Add back range dependent phase. Inverse of `util.bp_polar_range_dealias`.
    alias_fmod : float
        Range modulation frequency applied to input.
    output_alias : bool
        If True and `alias` is True apply `alias_fmod` to output.
    use_poly : bool
        If True (default), use polynomial-approximation kernel for knab interpolation.
    poly_coefs : Tensor, optional
        Precomputed polynomial coefficients.
        Use compute_knab_poly_coefs_full() to compute these for Knab kernels.
    out_dtype : torch.dtype or None
        Output image dtype (``torch.complex64`` or ``torch.complex32``);
        None matches the input dtype. complex32 storage (input or output)
        is only supported by the polynomial kernel (``use_poly`` with
        order <= 8).

    Returns
    -------
    out : Tensor
        Interpolated radar image.
    """
    _, order, oversample = parse_interp_method(method, allowed=("knab",))

    use_poly = use_poly and order <= 8
    if not use_poly and (img0.dtype == torch.complex32
                         or out_dtype == torch.complex32):
        raise ValueError(
            "complex32 merge storage requires the polynomial kernel "
            "(use_poly=True and order <= 8)")
    knab_func = ffbp_merge2_poly if use_poly else ffbp_merge2_knab
    kwargs = dict(
        dem=dem,
        order=order,
        oversample=oversample,
        alias=alias,
        alias_fmod=alias_fmod,
        output_alias=output_alias,
        m2_0=m2_0,
        m2_1=m2_1,
    )
    if use_poly:
        kwargs['out_dtype'] = out_dtype
    if use_poly and poly_coefs is not None:
        kwargs['poly_coefs'] = poly_coefs
    return knab_func(
        img0,
        img1,
        dorigin0,
        dorigin1,
        grid_polars,
        fc,
        grid_polar_new,
        z0,
        **kwargs
    )


def ffbp_tx_power_merge2(
    acc0: Tensor,
    acc1: Tensor | None,
    dorigin0: Tensor,
    dorigin1: Tensor | None,
    grid_polars: list["PolarGrid | dict"],
    grid_polar_new: "PolarGrid | dict",
    altitude: float = 0.0,
    in_psi: bool = False,
    out_psi: bool = False,
) -> Tensor:
    """
    Merge two tx_power accumulator maps to a new grid with origin shifts.

    Interpolates the 4-channel accumulator maps (S, W, P1, M2, see
    :func:`torchbp.ops.backproj._backprojection_polar_2d_tx_power_accum`)
    bilinearly onto the output grid and combines them. The psi moments are
    combined with Chan's parallel variance formula so the merge is exact up
    to interpolation. Used internally by :func:`~torchbp.ops.backprojection_polar_2d_tx_power_ffbp`.

    Parameters
    ----------
    acc0 : Tensor
        First accumulator map, shape [4, nr, ntheta] matching grid_polars[0].
    acc1 : Tensor or None
        Second accumulator map matching grid_polars[1]. None interpolates
        only acc0 to the new grid (single input regrid).
    dorigin0 : Tensor
        Origin of the output grid relative to acc0 grid origin, shape [3].
        Only x and y components are used.
    dorigin1 : Tensor or None
        Same for acc1.
    grid_polars : list of PolarGrid or dict
        Input grid definitions.
    grid_polar_new : PolarGrid or dict
        Output grid definition.
    altitude : float
        Slant grid altitude. 0 for ground grid.
    in_psi : bool
        Input grid theta extents are psi = asin(theta) in radians and the
        maps are sampled uniformly in psi.
    out_psi : bool
        Same for the output grid.

    Returns
    -------
    out : Tensor
        Merged accumulator map, shape [4, nr_new, ntheta_new].
    """
    device = acc0.device

    if hasattr(grid_polar_new, "to_dict"):
        grid_polar_new = grid_polar_new.to_dict()
    grid_polars = [
        g.to_dict() if hasattr(g, "to_dict") else g for g in grid_polars
    ]

    # Unused second slot keeps a unit step so the kernel never divides by zero.
    nvalid = 1 if acc1 is None else 2
    (r0, dr0_t, theta0_t, dtheta0_t, Nr0, Ntheta0,
     r3_0, dr3, theta3_0, dtheta3, nr3, ntheta3) = _pack_merge_grids(
        grid_polars, grid_polar_new, device, nvalid=nvalid, step_fill=1.0)

    assert dorigin0.shape == (3,)
    if acc1 is None:
        acc1 = torch.empty(0, dtype=torch.float32, device=device)
        dorigin1 = torch.zeros(3, dtype=torch.float32, device=device)
    assert dorigin1.shape == (3,)
    dorigin = torch.stack((dorigin0, dorigin1), dim=0)

    return torch.ops.torchbp.ffbp_tx_power_merge2.default(
        acc0,
        acc1,
        dorigin,
        r0,
        dr0_t,
        theta0_t,
        dtheta0_t,
        Nr0,
        Ntheta0,
        r3_0,
        dr3,
        theta3_0,
        dtheta3,
        nr3,
        ntheta3,
        altitude,
        int(in_psi),
        int(out_psi),
    )


def polar_to_cart(
    img: Tensor,
    origin: Tensor,
    grid_polar: "PolarGrid | dict",
    grid_cart: "CartesianGrid | dict",
    fc: float,
    rotation: float = 0,
    alias_fmod: float = 0,
    method: str | tuple = "linear",
) -> Tensor:
    """
    Interpolate polar radar image to cartesian grid.

    The input image should be either generated with `dealias=True` or call
    `torchbp.util.bp_polar_range_dealias` first.

    Parameters
    ----------
    img : Tensor
        2D radar image in [range, angle] format. Dimensions should match with grid_polar grid.
        [nbatch, range, angle] if interpolating multiple images at the same time.
    origin : Tensor
        3D antenna phase center of the old image in with respect to new image.
        Units in meters [nbatch, 3] if img shape is 3D.
    grid_polar : PolarGrid or dict
        Polar grid definition. Can be:

        - PolarGrid object: ``PolarGrid(r_range=(r0, r1), theta_range=(theta0, theta1), nr=nr, ntheta=ntheta)``
        - dict: ``{"r": (r0, r1), "theta": (theta0, theta1), "nr": nr, "ntheta": ntheta}``

        where ``theta`` represents sin of angle (-1, 1 for 180 degree view)
    grid_cart : CartesianGrid or dict
        Cartesian grid definition. Can be:

        - CartesianGrid object: ``CartesianGrid(x_range=(x0, x1), y_range=(y0, y1), nx=nx, ny=ny)``
        - dict: ``{"x": (x0, x1), "y": (y0, y1), "nx": nx, "ny": ny}``
    fc : float
        Phase reference frequency in Hz that the image was formed with, the
        same ``fc`` that was passed to backprojection.
    rotation : float
        Polar origin rotation angle.
    method : str or tuple
        Interpolation method. Valid choices are:
        - "linear": Linear interpolation.
        - ("lanczos", n): Lanczos resampling. `n` is the half of kernel length.
    alias_fmod : float
        Range modulation frequency applied to input.

    Returns
    -------
    out : Tensor
        Interpolated radar image.
    """
    method_spec = parse_interp_method(
        method, allowed=("linear", "lanczos"), name="method")
    method = method_spec[0]

    if method == "linear":
        return polar_to_cart_linear(img, origin, grid_polar, grid_cart, fc, rotation, alias_fmod)
    else:
        return polar_to_cart_lanczos(
            img, origin, grid_polar, grid_cart, fc, rotation, alias_fmod,
            order=method_spec[1]
        )


def _prepare_polar_to_cart_linear_args(
    img: Tensor,
    origin: Tensor,
    grid_polar: "PolarGrid | dict",
    grid_cart: "CartesianGrid | dict",
    fc: float,
    rotation: float = 0,
    alias_fmod: float = 0
) -> tuple:
    """Prepare arguments for C++ polar_to_cart_linear operator.

    Returns tuple of arguments matching C++ operator signature.
    Used internally by polar_to_cart_linear and for testing.
    """
    nbatch = get_batch_dims_img(img, origin)
    r0, r1, theta0, theta1, nr, ntheta, dr, dtheta = unpack_polar_grid(grid_polar)
    x0, x1, y0, y1, nx, ny, dx, dy = unpack_cartesian_grid(grid_cart)
    check_polar_grid_matches_img(img, nr, ntheta)

    return (img, origin, nbatch, rotation, fc, r0, dr, theta0, dtheta,
            nr, ntheta, x0, y0, dx, dy, nx, ny, alias_fmod)


def polar_to_cart_linear(
    img: Tensor,
    origin: Tensor,
    grid_polar: "PolarGrid | dict",
    grid_cart: "CartesianGrid | dict",
    fc: float,
    rotation: float = 0,
    alias_fmod: float = 0
) -> Tensor:
    """
    Interpolate polar radar image to cartesian grid with linear interpolation.

    The input image should be either generated with `dealias=True` or call
    `torchbp.util.bp_polar_range_dealias` first.

    Parameters
    ----------
    img : Tensor
        2D radar image in [range, angle] format. Dimensions should match with grid_polar grid.
        [nbatch, range, angle] if interpolating multiple images at the same time.
    origin : Tensor
        3D antenna phase center of the old image in with respect to new image.
        Units in meters [nbatch, 3] if img shape is 3D.
    grid_polar : PolarGrid or dict
        Polar grid definition. Can be:

        - PolarGrid object: ``PolarGrid(r_range=(r0, r1), theta_range=(theta0, theta1), nr=nr, ntheta=ntheta)``
        - dict: ``{"r": (r0, r1), "theta": (theta0, theta1), "nr": nr, "ntheta": ntheta}``

        where ``theta`` represents sin of angle (-1, 1 for 180 degree view)
    grid_cart : CartesianGrid or dict
        Cartesian grid definition. Can be:

        - CartesianGrid object: ``CartesianGrid(x_range=(x0, x1), y_range=(y0, y1), nx=nx, ny=ny)``
        - dict: ``{"x": (x0, x1), "y": (y0, y1), "nx": nx, "ny": ny}``
    fc : float
        Phase reference frequency in Hz that the image was formed with, the
        same ``fc`` that was passed to backprojection.
    rotation : float
        Polar origin rotation angle.
    alias_fmod : float
        Range modulation frequency applied to input.

    Returns
    -------
    out : Tensor
        Interpolated radar image.
    """
    cpp_args = _prepare_polar_to_cart_linear_args(
        img, origin, grid_polar, grid_cart, fc, rotation, alias_fmod
    )
    return torch.ops.torchbp.polar_to_cart_linear.default(*cpp_args)


def polar_to_cart_lanczos(
    img: Tensor,
    origin: Tensor,
    grid_polar: "PolarGrid | dict",
    grid_cart: "CartesianGrid | dict",
    fc: float,
    rotation: float = 0,
    alias_fmod: float = 0,
    order: int = 6,
) -> Tensor:
    """
    Interpolate polar radar image to cartesian grid with linear interpolation.

    The input image should be either generated with `dealias=True` or call
    `torchbp.util.bp_polar_range_dealias` first.

    Parameters
    ----------
    img : Tensor
        2D radar image in [range, angle] format. Dimensions should match with grid_polar grid.
        [nbatch, range, angle] if interpolating multiple images at the same time.
    origin : Tensor
        3D antenna phase center of the old image in with respect to new image.
        Units in meters [nbatch, 3] if img shape is 3D.
    grid_polar : PolarGrid or dict
        Polar grid definition. Can be:

        - PolarGrid object: ``PolarGrid(r_range=(r0, r1), theta_range=(theta0, theta1), nr=nr, ntheta=ntheta)``
        - dict: ``{"r": (r0, r1), "theta": (theta0, theta1), "nr": nr, "ntheta": ntheta}``

        where ``theta`` represents sin of angle (-1, 1 for 180 degree view)
    grid_cart : CartesianGrid or dict
        Cartesian grid definition. Can be:

        - CartesianGrid object: ``CartesianGrid(x_range=(x0, x1), y_range=(y0, y1), nx=nx, ny=ny)``
        - dict: ``{"x": (x0, x1), "y": (y0, y1), "nx": nx, "ny": ny}``
    fc : float
        Phase reference frequency in Hz that the image was formed with, the
        same ``fc`` that was passed to backprojection.
    rotation : float
        Polar origin rotation angle.
    order : int
        Number of nearby samples to use for interpolation of one new sample.
    alias_fmod : float
        Range modulation frequency applied to input.

    Returns
    -------
    out : Tensor
        Interpolated radar image.
    """

    if img.dim() == 3:
        nbatch = img.shape[0]
        assert origin.shape == (nbatch, 3)
    else:
        nbatch = 1
        assert origin.shape == (3,)

    r0, r1, theta0, theta1, nr, ntheta, dr, dtheta = unpack_polar_grid(grid_polar)
    x0, x1, y0, y1, nx, ny, dx, dy = unpack_cartesian_grid(grid_cart)
    check_polar_grid_matches_img(img, nr, ntheta)

    return torch.ops.torchbp.polar_to_cart_lanczos.default(
        img,
        origin,
        nbatch,
        rotation,
        fc,
        r0,
        dr,
        theta0,
        dtheta,
        nr,
        ntheta,
        x0,
        y0,
        dx,
        dy,
        nx,
        ny,
        alias_fmod,
        order,
    )


def cart_to_polar(
    img: Tensor,
    origin: Tensor,
    grid_cart: "CartesianGrid | dict",
    grid_polar: "PolarGrid | dict",
    fc: float,
    rotation: float = 0,
    alias_fmod: float = 0,
    method: str | tuple = "linear",
) -> Tensor:
    """
    Interpolate Cartesian radar image to pseudo-polar grid.

    Inverse of :func:`polar_to_cart`. The input is an ordinary Cartesian
    image including the range carrier (as generated by
    :func:`~torchbp.ops.cfbp`, :func:`~torchbp.ops.backprojection_cart_2d` or
    :func:`polar_to_cart`). The interpolation removes the carrier so that the
    output matches a polar image generated with `dealias=True` and range
    modulation `alias_fmod`. The main use is applying algorithms that assume
    a polar grid, such as phase gradient autofocus, to Cartesian format
    images: ``cart_to_polar`` -> process -> :func:`polar_to_cart` back.

    Parameters
    ----------
    img : Tensor
        2D radar image in [x, y] format. Dimensions should match with grid_cart grid.
        [nbatch, x, y] if interpolating multiple images at the same time.
    origin : Tensor
        3D antenna phase center of the new polar image with respect to the input image.
        Units in meters [nbatch, 3] if img shape is 3D.
    grid_cart : CartesianGrid or dict
        Cartesian grid definition. Can be:

        - CartesianGrid object: ``CartesianGrid(x_range=(x0, x1), y_range=(y0, y1), nx=nx, ny=ny)``
        - dict: ``{"x": (x0, x1), "y": (y0, y1), "nx": nx, "ny": ny}``
    grid_polar : PolarGrid or dict
        Polar grid definition. Can be:

        - PolarGrid object: ``PolarGrid(r_range=(r0, r1), theta_range=(theta0, theta1), nr=nr, ntheta=ntheta)``
        - dict: ``{"r": (r0, r1), "theta": (theta0, theta1), "nr": nr, "ntheta": ntheta}``

        where ``theta`` represents sin of angle (-1, 1 for 180 degree view)
    fc : float
        Phase reference frequency in Hz that the image was formed with, the
        same ``fc`` that was passed to backprojection.
    rotation : float
        Polar origin rotation angle.
    alias_fmod : float
        Range modulation frequency applied to output.
    method : str or tuple
        Interpolation method. Valid choices are:
        - "linear": Linear interpolation.
        - ("lanczos", n): Lanczos resampling. `n` is the half of kernel length.

    Returns
    -------
    out : Tensor
        Interpolated radar image in [range, angle] format.
    """
    method_spec = parse_interp_method(
        method, allowed=("linear", "lanczos"), name="method")
    method = method_spec[0]

    if method == "linear":
        return cart_to_polar_linear(img, origin, grid_cart, grid_polar, fc, rotation, alias_fmod)
    else:
        return cart_to_polar_lanczos(
            img, origin, grid_cart, grid_polar, fc, rotation, alias_fmod,
            order=method_spec[1]
        )


def _prepare_cart_to_polar_linear_args(
    img: Tensor,
    origin: Tensor,
    grid_cart: "CartesianGrid | dict",
    grid_polar: "PolarGrid | dict",
    fc: float,
    rotation: float = 0,
    alias_fmod: float = 0
) -> tuple:
    """Prepare arguments for C++ cart_to_polar_linear operator.

    Returns tuple of arguments matching C++ operator signature.
    Used internally by cart_to_polar_linear and for testing.
    """
    nbatch = get_batch_dims_img(img, origin)
    x0, x1, y0, y1, nx, ny, dx, dy = unpack_cartesian_grid(grid_cart)
    r0, r1, theta0, theta1, nr, ntheta, dr, dtheta = unpack_polar_grid(grid_polar)
    check_cartesian_grid_matches_img(img, nx, ny)

    return (img, origin, nbatch, rotation, fc, x0, y0, dx, dy,
            nx, ny, r0, dr, theta0, dtheta, nr, ntheta, alias_fmod)


def cart_to_polar_linear(
    img: Tensor,
    origin: Tensor,
    grid_cart: "CartesianGrid | dict",
    grid_polar: "PolarGrid | dict",
    fc: float,
    rotation: float = 0,
    alias_fmod: float = 0
) -> Tensor:
    """
    Interpolate Cartesian radar image to pseudo-polar grid with linear interpolation.

    Inverse of :func:`polar_to_cart_linear`. The input image should include
    the range carrier, the output is dealiased. See :func:`cart_to_polar`.

    Parameters
    ----------
    img : Tensor
        2D radar image in [x, y] format. Dimensions should match with grid_cart grid.
        [nbatch, x, y] if interpolating multiple images at the same time.
    origin : Tensor
        3D antenna phase center of the new polar image with respect to the input image.
        Units in meters [nbatch, 3] if img shape is 3D.
    grid_cart : CartesianGrid or dict
        Cartesian grid definition. Can be:

        - CartesianGrid object: ``CartesianGrid(x_range=(x0, x1), y_range=(y0, y1), nx=nx, ny=ny)``
        - dict: ``{"x": (x0, x1), "y": (y0, y1), "nx": nx, "ny": ny}``
    grid_polar : PolarGrid or dict
        Polar grid definition. Can be:

        - PolarGrid object: ``PolarGrid(r_range=(r0, r1), theta_range=(theta0, theta1), nr=nr, ntheta=ntheta)``
        - dict: ``{"r": (r0, r1), "theta": (theta0, theta1), "nr": nr, "ntheta": ntheta}``

        where ``theta`` represents sin of angle (-1, 1 for 180 degree view)
    fc : float
        Phase reference frequency in Hz that the image was formed with, the
        same ``fc`` that was passed to backprojection.
    rotation : float
        Polar origin rotation angle.
    alias_fmod : float
        Range modulation frequency applied to output.

    Returns
    -------
    out : Tensor
        Interpolated radar image in [range, angle] format.
    """
    cpp_args = _prepare_cart_to_polar_linear_args(
        img, origin, grid_cart, grid_polar, fc, rotation, alias_fmod
    )
    return torch.ops.torchbp.cart_to_polar_linear.default(*cpp_args)


def cart_to_polar_lanczos(
    img: Tensor,
    origin: Tensor,
    grid_cart: "CartesianGrid | dict",
    grid_polar: "PolarGrid | dict",
    fc: float,
    rotation: float = 0,
    alias_fmod: float = 0,
    order: int = 6,
) -> Tensor:
    """
    Interpolate Cartesian radar image to pseudo-polar grid with Lanczos interpolation.

    Inverse of :func:`polar_to_cart_lanczos`. The input image should include
    the range carrier, the output is dealiased. See :func:`cart_to_polar`.

    Gradient not supported.

    Parameters
    ----------
    img : Tensor
        2D radar image in [x, y] format. Dimensions should match with grid_cart grid.
        [nbatch, x, y] if interpolating multiple images at the same time.
    origin : Tensor
        3D antenna phase center of the new polar image with respect to the input image.
        Units in meters [nbatch, 3] if img shape is 3D.
    grid_cart : CartesianGrid or dict
        Cartesian grid definition. Can be:

        - CartesianGrid object: ``CartesianGrid(x_range=(x0, x1), y_range=(y0, y1), nx=nx, ny=ny)``
        - dict: ``{"x": (x0, x1), "y": (y0, y1), "nx": nx, "ny": ny}``
    grid_polar : PolarGrid or dict
        Polar grid definition. Can be:

        - PolarGrid object: ``PolarGrid(r_range=(r0, r1), theta_range=(theta0, theta1), nr=nr, ntheta=ntheta)``
        - dict: ``{"r": (r0, r1), "theta": (theta0, theta1), "nr": nr, "ntheta": ntheta}``

        where ``theta`` represents sin of angle (-1, 1 for 180 degree view)
    fc : float
        Phase reference frequency in Hz that the image was formed with, the
        same ``fc`` that was passed to backprojection.
    rotation : float
        Polar origin rotation angle.
    alias_fmod : float
        Range modulation frequency applied to output.
    order : int
        Number of nearby samples to use for interpolation of one new sample.

    Returns
    -------
    out : Tensor
        Interpolated radar image in [range, angle] format.
    """

    if img.dim() == 3:
        nbatch = img.shape[0]
        assert origin.shape == (nbatch, 3)
    else:
        nbatch = 1
        assert origin.shape == (3,)

    x0, x1, y0, y1, nx, ny, dx, dy = unpack_cartesian_grid(grid_cart)
    r0, r1, theta0, theta1, nr, ntheta, dr, dtheta = unpack_polar_grid(grid_polar)
    check_cartesian_grid_matches_img(img, nx, ny)

    return torch.ops.torchbp.cart_to_polar_lanczos.default(
        img,
        origin,
        nbatch,
        rotation,
        fc,
        x0,
        y0,
        dx,
        dy,
        nx,
        ny,
        r0,
        dr,
        theta0,
        dtheta,
        nr,
        ntheta,
        alias_fmod,
        order,
    )


# Registers a FakeTensor kernel (aka "meta kernel", "abstract impl")
# that describes what the properties of the output Tensor are given
# the properties of the input Tensor. The FakeTensor kernel is necessary
# for the op to work performantly with torch.compile.
@torch.library.register_fake("torchbp::polar_interp_linear")
def _fake_polar_interp_linear(
    img: Tensor,
    dorigin: Tensor,
    nbatch: int,
    rotation: float,
    fc: float,
    r0: float,
    dr0: float,
    theta0: float,
    dtheta0: float,
    Nr0: int,
    Ntheta0: int,
    r1: float,
    dr1: float,
    theta1: float,
    dtheta1: float,
    Nr1: int,
    Ntheta1: int,
    z1: float,
    alias_fmod: float,
) -> Tensor:
    torch._check(dorigin.dtype == torch.float32)
    torch._check(img.dtype == torch.complex64)
    return torch.empty((nbatch, Nr1, Ntheta1), dtype=torch.complex64, device=img.device)


@torch.library.register_fake("torchbp::polar_interp_linear_grad")
def _fake_polar_interp_linear_grad(
    grad: Tensor,
    img: Tensor,
    dorigin: Tensor,
    nbatch: int,
    rotation: float,
    fc: float,
    r0: float,
    dr0: float,
    theta0: float,
    dtheta0: float,
    Nr0: int,
    Ntheta0: int,
    r1: float,
    dr1: float,
    theta1: float,
    dtheta1: float,
    Nr1: int,
    Ntheta1: int,
    z1: float,
    alias_fmod: float,
) -> Tensor:
    torch._check(dorigin.dtype == torch.float32)
    torch._check(img.dtype == torch.complex64)
    ret = []
    if img.requires_grad:
        ret.append(torch.empty_like(img))
    else:
        ret.append(None)
    if dorigin.requires_grad:
        ret.append(torch.empty_like(dorigin))
    else:
        ret.append(None)
    return ret


@torch.library.register_fake("torchbp::polar_to_cart_linear")
def _fake_polar_to_cart_linear(
    img: Tensor,
    origin: Tensor,
    nbatch: int,
    rotation: float,
    fc: float,
    r0: float,
    dr: float,
    theta0: float,
    dtheta: float,
    nr: int,
    ntheta: int,
    x0: float,
    y0: float,
    dx: float,
    dy: float,
    nx: int,
    ny: int,
    alias_fmod: float,
) -> Tensor:
    torch._check(origin.dtype == torch.float32)
    torch._check(img.dtype == torch.complex64)
    return torch.empty((nbatch, nx, ny), dtype=torch.complex64, device=img.device)


@torch.library.register_fake("torchbp::polar_to_cart_linear_grad")
def _fake_polar_to_cart_linear_grad(
    grad: Tensor,
    img: Tensor,
    origin: Tensor,
    nbatch: int,
    rotation: float,
    fc: float,
    r0: float,
    dr: float,
    theta0: float,
    dtheta: float,
    nr: int,
    ntheta: int,
    x0: float,
    y0: float,
    dx: float,
    dy: float,
    nx: int,
    ny: int,
    alias_fmod: float,
) -> Tensor:
    torch._check(origin.dtype == torch.float32)
    torch._check(img.dtype == torch.complex64)
    ret = []
    if img.requires_grad:
        ret.append(torch.empty_like(img))
    else:
        ret.append(None)
    if origin.requires_grad:
        ret.append(torch.empty_like(origin))
    else:
        ret.append(None)
    return ret


@torch.library.register_fake("torchbp::cart_to_polar_linear")
def _fake_cart_to_polar_linear(
    img: Tensor,
    origin: Tensor,
    nbatch: int,
    rotation: float,
    fc: float,
    x0: float,
    y0: float,
    dx: float,
    dy: float,
    nx: int,
    ny: int,
    r0: float,
    dr: float,
    theta0: float,
    dtheta: float,
    nr: int,
    ntheta: int,
    alias_fmod: float,
) -> Tensor:
    torch._check(origin.dtype == torch.float32)
    torch._check(img.dtype == torch.complex64)
    return torch.empty((nbatch, nr, ntheta), dtype=torch.complex64, device=img.device)


@torch.library.register_fake("torchbp::cart_to_polar_linear_grad")
def _fake_cart_to_polar_linear_grad(
    grad: Tensor,
    img: Tensor,
    origin: Tensor,
    nbatch: int,
    rotation: float,
    fc: float,
    x0: float,
    y0: float,
    dx: float,
    dy: float,
    nx: int,
    ny: int,
    r0: float,
    dr: float,
    theta0: float,
    dtheta: float,
    nr: int,
    ntheta: int,
    alias_fmod: float,
) -> Tensor:
    torch._check(origin.dtype == torch.float32)
    torch._check(img.dtype == torch.complex64)
    ret = []
    if img.requires_grad:
        ret.append(torch.empty_like(img))
    else:
        ret.append(None)
    if origin.requires_grad:
        ret.append(torch.empty_like(origin))
    else:
        ret.append(None)
    return ret


def _backward_polar_interp_linear(ctx, grad):
    img = ctx.saved_tensors[0]
    dorigin = ctx.saved_tensors[1]
    ret = torch.ops.torchbp.polar_interp_linear_grad.default(
        grad, img, dorigin, *ctx.saved
    )
    grads = [None] * polar_interp_linear_args
    grads[0] = ret[0]
    grads[1] = ret[1]
    return tuple(grads)


def _setup_context_polar_interp_linear(ctx, inputs, output):
    img, dorigin, *rest = inputs
    for i in range(len(ctx.needs_input_grad)):
        if ctx.needs_input_grad[i]:
            if i <= 1:
                continue
            raise NotImplementedError("Only img and dorigin gradient supported")
    ctx.saved = rest
    ctx.save_for_backward(img, dorigin)


def _backward_polar_to_cart_linear(ctx, grad):
    img = ctx.saved_tensors[0]
    origin = ctx.saved_tensors[1]
    ret = torch.ops.torchbp.polar_to_cart_linear_grad.default(
        grad, img, origin, *ctx.saved
    )
    grads = [None] * polar_to_cart_linear_args
    grads[0] = ret[0]
    grads[1] = ret[1]
    return tuple(grads)


def _setup_context_polar_to_cart_linear(ctx, inputs, output):
    img, origin, *rest = inputs
    for i in range(len(ctx.needs_input_grad)):
        if ctx.needs_input_grad[i]:
            if i <= 1:
                continue
            raise NotImplementedError("Only img gradient supported")
    ctx.saved = rest
    ctx.save_for_backward(img, origin)


torch.library.register_autograd(
    "torchbp::polar_interp_linear",
    _backward_polar_interp_linear,
    setup_context=_setup_context_polar_interp_linear,
)
torch.library.register_autograd(
    "torchbp::polar_to_cart_linear",
    _backward_polar_to_cart_linear,
    setup_context=_setup_context_polar_to_cart_linear,
)


def _backward_cart_to_polar_linear(ctx, grad):
    img = ctx.saved_tensors[0]
    origin = ctx.saved_tensors[1]
    ret = torch.ops.torchbp.cart_to_polar_linear_grad.default(
        grad, img, origin, *ctx.saved
    )
    grads = [None] * cart_to_polar_linear_args
    grads[0] = ret[0]
    grads[1] = ret[1]
    return tuple(grads)


def _setup_context_cart_to_polar_linear(ctx, inputs, output):
    img, origin, *rest = inputs
    for i in range(len(ctx.needs_input_grad)):
        if ctx.needs_input_grad[i]:
            if i <= 1:
                continue
            raise NotImplementedError("Only img and origin gradient supported")
    ctx.saved = rest
    ctx.save_for_backward(img, origin)


torch.library.register_autograd(
    "torchbp::cart_to_polar_linear",
    _backward_cart_to_polar_linear,
    setup_context=_setup_context_cart_to_polar_linear,
)


def div_2d_interp_linear(
    img1: Tensor,
    img2: Tensor
) -> Tensor:
    """
    Calculate img1 / img2 and interpolate img2 dimensions to match img1.

    Gradient is not supported.

    Parameters
    ----------
    img1 : Tensor
        2D or 3D image with complex64 or float type.
    img2 : Tensor
        2D or 3D image with complex64 or float type.
        If 3D, the first dimension must match with img1.

    Returns
    -------
    out : Tensor
        img1 / img2.
    """

    if img1.dim() == 3:
        nbatch = img1.shape[0]
        if img2.dim() == 3 and img2.shape[0] != nbatch or img2.dim() == 2 and nbatch != 1:
            raise ValueError(f"Invalid dimensions {img1.shape} and {img2.shape}")
    else:
        nbatch = 1
        if img2.dim() == 3 and img2.shape[0] != 1:
            raise ValueError(f"Invalid dimensions {img1.shape} and {img2.shape}")

    na0 = img1.shape[-2]
    na1 = img1.shape[-1]
    nb0 = img2.shape[-2]
    nb1 = img2.shape[-1]

    return torch.ops.torchbp.div_2d_interp_linear.default(
        img1,
        img2,
        nbatch,
        na0, na1,
        nb0, nb1
    )


def mul_2d_interp_linear(
    img1: Tensor,
    img2: Tensor
) -> Tensor:
    """
    Calculate img1 * img2 and interpolate img2 dimensions to match img1.

    Gradient is not supported.

    Parameters
    ----------
    img1 : Tensor
        2D or 3D image with complex64 or float type.
    img2 : Tensor
        2D or 3D image with complex64 or float type.
        If 3D, the first dimension must match with img1.

    Returns
    -------
    out : Tensor
        img1 * img2.
    """

    if img1.dim() == 3:
        nbatch = img1.shape[0]
        if img2.dim() == 3 and img2.shape[0] != nbatch or img2.dim() == 2 and nbatch != 1:
            raise ValueError(f"Invalid dimensions {img1.shape} and {img2.shape}")
    else:
        nbatch = 1
        if img2.dim() == 3 and img2.shape[0] != 1:
            raise ValueError(f"Invalid dimensions {img1.shape} and {img2.shape}")

    na0 = img1.shape[-2]
    na1 = img1.shape[-1]
    nb0 = img2.shape[-2]
    nb1 = img2.shape[-1]

    return torch.ops.torchbp.mul_2d_interp_linear.default(
        img1,
        img2,
        nbatch,
        na0, na1,
        nb0, nb1
    )
