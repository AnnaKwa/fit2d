import numpy as np
from typing import Sequence, Tuple, Mapping

from ._likelihood import lnlike
import random

# for using emcee, neet to generate starting positions


def piecewise_start_points(
        nwalkers: int,
        bounds: Sequence[Tuple[float, float]],
        k_i: int,
        nki: int,
        k_pa: int,
        nkpa: int,
        radii_to_interpolate: Sequence[float],
        kpc_per_pixel: float,
        random_seed: int = 1234
) -> np.ndarray:
    start_points=[]
    nbins = len(bounds)
    np.random.seed(random_seed)
    # needed for n_i (clean up later)
    r_max_kpc = np.max(radii_to_interpolate)
    intl_knots_i = list(np.linspace(0, r_max_kpc / kpc_per_pixel, nki))
    t_i = [intl_knots_i[0]]*k_i + intl_knots_i + [intl_knots_i[-1]]*k_i
    n_i = len(t_i) - k_i - 1 # order of B-spline
    # needed for n_pa (clean up later)
    intl_knots_pa = list(np.linspace(0, r_max_kpc / kpc_per_pixel, nkpa))
    t_pa = [intl_knots_pa[0]]*k_pa + intl_knots_pa + [intl_knots_pa[-1]]*k_pa
    n_pa = len(t_pa) - k_pa - 1 # order of B-spline

    for walker in range(nwalkers):
        start_pos = []
        # treating last 2 bounds separately (lists)
        for bin in range(nbins - (n_i+ n_pa)):
            start_pos.append(np.random.random()*(bounds[bin][1] - bounds[bin][0]) + bounds[bin][0])
        # bounds for bspline coeff params (lists)
        for i in range(n_i):
            start_pos.append(random.uniform(bounds[-(n_i+n_pa)+i][0],bounds[-(n_i+n_pa)+i][-1]))
        for i in range(n_pa):
            start_pos.append(random.uniform(bounds[-(n_pa)+i][0],bounds[-(n_pa)+i][-1]))

        start_points.append(start_pos)
    return np.array(start_points)


def nfw_start_points(
        nwalkers: int,
        bounds: Sequence[Tuple[float, float]],
        lnlike_args: Mapping,
        grid_points_per_param: Sequence[int] = None,
        random_seed: int = 1234,
):
    grid_points_per_param = grid_points_per_param or [4 for param in bounds]
    boundary_offsets = [0.1 * (bound[1] - bound[0]) for bound in bounds]

    start_grid = [
        np.linspace(bound[0] + boundary_offset, bound[1] - boundary_offset, num_to_sample)
        for bound, boundary_offset, num_to_sample
        in zip(bounds, boundary_offsets, grid_points_per_param)
        ]
    # explode to all possible combinations of starting params
    possible_start_combinations_0 = [row.flatten() for row in np.meshgrid(*start_grid)]
    possible_start_combinations = list(zip(*possible_start_combinations_0))

    lnlike_grid = [
        lnlike(
            parameter_space_point, **lnlike_args)[0]
        for parameter_space_point in possible_start_combinations]
    start_point = possible_start_combinations[np.argmax(np.array(lnlike_grid))]
    # random draw to start slightly away (5% of bounds range) from each start point
    start_point_radii = [0.05 * (bound[1]-bound[0]) for bound in bounds]
    return start_point, start_point_radii
