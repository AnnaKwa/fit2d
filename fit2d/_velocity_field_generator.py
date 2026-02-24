from missingpy import KNNImputer
import numpy as np
from scipy.interpolate import interp1d, UnivariateSpline
from typing import Sequence

from ._galaxy import RingModel
from ._helpers import create_blurred_mask
from scipy.optimize import newton # root finder
from scipy import interpolate # for B-spline fitting
import time
import sympy as sp


def _filter_indices(x, y, xdim, ydim):
    x_mask = x < xdim
    y_mask = y < ydim
    mask = x_mask * y_mask
    return mask

def root_solve(r_cen, x, y, x_center, y_center, ti, ci, ki, tpa, cpa, kpa, kpc_per_pixel):
    inc_r = interpolate.BSpline(ti,ci,ki)(r_cen * kpc_per_pixel)
    pa_r = interpolate.BSpline(tpa,cpa,kpa)(r_cen * kpc_per_pixel)

    val = np.sqrt(
        np.cos(pa_r) **2 * ((y - y_center)**2 + (x - x_center)**2 / np.cos(inc_r)**2 )
        + np.sin(pa_r) **2 * ((x - x_center)**2 + (y - y_center)**2 / np.cos(inc_r)**2 )
        + np.sin(2 * pa_r) * np.tan(inc_r) **2 * (x - x_center) * (y - y_center)) - r_cen
    return val

def create_2d_velocity_field(
        galaxy,
        radii: Sequence[float],
        v_rot: Sequence[float],
        #i: Sequence[float],
        #pa: Sequence[float],
        k_i: int,
        k_pa: int,
        nknots_i: int,
        nknots_pa: int,
        model,
        bin_edges,
        radii_to_interpolate: Sequence[float],
        v_sys,
        x_dim,
        y_dim,
        #x_center,
        #y_center,
        params,
        kpc_per_pixel: float,
        r_min_kpc: float=0.,
        r_max_kpc: float=None,
):
    # when I timed each piece below, the entire function took about 0.8 seconds (lnlike took about 1 second)

    ############ 0.001 seconds
    v_interp_func = interp1d(radii, v_rot, bounds_error=False, fill_value=np.nan)
    r_max_kpc = r_max_kpc or np.max(radii)
    # flattened_x_y_pairs = np.array(np.meshgrid(np.arange(x_dim), np.arange(y_dim))).T.reshape(-1, 2).T
    # x, y = flattened_x_y_pairs[0], flattened_x_y_pairs[1]
    x_y_pairs = np.array(np.meshgrid(np.arange(0, x_dim, 10), np.arange(0, y_dim, 10))).T.reshape(-1, 2).T
    x, y = x_y_pairs[0], x_y_pairs[1]

    # Defining an array for the pixel center (same shape as x,y)
    #x_center = (np.full((1024,1024),512)).flatten()
    #y_center = (np.full((1024,1024),512)).flatten()
    x_center = np.full_like(x, x_dim/2)
    y_center = np.full_like(y, y_dim/2)

    # Constant struct param values given in notebook
    inc_const = np.radians(67)
    pa_const = np.radians(40)
    ########################

    ############ 0.001 seconds
    # Initial guesses for rcen vals based off const inc and pa
    rcs = np.sqrt(
    np.cos(pa_const) **2 * ((y - y_center)**2 + (x - x_center)**2 / np.cos(inc_const)**2 )
    + np.sin(pa_const) **2 * ((x - x_center)**2 + (y - y_center)**2 / np.cos(inc_const)**2 )
    + np.sin(2 * pa_const) * np.tan(inc_const) **2 * (x - x_center) * (y - y_center))
    ########################

    ############ 0.0009 seconds
    # rmax in units of pixels (change to unitless)
    rmax_kpc = np.max(radii_to_interpolate)
    intl_knots_i = list(np.linspace(0, rmax_kpc/kpc_per_pixel, nknots_i))
    intl_knots_pa = list(np.linspace(0, r_max_kpc/kpc_per_pixel, nknots_pa))

    # Open uniform B-splines need 2k end knots
    t_i = [intl_knots_i[0]]*k_i + intl_knots_i + [intl_knots_i[-1]]*k_i
    t_pa = [intl_knots_pa[0]]*k_pa + intl_knots_pa + [intl_knots_pa[-1]]*k_pa

    n_i, n_pa = len(t_i) - k_i - 1, len(t_pa) - k_pa - 1
    # B-spline parameters defined in notebook
    c_i = params[-(n_i + n_pa): -n_pa]
    c_pa = np.array(params[-n_pa:])
    ########################

    ############ 0.03 seconds
    f = interpolate.interp2d(
    np.arange(0, x_dim, 10),
    np.arange(0, y_dim, 10),
    newton(root_solve, rcs, args=(x, y, x_center, y_center, t_i, c_i, k_i, t_pa, c_pa, k_pa, kpc_per_pixel,), maxiter = 50),
    kind = 'linear'
    )
    ########################

    # change params to ci, cpa, etc.
    #roots = newton(root_solve, rcs, args=(x, y, x_center, y_center, t_i, c_i, k_i, t_pa, c_pa, k_pa, kpc_per_pixel,), maxiter = 50)
    #r_cen = roots

    ############ about 0.1 seconds
    #r_cen = rcs # rcen with const inc and pa chosen by us
    r_cen = f(np.arange(x_dim), np.arange(y_dim)).flatten()
    ########################

    ############ almost 0.2 seconds
    inc_r = interpolate.BSpline(t_i,c_i,k_i)(r_cen * kpc_per_pixel)
    pa_r = interpolate.BSpline(t_pa,c_pa,k_pa)(r_cen * kpc_per_pixel)
    ########################

    ############ 0.05 seconds (used to be 0.2 seconds)
    # The arrays need to be flattened like before
    #flattened_x_y_pairs = np.array(np.meshgrid(np.arange(x_dim), np.arange(y_dim))).T.reshape(-1, 2).T
    #x, y = flattened_x_y_pairs[0], flattened_x_y_pairs[1]
    xrange = np.arange(x_dim)
    x = np.repeat(xrange, y_dim)
    y = np.tile(xrange, x_dim)

    x_center, y_center = np.full_like(x, x_dim/2), np.full_like(y, y_dim/2)
    ########################

    ######## Rohit's asymm drift #########

    #Asymmetric Drift Correction: sigma_D^2 = -R*sigma^2 d/dR(ln(Sigma_HI*sigma^2))
    #Convert Bins in Log-Log space
    #st = time.process_time()
    sigma = galaxy.observed_2d_dispersion.flatten()
    SigmaHI = galaxy.observed_2d_intensity_field.flatten()

    interpolate_x=[]
    interpolate_y=[]
    sigma_bin = []
    sigma_bin_err = []
    SigmaHI_bin = []
    SigmaHI_bin_err = []
    S_bin = []
    r=[]
    #S_bin_err = []

    bins = np.linspace(0,np.max(r_cen*kpc_per_pixel),30)
    #change bin size --> create new list of bins (don't have to use bin_edges)
    #test error size of approximation based on bin size
    for i in range(len(bins)-1):
    	bin_mask = (r_cen >= bins[i]/kpc_per_pixel) & (r_cen <= bins[i+1]/kpc_per_pixel)
    	ring = sigma[bin_mask]**2*SigmaHI[bin_mask]
    	sigma_ring = np.nanmean(sigma[bin_mask])
    	sigma_err = np.nanstd(sigma[bin_mask])
    	SigmaHI_ring = np.nanmean(SigmaHI[bin_mask])
    	SigmaHI_err = np.nanstd(SigmaHI[bin_mask])
    	sigma_bin.append(sigma_ring)
    	sigma_bin_err.append(sigma_err)
    	SigmaHI_bin.append(SigmaHI_ring)
    	SigmaHI_bin_err.append(SigmaHI_err)
    	S_bin.append(SigmaHI_ring*sigma_ring**2)
    	r.append((bins[i]+bins[i+1])/2)

    	#print('mean for ring:',np.log(np.nanmean(ring)))
    	if not np.isnan(np.nanmean(ring)):
	    	interpolate_y.append(np.log(sigma_ring**2*SigmaHI_ring))
	    	interpolate_x.append((bins[i]+bins[i+1])/2)

    #print(interpolate_x,interpolate_y)
    spline = UnivariateSpline(interpolate_x,interpolate_y,k=2,s=1)
    ddR = spline.derivative(n=1)
    r_cen_kpc = r_cen*kpc_per_pixel
    asym_drift = -(sigma)**2*ddR(r_cen_kpc)*(r_cen_kpc)
    #print(np.shape(asym_drift)[0])
    #if np.shape(asym_drift)[0] != 262144:
    #	print(f'AD: {np.shape(asym_drift)}')
    #drift_map = np.zeros(shape=(y_dim, x_dim))
    #drift_map[y_new, x_new] = asym_drift


    ######################
    # SAVING DATA TO NPY #
    ######################
    with open('interp_x.npy','wb') as f:
    	np.save(f,interpolate_x)
    with open('interp_y.npy','wb') as f:
    	np.save(f,interpolate_y)
    with open('drift_map.npy','wb') as f:
    	np.save(f,asym_drift)
    ddr_save = ddR(r_cen*kpc_per_pixel)
    with open('ddR.npy','wb') as f:
    	np.save(f,ddr_save)
    with open('spline.npy','wb') as f:
    	np.save(f,spline(r_cen*kpc_per_pixel))
    with open('r_cen.npy','wb') as f:
    	np.save(f,r_cen*kpc_per_pixel)
    with open('sigma.npy','wb') as f:
    	np.save(f,sigma)
    with open('SigmaHI.npy','wb') as f:
    	np.save(f,SigmaHI)
    with open('sigma_bin.npy','wb') as f:
    	np.save(f,sigma_bin)
    with open('sigma_bin_err.npy','wb') as f:
    	np.save(f,sigma_bin_err)
    with open('SigmaHI_bin.npy','wb') as f:
    	np.save(f,SigmaHI_bin)
    with open('SigmaHI_bin_err.npy','wb') as f:
    	np.save(f,SigmaHI_bin_err)
    with open('r_bin.npy','wb') as f:
    	np.save(f,r)
    with open('S_bin.npy','wb') as f:
    	np.save(f,S_bin)
    ###########################################

    ############ 0.3 seconds
    # Anna's code - don't touch
    # 0.08 seconds
    cos_theta = ( (y - y_center) * np.cos(pa_r) - (x - x_center) * np.sin(pa_r) ) / r_cen
    # 0.08 seconds
    v_rot_interp = v_interp_func(r_cen * kpc_per_pixel)
    v_los_flattened = v_rot_interp * np.sin(inc_r) * cos_theta + v_sys

    # 0.1 seconds
    # could natural bounds on c params be whatever combination gives rcen values larger than 10,000 kpc (bin_edges[-1])?
    r_mask = (r_cen >= 0) & (r_cen <= bin_edges[-1]/kpc_per_pixel)
    v_los_flattened = v_los_flattened[r_mask]
    x_new = x[r_mask]
    y_new = y[r_mask]


    # switched indices order and rotation to match FITS file array data
    v_field = np.zeros(shape=(y_dim, x_dim))
    v_field[y_new, x_new] = v_los_flattened
    v_field = np.nan_to_num(v_field)
    #######################


    return v_field


def create_2d_velocity_field_old(
    radii: Sequence[float],
    v_rot: Sequence[float],
    ring_model: RingModel,
    kpc_per_pixel: float,
    v_systemic: float,
    image_xdim: int,
    image_ydim: int,
    n_interp_r=150,
    n_interp_theta=150,
    n_neighbors_impute=2,
    mask_sigma=1.,
    harmonic_coefficients=None
):
    """
        radii (Sequence[float]): radii for which modeled 1D velocities are provided. [kpc]
        v_rot (Sequence[float]): Modeled 1D velocities at radii.
        n_interp_r (int, optional): Number of radii to use in constructing modeled field.
            Defaults to 75.
        n_interp_theta (int, optional): Number of azimuthal angles to use in construction modeled field.
            Defaults to 700.
    
        This code takes a (r, theta) coordinate in the galaxy's coordinate frame
        and the rotational velocity at that point (also in the galaxy's rest coordinate frame)
        and calculates 
            i) the pixel position that corresponds to that coordinate, in the observer's frame,
            accounting for position angle and inclination of the galaxy disk & systemic velocity.
        ii) the line of sight velocity (i.e. what the first moment map shows) at that pixel

        We start in the galaxy coordinates and transform to the observer pixel coordinates, instead of vice versa,
        because there is a one to one mapping of galaxy coord -> pixel but there is not a one to one mapping in the other direction
        (multiple radii of the galaxy may lie in one pixel).

        It iterates over many radii and angles in the galaxy frame and fills in the corresponding pixels.
        Even then, however, there will be pixels that are not filled in with a line of sight velocity,
        because we are sampling discrete points in the galaxy coordinate frame.

        Therefore the last step is to use a nearest neighbors algorithm, which fill in the line of sight values for
        empty pixels by interpolating the values of nearby pixels.
  
    uses tilted ring model parameters to calculate velocity field
    using eqn 1-3 of 1709.02049 and v_rot from mass model
    it is easier to loop through polar coordinates and then map the v_los to the
    nearest x,y point
    returns 2d velocity field array
    """
    # ndarray x/y dims are flipped from ds9 display
    v_field = np.zeros(shape=(image_ydim, image_xdim))
    v_field[:] = np.nan
    v_rot_interp = interp1d(radii, v_rot)

    radii_interp = np.linspace(np.min(radii), np.max(radii), n_interp_r)
    theta = np.linspace(0, 2.0 * np.pi, n_interp_theta)
    flattened_r_v_pairs = np.array(np.meshgrid(radii_interp, theta)).T.reshape(-1, 2).T
    r, theta = flattened_r_v_pairs[0], flattened_r_v_pairs[1]
    v = v_rot_interp(r)

    x, y, v_los = _calc_v_los_at_r_theta(
        ring_model, v, r, theta, kpc_per_pixel, v_systemic, harmonic_coefficients,
    )
    x = np.round(x).astype(int) 
    y = np.round(y).astype(int)
    
    # mask to pixels within image dimensions
    image_dim_mask = _filter_indices(x, y, image_xdim, image_ydim)
    x_mask, y_mask, v_los_mask = x[image_dim_mask], y[image_dim_mask], v_los[image_dim_mask]

    v_field[y_mask, x_mask] = v_los_mask

    near_neighbors_mask = create_blurred_mask(v_field, mask_sigma)

    imputer = KNNImputer(n_neighbors=n_neighbors_impute, weights="distance")
    v_field = imputer.fit_transform(np.where(near_neighbors_mask == 1, v_field, 0.0))
    v_field[v_field == 0] = np.nan

    # rotate to match the fits data field
    v_field = np.rot90(v_field, 3)
    return v_field


def _convert_galaxy_to_observer_coords(ring_model, r, theta, kpc_per_pixel):
    """
    Transforms the r, theta coords in galaxy frame to the x,y pixel coords of observer frame.

    :param r: physical distance from center [kpc]
    :param theta: azimuthal measured CCW from major axis in plane of disk
    :return: x, y coords in observer frame after applying inc and position angle adjustment
    """
    inc = ring_model.interp_ring_parameters["inc"](r)
    pos_ang = ring_model.interp_ring_parameters["pos_ang"](r)
    x_kpc = -r * (
            -np.cos(pos_ang) * np.cos(theta) + np.sin(pos_ang) * np.sin(theta) * np.cos(
        inc)
    )
    y_kpc = r * (
            np.sin(pos_ang) * np.cos(theta) + np.cos(pos_ang) * np.sin(theta) * np.cos(
        inc)
    )
    x_pix = x_kpc / kpc_per_pixel
    y_pix = y_kpc / kpc_per_pixel
    return x_pix, y_pix


def _harmonic_expansion_los_velocity(theta, harmonic_coefficients=None):
    # sum over n: c_n * cos(n * phi + phase_n) + s_n * sin(n * phi + phase_n)
    # ANGLES ARE IN RADIANS
    harmonic_coefficients = harmonic_coefficients or {
        "c1": 0., "s1": 0., "phase1": 0.,
        "c2": 0., "s2": 0., "phase2": 0.
        }
    fit_order = max([int(key[-1]) for key in harmonic_coefficients])
    sum = 0.
    for i in range(fit_order):
        n = i+1
        c_n = harmonic_coefficients.get(f"c{n}", 0.)
        s_n = harmonic_coefficients.get(f"s{n}", 0.)
        phase_n = harmonic_coefficients.get(f"phase{n}", 0)
        sum += c_n * np.cos(theta + phase_n) + s_n * np.sin(theta + phase_n)
    return sum


def _calc_v_los_at_r_theta(ring_model, v_rot, r, theta, kpc_per_pixel, v_systemic, harmonic_coefficients=None):
    # transforms rotational velocity in galaxy frame to line of sight velocity in observer frame
    inc = ring_model.interp_ring_parameters["inc"](r)
    x0 = ring_model.interp_ring_parameters["x_center"](r)
    y0 = ring_model.interp_ring_parameters["y_center"](r)

    x_from_galaxy_center, y_from_galaxy_center = _convert_galaxy_to_observer_coords(
        ring_model, r, theta, kpc_per_pixel
    )
    v_los = v_rot * np.cos(theta) * np.sin(inc) + v_systemic \
        + _harmonic_expansion_los_velocity(theta, harmonic_coefficients)

    x = x0 + x_from_galaxy_center
    y = y0 + y_from_galaxy_center

    return x, y, v_los
