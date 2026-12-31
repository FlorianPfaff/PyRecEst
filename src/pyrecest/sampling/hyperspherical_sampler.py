import itertools
from abc import abstractmethod
from math import ceil

# pylint: disable=no-name-in-module,no-member
import numpy as np
from pyrecest import backend
from pyrecest.backend import (
    arange,
    arccos,
    arctan2,
    array,
    clip,
    column_stack,
    cos,
    deg2rad,
    empty,
    linspace,
    pi,
    sin,
    sqrt,
    stack,
    vstack,
)

from ..distributions.hypersphere_subset.abstract_spherical_distribution import (
    AbstractSphericalDistribution,
)
from ..distributions.hypersphere_subset.hyperhemispherical_uniform_distribution import (
    HyperhemisphericalUniformDistribution,
)
from ..distributions.hypersphere_subset.hyperspherical_uniform_distribution import (
    HypersphericalUniformDistribution,
)
from .abstract_sampler import AbstractSampler
from .hypertoroidal_sampler import CircularUniformSampler
from .leopardi_sampler import get_partition_points_cartesian

_TEXT_TYPES = (str, bytes, bytearray, np.str_, np.bytes_)


def _validate_integral_scalar(value, name: str, *, minimum: int) -> int:
    try:
        scalar = np.asarray(value)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if scalar.ndim != 0:
        raise ValueError(f"{name} must be a scalar integer")

    scalar_value = scalar.item()
    if isinstance(scalar_value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, not a boolean")
    if isinstance(scalar_value, _TEXT_TYPES):
        raise ValueError(f"{name} must be an integer")

    try:
        integer_value = int(scalar_value)
        float_value = float(scalar_value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc

    if not np.isfinite(float_value) or not float_value.is_integer():
        raise ValueError(f"{name} must be a finite integer")
    if integer_value < minimum:
        if minimum == 0:
            raise ValueError(f"{name} must be nonnegative")
        raise ValueError(f"{name} must be positive")
    return integer_value


def _validate_positive_integral_scalar(value, name: str) -> int:
    return _validate_integral_scalar(value, name, minimum=1)


def _normalize_hopf_grid_density_parameter(
    grid_density_parameter, *, first_minimum: int
):
    message = "grid_density_parameter must be a scalar or contain one or two entries"
    try:
        density_array = np.asarray(grid_density_parameter)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(message) from exc

    if density_array.ndim == 0:
        grid_density_values = [grid_density_parameter]
    else:
        try:
            grid_density_values = list(grid_density_parameter)
        except TypeError as exc:
            raise ValueError(message) from exc

    if len(grid_density_values) not in (1, 2):
        raise ValueError(message)

    normalized = [
        _validate_integral_scalar(
            grid_density_values[0],
            "grid_density_parameter[0]",
            minimum=first_minimum,
        )
    ]
    if len(grid_density_values) == 2:
        normalized.append(
            _validate_positive_integral_scalar(
                grid_density_values[1], "grid_density_parameter[1]"
            )
        )
    return normalized


def _normalize_fibonacci_hopf_grid_density_parameter(grid_density_parameter):
    return _normalize_hopf_grid_density_parameter(
        grid_density_parameter, first_minimum=1
    )


def _normalize_healpix_hopf_grid_density_parameter(grid_density_parameter):
    return _normalize_hopf_grid_density_parameter(
        grid_density_parameter, first_minimum=0
    )


def _validate_grid_dim(name: str, dim: int, expected_dim: int) -> None:
    if int(dim) != int(expected_dim):
        raise ValueError(
            f"{name} is only implemented for S{expected_dim} (dim={expected_dim})"
        )


def get_grid_hypersphere(method: str, grid_density_parameter: int, dim: int):
    if method == "healpix":
        _validate_grid_dim("HealpixSampler", dim, 2)
        samples, grid_specific_description = HealpixSampler().get_grid(
            grid_density_parameter
        )
    elif method == "driscoll_healy":
        _validate_grid_dim("DriscollHealySampler", dim, 2)
        samples, grid_specific_description = DriscollHealySampler().get_grid(
            grid_density_parameter
        )
    elif method in ("fibonacci", "spherical_fibonacci"):
        _validate_grid_dim("SphericalFibonacciSampler", dim, 2)
        samples, grid_specific_description = SphericalFibonacciSampler().get_grid(
            grid_density_parameter
        )
    elif method == "healpix_hopf":
        _validate_grid_dim("HealpixHopfSampler", dim, 3)
        samples, grid_specific_description = HealpixHopfSampler().get_grid(
            grid_density_parameter
        )
    elif method == "fibonacci_hopf":
        _validate_grid_dim("FibonacciHopfSampler", dim, 3)
        samples, grid_specific_description = FibonacciHopfSampler().get_grid(
            grid_density_parameter
        )
    elif method == "leopardi":
        ls = LeopardiSampler(original_code_column_order=True)
        samples, grid_specific_description = ls.get_grid(grid_density_parameter, dim)
    elif method in ("leopardi_symm_antipodal",):
        ls_symm = SymmetricLeopardiSampler(
            original_code_column_order=True,
            delete_half=False,
            symmetry_type="antipodal",
        )
        samples, grid_specific_description = ls_symm.get_grid(
            grid_density_parameter, dim
        )
    elif method in ("leopardi_symm_plane",):
        ls_symm = SymmetricLeopardiSampler(
            original_code_column_order=True, delete_half=False, symmetry_type="plane"
        )
        samples, grid_specific_description = ls_symm.get_grid(
            grid_density_parameter, dim
        )
    else:
        raise ValueError(f"Unknown method {method}")

    return samples, grid_specific_description


def get_grid_sphere(method: str, grid_density_parameter: int):
    return get_grid_hypersphere(method, grid_density_parameter, dim=2)


def get_grid_hyperhemisphere(method: str, grid_density_parameter: int, dim: int):
    if method in ("leopardi_symm",):
        ls_symm = SymmetricLeopardiSampler(
            original_code_column_order=True, delete_half=True, symmetry_type=""
        )
        samples, _ = ls_symm.get_grid(grid_density_parameter * 2, dim)
        # To have upper half along last dim instead of first
        grid_specific_description = {
            "scheme": method,
            "n_side": grid_density_parameter,
        }
    elif method in ("leopardi_symm_plane", "leopardi_symm_antipodal"):
        raise ValueError(
            "In grids for the hyperhemisphere, there is no southern hemisphere (those points are discarded). "
            "Hence, specifying the symmetry type (plane/antipodal) does not make sense."
            'Use "leopardi_symm" for hyperhemispheres instead of "leopardi_symm_plane" or "leopardi_symm_antipodal".'
        )
    elif method == "leopardi":
        raise ValueError(
            "Leopardi sampler does not support sampling on hyperhemispheres. Use 'leopardi_symm' instead."
        )
    else:
        raise ValueError(f"Unknown method {method}")

    return samples, grid_specific_description


class AbstractHypersphericalUniformSampler(AbstractSampler):
    def sample_stochastic(self, n_samples: int, dim: int):
        return HypersphericalUniformDistribution(dim).sample(n_samples)

    @abstractmethod
    def get_grid(self, grid_density_parameter, dim: int):
        raise NotImplementedError()


class AbstractHyperhemisphericalUniformSampler(AbstractSampler):
    def sample_stochastic(self, n_samples: int, dim: int):
        return HyperhemisphericalUniformDistribution(dim).sample(n_samples)

    @abstractmethod
    def get_grid(self, grid_density_parameter, dim: int):
        raise NotImplementedError()


class AbstractSphericalUniformSampler(AbstractHypersphericalUniformSampler):
    def sample_stochastic(
        self, n_samples: int, dim: int = 2
    ):  # Only having dim there for interface compatibility
        if dim != 2:
            raise ValueError(
                "AbstractSphericalUniformSampler is only implemented for S2 (dim=2)"
            )
        return HypersphericalUniformDistribution(2).sample(n_samples)


class AbstractSphericalCoordinatesBasedSampler(AbstractSphericalUniformSampler):
    @abstractmethod
    def get_grid_spherical_coordinates(
        self,
        grid_density_parameter: int,
    ):
        raise NotImplementedError()

    def get_grid(self, grid_density_parameter, dim: int = 2):
        _validate_grid_dim(type(self).__name__, dim, 2)
        phi, theta, grid_specific_description = self.get_grid_spherical_coordinates(
            grid_density_parameter
        )
        x, y, z = AbstractSphericalDistribution.sph_to_cart(phi, theta)
        grid = column_stack((x, y, z))

        return grid, grid_specific_description


class SphericalCoordinatesBasedFixedResolutionSampler(
    AbstractSphericalCoordinatesBasedSampler
):
    def get_grid_spherical_coordinates(self, grid_density_parameter):
        try:
            res_lon, res_lat = grid_density_parameter
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "grid_density_parameter must contain exactly two entries"
            ) from exc
        res_lon = _validate_positive_integral_scalar(res_lon, "res_lon")
        res_lat = _validate_positive_integral_scalar(res_lat, "res_lat")
        phi_values = linspace(0.0, 2 * pi, num=res_lon, endpoint=False)
        theta_values = linspace(pi / (res_lat + 1), pi, num=res_lat, endpoint=False)
        phi_theta_stacked = array(list(itertools.product(phi_values, theta_values)))
        phi = phi_theta_stacked[:, 0]
        theta = phi_theta_stacked[:, 1]
        return phi, theta, {"res_lat": res_lat, "res_lon": res_lon}


class HealpixSampler(AbstractHypersphericalUniformSampler):
    def get_grid(self, grid_density_parameter, dim: int = 2):
        import healpy as hp

        _validate_grid_dim("HealpixSampler", dim, 2)

        n_side = _validate_positive_integral_scalar(grid_density_parameter, "n_side")
        n_areas = hp.nside2npix(n_side)
        coordinates = hp.pix2vec(n_side, np.arange(n_areas))
        grid = backend.from_numpy(np.column_stack(coordinates))

        grid_specific_description = {
            "scheme": "healpix",
            "n_side": grid_density_parameter,
        }

        return grid, grid_specific_description


class LeopardiSampler(AbstractHypersphericalUniformSampler):
    def __init__(self, original_code_column_order=True):
        self.original_code_column_order = original_code_column_order
        if backend.__backend_name__ == "jax":
            raise NotImplementedError(
                "LeopardiSampler is not supported on the JAX backend"
            )

    def get_grid(self, grid_density_parameter, dim: int):
        # Use flip due to different convention
        grid_eucl = get_partition_points_cartesian(
            dim, grid_density_parameter, delete_half=False, symmetry_type="asymm"
        )

        if self.original_code_column_order:
            grid_eucl[:, [0, 1]] = grid_eucl[:, [1, 0]]

        grid_specific_description = {
            "scheme": "leopardi",
            "n_side": grid_density_parameter,
        }
        return grid_eucl, grid_specific_description


class SymmetricLeopardiSampler(AbstractHypersphericalUniformSampler):
    def __init__(
        self, original_code_column_order=True, delete_half=False, symmetry_type="plane"
    ):
        self.original_code_column_order = original_code_column_order
        self.delete_half = delete_half
        self.symmetry_type = symmetry_type
        if backend.__backend_name__ == "jax":
            raise NotImplementedError(
                "SymmetricLeopardiSampler is not supported on the JAX backend"
            )

    def get_grid(self, grid_density_parameter, dim: int):
        # Use [::-1] due to different convention
        grid_eucl = get_partition_points_cartesian(
            dim,
            grid_density_parameter,
            delete_half=self.delete_half,
            symmetry_type=self.symmetry_type,
        )

        if self.original_code_column_order:
            grid_eucl[:, [0, 1]] = grid_eucl[:, [1, 0]]

        grid_specific_description = {
            "scheme": "leopardi_symm",
            "n_side": grid_density_parameter,
            "delete_half": self.delete_half,
            "symmetry_type": self.symmetry_type,
        }
        return grid_eucl, grid_specific_description


class DriscollHealySampler(AbstractSphericalCoordinatesBasedSampler):
    def get_grid_spherical_coordinates(self, grid_density_parameter: int):
        import pyshtools as pysh

        grid = pysh.SHGrid.from_zeros(grid_density_parameter)

        # Get the longitudes (phi) and latitudes (theta) directly from the grid
        phi_deg_mat = grid.lons()
        theta_deg_mat = grid.lats()

        phi_theta_stacked_deg = array(
            list(itertools.product(phi_deg_mat, theta_deg_mat))
        )
        phi_theta_stacked_rad = deg2rad(phi_theta_stacked_deg)

        phi = phi_theta_stacked_rad[:, 0]
        theta = phi_theta_stacked_rad[:, 1]

        grid_specific_description = {
            "scheme": "driscoll_healy",
            "l_max": grid_density_parameter,
            "n_lat": grid.nlat,
            "n_lon": grid.nlon,
        }

        return phi, theta, grid_specific_description


class SphericalFibonacciSampler(AbstractSphericalCoordinatesBasedSampler):
    def get_grid_spherical_coordinates(self, grid_density_parameter: int):
        n_samples = _validate_positive_integral_scalar(
            grid_density_parameter, "grid_density_parameter"
        )
        indices = arange(0, n_samples, dtype=float) + 0.5
        phi = pi * (1 + 5**0.5) * indices
        theta = arccos(1 - 2 * indices / n_samples)
        grid_specific_description = {
            "scheme": "spherical_fibonacci",
            "n_samples": n_samples,
        }
        return phi, theta, grid_specific_description


class AbstractHopfBasedS3Sampler(AbstractHypersphericalUniformSampler):
    @staticmethod
    def hopf_coordinates_to_quaternion_yershova(θ, ϕ, ψ):
        """
        One possible way to index the S3-sphere via the hopf fibration.
        Using the convention from
        "Generating Uniform Incremental Grids on SO(3) Using the Hopf Fibration"
        by
        Anna Yershova, Swati Jain, Steven M. LaValle, Julie C. Mitchell
        As in appendix (or in Eq 4 if one reorders it).
        """

        quaternions = stack(
            [
                cos(θ / 2) * cos(ψ / 2),
                cos(θ / 2) * sin(ψ / 2),
                sin(θ / 2) * cos(ϕ + ψ / 2),
                sin(θ / 2) * sin(ϕ + ψ / 2),
            ],
            axis=1,
        )

        return quaternions

    @staticmethod
    def hopf_coordinates_to_quaterion_yershova(θ, ϕ, ψ):
        """Deprecated misspelled alias for :meth:`hopf_coordinates_to_quaternion_yershova`."""
        return AbstractHopfBasedS3Sampler.hopf_coordinates_to_quaternion_yershova(
            θ, ϕ, ψ
        )

    @staticmethod
    def quaternion_to_hopf_yershova(q):
        θ = 2 * arccos(clip(sqrt(q[:, 0] ** 2 + q[:, 1] ** 2), 0.0, 1.0))
        ϕ = arctan2(q[:, 3], q[:, 2]) - arctan2(q[:, 1], q[:, 0])
        ψ = 2 * arctan2(q[:, 1], q[:, 0])
        return θ, ϕ, ψ


# pylint: disable=too-many-locals
class HealpixHopfSampler(AbstractHopfBasedS3Sampler):
    def get_grid(self, grid_density_parameter, dim: int = 3):
        """
        Hopf coordinates are (θ, ϕ, ψ) where θ and ϕ are the angles for the sphere and ψ is the angle on the circle.
        The first parameter is the maximum HEALPix refinement level; the optional second parameter is the number of circle points per level.
        """
        _validate_grid_dim("HealpixHopfSampler", dim, 3)
        grid_density_parameter = _normalize_healpix_hopf_grid_density_parameter(
            grid_density_parameter
        )
        import healpy as hp

        s3_points_list = []

        for i in range(grid_density_parameter[0] + 1):
            if len(grid_density_parameter) == 2:
                n_sample_circle = grid_density_parameter[1]
            else:
                n_sample_circle = 2**i * 6

            psi_points = CircularUniformSampler().get_grid(n_sample_circle)

            if len(psi_points) == 0:
                raise ValueError("CircularUniformSampler returned an empty grid")

            nside = 2**i
            numpixels = hp.nside2npix(nside)

            healpix_points = empty((numpixels, 2))
            for j in range(numpixels):
                theta, phi = hp.pix2ang(nside, j, nest=True)
                healpix_points[j] = array([theta, phi])

            for j in range(len(healpix_points)):
                for k in range(len(psi_points)):
                    temp = array(
                        [healpix_points[j, 0], healpix_points[j, 1], psi_points[k]]
                    )
                    s3_points_list.append(temp)

        s3_points = vstack(s3_points_list)  # Need to stack like this and unpack
        grid = AbstractHopfBasedS3Sampler.hopf_coordinates_to_quaternion_yershova(
            s3_points[:, 0], s3_points[:, 1], s3_points[:, 2]
        )

        grid_specific_description = {
            "scheme": "healpix_hopf",
            "layer-parameter": grid_density_parameter,
        }
        return grid, grid_specific_description


class FibonacciHopfSampler(AbstractHopfBasedS3Sampler):
    def get_grid(self, grid_density_parameter, dim: int = 3):
        """
        Hopf coordinates are (θ, ϕ, ψ) where θ and ϕ are the angles for the sphere and ψ is the angle on the circle
        First parameter is the number of points on the sphere, second parameter is the number of points on the circle.
        """
        _validate_grid_dim("FibonacciHopfSampler", dim, 3)
        grid_density_parameter = _normalize_fibonacci_hopf_grid_density_parameter(
            grid_density_parameter
        )

        s3_points_list = []

        # Step 1: Discretize the sphere using the Fibonacci grid
        spherical_sampler = SphericalFibonacciSampler()
        phi, theta, _ = spherical_sampler.get_grid_spherical_coordinates(
            grid_density_parameter[0]
        )
        spherical_points = column_stack((theta, phi))  # stack to match expected shape

        # Step 2: Discretize the unit circle using the circular grid
        circular_sampler = CircularUniformSampler()
        if len(grid_density_parameter) == 2:
            n_sample_circle = int(grid_density_parameter[1])
        else:
            n_sample_circle = int(ceil(float(grid_density_parameter[0]) ** 0.5))
        psi_points = circular_sampler.get_grid(n_sample_circle)

        # Step 3: Combine the two grids to generate a grid for S3
        for spherical_point in spherical_points:
            for psi in psi_points:
                s3_point = array([spherical_point[0], spherical_point[1], psi])
                s3_points_list.append(s3_point)

        s3_points = vstack(s3_points_list)
        grid = AbstractHopfBasedS3Sampler.hopf_coordinates_to_quaternion_yershova(
            s3_points[:, 0], s3_points[:, 1], s3_points[:, 2]
        )

        grid_specific_description = {
            "scheme": "fibonacci_hopf",
            "layer-parameter": grid_density_parameter,
        }
        return grid, grid_specific_description
