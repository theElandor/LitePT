"""Point-sampling strategies shared by Teeth3DLandmarkDataset and
tools/visualize_sampling.py -- one implementation, so the dataloader and the
visual comparison tool can never drift apart.

Three strategies:
    fps        farthest-point sampling, uniform over mesh surface area.
    random     uniform over mesh vertices, follows the scanner's own
               triangulation density (denser near teeth than gum/base).
    curvature  importance sampling proportional to per-vertex curvature
               magnitude, denser near tooth cusps/boundaries and the
               gumline, with a uniform floor so flat regions still get
               baseline coverage (see compute_curvature/curvature_indices).
"""

import fpsample
import numpy as np
import trimesh

SAMPLING_METHODS = ("fps", "random", "curvature")


def pad_indices(num_src, num_points, deterministic=False):
    """Indices for num_src < num_points: every source point once, plus a
    (deterministic or random) repeat-with-replacement pad up to num_points.
    Shared fallback for every sampling method below.
    """
    if deterministic:
        extra = np.arange(num_points - num_src, dtype=np.int64) % num_src
    else:
        extra = np.random.choice(num_src, num_points - num_src, replace=True).astype(np.int64)
    return np.concatenate([np.arange(num_src, dtype=np.int64), extra])


def fps_indices(coord, num_points, deterministic=False):
    """Farthest-point sampling, uniform over mesh surface area."""
    num_src = coord.shape[0]
    if num_points <= 0 or num_src == num_points:
        return np.arange(num_src, dtype=np.int64)
    if num_src < num_points:
        return pad_indices(num_src, num_points, deterministic=deterministic)

    # fpsample picks a random start index unless one is given, so pin it
    # for deterministic val/test/visualization runs
    points_np = np.ascontiguousarray(coord, dtype=np.float32)
    start_idx = 0 if deterministic else None
    selected = fpsample.bucket_fps_kdline_sampling(points_np, num_points, h=3, start_idx=start_idx)
    return np.asarray(selected, dtype=np.int64)


def random_indices(coord, num_points, deterministic=False):
    """Uniform sampling over mesh vertices."""
    num_src = coord.shape[0]
    if num_points <= 0 or num_src == num_points:
        return np.arange(num_src, dtype=np.int64)
    if num_src < num_points:
        return pad_indices(num_src, num_points, deterministic=deterministic)

    rng = np.random.RandomState(0) if deterministic else np.random
    return np.asarray(rng.choice(num_src, num_points, replace=False), dtype=np.int64)


def compute_curvature(mesh):
    """Per-vertex curvature magnitude, |angle defect| (discrete Gaussian
    curvature via Gauss-Bonnet): 2*pi minus the sum of the angles of every
    face incident to that vertex. Zero on flat/coplanar patches, large at
    sharp features -- tooth cusps, inter-tooth boundaries, the gumline.

    O(num_faces) and fully vectorized (trimesh sums per-face angles into a
    sparse per-vertex matrix internally, cached on the mesh) -- no
    neighborhood search, which is what keeps this fast on the ~50-150k
    vertex meshes intraoral scans are. Pass the already-loaded
    trimesh.Trimesh (not raw vertices/faces) so callers that already have
    one (the dataset, tools/visualize_sampling.py) don't pay to rebuild it.
    """
    return np.abs(trimesh.curvature.vertex_defects(mesh)).astype(np.float32)


def curvature_indices(coord, curvature, num_points, power=1.0, uniform_mix=0.2, deterministic=False):
    """Importance sampling proportional to curvature magnitude.

    power: exponent applied to curvature before turning it into a sampling
        weight. >1 sharpens the bias toward the highest-curvature points
        (fewer, more concentrated regions get sampled); <1 flattens it
        (closer to uniform, but still curvature-ordered); 1.0 is linear.
    uniform_mix: fraction of the final sampling probability mass kept
        uniform, in [0, 1]. 0.0 = purely curvature-driven (flat regions can
        end up with very few or zero points); 1.0 = ignores curvature
        entirely (same as random_indices). Keeps some baseline coverage of
        flat/low-curvature surface so the sample isn't purely edges.
    """
    num_src = coord.shape[0]
    if num_points <= 0 or num_src == num_points:
        return np.arange(num_src, dtype=np.int64)
    if num_src < num_points:
        return pad_indices(num_src, num_points, deterministic=deterministic)

    weights = np.clip(curvature, 0, None).astype(np.float64) ** power
    total = weights.sum()
    if total <= 0 or not np.isfinite(total):
        # degenerate/perfectly flat curvature signal -- fall back to uniform
        weights = np.ones(num_src, dtype=np.float64)
        total = weights.sum()
    weights = weights / total

    uniform = np.full(num_src, 1.0 / num_src, dtype=np.float64)
    uniform_mix = float(np.clip(uniform_mix, 0.0, 1.0))
    probs = (1.0 - uniform_mix) * weights + uniform_mix * uniform
    probs = probs / probs.sum()  # renormalize away any floating-point drift

    rng = np.random.RandomState(0) if deterministic else np.random
    return np.asarray(rng.choice(num_src, num_points, replace=False, p=probs), dtype=np.int64)


def sample_indices(method, coord, num_points, deterministic=False, curvature=None, power=1.0, uniform_mix=0.2):
    """Dispatch to the sampling method by name -- single entry point shared
    by Teeth3DLandmarkDataset and tools/visualize_sampling.py.
    """
    if method == "fps":
        return fps_indices(coord, num_points, deterministic=deterministic)
    if method == "random":
        return random_indices(coord, num_points, deterministic=deterministic)
    if method == "curvature":
        if curvature is None:
            raise ValueError("curvature sampling requires curvature=compute_curvature(vertices, faces)")
        return curvature_indices(
            coord, curvature, num_points, power=power, uniform_mix=uniform_mix, deterministic=deterministic
        )
    raise ValueError(f"Unknown sampling method '{method}', expected one of {SAMPLING_METHODS}")
