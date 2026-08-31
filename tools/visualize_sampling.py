"""Visualize point-cloud sampling strategies on a single scan.

Loads a scan (.obj/.stl), samples it with one or more of fps/random/curvature
-- the exact same implementations Teeth3DLandmarkDataset uses (see
datasets/sampling.py), not reimplementations -- and writes each result as a
colored .ply point cloud so the strategies can be visually compared side by
side (in MeshLab, CloudCompare, or any .ply viewer).

Points in every output (including fps/random) are colored by per-vertex
curvature magnitude, so it's easy to see whether a method is or isn't
concentrating points in high-curvature regions: tooth cusps, inter-tooth
boundaries, the gumline.

Usage:
    python tools/visualize_sampling.py SCAN.obj --output-dir out/
    python tools/visualize_sampling.py SCAN.obj --output-dir out/ \\
        --method fps random curvature --num-points 8192
    python tools/visualize_sampling.py SCAN.obj --output-dir out/ \\
        --method curvature --curvature-power 2.0 --curvature-uniform-mix 0.1
    python tools/visualize_sampling.py SCAN.obj --output-dir out/ --include-full-mesh
"""

import argparse
import time
from pathlib import Path

import numpy as np
import trimesh

from datasets.sampling import SAMPLING_METHODS, compute_curvature, sample_indices


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("scan", type=Path, help="input mesh (.obj/.stl)")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("out/sampling_viz"),
        help="folder .ply outputs are written to (default: out/sampling_viz)",
    )
    parser.add_argument(
        "--method", nargs="+", choices=SAMPLING_METHODS, default=list(SAMPLING_METHODS),
        help="sampling strateg(y/ies) to run and compare (default: all three)",
    )
    parser.add_argument(
        "--num-points", type=int, default=16384,
        help="points to sample, matching the landmark dataset's num_points (default: 16384)",
    )
    parser.add_argument(
        "--curvature-power", type=float, default=1.0,
        help="curvature method only: exponent applied to curvature before turning it "
        "into a sampling weight -- higher concentrates points into fewer/sharper "
        "regions, lower flattens toward uniform (default: 1.0, see datasets/sampling.py)",
    )
    parser.add_argument(
        "--curvature-uniform-mix", type=float, default=0.2,
        help="curvature method only: fraction of sampling weight kept uniform, in "
        "[0, 1] -- 0 is purely curvature-driven, 1 ignores curvature entirely "
        "(default: 0.2, see datasets/sampling.py)",
    )
    parser.add_argument(
        "--deterministic", action="store_true",
        help="pin the fps start index / use a fixed RNG seed for reproducible output "
        "across runs (matches deterministic_fps=True in the dataloader, used for val/test)",
    )
    parser.add_argument(
        "--color-map", default="viridis", choices=("viridis", "inferno", "plasma", "magma"),
        help="colormap points are shaded with by curvature magnitude (default: viridis)",
    )
    parser.add_argument(
        "--include-full-mesh", action="store_true",
        help="also write the full, unsampled mesh's vertices as a curvature-colored "
        ".ply, for reference/context alongside the sampled outputs",
    )
    return parser.parse_args()


def write_ply(path, coord, curvature, color_map):
    colors = trimesh.visual.color.interpolate(curvature, color_map=color_map)
    trimesh.PointCloud(coord, colors=colors).export(path)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.scan.stem

    print(f"Loading {args.scan} ...")
    mesh = trimesh.load_mesh(args.scan, force="mesh")
    coord = mesh.vertices.astype(np.float32)
    print(f"  {len(coord)} vertices, {len(mesh.faces)} faces")

    # curvature is computed once and reused for every method's point coloring
    # (and, for --method curvature, for the sampling weights themselves)
    t0 = time.perf_counter()
    curvature = compute_curvature(mesh)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    print(
        f"Computed curvature: {elapsed_ms:.1f} ms, "
        f"range [{curvature.min():.4f}, {curvature.max():.4f}], mean {curvature.mean():.4f}"
    )

    if args.include_full_mesh:
        full_path = args.output_dir / f"{stem}_full_mesh.ply"
        write_ply(full_path, coord, curvature, args.color_map)
        print(f"[full mesh] {len(coord)} points -> {full_path}")

    for method in args.method:
        t0 = time.perf_counter()
        idx = sample_indices(
            method,
            coord,
            args.num_points,
            deterministic=args.deterministic,
            curvature=curvature,
            power=args.curvature_power,
            uniform_mix=args.curvature_uniform_mix,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000

        sampled_curvature = curvature[idx]
        suffix = (
            f"_p{args.curvature_power:g}_m{args.curvature_uniform_mix:g}"
            if method == "curvature"
            else ""
        )
        out_path = args.output_dir / f"{stem}_{method}{suffix}_n{args.num_points}.ply"
        write_ply(out_path, coord[idx], sampled_curvature, args.color_map)

        print(
            f"[{method}] {elapsed_ms:.1f} ms, {len(idx)} points, "
            f"mean curvature {sampled_curvature.mean():.4f} "
            f"(full-mesh mean {curvature.mean():.4f}) -> {out_path}"
        )


if __name__ == "__main__":
    main()
