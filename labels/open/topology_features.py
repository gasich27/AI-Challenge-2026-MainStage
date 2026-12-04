from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


FEATURES = [
    'pca_thinness', 'boundary_share', 'nonmanifold_share', 'euler',
    'boundary_length_relative', 'largest_loop_relative', 'boundary_loops',
    'irregular_boundaries', 'components', 'open_components',
    'open_area_share', 'largest_component_open',
]


def components(edges, size):
    a, b = edges.T
    graph = csr_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(size, size))
    return connected_components(graph, directed=False)


def measure(vertices, faces):
    used, indices = np.unique(faces, return_inverse=True)
    points = vertices[used].astype(np.float64)
    if not np.isfinite(points).all():
        raise ValueError('nonfinite vertices')
    order = np.lexsort(points.T)
    ordered = points[order]
    changes = np.r_[True, np.any(ordered[1:] != ordered[:-1], axis=1)]
    merged = np.empty(len(points), dtype=np.int64)
    merged[order] = np.cumsum(changes) - 1
    points = ordered[changes]
    faces = merged[indices].reshape(-1, 3)
    a, b, c = faces.T
    faces = faces[(a != b) & (b != c) & (a != c)]
    if not len(faces):
        raise ValueError('no valid faces')
    diagonal = float(np.linalg.norm(np.ptp(points, axis=0)))
    if diagonal <= 1e-12:
        raise ValueError('zero size')
    points = (points - points.mean(axis=0)) / diagonal
    size = len(points)
    pca = np.maximum(np.linalg.eigvalsh(points.T @ points / size), 0)
    a, b, c = faces.T
    keys = np.concatenate([np.minimum(u, v) * size + np.maximum(u, v) for u, v in [(a, b), (b, c), (a, c)]])
    keys, counts = np.unique(keys, return_counts=True)
    edges = np.column_stack([keys // size, keys % size])
    boundary = edges[counts == 1]
    n_components, membership = components(edges, size)
    area = np.linalg.norm(np.cross(points[b] - points[a], points[c] - points[a]), axis=1) / 2
    component_area = np.bincount(membership[a], weights=area, minlength=n_components)
    present = np.unique(membership[a])
    opened = np.unique(membership[boundary[:, 0]])
    surface_area = area.sum()
    loops = irregular = 0
    length_total = length_max = 0.
    if len(boundary):
        u, v = boundary.T
        lengths = np.linalg.norm(points[u] - points[v], axis=1)
        outline_vertices, outline_indices = np.unique(boundary, return_inverse=True)
        outline_edges = outline_indices.reshape(-1, 2)
        n_outlines, outlines = components(outline_edges, len(outline_vertices))
        degree = np.bincount(outline_indices.ravel(), minlength=len(outline_vertices))
        irregular_outline = np.bincount(outlines, weights=(degree != 2), minlength=n_outlines) > 0
        perimeter = np.bincount(outlines[outline_edges[:, 0]], weights=lengths, minlength=n_outlines)
        loops, irregular = int((~irregular_outline).sum()), int(irregular_outline.sum())
        length_total = lengths.sum()
        length_max = perimeter[~irregular_outline].max(initial=0)
    return [
        np.sqrt(pca[0] / max(pca[-1], 1e-15)), len(boundary) / len(edges), (counts > 2).mean(),
        len(np.unique(faces)) - len(edges) + len(faces), length_total, length_max, loops, irregular,
        len(present), len(opened), component_area[opened].sum() / surface_area if surface_area > 0 else np.nan,
        float(present[component_area[present].argmax()] in opened) if surface_area > 0 else np.nan,
    ]


def extract_one(item_id, data_dir):
    path = Path(data_dir) / f'{item_id}.npz'
    if not path.is_file():
        return {'status': 'missing'}
    if path.stat().st_size > 50_000_000:
        return {'status': 'large'}
    try:
        with np.load(path, allow_pickle=False) as data:
            faces = data['faces']
            if faces.ndim == 2 and len(faces) > 500_000:
                return {'status': 'large'}
            vertices = data['vertices']
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3
                or not len(faces) or not np.issubdtype(faces.dtype, np.integer)
                or faces.min() < 0 or faces.max() >= len(vertices)):
            return {'status': 'invalid'}
        return {'status': 'ok', **dict(zip(FEATURES, measure(vertices, faces)))}
    except (OSError, ValueError, KeyError, MemoryError):
        return {'status': 'invalid'}
