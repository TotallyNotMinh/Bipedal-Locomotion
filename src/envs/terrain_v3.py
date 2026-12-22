"""Terrain tiles for the periodic_v3 G1 environment (terrain study, docs/PLAN.md phase 4).

The arena is one MuJoCo heightfield made of square tiles: one column per terrain type,
one row per difficulty level (d = level / (levels - 1)). Pyramids (slopes, stairs) have a
flat platform in the tile centre, where the robot spawns, and height 0 on the tile edges,
so neighbouring tiles join without cliffs:

  slope_up / stairs_up      centre is a pit: walking away from the centre goes up
  slope_down / stairs_down  centre is a peak: walking away from the centre goes down
  rough                     uniform random blocks, zero mean
  rough_slope               slope_up pyramid plus the rough blocks (legged_gym "rough slope")
  flat                      height 0

Difficulty d scales each type linearly; d > 1 gives held-out (harder than training)
terrain for evaluation (d = 4/3: 20 deg slopes, 18.7 cm steps).

Training uses the legged_gym game-inspired curriculum (Rudin et al. 2022): each robot keeps
its terrain type, starts on a level <= ``init_max_level`` and after every episode moves up a
level if it walked farther than half a tile from the tile centre, or down if it covered less
than half of its commanded distance; past the top level it restarts on a random level. ``eval_arena`` builds one large tile of one type and difficulty,
so a 20 s evaluation episode stays on that terrain.
"""

from dataclasses import asdict, dataclass, field
import math

import numpy as np

TERRAIN_TYPES = ('flat', 'slope_up', 'slope_down', 'rough', 'rough_slope', 'stairs_up', 'stairs_down')


@dataclass(frozen=True)
class TerrainSpec:
    """Arena layout and difficulty scaling. ``types`` maps type -> spawn probability."""
    types: dict = field(default_factory=lambda: {t: 1 / len(TERRAIN_TYPES) for t in TERRAIN_TYPES})
    levels: int = 10
    max_level: int | None = None  # training levels 0..max_level (default: all)
    curriculum: bool = True  # game-inspired level curriculum; False = uniform random levels
    init_max_level: int = 4  # curriculum start: uniform level in 0..init_max_level
    tile: float = 8.0
    cell: float = 0.08
    border: float = 4.0
    platform: float = 1.0  # half-size of the flat centre platform (m)
    slope_max_deg: float = 15.0
    rough_min: float = 0.01
    rough_max: float = 0.05
    rough_block: float = 0.16
    stair_min: float = 0.04
    stair_max: float = 0.15
    stair_depth: float = 0.32
    seed: int = 0

    def __post_init__(self):
        object.__setattr__(self, 'types', {str(k): float(v) for k, v in dict(self.types).items()})
        if not self.types or set(self.types) - set(TERRAIN_TYPES) or any(v < 0 for v in self.types.values()) \
                or not math.isclose(sum(self.types.values()), 1., abs_tol=1e-6):
            raise ValueError(f'terrain types must be a subset of {TERRAIN_TYPES} with probabilities summing to 1')
        if int(self.levels) != self.levels or self.levels < 2:
            raise ValueError('terrain levels must be an integer >= 2')
        if self.max_level is not None and not 0 <= self.max_level < self.levels:
            raise ValueError('terrain max_level must be in [0, levels)')
        if not 0 <= self.init_max_level < self.levels:
            raise ValueError('terrain init_max_level must be in [0, levels)')
        for name in ('tile', 'border', 'stair_depth', 'rough_block'):
            ratio = getattr(self, name) / self.cell
            if self.cell <= 0 or abs(ratio - round(ratio)) > 1e-6 or round(ratio) < 1:
                raise ValueError(f'terrain {name} must be a positive multiple of cell')
        if not 0 <= self.platform < self.tile / 2:
            raise ValueError('terrain platform must be in [0, tile / 2)')
        if min(self.slope_max_deg, self.rough_min, self.rough_max, self.stair_min, self.stair_max) < 0:
            raise ValueError('terrain magnitudes must be nonnegative')

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f'Unknown terrain keys: {sorted(unknown)}')
        return cls(**data)

    def to_dict(self):
        return asdict(self)

    @property
    def type_names(self):
        return tuple(self.types)

    def difficulty(self, level):
        return level / (self.levels - 1)


def tile_heights(kind, d, size, spec, rng):
    """(n, n) heights (m) of one tile of ``size`` metres, indexed [x, y]; edges at 0 for pyramids."""
    n = int(round(size / spec.cell)) + 1
    if kind not in TERRAIN_TYPES:
        raise ValueError(f'unknown terrain type {kind!r}')
    if kind == 'flat':
        return np.zeros((n, n), np.float32)
    if kind == 'rough':
        return _rough(n, d, spec, rng)
    if kind == 'rough_slope':
        return tile_heights('slope_up', d, size, spec, rng) + _rough(n, d, spec, rng)
    c = np.arange(n) * spec.cell - size / 2
    # Chebyshev distance from the platform edge, so the pyramid has square terraces.
    r = np.maximum(np.maximum(np.abs(c)[:, None], np.abs(c)[None, :]) - spec.platform, 0.)
    rmax = size / 2 - spec.platform
    if kind.startswith('slope'):
        h = math.tan(math.radians(d * spec.slope_max_deg)) * (rmax - r)
    else:
        rise = spec.stair_min + d * (spec.stair_max - spec.stair_min)
        steps = math.floor(rmax / spec.stair_depth + 1e-9)
        h = rise * np.maximum(steps - np.floor(r / spec.stair_depth + 1e-9), 0.)
    h = h if kind.endswith('down') else -h
    return h.astype(np.float32)


def _rough(n, d, spec, rng):
    amp = spec.rough_min + d * (spec.rough_max - spec.rough_min)
    block = int(round(spec.rough_block / spec.cell))
    coarse = rng.uniform(-amp, amp, size=(n // block + 1, n // block + 1))
    return np.kron(coarse, np.ones((block, block)))[:n, :n].astype(np.float32)


@dataclass(frozen=True)
class Arena:
    """Heightfield heights[iy, ix] (m) with world x = ix * cell, y = iy * cell."""
    heights: np.ndarray
    cell: float
    centers: np.ndarray  # (n_types, n_levels, 2) spawn centres (m)
    type_names: tuple
    difficulties: tuple  # difficulty per level row
    margin: float  # robots closer than this to the arena edge are terminated

    @property
    def span(self):
        ny, nx = self.heights.shape
        return (nx - 1) * self.cell, (ny - 1) * self.cell


def _assemble(spec, kinds, diffs, tile):
    rng = np.random.default_rng(spec.seed)
    per_tile = int(round(tile / spec.cell))
    b = int(round(spec.border / spec.cell))
    nx, ny = 2 * b + len(kinds) * per_tile + 1, 2 * b + len(diffs) * per_tile + 1
    hx = np.zeros((nx, ny), np.float32)  # [x, y]
    centers = np.zeros((len(kinds), len(diffs), 2), np.float32)
    for t, kind in enumerate(kinds):
        for lvl, d in enumerate(diffs):
            x0, y0 = b + t * per_tile, b + lvl * per_tile
            hx[x0:x0 + per_tile + 1, y0:y0 + per_tile + 1] = tile_heights(kind, d, tile, spec, rng)
            centers[t, lvl] = ((x0 + per_tile / 2) * spec.cell, (y0 + per_tile / 2) * spec.cell)
    return Arena(heights=np.ascontiguousarray(hx.T), cell=spec.cell, centers=centers, type_names=tuple(kinds),
                 difficulties=tuple(float(d) for d in diffs), margin=spec.border / 2)


def training_arena(spec):
    """All types x all levels, ``spec.tile`` metre tiles."""
    return _assemble(spec, spec.type_names, [spec.difficulty(i) for i in range(spec.levels)], spec.tile)


def eval_arena(spec, kind, difficulty, tile=48.0):
    """One large tile of one type and difficulty (d may exceed 1: held-out terrain)."""
    tile = round(tile / spec.cell) * spec.cell
    return _assemble(spec, [kind], [float(difficulty)], tile)


def arena_height(arena, x, y):
    """Bilinear terrain height (m) at world (x, y); numpy, for offline statistics."""
    h = arena.heights
    ny, nx = h.shape
    ax = np.clip(np.asarray(x) / arena.cell, 0., nx - 1.)
    ay = np.clip(np.asarray(y) / arena.cell, 0., ny - 1.)
    ix = np.minimum(ax.astype(np.int64), nx - 2)
    iy = np.minimum(ay.astype(np.int64), ny - 2)
    u, v = ax - ix, ay - iy
    return ((1 - u) * (1 - v) * h[iy, ix] + u * (1 - v) * h[iy, ix + 1]
            + (1 - u) * v * h[iy + 1, ix] + u * v * h[iy + 1, ix + 1])


def scan_statistics(spec, points, samples=20000, seed=0, min_std=0.03):
    """Approximate per-point mean / std of the height scan on the training arena.

    Used to initialise the observation normaliser of new scan inputs when a flat-ground
    checkpoint is warm-started on terrain (scripts/expand_obs_checkpoint.py). Without a
    rollout we assume the pelvis keeps its nominal height above the ground under it, so
    scan_i = h(pelvis) - h(pelvis + offset_i), with the pelvis uniform over the tiles of
    every type (spec.types) and level (uniform), and a uniform heading. ``min_std`` covers
    the pelvis-height motion the geometric estimate leaves out.
    """
    arena = training_arena(spec)
    rng = np.random.default_rng(seed)
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    probs = np.asarray([spec.types[t] for t in arena.type_names])
    kind = rng.choice(len(arena.type_names), size=samples, p=probs / probs.sum())
    level = rng.integers(0, len(arena.difficulties), size=samples)
    centre = arena.centers[kind, level]
    xy = centre + rng.uniform(-spec.tile / 2, spec.tile / 2, size=(samples, 2))
    yaw = rng.uniform(-math.pi, math.pi, size=samples)
    fwd = np.stack([np.cos(yaw), np.sin(yaw)], axis=1)
    left = np.stack([-fwd[:, 1], fwd[:, 0]], axis=1)
    px = xy[:, None, :] + pts[None, :, :1] * fwd[:, None] + pts[None, :, 1:] * left[:, None]
    scan = arena_height(arena, xy[:, 0], xy[:, 1])[:, None] - arena_height(arena, px[..., 0], px[..., 1])
    scan = np.clip(scan, -1., 1.)
    return scan.mean(axis=0).astype(np.float32), np.maximum(scan.std(axis=0), min_std).astype(np.float32)
