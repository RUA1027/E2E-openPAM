# -*- coding: utf-8 -*-
"""
Synthetic 3D absorbers (ground truth x >= 0, max = 1) for openPAM simulations.

Volumes have shape (Nz, N, N) with voxel size (dz, dx, dx) um.  Objects live in a depth slab around the focal plane
[z_focus - D, z_focus + D] (D = `slab` slices); the rest of the (periodic) volume is empty, mimicking a tissue layer.

kinds
    'vessels'     : random branching vascular trees (smooth 3D curves, Murray-like radius decay, mostly lateral)
    'beads'       : randomly placed Gaussian absorbers (diameter 2-6 um)
    'fibers'      : straight thin fibres with random 3D orientation
    'mixed'       : vessels + beads + a few fibres (default training distribution)
    'axial_pairs' : resolution target -- pairs of beads at the same (x, y) separated axially by dz_sep
    'lateral_pairs': resolution target -- pairs of beads at the same depth separated along x by 4-16 um
    'bead_grid'   : isolated beads on a lateral grid at many depths (FWHM vs depth)
    'dense_vessels': denser / more axially crowded vascular network (harder, used as an out-of-distribution test)
  fine-scale kinds for the lateral-resolution-sensitive setting (dx = 1 um, notebook 08):
    'capillaries' : capillary network, diameters 2-4 um (branches >= 1.5 um)
    'fine_beads'  : beads of diameter 1-3 um
    'fine_mixed'  : capillaries + fine beads + thin fibres (training distribution of the fine setting)
    'fine_bead_grid', 'fine_lateral_pairs': 1-um beads (isolated / pairs 2-8 um apart) with depths STRATIFIED evenly
                    over the slab, so that every depth bin of a FWHM-vs-depth curve gets the same number of targets
    'fiber_layers': replica of the paper's Fig. 4 target -- straight 8-um "carbon fibres" lying parallel to the surface
                    at stratified depths across the slab (one fibre per depth, random azimuth and lateral offset)

Reproducibility / splits: every volume is a deterministic function of (kind, seed, generator settings).  Disjoint seed
ranges are used for train / val / test (SPLIT_OFFSETS) so that no object instance is shared between splits.
All randomness is drawn on the CPU (torch.Generator) so results are identical on CPU and GPU; rendering runs on the
requested device.
"""
import math
import zlib

import numpy as np
import torch

SPLIT_OFFSETS = {'train': 0, 'val': 10_000_000, 'test': 20_000_000}
# fine-scale vessels: capillary radii 1-2 um, branches >= 0.75 um; tubes are rendered piece by piece (FINE_PIECE
# centre-line points per piece -> small bounding boxes; identical inside the tube, see _render_tube)
FINE_PIECE = 32
FINE_VESSELS = dict(n_main=(4, 8), n_branch=(2, 5), r_main=(1.0, 2.0), r_branch_min=0.75, piece=FINE_PIECE)


def _fold(x, lo, hi):
    """Triangle-wave folding of coordinates into [lo, hi] (= repeated specular reflection at the walls)."""
    L = hi - lo
    y = np.mod(x - lo, 2 * L)
    return lo + np.where(y > L, 2 * L - y, y)


class PhantomGenerator:
    def __init__(self, N=64, Nz=128, dx=2.0, dz=3.0, z_focus=None, slab=40, device='cpu', point_step_um=1.0,
                 edge_um=0.5, chunk=65536):
        self.N, self.Nz, self.dx, self.dz = int(N), int(Nz), float(dx), float(dz)
        self.z_focus = float(Nz // 2 if z_focus is None else z_focus)
        self.slab = int(slab)
        self.device = torch.device(device)
        self.h = float(point_step_um)
        self.edge = float(edge_um)
        self.chunk = int(chunk)
        self.Lx = self.N * self.dx
        self.z_lo = (self.z_focus - self.slab) * self.dz
        self.z_hi = (self.z_focus + self.slab) * self.dz

    # ------------------------------------------------------------------ public API
    def __call__(self, kind, seed, slab=None):
        # NOTE: python's hash() of str is salted per process -> use crc32 for a reproducible per-kind offset
        g = torch.Generator().manual_seed(int(seed) * 1_000_003 + zlib.crc32(kind.encode()) % 1_000_003)
        if slab is not None:
            old = self.slab
            self.slab = int(slab)
            self.z_lo = (self.z_focus - self.slab) * self.dz
            self.z_hi = (self.z_focus + self.slab) * self.dz
        try:
            vol = torch.zeros(self.Nz, self.N, self.N, device=self.device)
            meta = {'kind': kind, 'seed': int(seed)}
            if kind == 'vessels':
                self._vessels(vol, g)
            elif kind == 'dense_vessels':
                self._vessels(vol, g, n_main=(5, 9), n_branch=(2, 5))
            elif kind == 'beads':
                self._beads(vol, g)
            elif kind == 'fibers':
                self._fibers(vol, g)
            elif kind == 'mixed':
                self._vessels(vol, g, n_main=(2, 5))
                self._beads(vol, g, n=(0, 40))
                self._fibers(vol, g, n=(0, 3))
            elif kind == 'axial_pairs':
                meta['pairs'] = self._axial_pairs(vol, g)
            elif kind == 'lateral_pairs':
                meta['pairs'] = self._lateral_pairs(vol, g)
            elif kind == 'bead_grid':
                meta['beads'] = self._bead_grid(vol, g)
            elif kind == 'capillaries':
                self._vessels(vol, g, **FINE_VESSELS)
            elif kind == 'fine_beads':
                self._beads(vol, g, n=(20, 80), diam=(1.0, 3.0))
            elif kind == 'fine_mixed':
                self._vessels(vol, g, **{**FINE_VESSELS, 'n_main': (3, 6)})
                self._beads(vol, g, n=(0, 40), diam=(1.0, 3.0))
                self._fibers(vol, g, n=(0, 3), radius=(0.5, 1.0), piece=FINE_PIECE)
            elif kind == 'fine_bead_grid':
                meta['beads'] = self._bead_grid(vol, g, spacing_px=20, diam_um=1.0, stratified=True)
            elif kind == 'fiber_layers':
                meta['fibers'] = self._fiber_layers(vol, g)
            elif kind == 'fine_lateral_pairs':
                meta['pairs'] = self._lateral_pairs(vol, g, seps_px=(2, 3, 4, 5, 6, 8), site_dx_px=20, site_dy_px=10,
                                                    diam_um=1.0, stratified=True)
            else:
                raise ValueError(f'unknown phantom kind {kind}')
            m = vol.max()
            if m > 0:
                vol = vol / m
            meta['slab'] = (self.z_focus - self.slab, self.z_focus + self.slab)
            return vol, meta
        finally:
            if slab is not None:
                self.slab = old
                self.z_lo = (self.z_focus - self.slab) * self.dz
                self.z_hi = (self.z_focus + self.slab) * self.dz

    def batch(self, kind, seeds, slab=None):
        vols = [self(kind, s, slab)[0] for s in seeds]
        return torch.stack(vols, 0)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _u(g, lo, hi, n=None):
        if n is None:
            return lo + (hi - lo) * torch.rand((), generator=g).item()
        return lo + (hi - lo) * torch.rand(n, generator=g)

    @staticmethod
    def _ri(g, lo, hi):
        """random integer in [lo, hi]"""
        return int(torch.randint(lo, hi + 1, (), generator=g).item())

    def _render_tube(self, vol, pts, rad, amp, piece=None):
        """Max-composite a tube (union of balls around densely sampled centre-line points) into vol.

        pts: (P, 3) [z, y, x] in um; rad: (P,) radius in um; amp: float.  Soft edge: sigmoid((r - d) / edge).
        piece: render the tube in overlapping pieces of `piece` points, each within its own bounding box (much less
        work for long tubes on fine grids).  Because sigmoid is monotone, max over pieces = value of the nearest
        point, so the result is identical (up to the ~1e-4 float rounding of torch.cdist) except for the faint tail
        beyond rmax + 4 edge of every piece (<= 1.8 % of amp), which the single bounding box keeps.  None (default) = one box: the phantoms of rounds 1-3."""
        if piece is not None and pts.shape[0] > piece:
            for a in range(0, pts.shape[0] - 1, piece):
                self._render_tube(vol, pts[a:a + piece + 1], rad[a:a + piece + 1], amp)
            return
        pts = pts.to(self.device)
        rad = rad.to(self.device)
        rmax = float(rad.max()) + 4 * self.edge
        k0 = max(0, int(math.floor((float(pts[:, 0].min()) - rmax) / self.dz)))
        k1 = min(self.Nz - 1, int(math.ceil((float(pts[:, 0].max()) + rmax) / self.dz)))
        i0 = max(0, int(math.floor((float(pts[:, 1].min()) - rmax) / self.dx)))
        i1 = min(self.N - 1, int(math.ceil((float(pts[:, 1].max()) + rmax) / self.dx)))
        j0 = max(0, int(math.floor((float(pts[:, 2].min()) - rmax) / self.dx)))
        j1 = min(self.N - 1, int(math.ceil((float(pts[:, 2].max()) + rmax) / self.dx)))
        if k1 < k0 or i1 < i0 or j1 < j0:
            return
        zz = torch.arange(k0, k1 + 1, device=self.device, dtype=torch.float32) * self.dz
        yy = torch.arange(i0, i1 + 1, device=self.device, dtype=torch.float32) * self.dx
        xx = torch.arange(j0, j1 + 1, device=self.device, dtype=torch.float32) * self.dx
        Z, Y, X = torch.meshgrid(zz, yy, xx, indexing='ij')
        vox = torch.stack([Z.flatten(), Y.flatten(), X.flatten()], 1)
        s = torch.empty(vox.shape[0], device=self.device)
        for c in range(0, vox.shape[0], self.chunk):
            d = torch.cdist(vox[c:c + self.chunk], pts) - rad[None, :]
            s[c:c + self.chunk] = d.min(dim=1).values
        val = (amp * torch.sigmoid(-s / self.edge)).reshape(Z.shape)
        sub = vol[k0:k1 + 1, i0:i1 + 1, j0:j1 + 1]
        torch.maximum(sub, val, out=sub)

    def _render_gaussians(self, vol, centers, sigmas, amps):
        """Add isotropic 3D Gaussian absorbers (centres in um, sigma in um)."""
        for c, s, a in zip(centers.tolist(), sigmas.tolist(), amps.tolist()):
            r = 3.5 * s
            k0, k1 = max(0, int((c[0] - r) // self.dz)), min(self.Nz - 1, int((c[0] + r) // self.dz) + 1)
            i0, i1 = max(0, int((c[1] - r) // self.dx)), min(self.N - 1, int((c[1] + r) // self.dx) + 1)
            j0, j1 = max(0, int((c[2] - r) // self.dx)), min(self.N - 1, int((c[2] + r) // self.dx) + 1)
            if k1 < k0 or i1 < i0 or j1 < j0:
                continue
            zz = torch.arange(k0, k1 + 1, device=self.device) * self.dz - c[0]
            yy = torch.arange(i0, i1 + 1, device=self.device) * self.dx - c[1]
            xx = torch.arange(j0, j1 + 1, device=self.device) * self.dx - c[2]
            G = a * torch.exp(-(zz[:, None, None] ** 2 + yy[None, :, None] ** 2 + xx[None, None, :] ** 2) / (2 * s * s))
            sub = vol[k0:k1 + 1, i0:i1 + 1, j0:j1 + 1]
            torch.maximum(sub, G.float(), out=sub)

    def _curve(self, g, start, az0, el0, length, curvature=0.02, el_sigma=0.15, el_max=0.6):
        """Smooth random 3D curve (positions in um, [z, y, x]); azimuth/elevation follow mean-reverting random
        angular velocities, mostly lateral (vessels in skin / ear run roughly parallel to the surface)."""
        n = max(2, int(length / self.h))
        h = self.h
        noise = torch.randn(n, 2, generator=g).double().numpy()
        # angular dynamics: cheap scalar recursion in plain floats (the expensive part used to be per-step tensors)
        az = np.empty(n)
        el = np.empty(n)
        a, e, wa, we = float(az0), float(el0), 0.0, 0.0
        for k in range(n):
            wa = 0.95 * wa + curvature * h * noise[k, 0]
            we = 0.95 * we + 0.5 * curvature * h * noise[k, 1] - 0.02 * e * h
            a += wa
            e = max(-el_max, min(el_max, e + we))
            az[k], el[k] = a, e
        steps = h * np.stack([np.sin(el), np.cos(el) * np.sin(az), np.cos(el) * np.cos(az)], 1)
        # pts[0] = start, pts[k] = start + sum_{j<k} step_j
        free = np.asarray(start, dtype=np.float64)[None] + np.concatenate([np.zeros((1, 3)), np.cumsum(steps[:-1], 0)])
        # reflecting walls (depth slab, lateral field): folding the free path into the box is exactly the specular
        # reflection of the path (and of all later headings); the angular dynamics are symmetric under the flip
        pts = np.stack([_fold(free[:, 0], self.z_lo, self.z_hi), _fold(free[:, 1], 0.0, self.Lx),
                        _fold(free[:, 2], 0.0, self.Lx)], 1)
        return torch.from_numpy(pts).float()

    # ------------------------------------------------------------------ object families
    def _vessels(self, vol, g, n_main=(2, 6), n_branch=(1, 4), r_main=(2.5, 5.0), r_branch_min=1.5, piece=None):
        for _ in range(self._ri(g, *n_main)):
            start = [self._u(g, self.z_lo, self.z_hi), self._u(g, 0, self.Lx), self._u(g, 0, self.Lx)]
            az0, el0 = self._u(g, 0, 2 * math.pi), 0.25 * torch.randn((), generator=g).item()
            length = self._u(g, 0.8, 2.0) * self.Lx
            pts = self._curve(g, start, az0, el0, length)
            r0 = self._u(g, *r_main)
            taper = torch.linspace(1.0, self._u(g, 0.6, 1.0), pts.shape[0])
            amp = self._u(g, 0.5, 1.0)
            self._render_tube(vol, pts, r0 * taper, amp, piece)
            for _ in range(self._ri(g, *n_branch)):
                idx = self._ri(g, 0, pts.shape[0] - 2)
                d = pts[idx + 1] - pts[idx]
                az_p = math.atan2(float(d[1]), float(d[2]))
                sgn = 1 if torch.rand((), generator=g).item() < 0.5 else -1
                az_c = az_p + sgn * self._u(g, 0.5, 1.2)
                el_c = self._u(g, -0.4, 0.4)
                pc = self._curve(g, pts[idx].tolist(), az_c, el_c, self._u(g, 0.3, 1.0) * self.Lx)
                rc = float(r0 * taper[idx]) * self._u(g, 0.5, 0.8)
                self._render_tube(vol, pc, torch.full((pc.shape[0],), max(rc, r_branch_min)), amp * self._u(g, 0.7, 1.0),
                                  piece)

    def _beads(self, vol, g, n=(10, 60), diam=(2.0, 6.0)):
        k = self._ri(g, *n)
        if k == 0:
            return
        c = torch.stack([self._u(g, self.z_lo, self.z_hi, k), self._u(g, 0, self.Lx, k), self._u(g, 0, self.Lx, k)], 1)
        sig = self._u(g, *diam, k) / 2.355
        amp = self._u(g, 0.3, 1.0, k)
        self._render_gaussians(vol, c, sig, amp)

    def _fibers(self, vol, g, n=(3, 8), radius=(1.0, 2.5), piece=None):
        for _ in range(self._ri(g, *n)):
            c = torch.tensor([self._u(g, self.z_lo, self.z_hi), self._u(g, 0, self.Lx), self._u(g, 0, self.Lx)])
            az, el = self._u(g, 0, math.pi), self._u(g, -0.7, 0.7)
            d = torch.tensor([math.sin(el), math.cos(el) * math.sin(az), math.cos(el) * math.cos(az)])
            t = torch.arange(-self.Lx, self.Lx, self.h)
            pts = c[None] + t[:, None] * d[None]
            keep = (pts[:, 0] >= self.z_lo) & (pts[:, 0] <= self.z_hi) & (pts[:, 1] >= 0) & (pts[:, 1] <= self.Lx) \
                & (pts[:, 2] >= 0) & (pts[:, 2] <= self.Lx)
            pts = pts[keep]
            if pts.shape[0] < 2:
                continue
            self._render_tube(vol, pts, torch.full((pts.shape[0],), self._u(g, *radius)), self._u(g, 0.5, 1.0), piece)

    def _axial_pairs(self, vol, g, seps_um=(6.0, 9.0, 12.0, 15.0, 18.0, 24.0, 30.0), spacing_px=8, diam_um=2.5):
        """Pairs of small beads at the same (x, y), separated axially by s; returns list of
        dict(iy, ix, z1, z2, sep_um) in voxel units (z as float index)."""
        pairs = []
        sig = diam_um / 2.355
        sites = [(i, j) for i in range(spacing_px // 2, self.N, spacing_px) for j in range(spacing_px // 2, self.N, spacing_px)]
        perm = torch.randperm(len(sites), generator=g).tolist()
        cs, ss, aa = [], [], []
        for n, idx in enumerate(perm):
            i, j = sites[idx]
            s = seps_um[n % len(seps_um)]
            zc = self._u(g, self.z_lo + s / 2 + 3, self.z_hi - s / 2 - 3)
            # put BOTH beads on voxel centres (all separations are multiples of dz): with sub-voxel beads an
            # off-grid bead would be rendered with ~0.37 of the amplitude and confound separation with contrast
            z1 = round((zc - s / 2) / self.dz) * self.dz
            z2 = z1 + s
            for z in (z1, z2):
                cs.append([z, i * self.dx, j * self.dx])
                ss.append(sig)
                aa.append(1.0)
            pairs.append({'iy': i, 'ix': j, 'z1': z1 / self.dz, 'z2': z2 / self.dz, 'sep_um': s})
        self._render_gaussians(vol, torch.tensor(cs), torch.tensor(ss), torch.tensor(aa))
        return pairs

    def _depths(self, g, n, stratified):
        """n depth indices inside the slab (2 slices from its edges): independent uniform draws (rounds 1-3), or
        evenly spaced over the slab and randomly permuted (stratified: equal counts in every depth bin)."""
        lo, hi = self.z_focus - self.slab + 2, self.z_focus + self.slab - 2
        if not stratified:
            return [round(self._u(g, lo, hi)) for _ in range(n)]
        ks = np.round(np.linspace(lo, hi, n)).astype(int)
        return [int(ks[i]) for i in torch.randperm(n, generator=g).tolist()]

    def _lateral_pairs(self, vol, g, seps_px=(2, 3, 4, 5, 6, 8), site_dx_px=16, site_dy_px=8, diam_um=2.0,
                       stratified=False):
        """Pairs of small beads at the same depth and row, separated along x by s voxels (s * dx um; s >= 2 so that a
        valley voxel exists between them).  Both beads sit on voxel centres (no partial-voxel amplitude loss), at a
        random depth inside the slab (stratified=True: depths evenly spread, see _depths).  Returns list of
        dict(iz, iy, ix1, ix2, sep_um, z_um) (z_um from focus)."""
        pairs = []
        sig = diam_um / 2.355
        sites = [(i, j) for i in range(site_dy_px // 2, self.N, site_dy_px)
                 for j in range(2, self.N - max(seps_px) - 1, site_dx_px)]
        perm = torch.randperm(len(sites), generator=g).tolist()
        ks = self._depths(g, len(perm), True) if stratified else None
        cs = []
        for n, idx in enumerate(perm):
            i, j = sites[idx]
            s = seps_px[n % len(seps_px)]
            k = ks[n] if stratified else round(self._u(g, self.z_focus - self.slab + 2, self.z_focus + self.slab - 2))
            for jj in (j, j + s):
                cs.append([k * self.dz, i * self.dx, jj * self.dx])
            pairs.append({'iz': k, 'iy': i, 'ix1': j, 'ix2': j + s, 'sep_um': s * self.dx,
                          'z_um': (k - self.z_focus) * self.dz})
        self._render_gaussians(vol, torch.tensor(cs), torch.full((len(cs),), sig), torch.ones(len(cs)))
        return pairs

    def _fiber_layers(self, vol, g, n=10, radius_um=4.0):
        """Straight fibres of diameter 2 * radius_um, parallel to the surface (elevation 0), one at each of n depths
        evenly spread over the slab (stratified, see _depths); centre within the middle 40 % of the field, random
        azimuth.  Returns list of dict(iz, z_um, c_um=(y, x), dir=(dy, dx), radius_um)."""
        fibers = []
        for k in self._depths(g, n, True):
            az = self._u(g, 0, math.pi)
            c = torch.tensor([k * self.dz, self._u(g, 0.3, 0.7) * self.Lx, self._u(g, 0.3, 0.7) * self.Lx])
            d = torch.tensor([0.0, math.sin(az), math.cos(az)])
            t = torch.arange(-self.Lx, self.Lx, self.h)
            pts = c[None] + t[:, None] * d[None]
            keep = (pts[:, 1] >= 0) & (pts[:, 1] <= self.Lx) & (pts[:, 2] >= 0) & (pts[:, 2] <= self.Lx)
            pts = pts[keep]
            self._render_tube(vol, pts, torch.full((pts.shape[0],), radius_um), 1.0, piece=FINE_PIECE)
            fibers.append({'iz': int(k), 'z_um': (k - self.z_focus) * self.dz, 'c_um': (float(c[1]), float(c[2])),
                           'dir': (float(d[1]), float(d[2])), 'radius_um': radius_um})
        return fibers

    def _bead_grid(self, vol, g, spacing_px=8, diam_um=2.0, stratified=False):
        """Isolated beads (one per lateral site) at random depths covering the slab (stratified=True: evenly spread
        depths, see _depths); returns their positions."""
        sig = diam_um / 2.355
        beads = []
        cs = []
        sites = [(i, j) for i in range(spacing_px // 2, self.N, spacing_px) for j in range(spacing_px // 2, self.N, spacing_px)]
        ks = self._depths(g, len(sites), True) if stratified else None
        for n, (i, j) in enumerate(sites):          # same (row-major) draw order as rounds 1-3
            k = ks[n] if stratified else round(self._u(g, self.z_focus - self.slab + 2, self.z_focus + self.slab - 2))
            cs.append([k * self.dz, i * self.dx, j * self.dx])
            beads.append({'iy': i, 'ix': j, 'iz': k})
        self._render_gaussians(vol, torch.tensor(cs), torch.full((len(cs),), sig), torch.ones(len(cs)))
        return beads


def make_split(gen, kind, split, n, slab=None):
    """Deterministic list of (volume, meta) for a split."""
    off = SPLIT_OFFSETS[split]
    return [gen(kind, off + i, slab) for i in range(n)]


class TrainStream:
    """Infinite stream of training volumes: seeds advance monotonically within the 'train' range."""

    def __init__(self, gen, kind='mixed', batch=2, start_seed=0, slab_range=None):
        self.gen, self.kind, self.batch = gen, kind, int(batch)
        self.seed = int(start_seed)
        self.slab_range = slab_range

    def next(self):
        vols = []
        for _ in range(self.batch):
            slab = None
            if self.slab_range is not None:
                gg = torch.Generator().manual_seed(self.seed + 104729)
                slab = int(torch.randint(self.slab_range[0], self.slab_range[1] + 1, (), generator=gg))
            vols.append(self.gen(self.kind, SPLIT_OFFSETS['train'] + self.seed, slab)[0])
            self.seed += 1
        return torch.stack(vols, 0)

    def state_dict(self):
        return {'seed': self.seed}

    def load_state_dict(self, d):
        self.seed = int(d['seed'])
