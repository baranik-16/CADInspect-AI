"""Bounded CAD-to-photo registration from exterior assembly anchors."""
from dataclasses import dataclass
from itertools import product
import math
import cv2
import numpy as np


Affine = tuple[tuple[float, float, float], tuple[float, float, float]]
REVISION = 'exterior_similarity_v2'


@dataclass(frozen=True)
class Alignment:
    dx: float
    dy: float
    coverage: float
    median_residual_px: float
    accepted: bool
    method: str
    reason: str
    cad_to_photo: Affine | None = None
    photo_to_cad: Affine | None = None
    sector_coverage: float | None = None
    cost_margin_px: float | None = None
    revision: str | None = None

    @property
    def matrix(self) -> np.ndarray:
        # V1 reports stored translation alone.
        return np.asarray(self.cad_to_photo if self.cad_to_photo is not None else
                          ((1, 0, self.dx), (0, 1, self.dy)), dtype=np.float64)

    @property
    def area_scale(self) -> float:
        return float(np.linalg.det(self.matrix[:, :2])) if self.accepted else 1.


@dataclass(frozen=True)
class Fit:
    cost: float
    coverage: float
    residual: float
    sector_coverage: float


def register(ids: np.ndarray, real: np.ndarray, valid: np.ndarray) -> Alignment:
    """Fit identity, translation, or bounded in-plane rotation and uniform scale."""
    h, w = ids.shape
    if real.shape[:2] != (h, w) or valid.shape != (h, w):
        raise ValueError('Registration requires matching CAD/mask/photo dimensions')

    def rejected(reason, fit=None, margin=None):
        return Alignment(0, 0, fit.coverage if fit else 0., fit.residual / s if fit else 0.,
                         False, 'none', reason, sector_coverage=fit.sector_coverage if fit else None,
                         cost_margin_px=margin / s if margin is not None else None, revision=REVISION)

    s = min(1., 1000 / max(h, w))
    size = (max(1, round(w*s)), max(1, round(h*s)))
    silhouette = cv2.resize((ids != 0).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST_EXACT)
    silhouette = cv2.morphologyEx(silhouette, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(silhouette, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return rejected('Empty CAD foreground')
    contour = max(contours, key=cv2.contourArea)
    x0, y0, bw, bh = cv2.boundingRect(contour)
    if len(contour) < 40 or min(bw, bh) < 13 or cv2.contourArea(contour) < .12 * bw * bh:
        return rejected('Insufficient exterior anchors')
    outline = contour[:, 0].astype(np.float64)
    stride = max(1, math.ceil(len(outline) / 640))
    points = outline[::stride]
    tangents = (np.roll(outline, -4, axis=0) - np.roll(outline, 4, axis=0))[::stride]
    normal_angles = np.arctan2(tangents[:, 1], tangents[:, 0]) + np.pi/2
    x, y = points.T
    center = (float(np.median(x)), float(np.median(y)))
    sectors = (x > center[0]).astype(int) + 2*(y > center[1])
    sector_sizes = np.bincount(sectors, minlength=4)
    if sector_sizes.min() < 5:
        return rejected('Insufficient exterior anchors across the assembly')

    gray = cv2.cvtColor(cv2.resize(real, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    v = cv2.resize(valid.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(smooth, 20, 50)
    edges[~cv2.erode(v.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)] = 0
    if not edges.any():
        return rejected('No valid physical-image edges')
    tolerance = 4.0 if s < 1 else max(2.,max(h,w)*.004)
    radius = max(2, round(max(size)*.015))
    context = edges[max(0, y0-radius):y0+bh+radius, max(0, x0-radius):x0+bw+radius]
    if np.count_nonzero(context) / context.size > .24:
        return rejected('Scene edges too dense for reliable exterior registration')
    # The nearest edge must face roughly the same direction as the projected
    # silhouette. Contrast may reverse between CAD and a physical photograph.
    gradient_x = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    gradient_y = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    directions = np.arctan2(gradient_y, gradient_x)
    bins = 8
    angle_step = np.pi/bins
    distance = np.stack([
        cv2.distanceTransform(np.where((edges != 0) & (np.abs(np.cos(directions - i*angle_step))
                                                       >= np.cos(np.deg2rad(32))), 0, 255).astype(np.uint8),
                              cv2.DIST_L2, 5)
        for i in range(bins)
    ])
    cap = 3*tolerance
    probes = np.array([[x0, y0], [x0+bw, y0], [x0, y0+bh], [x0+bw, y0+bh]], dtype=float)

    def matrix(params):
        dx, dy, angle, scale = params
        transform = cv2.getRotationMatrix2D(center, angle, scale)
        transform[:, 2] += (dx, dy)
        return transform

    def samples(params, coordinates):
        transform = matrix(params)
        return coordinates @ transform[:, :2].T + transform[:, 2]

    def residuals(params):
        xx, yy = np.rint(samples(params, points)).astype(int).T
        inside = (xx >= 0) & (xx < size[0]) & (yy >= 0) & (yy < size[1])
        direction = np.rint((normal_angles - np.deg2rad(params[2]))/angle_step).astype(int) % bins
        result = np.full(len(points), cap, dtype=np.float32)
        result[inside] = np.where(v[yy[inside], xx[inside]], distance[direction[inside], yy[inside], xx[inside]], cap)
        return np.minimum(result, cap)

    def fit(params):
        residual = residuals(params)
        good = residual <= tolerance
        support = np.bincount(sectors[good], minlength=4) / sector_sizes
        return Fit(float(residual.mean()), float(good.mean()), float(np.median(residual)), float(support.min()))

    def accepted(params, quality, method, reason, margin=None):
        # Conjugate by the resize mapping, including pixel-center offsets.
        sx, sy = size[0]/w, size[1]/h
        resize = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]])
        transform = (np.linalg.inv(resize) @ np.vstack((matrix(params), [0, 0, 1])) @ resize)[:2]
        inverse = cv2.invertAffineTransform(transform)
        return Alignment(float(transform[0, 2]), float(transform[1, 2]), quality.coverage,
                         quality.residual/s, True, method, reason,
                         tuple(map(tuple, transform.tolist())), tuple(map(tuple, inverse.tolist())),
                         quality.sector_coverage, margin/s if margin is not None else None, REVISION)

    def separated(first, second, pixels):
        return float(np.linalg.norm(samples(first, probes)-samples(second, probes), axis=1).mean()) >= pixels

    def margin_from(params, quality, candidates):
        # Compare to a different placement, not neighboring samples in the same basin.
        for cost, other in candidates:
            if cost > quality.cost + tolerance:
                break
            if separated(params, other, 2.5*tolerance):
                return cost - quality.cost
        return None

    identity = (0, 0, 0, 1.)
    initial = fit(identity)
    if initial.coverage >= .86 and initial.sector_coverage >= .62 and initial.residual <= .55*tolerance:
        return accepted(identity, initial, 'identity', 'Exterior anchors support the supplied coordinate grid')

    def rank(params):
        return float(residuals(params).mean()), params

    translations = sorted(rank((dx, dy, 0, 1.)) for dx,dy in product(range(-radius,radius+1), repeat=2))
    _, candidate = translations[0]
    translated = fit(candidate)
    if (translated.coverage >= .86 and translated.sector_coverage >= .62
            and translated.residual <= .55*tolerance and translated.cost < .8*initial.cost
            and max(abs(candidate[0]), abs(candidate[1])) < radius):
        margin = margin_from(candidate, translated, translations)
        if margin is None or margin >= .15*tolerance:
            return accepted(candidate, translated, 'translation', 'Improved exterior alignment', margin)

    shifts = sorted(set(np.rint(np.linspace(-radius, radius, 7)).astype(int)))
    coarse = sorted(rank(params) for params in product(shifts, shifts, range(-8, 9, 2), np.linspace(.92, 1.08, 9)))
    seeds = []
    for _, params in coarse:
        if all(separated(params, seed, tolerance) for seed in seeds):
            seeds.append(params)
            if len(seeds) == 5:
                break
    bounds = ((-radius, radius), (-radius, radius), (-8, 8), (.92, 1.08))
    refined = []
    for seed in seeds:
        best = rank(seed)
        for steps in ((2., 2., 1., .01), (1., 1., .5, .005), (.5, .5, .25, .0025)):
            for index, step in enumerate(steps):
                params = best[1]
                lo, hi = bounds[index]
                variants = [params[:index] + (float(np.clip(params[index]+d, lo, hi)),) + params[index+1:]
                            for d in (-step, step)]
                best = min(best, *map(rank, variants))
        refined.append(best)
    _, candidate = min(refined)
    quality = fit(candidate)
    margin = margin_from(candidate, quality, sorted(refined+coarse+translations))
    interior = all(lo+1e-6 < p < hi-1e-6 for p, (lo, hi) in zip(candidate, bounds))
    if (quality.coverage >= .80 and quality.sector_coverage >= .60 and quality.residual <= .6*tolerance
            and quality.cost < .72*initial.cost and interior):
        if margin is not None and margin < .15*tolerance:
            return rejected('Competing exterior placements; review required', quality, margin)
        if candidate[2:] == identity[2:]:
            return accepted(candidate, quality, 'translation', 'Improved exterior alignment', margin)
        return accepted(candidate, quality, 'similarity', 'Bounded exterior rotation and scale improved alignment', margin)
    return rejected('Insufficient or out-of-range exterior alignment; review required', quality, margin)


def project_ids(ids: np.ndarray, alignment: Alignment) -> np.ndarray:
    return _project(ids, alignment, cv2.INTER_NEAREST)


def project_cad(cad: np.ndarray, alignment: Alignment) -> np.ndarray:
    return _project(cad, alignment, cv2.INTER_LINEAR)


def _project(image: np.ndarray, alignment: Alignment, interpolation: int) -> np.ndarray:
    if not alignment.accepted or alignment.method == 'identity':
        return image
    return cv2.warpAffine(image, alignment.matrix, image.shape[1::-1], flags=interpolation,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def align_reference(reference, ref_valid, real, valid):
    """Photo-to-photo translation via phase correlation, followed by residual check."""
    h,w=real.shape[:2]
    s=min(1.,1000/max(h,w)); size=(round(w*s),round(h*s))
    def gray(im): return cv2.cvtColor(cv2.resize(im,size,interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY).astype(np.float32)
    a,b=gray(reference),gray(real)
    window=cv2.createHanningWindow(size,cv2.CV_32F)
    (dx,dy),response=cv2.phaseCorrelate(a,b,window)
    if not np.isfinite([dx,dy,response]).all() or response<.25 or max(abs(dx),abs(dy))>max(size)*.015:
        return None,None,{'accepted':False,'reason':'Reference registration failed','response':float(response) if np.isfinite(response) else None}
    if max(abs(dx),abs(dy))<.5: dx=dy=0.
    mat=np.float32([[1,0,dx/s],[0,1,dy/s]])
    ref=cv2.warpAffine(reference,mat,(w,h),flags=cv2.INTER_LINEAR)
    rv=cv2.warpAffine(ref_valid.astype(np.uint8),mat,(w,h),flags=cv2.INTER_NEAREST).astype(bool)
    usable=rv&valid
    if not usable.any(): return None,None,{'accepted':False,'reason':'No valid overlap'}
    # Sample full image; robust to a small number of altered parts.
    diff=np.abs(cv2.cvtColor(ref,cv2.COLOR_RGB2GRAY).astype(np.int16)-cv2.cvtColor(real,cv2.COLOR_RGB2GRAY).astype(np.int16))
    median=float(np.median(diff[usable])); ok=median<=12 and float(usable.mean())>=.85
    return (ref if ok else None),(rv if ok else None),{'accepted':ok,'response':float(response),'dx':dx/s,'dy':dy/s,'median_gray_residual':median}
