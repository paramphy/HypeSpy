from __future__ import annotations
import argparse, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml
from scipy.signal import find_peaks, savgol_filter
from scipy.optimize import curve_fit
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
from hyperspectralspy.io import ENVIReader


def load_cfg(path):
    with Path(path).open('r', encoding='utf-8') as f: return yaml.safe_load(f)

def hdr_value(path, patterns):
    txt=Path(path).read_text(encoding='utf-8', errors='replace')
    for pat in patterns:
        m=re.search(pat, txt, re.I|re.M)
        if m:
            v=float(m.group(1))
            if not np.isfinite(v) or v<=0: raise ValueError(f'Invalid HDR value: {v}')
            return v
    raise ValueError(f'Required metadata not found in {path}')

def scale_factor(hdr,cfg):
    c=cfg['optical_analysis']['reflection']['scale_factor']
    if c.get('read_from_hdr',True):
        return hdr_value(hdr,[r'^\s*reflectance\s+scale\s+factor\s*=\s*([0-9.eE+-]+)',r'^\s*reflectance_scale_factor\s*=\s*([0-9.eE+-]+)'])
    return float(c['manual_factor'])

def mask_circle(shape,center,radius):
    h,w=shape; cx,cy=map(float,center); y,x=np.ogrid[:h,:w]
    return (x-cx)**2+(y-cy)**2<=float(radius)**2

def save_map(a,path,title,cbar,cmap='viridis',vmin=None,vmax=None):
    fig,ax=plt.subplots(figsize=(8,7)); im=ax.imshow(a,origin='upper',cmap=cmap,vmin=vmin,vmax=vmax,interpolation='nearest')
    ax.set_title(title); ax.set_xlabel('Sample (pixel)'); ax.set_ylabel('Line (pixel)'); fig.colorbar(im,ax=ax,label=cbar)
    fig.tight_layout(); fig.savefig(path,dpi=300,bbox_inches='tight'); plt.close(fig)

def save_lines(wl,ys,labels,path,title,ylabel='Reflectance'):
    fig,ax=plt.subplots(figsize=(10,6))
    for y,l in zip(ys,labels): ax.plot(wl,y,lw=1.5,label=l)
    ax.set(xlabel='Wavelength (nm)',ylabel=ylabel,title=title); ax.grid(alpha=.3); ax.legend(fontsize=8,ncol=2)
    fig.tight_layout(); fig.savefig(path,dpi=300,bbox_inches='tight'); plt.close(fig)

def extract_roi(data,film,center,pixel_mm,origin,xsign,ysign,angle_deg,sx,sy):
    if pixel_mm is None: raise ValueError('ROI analysis needs pixel_size_mm or pixel size in the HDR.')
    h,w,_=data.shape; cx,cy=center
    col=origin[0]+xsign*cx/pixel_mm; row=origin[1]-ysign*cy/pixel_mm
    pad=int(np.ceil(max(sx,sy)/(2*pixel_mm)))+3
    c0,c1=max(0,int(col)-pad),min(w,int(col)+pad+1); r0,r1=max(0,int(row)-pad),min(h,int(row)+pad+1)
    rr,cc=np.mgrid[r0:r1,c0:c1]; px=(cc-origin[0])*pixel_mm*xsign; py=-(rr-origin[1])*pixel_mm*ysign
    dx,dy=px-cx,py-cy; a=np.deg2rad(angle_deg)
    lx=dx*np.cos(a)+dy*np.sin(a); ly=-dx*np.sin(a)+dy*np.cos(a)
    valid=(np.abs(lx)<=sx/2)&(np.abs(ly)<=sy/2)&film[r0:r1,c0:c1]
    if valid.sum()==0: raise ValueError(f'ROI {center} contains no valid film pixels.')
    spec=np.nanmean(np.where(valid[...,None],data[r0:r1,c0:c1,:],np.nan),axis=(0,1))
    return spec,int(valid.sum())

def gaussian_sum(x,*p):
    y=np.full_like(x,p[0],dtype=float)
    for i in range(1,len(p),3):
        amp,mu,sigma=p[i:i+3]; y+=amp*np.exp(-0.5*((x-mu)/sigma)**2)
    return y

def peak_fit(wl,spectrum,pcfg,label):
    x=np.asarray(wl,float); y=np.asarray(spectrum,float); ok=np.isfinite(x)&np.isfinite(y); x=x[ok]; y=y[ok]
    if len(x)<7: return [],None
    yd=y.copy()
    if pcfg.get('smooth_for_detection',True):
        win=int(pcfg.get('smoothing_window',9)); poly=int(pcfg.get('smoothing_polyorder',2))
        if win%2==0: win+=1
        if win<=len(y) and win>poly: yd=savgol_filter(y,win,poly)
    prominence=float(pcfg.get('prominence_fraction',0.02))*max(float(np.nanmax(yd)-np.nanmin(yd)),1e-12)
    distance=max(1,int(pcfg.get('minimum_peak_distance_bands',5)))
    idx,_=find_peaks(yd,prominence=prominence,distance=distance)
    if len(idx)==0: return [],None
    max_peaks=int(pcfg.get('maximum_peaks_per_spectrum',4))
    idx=sorted(idx,key=lambda i: yd[i],reverse=True)[:max_peaks]
    idx=sorted(idx)
    baseline=float(np.nanpercentile(y,10)); p0=[baseline]
    lower=[-np.inf]; upper=[np.inf]
    widths=[]
    for i in idx:
        amp=max(float(y[i]-baseline),1e-8); sigma0=float(pcfg.get('initial_sigma_nm',12.0))
        p0 += [amp,float(x[i]),sigma0]
        lower += [0.0,float(x[max(0,i- max(2,distance))]),0.5]
        upper += [np.inf,float(x[min(len(x)-1,i+max(2,distance))]),float(pcfg.get('maximum_sigma_nm',100.0))]
        widths.append(sigma0)
    try:
        popt,_=curve_fit(gaussian_sum,x,y,p0=p0,bounds=(lower,upper),maxfev=30000)
        fit=gaussian_sum(x,*popt)
    except Exception:
        # A failed simultaneous fit is explicitly marked; retain detected peaks.
        return [{'spectrum':label,'peak_number':j+1,'peak_detected_nm':float(x[i]),'fit_status':'fit_failed',
                 'amplitude':np.nan,'centre_nm':np.nan,'sigma_nm':np.nan,'fwhm_nm':np.nan,'r_squared':np.nan} for j,i in enumerate(idx)],None
    ss_res=float(np.sum((y-fit)**2)); ss_tot=float(np.sum((y-y.mean())**2)); r2=1-ss_res/ss_tot if ss_tot>0 else np.nan
    rows=[]
    for j in range(len(idx)):
        amp,mu,sigma=popt[1+3*j:4+3*j]
        rows.append({'spectrum':label,'peak_number':j+1,'peak_detected_nm':float(x[idx[j]]),'fit_status':'ok',
                     'amplitude':float(amp),'centre_nm':float(mu),'sigma_nm':float(sigma),
                     'fwhm_nm':float(2.354820045*sigma),'r_squared_global_fit':r2})
    return rows,fit

def tauc_transform(energy_ev, quantity, transition):
    """Return direct/indirect allowed Tauc ordinate for positive quantity."""
    z = np.asarray(quantity, dtype=float) * np.asarray(energy_ev, dtype=float)
    out = np.full_like(z, np.nan, dtype=float)
    good = np.isfinite(z) & (z > 0)
    if transition == 'direct_allowed':
        out[good] = z[good] ** 2
    elif transition == 'indirect_allowed':
        out[good] = np.sqrt(z[good])
    else:
        raise ValueError(f'Unknown Tauc transition: {transition}')
    return out


def save_tauc_diagnostic(energy, quantity, label, path, transition,
                         fit_range=None, ylabel_prefix='Pseudo-absorbance'):
    """Save Tauc plot and, if supplied, overlay the manually specified fit."""
    y = tauc_transform(energy, quantity, transition)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(energy, y, color='black', lw=1.5, label='Tauc data')
    if fit_range is not None:
        lo, hi = map(float, fit_range)
        m = np.isfinite(y) & (energy >= lo) & (energy <= hi)
        if m.sum() >= 3:
            slope, intercept = np.polyfit(energy[m], y[m], 1)
            xx = energy[m]
            ax.plot(xx, slope*xx+intercept, 'r--', lw=2,
                    label=f'Manual fit: {lo:g}–{hi:g} eV')
            eg = -intercept/slope if slope != 0 else np.nan
            ax.axvline(eg, color='tab:blue', ls=':',
                       label=f'Extrapolated intercept = {eg:.3f} eV')
        else:
            ax.axvspan(lo, hi, color='red', alpha=.12,
                       label='Fit interval (insufficient valid points)')
    ax.set(xlabel='Photon energy (eV)',
           ylabel=f'{transition.replace("_", " ")} Tauc ordinate',
           title=f'{label}: {transition.replace("_", " ")}')
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=300, bbox_inches='tight'); plt.close(fig)


def fit_tauc_map(quantity_cube, wavelengths_nm, film_mask, fit_range_ev,
                 transition, min_r_squared=0.90, min_points=4):
    """Vectorised linear Tauc fit over one fixed energy interval for all pixels."""
    energy_all = 1239.841984 / np.asarray(wavelengths_nm, dtype=float)
    order = np.argsort(energy_all)
    energy_all = energy_all[order]
    q = np.asarray(quantity_cube, dtype=np.float32)[..., order]
    lo, hi = map(float, fit_range_ev)
    band = (energy_all >= lo) & (energy_all <= hi)
    energy = energy_all[band]
    if energy.size < min_points:
        raise ValueError(f'Tauc fit range {fit_range_ev} contains only {energy.size} measured bands; need {min_points}.')
    qfit = q[..., band]
    y = tauc_transform(energy[None, None, :], qfit, transition)
    h, w, nb = y.shape
    Y = y.reshape(-1, nb)
    finite = np.isfinite(Y)
    n = finite.sum(axis=1)
    xx = np.broadcast_to(energy, Y.shape)
    sx = np.where(finite, xx, 0).sum(axis=1)
    sy = np.where(finite, Y, 0).sum(axis=1)
    sxx = np.where(finite, xx*xx, 0).sum(axis=1)
    sxy = np.where(finite, xx*Y, 0).sum(axis=1)
    denom = n*sxx - sx*sx
    slope = np.divide(n*sxy-sx*sy, denom, out=np.full(len(Y), np.nan), where=(n >= min_points)&(denom > 0))
    intercept = np.divide(sy-slope*sx, n, out=np.full(len(Y), np.nan), where=n > 0)
    pred = slope[:, None]*xx + intercept[:, None]
    mean_y = np.divide(sy, n, out=np.full(len(Y), np.nan), where=n > 0)
    ss_res = np.where(finite, (Y-pred)**2, 0).sum(axis=1)
    ss_tot = np.where(finite, (Y-mean_y[:, None])**2, 0).sum(axis=1)
    r2 = 1.0 - np.divide(ss_res, ss_tot, out=np.full(len(Y), np.nan), where=ss_tot > 0)
    eg = np.divide(-intercept, slope, out=np.full(len(Y), np.nan), where=np.isfinite(slope)&(slope != 0))
    good = (n >= min_points) & np.isfinite(eg) & np.isfinite(r2) & (slope > 0) & (eg > 0) & (r2 >= float(min_r_squared))
    good &= np.repeat(np.asarray(film_mask, dtype=bool).reshape(-1), 1)
    eg[~good] = np.nan
    r2[~np.asarray(film_mask, dtype=bool).reshape(-1)] = np.nan
    slope[~np.asarray(film_mask, dtype=bool).reshape(-1)] = np.nan
    n[~np.asarray(film_mask, dtype=bool).reshape(-1)] = 0
    return (eg.reshape(h,w), r2.reshape(h,w), slope.reshape(h,w),
            n.reshape(h,w), good.reshape(h,w))



def _detect_tauc_edge(energy, quantity, transition, search_range=None):
    """Estimate the strongest positive Tauc-edge slope for ROI diagnostics."""
    y = tauc_transform(energy, quantity, transition)
    good = np.isfinite(energy) & np.isfinite(y)
    if search_range is not None:
        lo, hi = map(float, search_range)
        good &= (energy >= lo) & (energy <= hi)
    x, z = np.asarray(energy)[good], y[good]
    if x.size < 5:
        return np.nan
    # Light smoothing is used only to locate the edge, never for the regression.
    win = min(9, x.size if x.size % 2 else x.size-1)
    if win >= 5:
        z = savgol_filter(z, win, 2)
    gradient = np.gradient(z, x)
    if not np.isfinite(gradient).any():
        return np.nan
    return float(x[int(np.nanargmax(gradient))])


def _tauc_fit_stats(energy, quantity, transition, fit_range, min_points=6,
                    bandgap_bounds=(0.5, 3.5)):
    """Fit original Tauc data and return constrained regression diagnostics."""
    y = tauc_transform(energy, quantity, transition)
    lo, hi = map(float, fit_range)
    m = np.isfinite(energy) & np.isfinite(y) & (energy >= lo) & (energy <= hi)
    xfit, yfit = np.asarray(energy)[m], y[m]
    base = {'valid': False, 'r_squared': np.nan, 'rmse': np.nan,
            'slope': np.nan, 'intercept': np.nan, 'bandgap_eV': np.nan,
            'n_points': int(xfit.size), 'adjusted_r_squared': np.nan,
            'huber_rmse': np.nan, 'residual_trend': np.nan}
    if xfit.size < int(min_points):
        return base
    slope, intercept = np.polyfit(xfit, yfit, 1)
    pred = slope*xfit + intercept
    residual = yfit-pred
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((yfit-np.mean(yfit))**2))
    r2 = 1.0-ss_res/ss_tot if ss_tot > 0 else np.nan
    rmse = float(np.sqrt(np.mean(residual**2)))
    eg = float(-intercept/slope) if slope != 0 else np.nan
    n = int(xfit.size)
    adj = 1.0-(1.0-r2)*(n-1)/(n-2) if np.isfinite(r2) and n > 2 else np.nan
    # Huber-style residual score is diagnostic only; OLS remains the reported fit.
    scale = 1.4826*np.median(np.abs(residual-np.median(residual)))
    if not np.isfinite(scale) or scale <= 1e-12:
        huber_rmse = rmse
    else:
        delta = 1.345*scale
        absr = np.abs(residual)
        loss = np.where(absr <= delta, residual**2, 2*delta*absr-delta**2)
        huber_rmse = float(np.sqrt(np.mean(loss)))
    # A linear residual trend indicates systematic curvature left in the fit.
    residual_trend = float(np.polyfit(xfit, residual, 1)[0]) if n >= 3 else np.nan
    eg_lo, eg_hi = map(float, bandgap_bounds)
    valid = bool(np.isfinite(r2) and slope > 0 and np.isfinite(eg)
                 and eg_lo <= eg <= eg_hi and np.isfinite(rmse))
    return {'valid': valid, 'r_squared': r2, 'rmse': rmse,
            'slope': float(slope), 'intercept': float(intercept),
            'bandgap_eV': eg, 'n_points': n,
            'adjusted_r_squared': float(adj), 'huber_rmse': huber_rmse,
            'residual_trend': residual_trend}


def optimize_roi_tauc_interval(energy, quantity, transition, initial_range,
                               max_midpoint_shift=0.20, midpoint_step=0.05,
                               min_points=6, min_step=0.0125,
                               bandgap_bounds=(0.5, 3.5),
                               edge_search_range=None,
                               stability_tolerance_eV=0.12,
                               minimum_r_squared=0.90):
    """Move a fixed-width ROI window uphill in R², even when Eg is NaN.

    Eg plausibility is deliberately NOT used to steer the search. A fit can
    have a calculable R² while its extrapolated Eg is NaN or outside the
    plausible bounds. The midpoint therefore still moves according to R²;
    final Eg acceptance is assessed separately.
    """
    lo0, hi0 = map(float, initial_range)
    width = hi0-lo0
    if width <= 0:
        raise ValueError('Initial Tauc interval must have positive width.')
    initial_mid = (lo0+hi0)/2.0
    edge = _detect_tauc_edge(energy, quantity, transition, edge_search_range)
    initial = _tauc_fit_stats(energy, quantity, transition, (lo0, hi0),
                              min_points, bandgap_bounds)

    rows = []
    tested = {}

    def evaluate(mid, step, direction):
        lo, hi = mid-width/2.0, mid+width/2.0
        stats = _tauc_fit_stats(energy, quantity, transition, (lo, hi),
                                min_points, bandgap_bounds)
        # Search eligibility is based on regression quality availability,
        # not on the extrapolated Eg being physically plausible.
        search_eligible = bool(
            stats['n_points'] >= int(min_points)
            and np.isfinite(stats['r_squared'])
            and np.isfinite(stats['rmse'])
        )
        accepted = bool(
            search_eligible
            and np.isfinite(stats['bandgap_eV'])
            and float(bandgap_bounds[0]) <= stats['bandgap_eV'] <= float(bandgap_bounds[1])
            and stats['r_squared'] >= float(minimum_r_squared)
        )
        stats['search_eligible'] = search_eligible
        stats['accepted'] = accepted
        stats['valid'] = accepted  # backwards compatibility with existing output
        row = {'transition': transition, 'fit_min_eV': lo, 'fit_max_eV': hi,
               'midpoint_eV': mid, 'interval_width_eV': width,
               'search_step_eV': step, 'direction': direction,
               'detected_edge_eV': edge, **stats}
        rows.append(row)
        tested[round(mid, 8)] = (mid, (lo, hi), stats)
        return stats

    current_mid = initial_mid
    current = evaluate(current_mid, 0.0, 'initial')
    best_mid, best = current_mid, current
    step = float(midpoint_step)
    max_shift = float(max_midpoint_shift)
    min_step = float(min_step)

    # Test both directions. Move to the higher-R² interval even if its Eg is
    # NaN/out of bounds. If neither direction improves R², reduce step size.
    while step >= min_step-1e-12:
        candidates = []
        for direction in (-1, 1):
            candidate_mid = current_mid + direction*step
            if abs(candidate_mid-initial_mid) > max_shift+1e-12:
                continue
            stats = evaluate(candidate_mid, step,
                             'lower' if direction < 0 else 'higher')
            if stats['search_eligible']:
                candidates.append((candidate_mid, stats))

        current_r2 = current.get('r_squared', np.nan)
        if candidates:
            candidate_mid, candidate_stats = max(
                candidates,
                key=lambda item: (item[1]['r_squared'], -item[1]['rmse'])
            )
            improves = (not np.isfinite(current_r2)
                        or candidate_stats['r_squared'] > current_r2 + 1e-10)
            if improves:
                current_mid, current = candidate_mid, candidate_stats
                best_mid, best = current_mid, current
                continue
        step /= 2.0

    # Stability is evaluated only from physically accepted fits near the
    # selected R² optimum. NaN means there were too few accepted neighbours.
    valid_near = [
        (mid, stats['bandgap_eV'])
        for mid, _, stats in tested.values()
        if stats.get('accepted', False)
        and abs(mid-best_mid) <= max(2*min_step, 0.05)+1e-12
    ]
    local_gaps = np.asarray([v for _, v in valid_near], dtype=float)
    stability_span = float(np.ptp(local_gaps)) if local_gaps.size >= 2 else np.nan
    stable = bool(np.isfinite(stability_span)
                  and stability_span <= float(stability_tolerance_eV))
    best_range = (best_mid-width/2.0, best_mid+width/2.0)
    return {'initial_range': (lo0, hi0), 'initial': initial,
            'best_range': best_range, 'best': best, 'candidates': rows,
            'detected_edge_eV': edge, 'local_bandgap_span_eV': stability_span,
            'stability_pass': stable, 'stability_verified': local_gaps.size >= 2,
            'midpoint_shift_eV': best_mid-initial_mid,
            'search_moved': abs(best_mid-initial_mid) > 1e-10,
            'search_objective': 'r_squared',
            'best_fit_accepted': bool(best.get('accepted', False))}


def save_roi_optimization_plot(energy, quantity, label, path, transition,
                               initial_range, optimized_range, initial_stats, best_stats,
                               detected_edge=np.nan, stability_span=np.nan):
    """Save Tauc fit comparison plus residual diagnostics."""
    y = tauc_transform(energy, quantity, transition)
    fig, (ax, rx) = plt.subplots(2, 1, figsize=(9, 8), sharex=True,
                                 gridspec_kw={'height_ratios': [3, 1]})
    ax.plot(energy, y, color='black', lw=1.5, label='Tauc data')
    for fit_range, stats, color, name in (
        (initial_range, initial_stats, 'tab:orange', 'Initial'),
        (optimized_range, best_stats, 'red', 'Constrained refined'),
    ):
        lo, hi = fit_range
        m = np.isfinite(y) & (energy >= lo) & (energy <= hi)
        if m.sum() >= 2 and np.isfinite(stats['slope']):
            xx = energy[m]
            pred = stats['slope']*xx+stats['intercept']
            ax.plot(xx, pred, '--', color=color, lw=2,
                    label=f'{name}: {lo:.2f}–{hi:.2f} eV, R²={stats["r_squared"]:.4f}')
            if np.isfinite(stats.get('bandgap_eV', np.nan)):
                ax.axvline(stats['bandgap_eV'], color=color, ls=':', alpha=.8,
                           label=f'{name} Eg={stats["bandgap_eV"]:.3f} eV')
            if name.startswith('Constrained'):
                rx.plot(xx, y[m]-pred, 'o-', color=color, ms=3, label='Refined residuals')
    if np.isfinite(detected_edge):
        ax.axvline(detected_edge, color='tab:green', ls='-.', alpha=.8,
                   label=f'Detected edge={detected_edge:.3f} eV')
    ax.set_ylabel(f'{transition.replace("_", " ")} Tauc ordinate')
    ax.set_title(f'{label}: constrained fixed-width fit; local Eg span={stability_span:.3g} eV')
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    rx.axhline(0, color='black', lw=1); rx.set_xlabel('Photon energy (eV)')
    rx.set_ylabel('Residual'); rx.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=300, bbox_inches='tight'); plt.close(fig)


def optimize_tauc_map_midpoints(quantity_cube, energy, film_mask, transition,
                                initial_range, max_midpoint_shift=0.20,
                                midpoint_step=0.05, min_step=0.0125,
                                min_points=6, bandgap_bounds=(0.5, 3.5),
                                minimum_r_squared=0.90):
    """Vectorized per-pixel equivalent of optimize_roi_tauc_interval.

    Each pixel independently shifts a fixed-width Tauc window. The search
    objective is R² only; Eg plausibility is checked after the search and
    never prevents midpoint movement. Both directions are tested, and the
    step is halved independently for pixels that cannot improve R².
    """
    q = np.asarray(quantity_cube, dtype=np.float32)
    energy = np.asarray(energy, dtype=float)
    mask = np.asarray(film_mask, dtype=bool)
    h, w, _ = q.shape
    lo0, hi0 = map(float, initial_range)
    width = hi0 - lo0
    if width <= 0:
        raise ValueError('Initial Tauc interval must have positive width.')

    # Input is already sorted in ascending photon energy.
    qflat = q.reshape(-1, q.shape[-1])
    inside = mask.reshape(-1)
    npx = qflat.shape[0]
    initial_mid = (lo0 + hi0) / 2.0
    midpoint = np.full(npx, initial_mid, dtype=float)
    step = np.full(npx, float(midpoint_step), dtype=float)
    best_r2 = np.full(npx, np.nan)
    best_eg = np.full(npx, np.nan)
    best_slope = np.full(npx, np.nan)
    best_intercept = np.full(npx, np.nan)
    best_rmse = np.full(npx, np.nan)
    best_n = np.zeros(npx, dtype=np.int16)

    def evaluate(mid):
        lo = mid - width/2.0
        hi = mid + width/2.0
        # The initial range is identical for every pixel at the first call;
        # subsequent ranges are pixel-specific. Evaluate each unique band
        # selection in groups to avoid a Python fit per pixel.
        slope = np.full(npx, np.nan); intercept = np.full(npx, np.nan)
        r2 = np.full(npx, np.nan); rmse = np.full(npx, np.nan)
        eg = np.full(npx, np.nan); npts = np.zeros(npx, dtype=np.int16)
        pairs = np.column_stack((lo, hi))
        unique, inverse = np.unique(np.round(pairs, 10), axis=0, return_inverse=True)
        for gi, (a, b) in enumerate(unique):
            ids = np.flatnonzero(inverse == gi)
            if ids.size == 0: continue
            bands = (energy >= a) & (energy <= b)
            x = energy[bands]
            if x.size < int(min_points): continue
            yy = tauc_transform(x[None, :], qflat[ids][:, bands], transition)
            finite = np.isfinite(yy)
            nn = finite.sum(axis=1).astype(np.int16)
            xx = np.broadcast_to(x, yy.shape)
            sx = np.where(finite, xx, 0).sum(axis=1)
            sy = np.where(finite, yy, 0).sum(axis=1)
            sxx = np.where(finite, xx*xx, 0).sum(axis=1)
            sxy = np.where(finite, xx*yy, 0).sum(axis=1)
            den = nn*sxx - sx*sx
            sl = np.divide(nn*sxy-sx*sy, den, out=np.full(ids.size, np.nan), where=(nn >= min_points)&(den > 0))
            it = np.divide(sy-sl*sx, nn, out=np.full(ids.size, np.nan), where=nn > 0)
            pred = sl[:, None]*xx + it[:, None]
            mean = np.divide(sy, nn, out=np.full(ids.size, np.nan), where=nn > 0)
            ssr = np.where(finite, (yy-pred)**2, 0).sum(axis=1)
            sst = np.where(finite, (yy-mean[:, None])**2, 0).sum(axis=1)
            rr = 1.0-np.divide(ssr, sst, out=np.full(ids.size, np.nan), where=sst > 0)
            er = np.divide(-it, sl, out=np.full(ids.size, np.nan), where=np.isfinite(sl)&(sl != 0))
            rms = np.sqrt(np.divide(ssr, nn, out=np.full(ids.size, np.nan), where=nn > 0))
            slope[ids], intercept[ids], r2[ids] = sl, it, rr
            eg[ids], rmse[ids], npts[ids] = er, rms, nn
        eligible = inside & (npts >= int(min_points)) & np.isfinite(r2) & np.isfinite(rmse)
        return slope, intercept, r2, rmse, eg, npts, eligible

    sl, it, rr, rms, eg, nn, eligible = evaluate(midpoint)
    best_slope[eligible], best_intercept[eligible] = sl[eligible], it[eligible]
    best_r2[eligible], best_rmse[eligible], best_eg[eligible], best_n[eligible] = rr[eligible], rms[eligible], eg[eligible], nn[eligible]

    max_shift = float(max_midpoint_shift)
    min_step = float(min_step)
    # Independent per-pixel hill-climb with step reduction on local stalls.
    for _ in range(100):
        active = inside & (step >= min_step - 1e-12)
        if not np.any(active): break
        candidates = []
        for direction in (-1.0, 1.0):
            cmid = midpoint + direction*step
            allowed = active & (np.abs(cmid-initial_mid) <= max_shift+1e-12)
            if not np.any(allowed):
                candidates.append((None, None, allowed)); continue
            csl, cit, cr2, crm, ceg, cn, cel = evaluate(cmid)
            cel &= allowed
            candidates.append(((csl,cit,cr2,crm,ceg,cn), cel, allowed))
        # Pick the better eligible direction for each pixel.
        chosen = np.zeros(npx, dtype=bool)
        new_values = [np.full(npx, np.nan) for _ in range(6)]
        chosen_direction = np.zeros(npx, dtype=float)
        for ci, (vals, elig, _) in enumerate(candidates):
            if vals is None: continue
            csl,cit,cr2,crm,ceg,cn = vals
            improves = elig & (~np.isfinite(best_r2) | (cr2 > best_r2 + 1e-10))
            improves &= (~chosen | ~np.isfinite(new_values[2]) | (cr2 > new_values[2]))
            if np.any(improves):
                for j, arr in enumerate(vals): new_values[j][improves] = arr[improves]
                chosen[improves] = True
                chosen_direction[improves] = -1.0 if ci == 0 else 1.0
        if np.any(chosen):
            midpoint[chosen] += chosen_direction[chosen]*step[chosen]
            best_slope[chosen], best_intercept[chosen], best_r2[chosen], best_rmse[chosen], best_eg[chosen], best_n[chosen] = new_values[0][chosen],new_values[1][chosen],new_values[2][chosen],new_values[3][chosen],new_values[4][chosen],new_values[5][chosen]
        stalled = active & ~chosen
        step[stalled] /= 2.0

    fit_min = midpoint-width/2.0
    fit_max = midpoint+width/2.0
    eg_lo, eg_hi = map(float, bandgap_bounds)
    accepted = (inside & (best_n >= int(min_points)) & np.isfinite(best_eg)
                & (best_eg >= eg_lo) & (best_eg <= eg_hi)
                & np.isfinite(best_r2) & (best_r2 >= float(minimum_r_squared))
                & (best_slope > 0))
    # Preserve fit diagnostics for all in-film pixels, but mask reported Eg
    # where final physical/quality acceptance fails.
    eg_map = best_eg.copy(); eg_map[~accepted] = np.nan
    def image(a, fill=np.nan):
        out = np.full(npx, fill, dtype=float); out[inside] = a[inside]; return out.reshape(h,w)
    return {
        'bandgap_eV': image(eg_map), 'r_squared': image(best_r2),
        'slope': image(best_slope), 'fit_points': image(best_n, 0),
        'accepted_mask': accepted.reshape(h,w),
        'fit_min_eV': image(fit_min), 'fit_max_eV': image(fit_max),
        'midpoint_eV': image(midpoint),
        'midpoint_shift_eV': image(midpoint-initial_mid),
        'rmse': image(best_rmse),
    }

def run_bandgap_analysis(data, wavelengths_nm, film_mask, root, cfg, mode, thickness_nm=None):
    """Create Tauc diagnostics and maps using manually approved fit windows."""
    bcfg = cfg.get('bandgap_analysis', {})
    if not bcfg.get('enabled', False):
        return
    out = root / '08_bandgap_mapping'; out.mkdir(exist_ok=True)
    energy = 1239.841984 / np.asarray(wavelengths_nm, dtype=float)
    order = np.argsort(energy); energy = energy[order]
    d = np.asarray(data, dtype=np.float32)[..., order]
    if mode == 'reflection':
        qcube = np.full_like(d, np.nan, dtype=np.float32)
        ok = np.isfinite(d) & (d > 0)
        qcube[ok] = -np.log10(d[ok])
        q_label = 'Pseudo-absorbance −log10(R)'
        kind = 'pseudo_bandgap'
    elif mode == 'transmission':
        if thickness_nm is None or not np.isfinite(thickness_nm) or thickness_nm <= 0:
            raise ValueError('Transmission bandgap mapping requires bandgap_analysis.transmission.thickness_nm > 0.')
        # Beer-Lambert estimate. This assumes calibrated film transmission with
        # substrate/interface losses already corrected or negligible.
        qcube = np.full_like(d, np.nan, dtype=np.float32)
        ok = np.isfinite(d) & (d > 0) & (d <= 1.0)
        qcube[ok] = -np.log(d[ok]) / (float(thickness_nm) * 1e-7)  # alpha in cm^-1
        q_label = 'Absorption coefficient α (cm⁻¹)'
        kind = 'bandgap'
    else:
        raise ValueError("optical_analysis.mode must be 'reflection' or 'transmission'.")

    mean_q = np.nanmean(qcube[film_mask], axis=0)
    roi_q = []
    # Diagnostic spectra: film mean and ROI means if ROI extraction was enabled.
    diagnostic = [('film_mean', mean_q)]
    if cfg.get('roi_analysis', {}).get('enabled', True):
        for label, spec in zip(cfg.get('_runtime_roi_labels', []), cfg.get('_runtime_roi_spectra', [])):
            sp = np.asarray(spec, dtype=float)
            if mode == 'reflection':
                qq = np.where(sp > 0, -np.log10(sp), np.nan)
            else:
                qq = np.where((sp > 0)&(sp <= 1), -np.log(sp)/(float(thickness_nm)*1e-7), np.nan)
            diagnostic.append((label, qq[order]))

    transitions = bcfg.get('transitions', ['direct_allowed', 'indirect_allowed'])
    ranges = bcfg.get('fit_ranges_ev', {})
    min_r2 = float(bcfg.get('minimum_r_squared', 0.90))
    min_points = int(bcfg.get('minimum_fit_points', 4))
    opt_cfg = bcfg.get('roi_midpoint_optimization', {})
    optimize_enabled = bool(opt_cfg.get('enabled', True))
    initial_range = opt_cfg.get('initial_fit_range_ev', [2.0, 3.0])
    candidate_rows = []
    roi_fit_rows = []
    summary = []
    for transition in transitions:
        fit_range = ranges.get(transition)
        # Refine each ROI independently. The interval width is held constant;
        # only its midpoint moves in the direction of increasing R².
        roi_labels = cfg.get('_runtime_roi_labels', [])
        roi_specs = diagnostic[1:] if len(diagnostic) > 1 else []
        if optimize_enabled and roi_specs:
            for label, qspec in roi_specs:
                safe = re.sub(r'[^A-Za-z0-9_-]+', '_', label)
                start_range = fit_range if fit_range is not None else initial_range
                result = optimize_roi_tauc_interval(
                    energy, qspec, transition, start_range,
                    max_midpoint_shift=float(opt_cfg.get('maximum_midpoint_shift_eV', 0.20)),
                    midpoint_step=float(opt_cfg.get('midpoint_step_eV', 0.05)),
                    min_points=int(opt_cfg.get('minimum_points', 6)),
                    min_step=float(opt_cfg.get('minimum_step_eV', 0.0125)),
                    bandgap_bounds=opt_cfg.get('plausible_bandgap_range_eV', [0.5, 3.5]),
                    edge_search_range=opt_cfg.get('edge_search_range_eV'),
                    stability_tolerance_eV=float(opt_cfg.get('stability_tolerance_eV', 0.12)),
                    minimum_r_squared=float(opt_cfg.get('minimum_r_squared', 0.90)))
                candidate_rows.extend([{'roi': label, **r} for r in result['candidates']])
                roi_fit_rows.append({
                    'roi': label, 'transition': transition,
                    'initial_fit_min_eV': result['initial_range'][0],
                    'initial_fit_max_eV': result['initial_range'][1],
                    'initial_r_squared': result['initial']['r_squared'],
                    'initial_bandgap_eV': result['initial']['bandgap_eV'],
                    'refined_fit_min_eV': result['best_range'][0],
                    'refined_fit_max_eV': result['best_range'][1],
                    'refined_r_squared': result['best']['r_squared'],
                    'refined_rmse': result['best']['rmse'],
                    'refined_bandgap_eV': result['best']['bandgap_eV'],
                    'refined_slope': result['best']['slope'],
                    'midpoint_shift_eV': result['midpoint_shift_eV'],
                    'search_moved': result['search_moved'],
                    'search_objective': result['search_objective'],
                    'best_fit_accepted': result['best_fit_accepted'],
                    'fit_points': result['best']['n_points'],
                    'detected_edge_eV': result['detected_edge_eV'],
                    'local_bandgap_span_eV': result['local_bandgap_span_eV'],
                    'stability_verified': result['stability_verified'],
                    'stability_pass': result['stability_pass'],
                    'fit_quality_status': ('candidate_passed' if result['best_fit_accepted'] and result['stability_pass'] else ('accepted_but_stability_unverified_or_failed' if result['best_fit_accepted'] else ('midpoint_moved_but_Eg_rejected' if result['search_moved'] else 'no_acceptable_R2_improvement'))),
                    'adjusted_r_squared': result['best']['adjusted_r_squared'],
                    'huber_rmse': result['best']['huber_rmse'],
                    'residual_trend': result['best']['residual_trend'],
                    'interval_width_eV': result['best_range'][1]-result['best_range'][0],
                })
                save_roi_optimization_plot(
                    energy, qspec, label,
                    out/f'{transition}_{safe}_midpoint_refinement.png', transition,
                    result['initial_range'], result['best_range'],
                    result['initial'], result['best'],
                    result['detected_edge_eV'], result['local_bandgap_span_eV'])
        # Also save standard diagnostics. A configured manual range remains
        # the only range used for the pixelwise map; ROI refinements are reports.
        for label, qspec in diagnostic:
            safe = re.sub(r'[^A-Za-z0-9_-]+', '_', label)
            save_tauc_diagnostic(energy, qspec,
                                 label, out/f'{transition}_{safe}_diagnostic.png',
                                 transition, fit_range)
        # Apply the same fixed-width, R²-driven midpoint search independently
        # to every pixel, not merely to the ROI-averaged spectra.
        start_range = fit_range if fit_range is not None else initial_range
        map_result = optimize_tauc_map_midpoints(
            qcube, energy, film_mask, transition, start_range,
            max_midpoint_shift=float(opt_cfg.get('maximum_midpoint_shift_eV', 0.20)),
            midpoint_step=float(opt_cfg.get('midpoint_step_eV', 0.05)),
            min_step=float(opt_cfg.get('minimum_step_eV', 0.0125)),
            min_points=int(opt_cfg.get('minimum_points', max(6, min_points))),
            bandgap_bounds=opt_cfg.get('plausible_bandgap_range_eV', [0.5, 3.5]),
            minimum_r_squared=float(opt_cfg.get('minimum_r_squared', min_r2)))
        prefix = f'{kind}_{transition}'
        for key, suffix in [('bandgap_eV','eV'),('r_squared','r_squared'),
                            ('slope','slope'),('fit_points','fit_points'),
                            ('accepted_mask','accepted_fit_mask'),
                            ('fit_min_eV','fit_min_eV'),('fit_max_eV','fit_max_eV'),
                            ('midpoint_eV','optimized_midpoint_eV'),
                            ('midpoint_shift_eV','midpoint_shift_eV'),('rmse','rmse')]:
            np.save(out/f'{prefix}_{suffix}.npy', map_result[key])
        eg = map_result['bandgap_eV']; r2 = map_result['r_squared']; accepted = map_result['accepted_mask']
        save_map(eg,out/f'{prefix}_map.png',
                 f'{kind.replace("_", " ").title()} ({transition.replace("_", " ")})',
                 'Energy (eV)','turbo')
        save_map(r2,out/f'{prefix}_r_squared_map.png',
                 f'Pixelwise optimized Tauc fit R² ({transition.replace("_", " ")})','R²','viridis',0,1)
        save_map(map_result['midpoint_eV'],out/f'{prefix}_optimized_midpoint_map.png',
                 f'Optimized Tauc-window midpoint ({transition.replace("_", " ")})','Midpoint energy (eV)','plasma')
        save_map(map_result['midpoint_shift_eV'],out/f'{prefix}_midpoint_shift_map.png',
                 f'Tauc-window midpoint shift ({transition.replace("_", " ")})','Shift from initial midpoint (eV)','coolwarm')
        save_map(np.where(accepted,1.0,0.0),out/f'{prefix}_accepted_fit_mask.png',
                 f'Accepted pixel fits ({transition.replace("_", " ")})','Accepted (1) / rejected (0)','gray',0,1)
        summary.append({'mode':mode,'quantity':q_label,'transition':transition,
                        'initial_fit_min_eV':start_range[0],'initial_fit_max_eV':start_range[1],
                        'maximum_midpoint_shift_eV':float(opt_cfg.get('maximum_midpoint_shift_eV',0.20)),
                        'minimum_r_squared':float(opt_cfg.get('minimum_r_squared',min_r2)),
                        'accepted_pixels':int(accepted.sum()),'film_pixels':int(film_mask.sum()),
                        'median_gap_eV':float(np.nanmedian(eg)) if np.isfinite(eg).any() else np.nan,
                        'median_optimized_midpoint_eV':float(np.nanmedian(map_result['midpoint_eV'])) if np.isfinite(map_result['midpoint_eV']).any() else np.nan})
    if candidate_rows:
        pd.DataFrame(candidate_rows).to_csv(out/'roi_tauc_midpoint_candidates.csv', index=False)
    if roi_fit_rows:
        pd.DataFrame(roi_fit_rows).to_csv(out/'roi_tauc_midpoint_refinement_summary.csv', index=False)
    if summary:
        pd.DataFrame(summary).to_csv(out/'bandgap_mapping_summary.csv', index=False)
    pd.DataFrame({'wavelength_nm': np.asarray(wavelengths_nm)[order],
                  'photon_energy_eV': energy,
                  'film_mean_input_quantity': mean_q}).to_csv(out/'bandgap_input_spectrum.csv', index=False)
    with (out/'MANUAL_FIT_INSTRUCTIONS.txt').open('w', encoding='utf-8') as f:
        f.write('ROI fitting keeps the initial interval width fixed and shifts only its midpoint.\n')
        f.write('The ROI midpoint search follows increasing R-squared even when extrapolated Eg is NaN or outside plausible bounds.\n')
        f.write('The interval width remains fixed and midpoint movement is limited by maximum_midpoint_shift_eV.\n')
        f.write('Physical Eg acceptance is evaluated after the R-squared search, not used to steer it.\n')
        f.write('Edge location, adjusted R2, Huber RMSE, residual trend and local bandgap stability are reported.\n')
        f.write('A fit with unverified or failed local stability must be inspected manually.\n')
        f.write('Inspect *_midpoint_refinement.png and roi_tauc_midpoint_refinement_summary.csv.\n')
        f.write('Every pixel is independently optimized with the same fixed-width midpoint search used for ROI spectra.\n')
        f.write('Each pixel follows increasing R-squared even if its current extrapolated Eg is NaN or outside plausible bounds.\n')
        f.write('Per-pixel optimized interval bounds, midpoint, shift, R2, RMSE and accepted-fit mask are saved.\n')
        f.write('Reflection results are pseudo-bandgap estimates, not true optical bandgaps.\n')
        f.write('Transmission alpha assumes corrected/negligible substrate and interface losses.\n')


def main(config_path):
    cfg=load_cfg(config_path); hdr=Path(cfg['input']['hdr_file'])
    if not hdr.exists(): raise FileNotFoundError(hdr)
    sample=cfg['output'].get('sample_name') or hdr.stem
    root=Path(cfg['output']['root_folder'])/sample; root.mkdir(parents=True,exist_ok=True)
    print(f'Loading {hdr}')
    envi=ENVIReader(str(hdr)).read(); raw=np.asarray(envi.data,dtype=np.float32); wl=np.asarray(envi.wavelengths,float)
    mode=cfg.get('optical_analysis',{}).get('mode','reflection').lower()
    if mode == 'reflection':
        sf=scale_factor(hdr,cfg); data=raw/sf
    elif mode == 'transmission':
        tscfg=cfg.get('optical_analysis',{}).get('transmission',{}).get('scale_factor',{})
        sf=float(tscfg.get('factor',1.0))
        if not np.isfinite(sf) or sf <= 0: raise ValueError('Transmission scale factor must be positive.')
        data=raw/sf
    else:
        raise ValueError("optical_analysis.mode must be 'reflection' or 'transmission'.")
    if cfg.get('rotation',{}).get('rotate_cube_180',False): data=np.rot90(data,2,axes=(0,1))
    fcfg=cfg['film_mask']; film=mask_circle(data.shape[:2],fcfg['center_pixel_xy'],fcfg['radius_pixels'])
    scfg=cfg['spectral']; band=(wl>=float(scfg['wavelength_min_nm']))&(wl<=float(scfg['wavelength_max_nm']))
    wl=wl[band]; data=data[:,:,band]
    if len(wl)<3: raise ValueError('Selected spectral range has fewer than three bands.')
    finite=np.all(np.isfinite(data),axis=2); valid=film&finite
    data=np.where(film[:,:,None],data,np.nan)
    print(f'Cube: {data.shape}; valid film pixels: {valid.sum():,}; scale factor: {sf:g}')

    # 01: overview, per-pixel spectral maximum and integrated reflectance
    vcfg=cfg.get('visualization',{})
    if vcfg.get('enabled',True):
        out=root/'01_visualization'; out.mkdir(exist_ok=True)
        safe_data=np.where(film[:,:,None],data,-np.inf)
        max_i=np.argmax(safe_data,axis=2); max_r=np.max(safe_data,axis=2)
        max_r[~film]=np.nan; max_wl=wl[max_i].astype(float); max_wl[~film]=np.nan
        mean_spec=np.nanmean(data[valid],axis=0)
        np.save(out/'maximum_reflectance_map.npy',max_r); np.save(out/'wavelength_at_maximum_reflectance_nm.npy',max_wl)
        np.save(out/'integrated_reflectance_map.npy',np.trapezoid(data,wl,axis=2))
        save_map(max_r,out/'maximum_reflectance_map.png','Maximum measured reflectance','Maximum reflectance','inferno')
        save_map(max_wl,out/'wavelength_at_maximum_reflectance.png','Wavelength at maximum reflectance','Wavelength (nm)','turbo')
        save_map(np.trapezoid(data,wl,axis=2),out/'integrated_reflectance_map.png','Integrated reflectance','Integrated reflectance × nm','magma')
        pd.DataFrame({'wavelength_nm':wl,'mean_reflectance':mean_spec}).to_csv(out/'mean_spectrum.csv',index=False)
        save_lines(wl,[mean_spec],['Film mean'],out/'mean_spectrum.png','Mean film reflectance')
        # RGB composite uses nearest measured bands and percentile stretching.
        rgbc=cfg.get('rgb_image',{})
        if rgbc.get('enabled',True):
            chans=[]
            vals=data[valid]
            for key in ['red','green','blue']:
                target=float(rgbc[f'{key}_wavelength_nm']); j=int(np.argmin(abs(wl-target)))
                plane=data[:,:,j]; lo,hi=np.nanpercentile(plane[valid],[rgbc.get('stretch_percentile_low',1),rgbc.get('stretch_percentile_high',99)])
                chans.append(np.clip((plane-lo)/(hi-lo),0,1) if hi>lo else np.zeros_like(plane))
            rgb=np.stack(chans,axis=-1); rgb[~film]=0
            plt.imsave(out/'sample_rgb.png',np.nan_to_num(rgb))

    # 02: ROI spectra, derivatives and peak fitting
    roi_cfg=cfg.get('roi_analysis',{}); peak_cfg=cfg.get('peak_analysis',{})
    roi_records=[]; roi_labels=[]; roi_spectra=[]
    if roi_cfg.get('enabled',True):
        pix_cfg=cfg.get('spatial_calibration',{}); pixel_mm=pix_cfg.get('pixel_size_mm')
        if pixel_mm is None:
            try:
                rawps=hdr_value(hdr,[r'^\s*pixel size\s*=\s*([0-9.eE+-]+)'])
                unit=pix_cfg.get('pixel_size_unit','m').lower(); pixel_mm=rawps*({'m':1000,'mm':1,'um':.001,'µm':.001}[unit])
            except Exception: pixel_mm=None
        if pixel_mm is None: print('ROI analysis skipped: pixel size unavailable.')
        else:
            out=root/'02_roi_spectra'; out.mkdir(exist_ok=True)
            origin=fcfg['center_pixel_xy']; cm=cfg.get('coordinate_mapping',{}); xs=int(cm.get('x_direction',1)); ys=int(cm.get('y_direction',1))
            angle=float(cfg.get('measurement_axis',{}).get('rotation_angle_deg',0)); size=roi_cfg.get('size_mm',[20,2])
            for i,p in enumerate(cfg.get('line_positions',[]),1):
                label=str(p.get('label',f'L{i:02d}'))
                # Position coordinates are in the existing composition-map frame; no extra 90-degree transform.
                spec,n=extract_roi(data,film,(float(p['x_mm']),float(p['y_mm'])),float(pixel_mm),origin,xs,ys,angle,float(size[0]),float(size[1]))
                roi_labels.append(label); roi_spectra.append(spec); roi_records.append({'position':label,'valid_pixels':n,'x_mm':p['x_mm'],'y_mm':p['y_mm']})
            if roi_spectra:
                arr=np.asarray(roi_spectra)
                cfg['_runtime_roi_labels'] = roi_labels
                cfg['_runtime_roi_spectra'] = [a.tolist() for a in arr]
                table={'wavelength_nm':wl}
                for j,l in enumerate(roi_labels): table[l]=arr[j]
                pd.DataFrame(table).to_csv(out/'roi_mean_spectra.csv',index=False)
                pd.DataFrame(roi_records).to_csv(out/'roi_metadata.csv',index=False)
                save_lines(wl,arr,roi_labels,out/'roi_mean_spectra.png','ROI mean reflectance')
                if cfg.get('derivative_analysis',{}).get('enabled',True):
                    d1=np.gradient(arr,wl,axis=1); d2=np.gradient(d1,wl,axis=1)
                    dt={'wavelength_nm':wl}
                    for j,l in enumerate(roi_labels): dt[l+'_dR_dlambda']=d1[j]; dt[l+'_d2R_dlambda2']=d2[j]
                    pd.DataFrame(dt).to_csv(out/'roi_derivatives.csv',index=False)
                    save_lines(wl,d1,roi_labels,out/'first_derivatives.png','First spectral derivatives','dR/dλ (nm⁻¹)')
                    save_lines(wl,d2,roi_labels,out/'second_derivatives.png','Second spectral derivatives','d²R/dλ² (nm⁻²)')
                    # Derivative maps at configured nearest wavelengths.
                    if cfg['derivative_analysis'].get('save_spatial_maps',True):
                        d1cube=np.gradient(data,wl,axis=2); d2cube=np.gradient(d1cube,wl,axis=2)
                        for target in cfg['derivative_analysis'].get('map_wavelengths_nm',[450,550,650,750]):
                            j=int(np.argmin(abs(wl-float(target)))); actual=wl[j]
                            save_map(d1cube[:,:,j],out/f'd1_map_{actual:.1f}nm.png',f'First derivative at {actual:.1f} nm','dR/dλ','RdBu_r')
                            save_map(d2cube[:,:,j],out/f'd2_map_{actual:.1f}nm.png',f'Second derivative at {actual:.1f} nm','d²R/dλ²','RdBu_r')
                if peak_cfg.get('enabled',True):
                    peakout=root/'03_peak_fitting'; peakout.mkdir(exist_ok=True); rows=[]
                    fig,ax=plt.subplots(figsize=(11,7))
                    for l,spec in zip(roi_labels,arr):
                        ax.plot(wl,spec,lw=1.1,label=l)
                        found,fit=peak_fit(wl,spec,peak_cfg,l); rows.extend(found)
                        if fit is not None: ax.plot(wl,fit,lw=1.0,ls='--')
                    ax.set(xlabel='Wavelength (nm)',ylabel='Reflectance',title='ROI spectra and multi-Gaussian peak fits'); ax.grid(alpha=.3); ax.legend(fontsize=8,ncol=2)
                    fig.tight_layout(); fig.savefig(peakout/'roi_spectra_peak_fits.png',dpi=300); plt.close(fig)
                    pd.DataFrame(rows).to_csv(peakout/'fitted_peaks.csv',index=False)
                    # A simple peak-count summary makes single/multiple-peak spectra easy to compare.
                    if rows:
                        counts=pd.DataFrame(rows).groupby('spectrum').size().rename('detected_peak_count').reset_index()
                        counts.to_csv(peakout/'peak_count_by_roi.csv',index=False)

    # 04: neighbour spectral similarity, once only
    sim=cfg.get('similarity_analysis',{})
    if sim.get('enabled',True):
        out=root/'04_similarity'; out.mkdir(exist_ok=True); connectivity=int(sim.get('connectivity',8))
        if connectivity not in (4,8): raise ValueError('similarity connectivity must be 4 or 8')
        shifts=[(-1,0),(1,0),(0,-1),(0,1)]
        if connectivity==8: shifts += [(-1,-1),(-1,1),(1,-1),(1,1)]
        corr_sum=np.zeros(data.shape[:2]); sam_sum=np.zeros_like(corr_sum); dist_sum=np.zeros_like(corr_sum); count=np.zeros_like(corr_sum)
        for dy,dx in shifts:
            a=data[max(0,dy):data.shape[0]+min(0,dy),max(0,dx):data.shape[1]+min(0,dx),:]
            b=data[max(0,-dy):data.shape[0]-max(0,dy),max(0,-dx):data.shape[1]-max(0,dx),:]
            ma=film[max(0,dy):film.shape[0]+min(0,dy),max(0,dx):film.shape[1]+min(0,dx)]
            mb=film[max(0,-dy):film.shape[0]-max(0,dy),max(0,-dx):film.shape[1]-max(0,dx)]
            good=ma&mb&np.all(np.isfinite(a),2)&np.all(np.isfinite(b),2)
            if not good.any(): continue
            av=a[good]; bv=b[good]; ac=av-av.mean(1,keepdims=True); bc=bv-bv.mean(1,keepdims=True)
            den=np.linalg.norm(ac,axis=1)*np.linalg.norm(bc,axis=1); corr=np.divide(np.sum(ac*bc,1),den,out=np.full(len(av),np.nan),where=den>0)
            na=np.linalg.norm(av,axis=1); nb=np.linalg.norm(bv,axis=1); cos=np.divide(np.sum(av*bv,1),na*nb,out=np.full(len(av),np.nan),where=(na*nb)>0); sam=np.degrees(np.arccos(np.clip(cos,-1,1)))
            dist=np.linalg.norm(av-bv,axis=1)
            ys0,xs0=np.where(good); corr_sum[ys0+max(0,dy),xs0+max(0,dx)]+=np.nan_to_num(corr); sam_sum[ys0+max(0,dy),xs0+max(0,dx)]+=np.nan_to_num(sam); dist_sum[ys0+max(0,dy),xs0+max(0,dx)]+=np.nan_to_num(dist); count[ys0+max(0,dy),xs0+max(0,dx)]+=1
        for name,total,label,cmap in [('correlation',corr_sum/count.clip(1), 'Mean Pearson correlation','coolwarm'),('spectral_angle_deg',sam_sum/count.clip(1),'Mean spectral angle (degrees)','viridis'),('euclidean_distance',dist_sum/count.clip(1),'Mean Euclidean distance','magma')]:
            total[count==0]=np.nan; np.save(out/f'{name}.npy',total); save_map(total,out/f'{name}.png',label,label,cmap)
        np.save(out/'valid_neighbour_count.npy',count)

    # 05: PCA on unstandardised calibrated reflectance
    pcfg=cfg.get('pca_analysis',{})
    if pcfg.get('enabled',True):
        out=root/'05_pca'; out.mkdir(exist_ok=True); X=data[valid].astype(np.float32)
        n=min(int(pcfg.get('n_components',5)),min(X.shape))
        model=PCA(n_components=n,svd_solver='full'); scores=model.fit_transform(X)
        pd.DataFrame({'component':np.arange(1,n+1),'explained_variance_ratio':model.explained_variance_ratio_,'cumulative_variance':np.cumsum(model.explained_variance_ratio_)}).to_csv(out/'explained_variance.csv',index=False)
        fig,ax=plt.subplots(figsize=(8,5)); ax.plot(np.arange(1,n+1),np.cumsum(model.explained_variance_ratio_)*100,'o-'); ax.set(xlabel='Number of components',ylabel='Cumulative explained variance (%)'); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(out/'explained_variance.png',dpi=300); plt.close(fig)
        for k in range(min(3,n)):
            m=np.full(data.shape[:2],np.nan); m[valid]=scores[:,k]; save_map(m,out/f'PC{k+1}_score_map.png',f'PCA score map PC{k+1}',f'PC{k+1} score','coolwarm')
        save_lines(wl,model.components_,[f'PC{i+1}' for i in range(n)],out/'pca_loadings.png','PCA loading spectra','Loading')
        pd.DataFrame(model.components_.T,columns=[f'PC{i+1}' for i in range(n)]).assign(wavelength_nm=wl).to_csv(out/'pca_loadings.csv',index=False)
        if n>=2:
            fig,ax=plt.subplots(figsize=(7,6)); take=min(len(scores),int(pcfg.get('scatter_max_points',30000))); ids=np.linspace(0,len(scores)-1,take,dtype=int); ax.scatter(scores[ids,0],scores[ids,1],s=2,alpha=.4); ax.set(xlabel='PC1 score',ylabel='PC2 score',title='PC1 vs PC2'); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out/'PC1_PC2_scatter.png',dpi=300); plt.close(fig)
        np.save(out/'pca_scores_valid_pixels.npy',scores); np.save(out/'valid_pixel_mask.npy',valid)

    # 06: MiniBatch K-means on raw reflectance; no arbitrary normalisation.
    ccfg=cfg.get('clustering_analysis',{})
    if ccfg.get('enabled',True):
        out=root/'06_clustering'; out.mkdir(exist_ok=True); X=data[valid].astype(np.float32)
        maxfit=int(ccfg.get('max_fit_pixels',50000)); rng=np.random.default_rng(int(ccfg.get('random_state',42)))
        if len(X)>maxfit: fitX=X[rng.choice(len(X),maxfit,replace=False)]
        else: fitX=X
        rows=[]
        for k in ccfg.get('cluster_counts',[2,3,4,5]):
            model=MiniBatchKMeans(n_clusters=int(k),random_state=int(ccfg.get('random_state',42)),batch_size=int(ccfg.get('batch_size',4096)),n_init=3)
            model.fit(fitX); lab=model.predict(X); full=np.full(data.shape[:2],-1,dtype=np.int16); full[valid]=lab
            np.save(out/f'kmeans_k{k}_labels.npy',full); save_map(np.where(full>=0,full,np.nan),out/f'kmeans_k{k}_map.png',f'MiniBatch K-means, k={k}','Cluster','tab10')
            spectra=[]
            for j in range(int(k)):
                spec=X[lab==j].mean(0) if np.any(lab==j) else np.full(len(wl),np.nan); spectra.append(spec)
                rows.append({'k':k,'cluster':j,'pixel_count':int(np.sum(lab==j)),'percentage':float(np.mean(lab==j)*100)})
            save_lines(wl,spectra,[f'Cluster {j}' for j in range(int(k))],out/f'kmeans_k{k}_mean_spectra.png',f'Cluster mean spectra, k={k}')
            if len(np.unique(lab))>1 and len(X)>2:
                sample_n=min(len(X),int(ccfg.get('evaluation_sample',5000))); ii=rng.choice(len(X),sample_n,replace=False)
                try: sil=silhouette_score(X[ii],lab[ii]); pd.DataFrame([{'k':k,'silhouette_sample':sil}]).to_csv(out/f'kmeans_k{k}_evaluation.csv',index=False)
                except Exception: pass
        pd.DataFrame(rows).to_csv(out/'cluster_populations.csv',index=False)

    # 07: reflectance pseudo-absorbance or transmission absorbance
    tcfg=cfg.get('pseudo_absorbance_analysis',{})
    if tcfg.get('enabled',True) and mode == 'reflection':
        out=root/'07_pseudo_absorbance'; out.mkdir(exist_ok=True)
        pseudo=np.full_like(data,np.nan,dtype=np.float32); positive=np.isfinite(data)&(data>0); pseudo[positive]=-np.log10(data[positive])
        integrated=np.trapezoid(pseudo,wl,axis=2); np.save(out/'integrated_pseudo_absorbance.npy',integrated)
        save_map(integrated,out/'integrated_pseudo_absorbance.png','Integrated pseudo-absorbance (−log10 R)','Integrated pseudo-absorbance × nm')
        mean=np.nanmean(pseudo[valid],axis=0); pd.DataFrame({'wavelength_nm':wl,'mean_pseudo_absorbance':mean}).to_csv(out/'mean_pseudo_absorbance.csv',index=False)
        save_lines(wl,[mean],['Film mean'],out/'mean_pseudo_absorbance.png','Mean pseudo-absorbance','−log10(R)')
    elif tcfg.get('enabled',True) and mode == 'transmission':
        out=root/'07_transmission_absorbance'; out.mkdir(exist_ok=True)
        absorb=np.full_like(data,np.nan,dtype=np.float32); ok=np.isfinite(data)&(data>0); absorb[ok]=-np.log10(data[ok])
        integrated=np.trapezoid(absorb,wl,axis=2); np.save(out/'integrated_absorbance.npy',integrated)
        save_map(integrated,out/'integrated_absorbance.png','Integrated transmission optical density','Integrated optical density × nm')
        mean=np.nanmean(absorb[valid],axis=0); pd.DataFrame({'wavelength_nm':wl,'mean_optical_density':mean}).to_csv(out/'mean_optical_density.csv',index=False)
        save_lines(wl,[mean],['Film mean'],out/'mean_optical_density.png','Mean transmission optical density','−log10(T)')

    # 08: bandgap diagnostics and maps. Maps are deliberately gated by manual fit ranges.
    thickness = cfg.get('bandgap_analysis',{}).get('transmission',{}).get('thickness_nm')
    run_bandgap_analysis(data, wl, film, root, cfg, mode, thickness)

    # Run manifest makes analysis settings traceable.
    cfg.pop('_runtime_roi_labels', None); cfg.pop('_runtime_roi_spectra', None)
    with (root/'analysis_config_used.yaml').open('w',encoding='utf-8') as f: yaml.safe_dump(cfg,f,sort_keys=False)
    print(f'Analysis complete. Results: {root.resolve()}')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Unified CuS-ZnS hyperspectral analysis')
    parser.add_argument('--config',type=Path,default=Path(__file__).resolve().with_name('config_cus_zn_master.yaml'))
    args=parser.parse_args(); main(args.config)
