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

def main(config_path):
    cfg=load_cfg(config_path); hdr=Path(cfg['input']['hdr_file'])
    if not hdr.exists(): raise FileNotFoundError(hdr)
    sample=cfg['output'].get('sample_name') or hdr.stem
    root=Path(cfg['output']['root_folder'])/sample; root.mkdir(parents=True,exist_ok=True)
    print(f'Loading {hdr}')
    envi=ENVIReader(str(hdr)).read(); raw=np.asarray(envi.data,dtype=np.float32); wl=np.asarray(envi.wavelengths,float)
    mode=cfg.get('optical_analysis',{}).get('mode','reflection').lower()
    if mode!='reflection': raise ValueError('This master script currently expects reflection data.')
    sf=scale_factor(hdr,cfg); data=raw/sf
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
                arr=np.asarray(roi_spectra); table={'wavelength_nm':wl}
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

    # 07: pseudo-absorbance (reflectance only, not true absorbance)
    tcfg=cfg.get('pseudo_absorbance_analysis',{})
    if tcfg.get('enabled',True):
        out=root/'07_pseudo_absorbance'; out.mkdir(exist_ok=True)
        pseudo=np.full_like(data,np.nan,dtype=np.float32); positive=np.isfinite(data)&(data>0); pseudo[positive]=-np.log10(data[positive])
        integrated=np.trapezoid(pseudo,wl,axis=2); np.save(out/'integrated_pseudo_absorbance.npy',integrated)
        save_map(integrated,out/'integrated_pseudo_absorbance.png','Integrated pseudo-absorbance (−log10 R)','Integrated pseudo-absorbance × nm')
        mean=np.nanmean(pseudo[valid],axis=0); pd.DataFrame({'wavelength_nm':wl,'mean_pseudo_absorbance':mean}).to_csv(out/'mean_pseudo_absorbance.csv',index=False)
        save_lines(wl,[mean],['Film mean'],out/'mean_pseudo_absorbance.png','Mean pseudo-absorbance','−log10(R)')

    # Run manifest makes analysis settings traceable.
    with (root/'analysis_config_used.yaml').open('w',encoding='utf-8') as f: yaml.safe_dump(cfg,f,sort_keys=False)
    print(f'Analysis complete. Results: {root.resolve()}')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Unified CuS-ZnS hyperspectral analysis')
    parser.add_argument('--config',type=Path,default=Path('config_cus_zn_master.yaml'))
    args=parser.parse_args(); main(args.config)
