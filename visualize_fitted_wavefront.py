#!/usr/bin/env python3
"""Visualize the fitted Zernike wavefront from the PSF-fit output.

Run this from the fit output directory, or pass that directory / file:
    python visualize_fitted_wavefront.py path/to/zernike_psf_fit_results...

Reads fit_results.json (preferred) or fit_coefficients.csv. Produces
fitted_wavefront.png and fitted_wavefront_3d.png in the output directory.
Coefficients are interpreted as RMS waves at the fit wavelength, using the
same RMS-normalized Zernike definitions as the fitting script.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

WAVELENGTH_NM_DEFAULT = 540.0
N = 501

# Keep exactly consistent with the fitting script's Zernike definitions.
def zernike_modes(rho: np.ndarray, theta: np.ndarray) -> dict[str, np.ndarray]:
    r2 = rho * rho
    r3 = r2 * rho
    r4 = r2 * r2
    r6 = r4 * r2
    c1, s1 = np.cos(theta), np.sin(theta)
    c2, s2 = np.cos(2 * theta), np.sin(2 * theta)
    c3, s3 = np.cos(3 * theta), np.sin(3 * theta)
    c4, s4 = np.cos(4 * theta), np.sin(4 * theta)
    return {
        "tilt_x": 2 * rho * c1,
        "tilt_y": 2 * rho * s1,
        "defocus_Z20": np.sqrt(3) * (2 * r2 - 1),
        "astigmatism_0_90": np.sqrt(6) * r2 * c2,
        "astigmatism_45": np.sqrt(6) * r2 * s2,
        "coma_x": np.sqrt(8) * (3 * r3 - 2 * rho) * c1,
        "coma_y": np.sqrt(8) * (3 * r3 - 2 * rho) * s1,
        "trefoil_x": np.sqrt(8) * r3 * c3,
        "trefoil_y": np.sqrt(8) * r3 * s3,
        "spherical_Z40": np.sqrt(5) * (6 * r4 - 6 * r2 + 1),
        "secondary_astig_0_90": np.sqrt(10) * (4 * r4 - 3 * r2) * c2,
        "secondary_astig_45": np.sqrt(10) * (4 * r4 - 3 * r2) * s2,
        "quadrafoil_x": np.sqrt(10) * r4 * c4,
        "quadrafoil_y": np.sqrt(10) * r4 * s4,
        "secondary_spherical_Z60": np.sqrt(7) * (20 * r6 - 30 * r4 + 12 * r2 - 1),
    }

def read_coefficients(folder: Path) -> tuple[dict[str, float], float, float]:
    json_path = folder if folder.is_file() and folder.name.lower().endswith('.json') else folder / 'fit_results.json'
    csv_path = folder if folder.is_file() and folder.name.lower().endswith('.csv') else folder / 'fit_coefficients.csv'
    wavelength_nm = WAVELENGTH_NM_DEFAULT
    pupil_mm = float('nan')
    coeffs: dict[str, float] = {}
    if json_path.exists():
        data = json.loads(json_path.read_text(encoding='utf-8'))
        wavelength_nm = float(data.get('wavelength_nm', wavelength_nm))
        pupil_mm = float(data.get('pupil_diameter_fixed_mm', data.get('pupil_diameter_mm', pupil_mm)))
        coeffs = data.get('all_mode_coefficients_rms_waves') or data.get('coefficients_rms_waves') or {}
        coeffs = {str(k): float(v) for k, v in coeffs.items() if k in zernike_modes(np.array([0.]), np.array([0.]))}
    elif csv_path.exists():
        with csv_path.open(newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                name = row.get('parameter', '')
                if name in zernike_modes(np.array([0.]), np.array([0.])):
                    try:
                        coeffs[name] = float(row['value'])
                    except (ValueError, KeyError):
                        pass
    else:
        raise FileNotFoundError(f"Could not find fit_results.json or fit_coefficients.csv in {folder}")
    if not coeffs:
        raise ValueError('No recognized Zernike coefficients found in fit output.')
    return coeffs, wavelength_nm, pupil_mm

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', nargs='?', default='.', help='fit output directory, fit_results.json, or fit_coefficients.csv')
    parser.add_argument('--wavelength-nm', type=float, default=None, help='override wavelength (default 540 nm)')
    parser.add_argument('--include-tilt', action='store_true', help='include fitted tilt terms; by default tilt is removed for aberration-only view')
    args = parser.parse_args()
    path = Path(args.path).expanduser().resolve()
    folder = path.parent if path.is_file() else path
    coeffs, wavelength_nm, pupil_mm = read_coefficients(path)
    if args.wavelength_nm is not None:
        wavelength_nm = args.wavelength_nm
    if not args.include_tilt:
        coeffs.pop('tilt_x', None)
        coeffs.pop('tilt_y', None)

    coords = np.linspace(-1, 1, N)
    X, Y = np.meshgrid(coords, coords)
    rho = np.sqrt(X**2 + Y**2)
    theta = np.arctan2(Y, X)
    mask = rho <= 1
    modes = zernike_modes(rho, theta)
    wavefront = np.zeros_like(rho, dtype=float)
    for name, value in coeffs.items():
        wavefront += value * modes[name]
    # Remove piston / arbitrary constant reference over the circular pupil.
    wavefront[mask] -= np.mean(wavefront[mask])
    wavefront[~mask] = np.nan
    wavefront_nm = wavefront * wavelength_nm
    valid = wavefront[mask]
    rms_waves = float(np.std(valid))
    pv_waves = float(np.max(valid) - np.min(valid))
    coeff_lines = '\n'.join(f'{k}: {v:+.4f} waves RMS' for k, v in coeffs.items())
    title_suffix = f"\nRMS={rms_waves:.3f} waves ({rms_waves*wavelength_nm:.1f} nm), PV={pv_waves:.3f} waves ({pv_waves*wavelength_nm:.1f} nm)"
    fig, ax = plt.subplots(figsize=(8.5, 7.2), constrained_layout=True)
    im = ax.imshow(wavefront, extent=(-1, 1, -1, 1), origin='lower', cmap='RdBu_r', interpolation='nearest')
    ax.set_xlabel('Normalized pupil x (radius = 1)')
    ax.set_ylabel('Normalized pupil y (radius = 1)')
    ax.set_title('Fitted pupil wavefront — waves' + title_suffix)
    ax.set_aspect('equal')
    cb = fig.colorbar(im, ax=ax, shrink=0.86)
    cb.set_label('Optical path difference (waves)')
    if coeff_lines:
        ax.text(1.03, 0.98, coeff_lines, transform=ax.transAxes, va='top', ha='left', fontsize=8,
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.9))
    out1 = folder / 'fitted_wavefront.png'
    fig.savefig(out1, dpi=180)
    plt.close(fig)

    fig = plt.figure(figsize=(9, 7), constrained_layout=True)
    ax = fig.add_subplot(111, projection='3d')
    stride = 5
    ax.plot_surface(X[::stride, ::stride], Y[::stride, ::stride], wavefront_nm[::stride, ::stride],
                    cmap='RdBu_r', linewidth=0, antialiased=True)
    ax.set_xlabel('Normalized pupil x')
    ax.set_ylabel('Normalized pupil y')
    ax.set_zlabel('Optical path difference (nm)')
    ax.set_title(f'Fitted pupil wavefront — 3D surface ({wavelength_nm:g} nm wavelength)')
    ax.set_box_aspect((1, 1, 0.55))
    out2 = folder / 'fitted_wavefront_3d.png'
    fig.savefig(out2, dpi=180)
    plt.close(fig)
    print('Zernike coefficients used (RMS waves):')
    for name, value in coeffs.items():
        print(f'  {name:28s} {value:+.6f}')
    print(f'Wavefront RMS: {rms_waves:.6f} waves = {rms_waves*wavelength_nm:.3f} nm')
    print(f'Wavefront PV:  {pv_waves:.6f} waves = {pv_waves*wavelength_nm:.3f} nm')
    if np.isfinite(pupil_mm):
        print(f'Pupil diameter from fit results: {pupil_mm:g} mm')
    print(f'Saved: {out1}')
    print(f'Saved: {out2}')

if __name__ == '__main__':
    main()
