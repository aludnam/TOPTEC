# -*- coding: utf-8 -*-
"""
Created on Mon Nov  9 09:54:57 2026

@author: lab
"""

import sys
import numpy as np
from pathlib import Path


sys.path.append(r"C:\Users\lab\Documents\Ondrej\python")

from psf_fit_refined_centering_gaussian_blur_alignment_refined_calculateCR_corrected import plot_fit_and_crlb_correlations, get_fit_parameter_names


DATA_ROOT = Path(r"C:\Users\lab\Documents\Ondrej\python")
# MANIP = "zernike_psf_fit_results_reversed_defocus_phase_refined_centering_gaussian_blurL1509_CurvedToPinhole-LensTilt5deg_CRLB_corrected"
MANIP = "zernike_psf_fit_results_reversed_defocus_phase_refined_centering_gaussian_blurL1509_CurvedToPinhole_CRLB_corrected"
data = DATA_ROOT.joinpath(MANIP)

param_names = get_fit_parameter_names()
fit_correlation = np.load(data.joinpath("fit_correlation_matrix.npy"))
crlb_correlation = np.load(data.joinpath("crlb_correlation_matrix.npy"))



fit_selected, crlb_selected, selected_names = plot_fit_and_crlb_correlations(
    fit_correlation=fit_correlation,
    crlb_correlation=crlb_correlation,
    fit_parameter_names=param_names,
    crlb_parameter_names=param_names, 
    save_path = data.joinpath("fit_and_crlb_zernike_correlations.png"),
)