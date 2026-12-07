# -*- coding: utf-8 -*-
"""
Created on Sun Sep 20 23:03:29 2026

@author: lab
"""

How to use it with your real telescope data
The important input is:

measured_psfs

with shape

(number_of_PSFS, N, N)

For example, if you have 9 measurements:

measured_psfs.shape

should be

(9, 512, 512)

and you would specify the corresponding longitudinal offsets:

defocus_positions = np.array([
    -0.020,
    -0.015,
    -0.010,
    -0.005,
     0.000,
     0.005,
     0.010,
     0.015,
     0.020
])

where the values are in meters.

Then change:

USE_SYNTHETIC_DATA = False

and load your data:

measured_psfs = np.load("telescope_psfs.npy")

One important correction for a real telescope
I would not use the propagation model in the example unchanged for your final reconstruction.

For a telescope, the physically correct relationship between the pupil and a defocused detector plane depends on the telescope's focal length, detector sampling, pupil sampling, and the exact location of the detector relative to focus. In particular, my example's combination of

pupil_to_focus()

followed by Fresnel propagation in the focal plane is mainly intended to demonstrate the iterative algorithm.

For a real system, I would formulate the forward model in physical pupil coordinates and detector coordinates, including the telescope's quadratic phase/defocus term. That will make the retrieved phase quantitatively meaningful in nm RMS, rather than merely producing a visually plausible phase map.

Also, if your measurements are in-focus + intra-focal + extra-focal PSFs, we can make this considerably more robust. We can use the known defocus to generate the propagation operators and perform a genuine multi-plane ptychographic/Wirtinger-style reconstruction.

If you give me these six numbers:

telescope aperture diameter

central obstruction diameter

focal length

wavelength

camera pixel size

distance of each PSF from best focus

I can adapt the code to your actual telescope geometry and make the reconstructed phase directly correspond to wavefront error over the collimated telescope pupil.



