#!/usr/bin/env python3
"""WT binaria dilatada 2 vóxeles para FastSurfer-LIT. Comprueba la rejilla."""
import sys
import numpy as np
import nibabel as nib
from scipy.ndimage import binary_dilation, generate_binary_structure

mask, t1, salida = sys.argv[1:4]
m, t = nib.load(mask), nib.load(t1)
if m.shape != t.shape or not np.allclose(m.affine, t.affine, atol=1e-3):
    sys.exit(f"máscara y T1 en rejillas distintas: {m.shape} vs {t.shape}")
d = binary_dilation(np.asanyarray(m.dataobj) > 0, generate_binary_structure(3, 1), iterations=2)
nib.save(nib.Nifti1Image(d.astype(np.uint8), m.affine), salida)
