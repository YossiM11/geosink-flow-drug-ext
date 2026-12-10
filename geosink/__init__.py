"""Trimmed copy of the Krishnaswamy lab GeoSinkhorn Flow code.

Source: reference/geosink-drug-ot/src (YossiM11/geosink-drug-ot, commit a694614).
Every file states at the top what was changed from the lab original, and every
changed line is marked "MODIFIED (drug-ext)". New file (not in the lab code).

NOTE: the lab's requirements.txt installs an unrelated PyPI package also named
`geosink` (used only by src/wasserstein.py, which is not copied here). Do not
install it in this project's environment, or it will be confused with this folder.
"""
