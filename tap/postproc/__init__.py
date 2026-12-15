"""Post-inference processing: trajectory smoothing.

``smooth.py`` / ``spatial_smooth.py`` are byte-for-byte identical to topology_smooth_export
(no algorithmic changes); ``run_match.py`` only replaces run.py's I/O with our
``id_XX/frameB_*_pred.txt`` directory structure.
"""
