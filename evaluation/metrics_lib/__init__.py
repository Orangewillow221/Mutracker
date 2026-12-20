"""mutracker evaluation metric library (self-contained).

Modules keep the legacy flat file names (eval_protocol / eval_rmse_hota_n_sweep /
eval_global100_headtail / eval_per_kp_hota_oks); the generic flow only calls their metric
functions, and the DLC/SLEAP-specific entry points in the original main() are never imported
or executed.
"""
