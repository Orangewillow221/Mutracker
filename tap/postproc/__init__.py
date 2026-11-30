"""推理后处理：轨迹平滑。

``smooth.py`` / ``spatial_smooth.py`` 与 topology_smooth_export 逐字节一致
（算法不做任何改动）；``run_match.py`` 只把 run.py 的 I/O 换成我们的
``id_XX/frameB_*_pred.txt`` 目录结构。
"""
