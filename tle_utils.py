# tle_utils.py
import numpy as np
from skyfield.api import load

def analyze_tle_epochs(tle_path, ts, shell1_only=True):
    """
    分析 TLE 文件，返回代表 Epoch 和离散度。
    
    Returns:
    --------
    mean_epoch (Time): 代表 Epoch
    spread_h (float): 最大离散度 (小时)
    n_sats (int): 统计的卫星数
    sats (list): 加载的卫星对象列表
    """
    try:
        sats = load.tle_file(tle_path, ts=ts)
    except FileNotFoundError:
        print(f"[Error] TLE file not found: {tle_path}")
        return None, 0, 0, []

    selected_sats = []
    epochs_tt = []

    for sat in sats:
        # 筛选 Starlink 壳层 1 (53度, ~550km)
        # Mean Motion ~ 15.06 rev/day
        if shell1_only:
            inc_deg = np.degrees(sat.model.inclo)
            mm = sat.model.no_kozai * 60 * 24 / (2 * np.pi)
            if not (52.0 <= inc_deg <= 54.0 and 14.8 <= mm <= 15.3):
                continue
        
        selected_sats.append(sat)
        epochs_tt.append(sat.epoch.tt)

    if not epochs_tt:
        print(f"[Warning] No valid satellites found in {tle_path}")
        return None, 0, 0, []

    epochs_tt = np.array(epochs_tt)
    mean_tt = np.mean(epochs_tt)
    
    # 计算离散度 (Max deviation from mean)
    spread_h = np.max(np.abs(epochs_tt - mean_tt)) * 24.0
    
    # 构造 Time 对象
    mean_epoch = ts.tt_jd(mean_tt)
    
    return mean_epoch, spread_h, len(selected_sats), selected_sats