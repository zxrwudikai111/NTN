import os
import glob
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from tqdm import tqdm  # 进度条显示，建议 pip install tqdm




# 引入项目依赖
import config
import tle_utils
from skyfield.api import load, wgs84
from datetime import timezone

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

# 1. 指定一个本机真实存在的中文字体文件路径
font_path = r"C:/Windows/Fonts/simsun.ttc"  # 这里换成你自己机器上的，比如 msyh.ttc / simhei.ttf / simsun.ttc

# 2. 把这个字体加入 matplotlib 的字体管理器
fm.fontManager.addfont(font_path)

# 3. 用这个字体的“名字”作为全局字体
prop = fm.FontProperties(fname=font_path)
matplotlib.rcParams["font.family"] = prop.get_name()
matplotlib.rcParams["font.sans-serif"] = [prop.get_name()]

# 4. 防止负号显示成方块
matplotlib.rcParams["axes.unicode_minus"] = False

# ==========================================
# 1. 配置区
# ==========================================
TLE_FOLDER = 'starlink_clean_tle'   # 存放历史星历的文件夹
RESULT_FOLDER = 'analysis_aoe_results' # 结果输出路径
EVAL_DURATION_S = 10.0              # 每次评估推演的时长 (如 10s)
EVAL_STEP_S = 1.0                   # 评估步长

# 确保输出目录存在
os.makedirs(RESULT_FOLDER, exist_ok=True)

# ==========================================
# 2. 辅助函数
# ==========================================

def parse_orekit_date_str(date_str):
    """
    解析 Orekit 的 toString() 时间格式
    例如: "2024-12-31T14:00:01.000" -> datetime对象
    """
    # 去掉可能存在的末尾 Z 或其他字符，简单解析 ISO 格式
    clean_str = date_str.replace('Z', '')
    # 截取到毫秒 (有些字符串可能过长)
    if '.' in clean_str:
        main_part, micro = clean_str.split('.')
        clean_str = f"{main_part}.{micro[:6]}" # Python只支持到微秒
    return datetime.fromisoformat(clean_str).replace(tzinfo=timezone.utc)

def calculate_doppler_batch(r_vecs, v_vecs, freq_hz):
    """
    批量计算多普勒频移
    :param r_vecs: 相对位置向量 (N, 3) [km]
    :param v_vecs: 相对速度向量 (N, 3) [km/s]
    :return: doppler shift (N,) [Hz]
    """
    # 计算距离
    dists = np.linalg.norm(r_vecs, axis=1)
    # 避免除以0
    dists[dists == 0] = 1e-9
    
    # 径向速度 (Range Rate) = (r . v) / |r|
    # 使用 einsum 进行批量点积
    range_rates = np.einsum('ij,ij->i', r_vecs, v_vecs) / dists # km/s
    
    # Doppler: f_d = - (v_r / c) * f_c
    c_kms = 2.99792458e5
    return -(range_rates / c_kms) * freq_hz

# ==========================================
# 3. 核心分析逻辑
# ==========================================

def run_analysis():
    ts = load.timescale()
    
    # --- A. 加载真值数据 (Ground Truth) ---
    truth_path = config.TRUTH_DATA_CACHE
    if not os.path.exists(truth_path):
        print(f"[Error] 真值缓存未找到: {truth_path}")
        print("请先运行 main.py (设置长 SIM_DURATION) 以生成真值数据。")
        return

    print(f"正在加载真值数据: {truth_path} ...")
    with open(truth_path, 'rb') as f:
        truth_db = pickle.load(f)
    
    # 获取真值的时间基准 (T0)
    first_key = list(truth_db.keys())[0]
    t0_str = truth_db[first_key]['t0_str']
    
    # 将真值 T0 转换为 Skyfield Time 对象
    try:
        dt_obj = parse_orekit_date_str(t0_str)
        t0_truth = ts.from_datetime(dt_obj)
        print(f"真值 T0 基准: {t0_truth.utc_strftime('%Y-%m-%d %H:%M:%S')} UTC")
    except Exception as e:
        print(f"[Error] 无法解析真值时间字符串 '{t0_str}': {e}")
        return

    # 获取真值覆盖的时长范围
    truth_timestamps = truth_db[first_key]['timestamps']
    max_truth_time = truth_timestamps[-1]
    
    # 准备评估用的时间网格 (相对于 Truth T0 的秒数)
    # 我们只取前 EVAL_DURATION_S 秒进行密集比对
    eval_grid = np.arange(0, min(EVAL_DURATION_S, max_truth_time), EVAL_STEP_S)
    
    # 预计算评估时刻的 Absolute Time (Skyfield)
    eval_times_skyfield = t0_truth + (eval_grid / 86400.0)
    
    # 预计算地面站位置 (GCRS) 用于多普勒计算
    gs = wgs84.latlon(config.GS_LAT, config.GS_LON, config.GS_ALT)
    gs_gcrs = gs.at(eval_times_skyfield)
    gs_pos = gs_gcrs.position.km.T # (N, 3)
    gs_vel = gs_gcrs.velocity.km_per_s.T # (N, 3)

    # --- B. 遍历 TLE 文件 ---
    tle_files = glob.glob(os.path.join(TLE_FOLDER, "starlink_*.txt"))
    print(f"扫描到 {len(tle_files)} 个星历文件，开始分析...")
    
    all_errors = [] # 存储 [AoE, PosErr, DopErr, SatCount]

    for file_path in tqdm(tle_files, desc="Analyzing"):
        # 1. 计算该文件的代表时间 (Estimation T0)
        t0_est, _, n_sats, sats_est = tle_utils.analyze_tle_epochs(file_path, ts, shell1_only=True)
        
        if n_sats == 0: continue
        
        # 2. 计算 AoE (Age of Ephemeris)
        # AoE = 真值时间 - 星历时间
        # 如果 AoE > 0，说明星历是过去的 (正常情况)
        # 如果 AoE < 0，说明星历比真值还新 (未来星历)，这种我们跳过或单独标记
        aoe_hours = (t0_truth.tt - t0_est.tt) * 24.0
        
        # 只统计 AoE > -1h 的数据 (允许微小的时间偏差)
        if aoe_hours < -1.0: 
            continue 

        file_pos_errors = []
        file_dop_errors = []
        valid_sat_count = 0

        # 3. 遍历文件中的每一颗卫星
        for sat in sats_est:
            sat_id = f"SAT_{sat.model.satnum}"
            
            # 检查真值库里是否有这颗星
            if sat_id not in truth_db:
                continue
            
            # A. 获取真值 (HPOP)
            # 直接读取 eval_grid 对应的数据点 (假设 EVAL_DURATION 很短，且从 T0 开始)
            # 注意：truth_db['positions'] 是 (M, 3)，eval_grid 对应前 N 个点
            n_points = len(eval_grid)
            true_pos = truth_db[sat_id]['positions'][:n_points] # (N, 3)
            true_vel = truth_db[sat_id]['velocities'][:n_points] # (N, 3)
            
            # B. 获取估值 (SGP4 Propagate)
            # 将 SGP4 传播到真值所在的时间点 (t0_truth + eval_grid)
            geo = sat.at(eval_times_skyfield)
            est_pos = geo.position.km.T # (N, 3)
            est_vel = geo.velocity.km_per_s.T # (N, 3)
            
            # C. 计算误差
            # 位置误差: || P_est - P_true ||
            diff_pos = est_pos - true_pos
            pos_err = np.linalg.norm(diff_pos, axis=1) # (N,)
            
            # 多普勒误差
            # 相对地面站
            rel_pos_true = true_pos - gs_pos
            rel_vel_true = true_vel - gs_vel
            rel_pos_est = est_pos - gs_pos
            rel_vel_est = est_vel - gs_vel
            
            dop_true = calculate_doppler_batch(rel_pos_true, rel_vel_true, config.FREQ_HZ)
            dop_est = calculate_doppler_batch(rel_pos_est, rel_vel_est, config.FREQ_HZ)
            
            dop_err = np.abs(dop_est - dop_true) # (N,)
            
            # 聚合该卫星在 10s 内的平均误差
            file_pos_errors.append(np.mean(pos_err))
            file_dop_errors.append(np.mean(dop_err))
            valid_sat_count += 1

        # 4. 汇总该文件 (该 AoE 时刻) 的统计数据
        if valid_sat_count > 0:
            # 这一刻所有卫星的平均误差
            mean_pos = np.mean(file_pos_errors)
            p90_pos = np.percentile(file_pos_errors, 90)
            
            mean_dop = np.mean(file_dop_errors)
            p90_dop = np.percentile(file_dop_errors, 90)
            
            all_errors.append({
                'AoE_hours': aoe_hours,
                'SatCount': valid_sat_count,
                'PosErr_Mean_km': mean_pos,
                'PosErr_P90_km': p90_pos,
                'DopErr_Mean_Hz': mean_dop,
                'DopErr_P90_Hz': p90_dop
            })

    # --- C. 结果输出与绘图 ---
    if not all_errors:
        print("未生成任何数据。请检查 TLE 时间是否在真值覆盖范围内。")
        return

    df = pd.DataFrame(all_errors)
    # 按 AoE 排序
    df = df.sort_values('AoE_hours')
    
    # 过滤掉异常大的 AoE (如果文件夹里有几年前的数据)
    df = df[df['AoE_hours'] < 2160] # 只看 90 天内

    print("\n分析完成，结果摘要:")
    print(df[['AoE_hours', 'SatCount', 'PosErr_Mean_km', 'DopErr_Mean_Hz']].head())
    
    # 保存 CSV
    csv_path = os.path.join(RESULT_FOLDER, 'aoe_analysis_data.csv')
    df.to_csv(csv_path, index=False)
    print(f"数据已保存: {csv_path}")

    # 绘图
    plot_results(df)

def plot_results(df):
    # plt.style.use('seaborn-v0_8-whitegrid') # 使用整洁的样式
    
    # 图1: 位置误差
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(df['AoE_hours'], df['PosErr_Mean_km'], 'b-o', label='平均误差', linewidth=2, markersize=4)
    ax1.plot(df['AoE_hours'], df['PosErr_P90_km'], 'b--', label='P90 误差', alpha=0.6)
    
    ax1.set_xlabel('星历时龄 (hours)', fontsize=12)
    ax1.set_ylabel('位置误差 (km)', color='blue', fontsize=12)
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1.set_title('SGP4 位置误差与星历时龄', fontsize=14)
    ax1.legend(loc='upper left')
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    # 保存图1
    plt.savefig(os.path.join(RESULT_FOLDER, '位置误差曲线.png'), dpi=300)
    
    # 图2: 多普勒误差
    fig, ax2 = plt.subplots(figsize=(10, 6))
    ax2.plot(df['AoE_hours'], df['DopErr_Mean_Hz'], 'r-s', label='平均误差', linewidth=2, markersize=4)
    ax2.plot(df['AoE_hours'], df['DopErr_P90_Hz'], 'r--', label='P90 误差', alpha=0.6)
    
    ax2.set_xlabel('星历时龄 (hours)', fontsize=12)
    ax2.set_ylabel('多普勒误差 (Hz)', color='red', fontsize=12)
    ax2.tick_params(axis='y', labelcolor='red')
    ax2.set_title(f'SGP4 多普勒频移误差与星历时龄 ({config.FREQ_GHZ} GHz)', fontsize=14)
    ax2.legend(loc='upper left')
    ax2.grid(True, linestyle=':', alpha=0.6)
    
    # 保存图2
    plt.savefig(os.path.join(RESULT_FOLDER, '多普勒频移误差曲线.png'), dpi=300)
    print("图表已保存。")

if __name__ == "__main__":
    run_analysis()