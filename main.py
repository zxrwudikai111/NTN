# main.py
"""
系统级仿真主程序 (v8.2 - Folder Scan Fixed)
功能：
1. 管理双星历 (Truth vs User)
2. 生成或加载 HPOP 真值数据
3. 执行 Monte Carlo 仿真 (支持 Baseline, TM-Only, TM+OC)
4. 统计并输出结果 (支持 AoE 扫描统计)
"""
import numpy as np
import pandas as pd
import random
import os
import pickle
import time
import glob  # <--- 必须导入
from skyfield.api import load, wgs84
import config
from models import ChannelModel
from entities import UE_Terminal, NetworkController
from orekit_propagator import OrekitPropagator
import tle_utils 

# ==========================================
# 1. 辅助函数
# ==========================================

def ensure_two_tles_exist(truth_file, user_file):
    """ 
    确保真值和用户 TLE 文件存在 
    (修改：接受参数，不再硬编码读取 config)
    """
    files = [truth_file, user_file]
    missing = False
    for fname in files:
        if not os.path.exists(fname):
            print(f"[Warning] TLE 文件缺失: {fname}")
            missing = True
    return not missing

def get_or_generate_hpop_data(duration_s, t0_sim, truth_tle_path):
    """ 
    管理 HPOP 真值缓存 
    (修改：增加 truth_tle_path 参数以区分不同真值源)
    """
    # 为了区分不同真值TLE的缓存，将文件名加入缓存路径
    cache_path = config.TRUTH_DATA_CACHE
    
    # 确保目录存在
    os.makedirs("truth_data", exist_ok=True)

    # 1. 检查缓存是否存在
    if os.path.exists(cache_path):
        print(f"--> [HPOP] 加载真值缓存: {cache_path}")
        try:
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            print(f"    [Warning] 缓存读取失败 ({e})，将重新计算。")
    
    if not config.ENABLE_HPOP_ERROR:
        return {}

    print(f"--> [HPOP] 缓存未找到，启动 Orekit 计算 (基准: {truth_tle_path})...")
    try:
        # 初始化传播器 (传入当前的真值文件路径)
        prop = OrekitPropagator(truth_tle_path)
        
        # 将 Skyfield Time 转换为 Orekit AbsoluteDate
        from org.orekit.time import AbsoluteDate, TimeScalesFactory
        y, m, d, h, mn, s = t0_sim.utc
        utc_scale = TimeScalesFactory.getUTC()
        t0_abs = AbsoluteDate(int(y), int(m), int(d), int(h), int(mn), float(s), utc_scale)
        
        print(f"    时间对齐: Skyfield {t0_sim.utc_strftime('%H:%M:%S')} -> Orekit {t0_abs}")

        # 生成数据
        truth_db = prop.generate_ground_truth_data(
            duration_s=duration_s + 10, 
            step_s=1.0, 
            t0_absolute_date=t0_abs,
            max_sats= 5000
        )
        
        if truth_db:
            with open(cache_path, 'wb') as f:
                pickle.dump(truth_db, f)
            print(f"    HPOP 计算完成，已缓存 {len(truth_db)} 颗卫星数据。")
            return truth_db
        else:
            return {}
    except Exception as e:
        print(f"    [Error] HPOP 生成失败: {e}")
        return {}

# ==========================================
# 2. 单次仿真逻辑 (保持不变)
# ==========================================

def run_simulation_once(run_id, t0_sim, sats_user, truth_db):
    """ 执行一次完整的 Monte Carlo 仿真 """
    ts = load.timescale()
    ch = ChannelModel()
    net = NetworkController()
    
    ues = []
    
    # 随机位置生成器 (上海附近)
    def random_loc():
        return wgs84.latlon(config.GS_LAT + np.random.normal(0, 0.05), 
                            config.GS_LON + np.random.normal(0, 0.05))

    # --- 初始化各类 UE ---
    # 1. Blind Mode
    for i in range(config.NUM_UE_BLIND):
        ues.append(UE_Terminal(
            uid=i, mode='blind', loc=random_loc(), start_delay=random.uniform(0, 5.0), 
            ts=ts, t0_sim=t0_sim, user_sats=sats_user
        ))
    # 2. Ephemeris Mode
    for i in range(config.NUM_UE_EPHEM):
        ues.append(UE_Terminal(
            uid=100+i, mode='ephemeris', loc=random_loc(), start_delay=random.uniform(0, 2.0), 
            ts=ts, t0_sim=t0_sim, user_sats=sats_user
        ))
    # 3. TM-Only Mode
    for i in range(config.NUM_UE_TM_ONLY):
        ues.append(UE_Terminal(
            uid=200+i, mode='corrected', loc=random_loc(), start_delay=random.uniform(0, 2.0), 
            ts=ts, t0_sim=t0_sim, user_sats=sats_user
        ))
    # 4. TM + OC Mode
    for i in range(config.NUM_UE_TM_OC):
        ues.append(UE_Terminal(
            uid=300+i, mode='tm_oc', loc=random_loc(), start_delay=random.uniform(0, 2.0), 
            ts=ts, t0_sim=t0_sim, user_sats=sats_user
        ))
    
    # --- 时间步进循环 ---
    for t in np.arange(0, config.SIM_DURATION, config.TIME_STEP):
        net.reset()
        active_ues = [ue for ue in ues if not ue.is_finished]
        if not active_ues: break 
            
        for ue in active_ues:
            ue.step(t, ch, net, truth_data=truth_db)
            
        res = net.solve()
        for ue in active_ues:
            if ue.id in res:
                ue.on_rach_result(res[ue.id], t)

    # --- 收集结果 ---
    results = []
    for ue in ues:
        t_access = None
        if ue.is_finished:
            t_access = ue.connect_time - ue.first_attempt_time
            
        res = {
            'run_id': run_id,
            'mode': ue.mode,
            'success': ue.is_finished,
            't_access': t_access,
            'start_delay': ue.start_delay,
            'selected_sat': ue.selected_sat_id,       # 新增
            'eph_error_km': ue.ephemeris_error_km    # 新增
        }
        results.append(res)

    # [新增] 保存详细日志 (只保存前几个 UE，避免文件爆炸)
    for ue in ues:
        # 只保存 UE 100 (Ephemeris) 和 UE 300 (TM+OC)
        if ue.id in [100, 300]:
            # 构造文件名：trace_场景ID_RunID_UEID.csv
            # 注意：这里拿不到 scenario_idx，可以简单命名
            fname = f"logs/trace_UE{ue.id}_run{run_id}.csv"
            os.makedirs("logs", exist_ok=True)
            ue.save_trace(fname)
        
    return results

# ==========================================
# 3. 主程序入口
# ==========================================

def main():
    start_time = time.time()
    ts = load.timescale()

    print("="*60)
    print("   低轨卫星接入系统级仿真平台 (v8.2 - Folder Scan)")
    print("="*60)

    # ----------------------------------------------------------
    # [CONFIG] 动态构建 AoE 扫描场景
    # 逻辑：优先扫描文件夹，如果没找到文件，则回退到单文件配置
    # ----------------------------------------------------------
    AOE_SCENARIOS = []
    
    # 1. 尝试从文件夹加载
    if hasattr(config, 'TLE_USER_DIR') and config.TLE_USER_DIR and os.path.exists(config.TLE_USER_DIR):
        # 扫描 .txt 和 .tle 文件
        search_patterns = [
            os.path.join(config.TLE_USER_DIR, "*.txt"),
            os.path.join(config.TLE_USER_DIR, "*.tle")
        ]
        found_files = []
        for pattern in search_patterns:
            found_files.extend(glob.glob(pattern))
        
        # 排序
        found_files = sorted(list(set(found_files)))
        
        if found_files:
            print(f"[系统] 检测到星历文件夹 '{config.TLE_USER_DIR}'，共找到 {len(found_files)} 个文件。")
            for u_file in found_files:
                # 构建场景: (真值文件, 用户文件, 描述)
                desc = os.path.basename(u_file)
                AOE_SCENARIOS.append((config.TLE_FILE_TRUTH, u_file, desc))
        else:
            print(f"[警告] 文件夹 '{config.TLE_USER_DIR}' 存在但为空。")

    # 2. 如果文件夹没扫到，回退到单文件
    if not AOE_SCENARIOS:
        print("[系统] 使用 config.py 定义的单文件模式。")
        if ensure_two_tles_exist(config.TLE_FILE_TRUTH, config.TLE_FILE_USER):
            AOE_SCENARIOS.append((config.TLE_FILE_TRUTH, config.TLE_FILE_USER, "Single Config"))
        else:
            print("[错误] 无法加载任何有效的 TLE 配置，请检查 config.py")
            return

    N_MONTE_CARLO = 50 
    all_results_cumulative = []

    # --- 外层循环：遍历 AoE 场景 ---
    for s_idx, (tle_truth, tle_user, desc) in enumerate(AOE_SCENARIOS):
        print(f"\n>>> [场景 {s_idx+1}/{len(AOE_SCENARIOS)}] 处理文件: {desc}")
        
        if not ensure_two_tles_exist(tle_truth, tle_user):
            print("    [Skip] 文件缺失，跳过。")
            continue

        t0_truth, _, n_truth, _ = tle_utils.analyze_tle_epochs(tle_truth, ts)
        t0_user, _, n_user, sats_user = tle_utils.analyze_tle_epochs(tle_user, ts)

        if n_truth == 0 or n_user == 0:
            print("    [Skip] TLE 解析无有效卫星，跳过。")
            continue

        # 计算 AoE
        aoe_hours = (t0_truth.tt - t0_user.tt) * 24.0
        print(f"    -> AoE: {aoe_hours:.2f} h (Truth Epoch - User Epoch)")

        # 准备真值 (传入 tle_truth 路径以生成正确的缓存名)
        # [Fix] 这里调用时传入了 3 个参数，现在函数定义也接受 3 个参数了
        truth_db = get_or_generate_hpop_data(config.SIM_DURATION, t0_truth, tle_truth)
        # === [新增] 幽灵卫星过滤器 ===
        # 必须确保 UE 只能看到真值库里存在的卫星
        # 否则 UE 会优先连接误差为 0 的"漏网之鱼"
        available_ids = set(truth_db.keys())
        valid_sats = []
        
        for s in sats_user:
            # 注意 ID 格式要匹配: "SAT_" + satnum
            sid = f"SAT_{s.model.satnum}"
            if sid in available_ids:
                valid_sats.append(s)
                
        print(f"    -> 卫星清洗: {len(sats_user)} -> {len(valid_sats)} (剔除无真值卫星)")
        sats_user = valid_sats # 替换列表

        if len(sats_user) == 0:
            print("    [Error] 没有任何卫星通过真值匹配！跳过此场景。")
            continue
        # 蒙特卡洛循环
        print(f"    -> 仿真开始 (N={N_MONTE_CARLO})...")

        all_scene_results = []  # [新增] 收集本场景所有运行的结果
        for run_id in range(N_MONTE_CARLO):
            batch_res = run_simulation_once(run_id, t0_truth, sats_user, truth_db)
            for r in batch_res:
                r['aoe_hours'] = aoe_hours
                r['scenario_idx'] = s_idx
                r['user_file'] = desc 
            all_results_cumulative.extend(batch_res)
            all_scene_results.extend(batch_res)  # [新增] 累加到场景结果

        # === 统计本场景接入卫星误差 ===
        scene_errors = [r['eph_error_km'] for r in all_scene_results if r['eph_error_km'] is not None]
        if scene_errors:
            print(f"    -> 接入卫星误差: Mean={np.mean(scene_errors):.2f} km, "
                f"Median={np.median(scene_errors):.2f} km, "
                f"P95={np.percentile(scene_errors, 95):.2f} km, "
                f"Max={np.max(scene_errors):.2f} km "
                f"(N={len(scene_errors)} UEs)")
        else:
            print(f"    -> 接入卫星误差: 无数据")
    # ----------------------------------------------------------
    # [Step 4] 统计分析报告
    # ----------------------------------------------------------
    print("\n" + "="*60)
    print("AoE 扫描统计报告")
    print("="*60)
    
    if not all_results_cumulative:
        print("无有效仿真数据。")
        return

    df = pd.DataFrame(all_results_cumulative)

    # 1. 创建 AoE 分组 (Binning)
    bins = [-np.inf, 12, 24, 36, 48, 72, np.inf]
    labels = ['0-12h', '12-24h', '24-36h', '36-48h', '48-72h', '>72h']
    
    df['aoe_group'] = pd.cut(df['aoe_hours'], bins=bins, labels=labels)

    # 2. 按 [AoE Group, Mode] 聚合
    modes = ['blind', 'ephemeris', 'corrected', 'tm_oc']
    existing_modes = [m for m in modes if m in df['mode'].unique()]
    
    header = f"{'AoE Range':<10} | {'Mode':<10} | {'Succ Rate':<10} | {'T50 (s)':<8} | {'T95 (s)':<8}"
    print(header)
    print("-" * len(header))

    # 修正 observed=True 的用法以兼容旧版pandas (若报错可去掉)
    try:
        grouped = df.groupby(['aoe_group', 'mode'], observed=True)
    except TypeError:
        grouped = df.groupby(['aoe_group', 'mode'])
    
    for (aoe_grp, mode), sub in grouped:
        if len(sub) == 0: continue
        
        n_total = len(sub)
        n_success = sub['success'].sum()
        success_rate = (n_success / n_total) * 100
        
        t_50_str = "-"
        t_95_str = "-"
        
        if n_success > 0:
            times = sub[sub['success'] == True]['t_access'].values
            t_50 = np.percentile(times, 50)
            t_95 = np.percentile(times, 95)
            t_50_str = f"{t_50:.2f}"
            t_95_str = f"{t_95:.2f}"
            
        print(f"{aoe_grp:<10} | {mode:<10} | {success_rate:5.1f}%     | {t_50_str:<8} | {t_95_str:<8}")

    # 保存原始数据
    csv_name = f'result_aoe_sweep_total.csv'
    df.to_csv(csv_name, index=False)
    print("-" * 60)
    print(f"完整数据已保存至: {csv_name}")
    print(f"总耗时: {time.time() - start_time:.2f} s")

if __name__ == "__main__":
    main()