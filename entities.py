# entities.py
import numpy as np
import random
import copy
import pandas as pd
import config
from models import PhasedArrayUPA
from skyfield.api import wgs84, Distance, Velocity
from skyfield.positionlib import ICRF
from scipy.interpolate import CubicSpline

class UE_Terminal:
    def __init__(self, uid, mode, loc, start_delay, ts, t0_sim, user_sats):
        """
        初始化终端实体
        
        :param uid: 终端唯一ID
        :param mode: 工作模式 ('blind', 'ephemeris', 'corrected', 'tm_oc')
        :param loc: 地理位置 (skyfield.toposlib.GeographicPosition)
        :param start_delay: 开机延迟时间 (s)
        :param ts: Skyfield Timescale 对象
        :param t0_sim: 仿真基准时间 (Time 对象)
        :param user_sats: 用户持有的卫星列表 (基于用户 TLE 生成的 EarthSatellite 对象)
        """
        self.id = uid
        self.mode = mode
        self.loc = loc
        self.start_delay = start_delay
        self.ts = ts
        self.t0_sim = t0_sim
        self.user_sats = user_sats
        
        # 统计指标
        self.first_attempt_time = None  # 首次尝试接入的仿真时刻
        self.connect_time = None        # 首次成功接入的仿真时刻
        self.is_finished = False        # 是否已完成冷启动任务
        
        # 硬件状态
        self.state = "OFF"
        self.antenna = PhasedArrayUPA()
        self.curr_az = 0.0
        self.curr_el = 90.0 
        
        # 扫描与协议变量
        self.scan_az = 0.0
        self.scan_el = 30.0
        self.sync_counter = 0
        self.rach_slot = -1
        
        # 插值器缓存
        self._interpolators = {} 

        # === [核心修改] 卫星锁定机制 ===
        self.locked_sat_id = None           # 当前锁定的卫星ID
        self.locked_sat_az_el = None        # 锁定卫星的预测指向(az, el)
        
        # === 误差记录 ===
        self.selected_sat_id = None         # 记录选择的卫星ID（用于统计）
        self.ephemeris_error_km = None      # 星历误差

        # === OC (Opportunistic Correction) 状态变量 ===
        self.oc_active = False          # 是否正在进行 OC 扫描
        self.oc_scan_index = 0          # 当前扫描到了第几个格子
        self.oc_scan_plan = []          # 扫描计划列表 [(d_az, d_el, d_freq), ...]
        self.oc_correction = {'az':0, 'el':0, 'dop':0} # 扫描成功后获得的修正量
# === [新增] 详细链路日志 ===
        self.trace_logs = []
    def _get_interpolator(self, sat_id, truth_data):
        """ 获取或创建该卫星的三次样条插值器 """
        if sat_id not in self._interpolators:
            if sat_id not in truth_data:
                return None
            
            traj = truth_data[sat_id]
            timestamps = traj['timestamps']
            positions = traj['positions'] # Shape (N, 3)
            velocities = traj['velocities'] # Shape (N, 3)
            
            # 创建三次样条插值器 (Cubic Spline)
            self._interpolators[sat_id] = {
                'pos': CubicSpline(timestamps, positions, axis=0),
                'vel': CubicSpline(timestamps, velocities, axis=0)
            }
        return self._interpolators[sat_id]

    def _slew(self, tgt_az, tgt_el, dt):
        """ 天线机械/电子扫描的物理限制模拟 """
        d_az = (tgt_az - self.curr_az + 180) % 360 - 180
        d_el = tgt_el - self.curr_el
        step = config.MAX_SLEW_RATE * dt
        
        # 限制单步转动角度
        self.curr_az = (self.curr_az + np.clip(d_az, -step, step)) % 360
        self.curr_el = np.clip(self.curr_el + np.clip(d_el, -step, step), 10, 90)

    def apply_tm_correction(self, geo_est, t):
        """
        [预留接口] 轨迹修正模块 (Trajectory Mapping)
        目前阶段直接透传，未来在此处接入 ML 模型修正 SGP4 误差
        """
        return geo_est

    def _generate_oc_scan_plan(self):
        """ 生成 OC 扫描网格计划 (只在 tm_oc 模式初次进入 SEARCH 时调用) """
        # 生成以 (0,0,0) 为中心的网格
        az_grid = np.linspace(-config.TM_RESID_AZ_95_DEG, config.TM_RESID_AZ_95_DEG, config.OC_NUM_AZ_GRID)
        el_grid = np.linspace(-config.TM_RESID_EL_95_DEG, config.TM_RESID_EL_95_DEG, config.OC_NUM_EL_GRID)
        # 暂时不扫频偏，或者可以加上 config.TM_RESID_DOPPLER_95_HZ 的网格
        
        plan = []
        # 简单全排列扫描策略 (也可改为螺旋或概率优先)
        for daz in az_grid:
            for del_ in el_grid:
                plan.append((daz, del_, 0.0)) # (d_az, d_el, d_doppler)
        
        # 将 (0,0,0) 原点移到最前面，优先尝试中心点
        # plan.sort(key=lambda x: abs(x[0]) + abs(x[1])) 
        
        self.oc_scan_plan = plan
        self.oc_scan_index = 0

    def step(self, t, channel, net_ctrl, truth_data=None):
        """
        终端单步推演逻辑（双向链路判定版）
        """
        # 0. 任务完成锁定
        if self.is_finished:
            return

        # 1. 开机逻辑
        if t < self.start_delay: 
            return
        
        if self.state == "OFF":
            self.first_attempt_time = t
            self.state = "SEARCH" if self.mode in ['blind', 'tm_oc'] else "TRACK"
            if self.mode == 'tm_oc':
                self._generate_oc_scan_plan()
                self.oc_active = True

        # 初始化变量
        sat_cn0_map = {} # 存储 {sat_id: (cn0_dl, cn0_ul)}
        
        # 记录本轮循环中，锁定卫星的实时状态（用于更新指向）
        current_locked_sat_est = None 

        t_current = self.ts.tt_jd(self.t0_sim.tt + t/86400.0)
        observer_gcrs = self.loc.at(t_current)

        # 临时变量用于选星（仅当未锁定时使用）
        max_el_est = -1
        candidate_sat_id = None
        # 用于日志记录的临时变量
        log_entry = None
        # === [阶段1] 遍历所有卫星 ===
        for sat in self.user_sats:
            sat_id_str = f"SAT_{sat.model.satnum}"
            
            # A. SGP4 估算
            geo_est_raw = (sat - self.loc).at(t_current)
            
            if self.mode in ['corrected', 'tm_oc']:
                geo_used = self.apply_tm_correction(geo_est_raw, t)
            else:
                geo_used = geo_est_raw
            
            alt_est, az_est, _ = geo_used.altaz()
            
            # 仰角过滤
            if np.isnan(alt_est.degrees) or alt_est.degrees < 5: 
                continue

            # B. 准备目标指向 (Target Az/El)
            curr_az_tgt = az_est.degrees
            curr_el_tgt = alt_est.degrees
            curr_dop_bias = 0.0

            # 如果这颗星正是我们锁定的星，应用 OC 修正量
            if sat_id_str == self.locked_sat_id:
                # 实时更新锁定卫星的 Az/El
                current_locked_sat_est = (curr_az_tgt, curr_el_tgt)
                
                if self.mode == 'tm_oc':
                    # 叠加 OC 扫描/修正
                    if self.oc_active and self.oc_scan_index < len(self.oc_scan_plan):
                        daz, del_, ddop = self.oc_scan_plan[self.oc_scan_index]
                        curr_az_tgt += daz + self.oc_correction['az'] 
                        curr_el_tgt += del_ + self.oc_correction['el']
                        curr_dop_bias += ddop
                    else:
                        curr_az_tgt += self.oc_correction['az']
                        curr_el_tgt += self.oc_correction['el']
                        curr_dop_bias += self.oc_correction['dop']

                # 更新锁定卫星的实时指向目标 (用于阶段3驱动天线)
                self.locked_sat_az_el = (curr_az_tgt, curr_el_tgt)

            # 选星逻辑：只在没锁定时寻找最大仰角
            if self.locked_sat_id is None:
                if alt_est.degrees > max_el_est:
                    max_el_est = alt_est.degrees
                    candidate_sat_id = sat_id_str
                    # 候选者的指向暂不含 OC 偏置

            # C. 物理真值 (HPOP)
            true_pos_km = None
            true_vel_km_s = None
            if truth_data:
                interp = self._get_interpolator(sat_id_str, truth_data)
                if interp:
                    true_pos_km = interp['pos'](t)
                    true_vel_km_s = interp['vel'](t)

            if true_pos_km is None: # 幽灵卫星保底
                # === [新增] 抓捕作弊现场 ===
                print(f"!!! [严重警告] UE 100 触发 SGP4 保底逻辑！")
                print(f"    目标卫星: {sat_id_str}")
                print(f"    原因: 真值库里有ID，但插值器返回了 None？或者 ID 没对上？")
                # # ==========================
                # true_pos_km = geo_est_raw.position.km
                # true_vel_km_s = geo_est_raw.velocity.km_per_s

            # D. 链路计算 (双向)
            # ------------------------------------------------------
            # [修正] 先创建 Distance/Velocity 对象，提取出 au 和 au_per_d 数值，再传给 ICRF
            d_obj = Distance(km=true_pos_km)
            v_obj = Velocity(km_per_s=true_vel_km_s)
            
            # ICRF 构造函数只接受原始的 AU 数值数组，不接受对象
            sat_icrf = ICRF(d_obj.au, v_obj.au_per_d, t=t_current, center=399)
            
            # 利用 Skyfield 的向量减法计算相对位置 (自动处理 ECI vs GCRS)
            rel_vector = sat_icrf - observer_gcrs

            # 几何计算
            alt_true, az_true, dist_true = rel_vector.altaz()


            # 物理仰角检查
            if alt_true.degrees < 0: continue

            # 多普勒计算 (基于修复后的向量)
            pos_vec_true = rel_vector.position.km
            vel_vec_true = rel_vector.velocity.km_per_s
            norm_true = np.linalg.norm(pos_vec_true)
            range_rate_true = np.dot(pos_vec_true, vel_vec_true) / norm_true if norm_true > 0 else 0.0
            doppler_true = (range_rate_true * 1000 / 3e8) * config.FREQ_HZ

            if config.DOPPLER_MODEL.ENABLE_PRECOMP:
                if config.DOPPLER_MODEL.PRED_SOURCE == 'truth':
                    doppler_pred = doppler_true
                else:
                    # SGP4 Doppler
                    pos_vec_est = geo_used.position.km 
                    vel_vec_est = geo_used.velocity.km_per_s
                    norm_est = np.linalg.norm(pos_vec_est)
                    rr_est = np.dot(pos_vec_est, vel_vec_est) / norm_est if norm_est > 0 else 0.0
                    doppler_pred_base = (rr_est * 1000 / 3e8) * config.FREQ_HZ
                    doppler_pred = doppler_pred_base + curr_dop_bias
            else:
                doppler_pred = 0.0

            residual_cfo = (doppler_true - doppler_pred) + np.random.normal(0.0, config.DOPPLER_MODEL.LO_STD_HZ)

            # 1. UE 天线增益 (收发互易)
            gain_ue = self.antenna.get_quantized_gain(
                az_true.degrees, alt_true.degrees,
                self.curr_az, self.curr_el
            )
            
            # 2. 下行 C/N0 (Sat -> UE)
            # 使用默认 TX_EIRP_DL_DBW
            cn0_dl, _ = channel.calc_cn0(
                dist_true.m, alt_true.degrees, 
                rx_gain=gain_ue,  # UE 是接收端
                residual_doppler_hz=residual_cfo,
                link_type='DL'    # 标记为下行
            )
            # 3. 上行 C/N0 (UE -> Sat)
            # 发射端 EIRP = UE发射功率 + UE天线增益
            # 注意：需要检查 config 是否定义了 UE_TX_PWR_DBW，否则用默认值
            ue_pwr = getattr(config, 'UE_TX_PWR_DBW', 14.0) 
            tx_eirp_ul = ue_pwr + gain_ue
            
            # 接收端增益 = 卫星接收增益
            rx_gain_sat = getattr(config, 'SAT_RX_GAIN_DB', 35.0)
            
            cn0_ul, _ = channel.calc_cn0(
                dist_true.m, alt_true.degrees,
                rx_gain=rx_gain_sat, # Sat 是接收端
                residual_doppler_hz=residual_cfo,
                tx_eirp_dbw=tx_eirp_ul ,# 显式传入上行功率
                link_type='UL'
            )
            
            # 存入 map (Tuple: DL, UL)
            sat_cn0_map[sat_id_str] = (cn0_dl, cn0_ul)

            # === [新增] 记录当前锁定或候选卫星的详细数据 ===
            # 如果这颗星是锁定的，或者是候选的，就记录它
            if sat_id_str == self.locked_sat_id or (self.locked_sat_id is None and sat_id_str == candidate_sat_id):
                # 计算位置误差用于记录
                sgp4_eci = geo_est_raw.position.km
                pos_err = np.linalg.norm(geo_est_raw.position.km - rel_vector.position.km)

                
                log_entry = {
                    'time': t,
                    'ue_id': self.id,
                    'sat_id': sat_id_str,
                    'state': self.state,
                    'locked': (sat_id_str == self.locked_sat_id),
                    'true_el': alt_true.degrees,
                    'pred_el': alt_est.degrees,
                    'point_el': self.curr_el,
                    'pos_err_km': pos_err,
                    'gain_ue_dbi': gain_ue,
                    'doppler_loss_db': channel._calc_doppler_loss(residual_cfo),
                    'cn0_dl': cn0_dl,
                    'cn0_ul': cn0_ul,
                    'ul_margin': cn0_ul - getattr(config, 'THRESH_RACH_UL_CN0', 48.0) # 正数为通过
                }

        # === [阶段2] 锁定逻辑 ===
        if self.locked_sat_id is None:
            if candidate_sat_id is not None:
                self.locked_sat_id = candidate_sat_id
                if self.selected_sat_id is None: self.selected_sat_id = candidate_sat_id
        else:
            if self.locked_sat_id not in sat_cn0_map:
                self.locked_sat_id = None
                self.state = "SEARCH" if self.mode in ['blind', 'tm_oc'] else "TRACK"
                return

        if self.locked_sat_id is None: return
        curr_cn0_dl, curr_cn0_ul = sat_cn0_map.get(self.locked_sat_id, (-999.0, -999.0))

        # === [新增] 将日志写入列表 ===
        if log_entry:
            self.trace_logs.append(log_entry)

        # === [阶段3] 天线 ===
        if self.mode == 'blind' and self.state == "SEARCH":
            self.scan_az = (self.scan_az + config.MAX_SLEW_RATE * config.TIME_STEP) % 360
            if self.scan_az < config.MAX_SLEW_RATE * config.TIME_STEP: 
                self.scan_el += 10.0
                if self.scan_el > 80: self.scan_el = 30.0
            self._slew(self.scan_az, self.scan_el, config.TIME_STEP)
        elif self.locked_sat_az_el:
            self._slew(self.locked_sat_az_el[0], self.locked_sat_az_el[1], config.TIME_STEP)

        # === [阶段4] OC ===
        if self.mode == 'tm_oc' and self.oc_active:
             if curr_cn0_dl > config.THRESH_SSB_DET_CN0:
                daz, del_, ddop = self.oc_scan_plan[self.oc_scan_index]
                self.oc_correction['az'] = daz
                self.oc_correction['el'] = del_
                self.oc_correction['dop'] = ddop
                self.oc_active = False
                self.state = "SYNC"
                self.sync_counter = config.SYNC_FRAMES_REQ
             else:
                self.oc_scan_index += 1
                if self.oc_scan_index >= len(self.oc_scan_plan): self.oc_active = False

        # === [阶段5] 状态机 ===
        if self.state in ["SEARCH", "TRACK"]:
            if curr_cn0_dl > config.THRESH_SYNC_CN0:
                self.sync_counter += 1
                if self.sync_counter >= config.SYNC_FRAMES_REQ:
                    self.state = "SYNC"
                    self.sync_counter = 0
            else:
                self.sync_counter = 0
                
        elif self.state == "SYNC":
            if curr_cn0_dl > config.THRESH_SYNC_CN0:
                self.sync_counter += 1
                if self.sync_counter > 10: 
                    self.state = "RACH"
                    self.rach_slot = random.randint(0, config.RACH_SLOTS-1)
            else:
                self.state = "SEARCH" if self.mode in ['blind', 'tm_oc'] else "TRACK"
                self.locked_sat_id = None 
                self.sync_counter = 0
                
        elif self.state == "RACH":
            thresh_dl = getattr(config, 'THRESH_RACH_DL_CN0', 42.0)
            thresh_ul = getattr(config, 'THRESH_RACH_UL_CN0', 45.0)
            
            dl_ok = (curr_cn0_dl > thresh_dl)
            ul_ok = (curr_cn0_ul > thresh_ul)
            
            if dl_ok and ul_ok:
                net_ctrl.register_rach(self.rach_slot, self.id)
            else:
                self.state = "SEARCH" if self.mode in ['blind', 'tm_oc'] else "TRACK"
                self.locked_sat_id = None

    def on_rach_result(self, success, t):
        if self.state == "RACH":
            if success:
                self.state = "CONNECTED"
                self.connect_time = t
                self.is_finished = True 
                # 1) 记录成功时刻所锁定的卫星
                self.selected_sat_id = self.locked_sat_id

                # 2) 记录星历误差（LOS 误差）
                # 可以用最近一次 trace 的 pos_err_km，也可以在 step 里缓存
                if hasattr(self, 'trace_logs') and self.trace_logs:
                    last = self.trace_logs[-1]
                    self.ephemeris_error_km = last.get('pos_err_km', None)
            else:
                self.rach_slot = random.randint(0, config.RACH_SLOTS-1)

    def save_trace(self, filename):
        """ 保存详细日志到 CSV """
        if not self.trace_logs: return
        df = pd.DataFrame(self.trace_logs)
        df.to_csv(filename, index=False)
        print(f"    [Log] UE {self.id} trace saved to {filename}")

# ==========================================
# NetworkController 类
# ==========================================
class NetworkController:
    def __init__(self):
        self.slots = {}
        self.results = {}
    def reset(self):
        self.slots = {}
        self.results = {}
    def register_rach(self, slot, uid):
        if slot not in self.slots: self.slots[slot] = []
        self.slots[slot].append(uid)
    def solve(self):
        for slot, uids in self.slots.items():
            success = (len(uids) == 1)
            for uid in uids:
                self.results[uid] = success
        return self.results