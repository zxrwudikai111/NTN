# models.py
import numpy as np
from scipy.stats import rice
from skyfield.api import load
import config
# === [新增] 全局标记，防止刷屏 ===
_DEBUG_STATUS = {'DL': False, 'UL': False}
# --- 尝试导入 ITU-Rpy 库 ---
try:
    import itur
    from astropy import units as u
    ITUR_AVAILABLE = True
    # print("--> [系统] 已检测到 'itur' 库，物理层将启用 ITU-R 高精度信道模型。")
except ImportError:
    ITUR_AVAILABLE = False
    print("--> [警告] 未检测到 'itur' 库 (pip install itur astropy)。物理层将回退到简易经验模型。")

# ==========================================
# 1. 卫星加载器 (含时间对齐)
# ==========================================
def load_starlink_shell1_from_tle(ts, tle_path, max_sats=None):
    """
    从 TLE 文件加载卫星，筛选壳层1，并返回 (卫星列表, TLE Epoch时间)
    """
    try:
        sats = load.tle_file(tle_path, ts=ts)
    except FileNotFoundError:
        print(f"【错误】找不到文件 {tle_path}！")
        return [], None

    shell1 = []
    # print(f"正在筛选 Starlink 卫星 (总数: {len(sats)})...")
    
    for sat in sats:
        # 筛选壳层 1 (53度, ~550km, 约15.06 rev/day)
        inc_rad = sat.model.inclo
        mm = sat.model.no_kozai
        inc_deg = np.degrees(inc_rad)
        rev_per_day = mm * 60 * 24 / (2 * np.pi)

        if abs(inc_deg - 53.0) < 2.0 and abs(rev_per_day - 15.0) < 1.0:
            shell1.append(sat)

    # 数量限制
    if max_sats and len(shell1) > max_sats:
        step = max(1, len(shell1) // max_sats)
        shell1 = shell1[::step][:max_sats]
    
    # print(f"已加载 {len(shell1)} 颗 Starlink 壳层1 卫星。")
    
    # 获取 TLE 的 Epoch 时间作为仿真起点
    if shell1:
        t0_epoch = shell1[0].epoch
        return shell1, t0_epoch
    else:
        return [], None



# ==========================================
# 2. 相控阵天线模型 (UPA) - 修正版
# ==========================================
class PhasedArrayUPA:
    def __init__(self):
        self.N, self.M = config.ANT_N, config.ANT_M
        self.d = config.ANT_D
        self.phase_step = 2 * np.pi / (2**config.PHASE_BITS)
        # 预计算网格
        nx, ny = np.meshgrid(np.arange(self.N), np.arange(self.M))
        self.pos_x = nx * self.d
        self.pos_y = ny * self.d

    def get_quantized_gain(self, sat_az, sat_el, point_az, point_el):
        """
        计算量化后的阵列增益 (dBi)
        """
        # 简单的方向余弦转换
        def get_uv(az, el):
            el_rad, az_rad = np.radians(el), np.radians(az)
            theta = np.pi/2 - el_rad
            u = np.sin(theta) * np.cos(az_rad)
            v = np.sin(theta) * np.sin(az_rad)
            return u, v

        u_tgt, v_tgt = get_uv(sat_az, sat_el)
        u_steer, v_steer = get_uv(point_az, point_el)

        k = 2 * np.pi / config.LAMBDA
        
        # 1. 理想相位
        ideal_phase = -k * (self.pos_x * u_steer + self.pos_y * v_steer)
        
        # 2. 量化相位
        q_phase = np.round(ideal_phase / self.phase_step) * self.phase_step
        
        # 3. 空间相位
        geo_phase = k * (self.pos_x * u_tgt + self.pos_y * v_tgt)
        
        # 4. 阵列因子 (Array Factor)
        total_val = np.sum(np.exp(1j * (geo_phase + q_phase)))
        
        # 5. 增益计算 (修正)
        # Max Array Factor = N * M
        max_af = self.N * self.M
        
        # 归一化幅度 (0.0 ~ 1.0)
        af_norm = np.abs(total_val) / max_af
        
        # 理想最大增益 (dBi) = 10 * log10(N * M)
        # 对于 16x16, 约为 24 dBi
        max_gain_dbi = 10 * np.log10(max_af)
        
        # 实际增益 = 最大增益 + 归一化方向图损耗(dB)
        gain_dbi = max_gain_dbi + 20 * np.log10(af_norm + 1e-9)
        
        # 模拟大角度滚降
        if abs(point_el - sat_el) > 85: gain_dbi -= 15
            
        return max(gain_dbi, -30.0)

# ==========================================
# 3. 高保真信道模型 (ITU-R + Rician + Doppler)
# ==========================================
class RicianFading:
    """ Rician 小尺度衰落生成器 """
    @staticmethod
    def get_fading_db(el_deg):
        if el_deg < 0: return -99.0
        # K 因子经验公式: K(dB) = 5 + 0.15 * El
        k_db = 5.0 + 0.15 * el_deg
        K = 10**(k_db / 10.0)
        
        # 生成复高斯 (Rayleigh)
        h_rayleigh = (np.random.randn() + 1j * np.random.randn()) / np.sqrt(2)
        
        # 合成 Rician: h = sqrt(K/K+1) + sqrt(1/K+1)*h_ray
        h_rice = np.sqrt(K / (K + 1)) * 1.0 + np.sqrt(1 / (K + 1)) * h_rayleigh
        
        power_gain = np.abs(h_rice)**2
        return 10 * np.log10(power_gain + 1e-12)

class ChannelModel:
    def __init__(self):
        self.rng = np.random.default_rng()
        self._itur_warning_shown = False

    def _calc_doppler_loss(self, residual_cfo_hz):
        """
        残余频偏引起的相干积分损耗 (Implementation Loss)
        
        物理原理: Matched Filter Mismatch (矩形窗)
        Loss(dB) = -20 * log10( |sinc( delta_f * T_coh )| )
        
        :param residual_cfo_hz: 进入相关器的残余载波频偏 (Hz)
                                = (f_true - f_pred) + f_LO
        """
        x = residual_cfo_hz * config.COHERENT_INT_TIME_S
        sinc_val = np.sinc(x) # np.sinc(x) = sin(pi*x)/(pi*x)
        loss = np.abs(sinc_val)
        
        # 限制最大损耗，防止 log(0)
        if loss < 1e-3: return 30.0 
        return -20 * np.log10(loss)

    def calc_cn0(self, dist_m, el_deg, rx_gain, residual_doppler_hz, tx_eirp_dbw=None, link_type=None):
            """
            计算载噪比 (C/N0) - 支持双向链路调试打印
            :param link_type: 'DL' (下行) 或 'UL' (上行)，用于区分打印标签
            """
            global _DEBUG_STATUS
            
            # 1. 确定发射功率
            if tx_eirp_dbw is None:
                if hasattr(config, 'TX_EIRP_DL_DBW'):
                    tx_eirp_dbw = config.TX_EIRP_DL_DBW
                else:
                    tx_eirp_dbw = config.TX_EIRP_DBW
            # print(f"--> [链路] 链路类型: {link_type} (Tx EIRP={tx_eirp_dbw:.2f} dBW)")

            # 安全检查
            if np.isnan(el_deg) or np.isnan(dist_m) or el_deg < 5.0:
                return -150.0, -99.0

            # 2. 自由空间损耗 (FSPL)
            fspl = 20*np.log10(dist_m) + 20*np.log10(config.FREQ_HZ) - 147.55
            
            # 3. 大气损耗
            atmos_loss = 0.0
            is_clear_sky = getattr(config, 'CLEAR_SKY', False)
            loss_model_name = "Unknown"

            if ITUR_AVAILABLE:
                try:
                    ag = itur.models.itu676.gaseous_attenuation_slant_path(
                        config.FREQ_GHZ, el_deg, config.GS_LAT, config.GS_LON, config.ITU_P_PERCENT
                    ).value
                    if is_clear_sky:
                        atmos_loss = ag
                        loss_model_name = "ITU-R P.676 (Gas)"
                    else:
                        # 叠加雨/云/闪烁
                        ar = itur.models.itu618.rain_attenuation(
                            config.GS_LAT, config.GS_LON, config.FREQ_GHZ, el_deg, config.ITU_P_PERCENT
                        ).value
                        ac = itur.models.itu840.cloud_attenuation(
                            config.GS_LAT, config.GS_LON, config.FREQ_GHZ, el_deg, config.ITU_P_PERCENT
                        ).value
                        aS = itur.models.itu618.scintillation_attenuation(
                            config.GS_LAT, config.GS_LON, config.FREQ_GHZ, el_deg, config.ITU_P_PERCENT, 
                            D=0.5, eta=0.5
                        ).value
                        atmos_loss = ag + ar + ac + aS
                        loss_model_name = f"ITU-R Full (Gas={ag:.2f}, Rain={ar:.2f}, Cloud={ac:.2f}, Scint={aS:.2f})"
                except Exception as e:
                    if not self._itur_warning_shown:
                        print(f"ITU-R 计算出错: {e}")
                        self._itur_warning_shown = True
                    atmos_loss = 2.0 / np.sin(np.radians(el_deg)) 
                    loss_model_name = "Fallback (Simple)"
            else:
                atmos_loss = 2.0 / np.sin(np.radians(el_deg)) 
                loss_model_name = "Fallback (Simple)"

            # 4. 小尺度衰落 (Rician)
            fading_db = RicianFading.get_fading_db(el_deg)
            
            # 5. 多普勒损耗
            dop_loss = self._calc_doppler_loss(residual_doppler_hz)
            
            # 6. 链路预算
            # Rx = Tx + Gain - FSPL - Atmos - DopLoss + Fading
            rx_pwr = tx_eirp_dbw - fspl - atmos_loss + rx_gain + fading_db - dop_loss
            cn0 = rx_pwr - config.N0_DBW_HZ
            
    # === [核心修改] 分别打印下行和上行快照 ===
            # 只要该链路类型还没打印过，且 C/N0 > 10 (排除极低值)，就打印
            if not _DEBUG_STATUS.get(link_type, False) and cn0 > -1000.0:
                
                # 定义标题
                title = "下行链路 (Downlink: Sat->UE)" if link_type == 'DL' else "上行链路 (Uplink: UE->Sat)"
                
                print("\n" + "="*60)
                print(f"   链路预算快照: {title}")
                print("="*60)
                print(f"  模型状态: {'[OK] ITU-R Active' if ITUR_AVAILABLE else '[WARN] ITU-R Missing'}")
                print("-" * 60)
                print(f"  (+) 发射 EIRP      : {tx_eirp_dbw:.2f} dBW")
                print(f"  (+) 接收增益 (Gain): {rx_gain:.2f} dBi")
                print(f"  (-) 路径损耗 (FSPL): {fspl:.2f} dB (Dist={dist_m/1000:.1f}km)")
                print(f"  (-) 大气损耗 (Atmos): {atmos_loss:.2f} dB (El={el_deg:.1f}°)")
                print(f"  (-) 多普勒损耗     : {dop_loss:.2f} dB (ResFreq={residual_doppler_hz:.1f}Hz)")
                print(f"  (+) 小尺度衰落     : {fading_db:.2f} dB")
                print("-" * 60)
                print(f"  (=) 接收功率 (Rx)  : {rx_pwr:.2f} dBW")
                print(f"  (-) 噪声密度 (N0)  : {config.N0_DBW_HZ:.2f} dBW/Hz")
                print("-" * 60)
                print(f"  (=) 最终 C/N0      : {cn0:.2f} dBHz")
                print("="*60 + "\n")
                
                _DEBUG_STATUS[link_type] = True # 标记该类型已打印

            return cn0, fading_db