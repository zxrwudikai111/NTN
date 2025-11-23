# config.py
"""
系统级仿真参数配置文件
"""
import numpy as np
from scipy import constants

# ==========================================
# 1. 仿真控制参数
# ==========================================
SIM_DURATION = 20.0         # 仿真时长 (s) - 建议设长一点以观察盲扫过程
TIME_STEP = 0.1            # 时间步长 (s)

# 基础 UE 数量配置 (Baseline)
NUM_UE_BLIND   = 0          # 盲扫模式 (Baseline 1)
NUM_UE_EPHEM   = 5          # 星历模式 (Baseline 2: SGP4)


# ==========================================
# 2. 双星历与真值系统配置
# ==========================================
ENABLE_HPOP_ERROR = True
TRUTH_DATA_CACHE = 'truth_data/hpop_truth_cache.pkl'

# [核心修改]
# 真值文件 (始终固定，作为物理世界的基准)
TLE_FILE_TRUTH = 'TLE/starlink_hpop_constellation.tle'

# 用户星历配置模式
# 模式 A: 单文件模式 (调试用)
TLE_FILE_USER = 'starlink_clean_tle/starlink_20241231_0633_1081.txt'

# 模式 B: 文件夹批量扫描模式 (AoE 扫描用)
# 如果设置了有效路径，main.py 将优先遍历该文件夹下的所有 .txt/.tle 文件作为用户星历
# 如果设为 None 或路径不存在，则回退到使用上面的 TLE_FILE_USER 单文件
TLE_USER_DIR = 'starlink_clean_tle/'  # 请确保这里指向存放各种时龄 TLE 的文件夹

# ==========================================
# 3. 物理环境与 ITU-R 参数
# ==========================================
# 地面站坐标 (上海) - ITU 模型根据此坐标查询全球气象数据
GS_LAT = 31.23   # Latitude (deg)
GS_LON = 121.47  # Longitude (deg)
GS_ALT = 0.05    # Altitude (km)

# 链路可用性概率 (Unavailability %)
# 1.0% 代表 99% 可用性 (常见降雨)
# 0.01% 代表 99.99% 可用性 (极端暴雨)
ITU_P_PERCENT = 1.0 

# 气象参数 (仅在回退到简易经验模型时使用)
RAINFALL_RATE_MM_H = 30.0   # mm/h
ATM_TEMP_K = 293.15         # 20°C
ATM_PRESSURE_HPA = 1013.0   # hPa

# [环境开关]
# True: 晴天模式 (只计算气体衰减 ITU-P.676)
# False: 全天候模式 (叠加计算雨衰 P.618、云雾 P.840、闪烁)
CLEAR_SKY = True

# ==========================================
# 4. 射频参数 (Ka-band 上下行双向配置)
# ==========================================
# 频率选用 28GHz (Ka)
FREQ_HZ = 28e9              
FREQ_GHZ = 28.0             
LAMBDA = constants.c / FREQ_HZ
# ---- 下行链路 (Downlink: Sat -> UE) ----
# 卫星发射功率 (EIRP)，包含卫星天线增益
# Starlink 网关下行可达 66.5 dBW，普通波束约 53-58 dBW
TX_EIRP_DL_DBW = 53.0       

# ---- 上行链路 (Uplink: UE -> Sat) ----
# 用户终端发射功率 (不含天线增益)
# 假设发射功率 2W (3dBW) + 天线增益(约24dBi) - 损耗，这里直接定义发射端 P_tx
# 或者直接定义 UE_EIRP_MAX = 38.2 dBW (含增益)
# 为了代码里方便计算(P_tx + Gain)，我们定义 P_tx
UE_TX_PWR_DBW   = 14      # 假设终端发射功率 25W (14dBW)，加上约24dBi增益 = 38dBW

# 卫星接收天线增益 (G/T 中的 G)
# 假设卫星接收端是高增益天线
SAT_RX_GAIN_DB  = 35.0      

# [兼容旧代码] 防止其他地方报错
TX_EIRP_DBW = TX_EIRP_DL_DBW

# 噪声参数
TEMP_K    = 290.0
# 噪声密度 (dBW/Hz) = -204 + 10log10(T) ≈ -204 + 24.6 = -179.4
N0_DBW_HZ = 10 * np.log10(constants.k * TEMP_K)

# ==========================================
# 5. 天线阵列参数 (UPA 24x24)
# ==========================================
ANT_N, ANT_M = 16, 16       # 阵元数量
ANT_D = 0.5 * LAMBDA        # 阵元间距
PHASE_BITS = 6              # 移相器量化位数
MAX_SLEW_RATE = 80.0        # 最大扫描角速度 (deg/s)

# ==========================================
# 6. 接入协议与物理层检测
# ==========================================
THRESH_SYNC_CN0 = 48.0      # 同步解调门限 (dBHz)
THRESH_SSB_DET_CN0 = 38.0   # 粗检测/扫描所需
SYNC_FRAMES_REQ = 4         # 进入同步态所需的连续有效帧数
RACH_SLOTS = 20             # RACH 竞争时隙总数


# RACH 判定门限 (双向)
# 下行: 接收 RAR/MSG4 需要的质量
THRESH_RACH_DL_CN0 = 42.0   
# 上行: 卫星检测 Preamble 需要的质量 (通常上行更难，门限可设低点或高点)
# 这里设为 45.0，意味着上行链路必须质量较好才能接入
THRESH_RACH_UL_CN0 = 45.0   

# [兼容旧代码]
THRESH_RACH_CN0 = THRESH_RACH_DL_CN0

# 多普勒处理参数
# 相干积分时间 (Coherent Integration Time)
# 用于计算 matched filter mismatch loss: -20log|sinc(df*T)|
COHERENT_INT_TIME_S = 1e-4  # 0.1 ms

# ==========================================
# 7. 多普勒与接收机模型配置
# ==========================================
class DOPPLER_MODEL:
    # 是否启用几何预补偿 (Pre-compensation)
    # True: 接收机利用星历计算多普勒并在基带做反向旋转
    # False: 接收机不做补偿，全部多普勒频偏直接进入相关器 (极高损耗)
    ENABLE_PRECOMP = True

    # 本振 (LO) 残余频偏标准差 (Hz)
    # 模拟晶振老化、温漂等硬件非理想性
    LO_STD_HZ = 50.0

    # 预测源选择 (用于计算预补偿量 f_pred)
    # 'truth': 使用 HPOP 真值 (理想预补偿，只剩 LO 误差)
    # 'sgp4_user': 使用用户 TLE + SGP4 (包含星历误差带来的残余频偏)
    PRED_SOURCE = 'sgp4_user' 

# ==========================================
# 8. 仿真策略与 UE 规模 (Extended)
# ==========================================
# [新增] 策略模式 UE 数量
NUM_UE_TM_ONLY = 0      # 仅 TM 修复，不做 OC 扫描 (用于第三章验证)
NUM_UE_TM_OC   = 0      # TM + OC + SSB 辅助 (用于第四章验证)

# ==========================================
# 9. TM + OC + SSB 扫描相关参数 (New!)
# ==========================================
# SSB 周期 (假设等于仿真步长，便于离散化)
SSB_PERIOD_S = 0.05  # (需确保与 TIME_STEP 匹配或倍数关系)

# OC 扫描预算：最多允许扫描多少个 SSB 周期
OC_MAX_SSB_PERIODS = 10
OC_MAX_SCAN_TIME_S = SSB_PERIOD_S * OC_MAX_SSB_PERIODS

# TM 残差 95% 不确定度 (用于定义扫描范围)
# 这些值代表 TM 修正后仍残留误差的统计边界 (3-sigma)
TM_RESID_AZ_95_DEG      = 5.0       # 方位方向 95% 误差范围 (+/-)
TM_RESID_EL_95_DEG      = 5.0       # 仰角方向 95% 误差范围 (+/-)
TM_RESID_DOPPLER_95_HZ  = 2000.0    # 多普勒 95% 误差范围 (+/-)

# OC 扫描栅格离散度 (Grid Size)
OC_NUM_AZ_GRID  = 5   # 方位角切分数量
OC_NUM_EL_GRID  = 3   # 仰角切分数量
OC_NUM_CFO_GRID = 3   # 频偏切分数量 (暂未启用)

# SSB 检测门限 (dBHz) - 通常比数据解调门限低，因其有扩频增益
THRESH_SSB_DET_CN0 = 38.0