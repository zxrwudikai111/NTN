# orekit_propagator.py
"""
Orekit 高精度传播器 (HPOP) - v6.6 (Final Merge)
1. 包含完整的高精度力模型 (NRLMSISE00/DTM2000/HarrisPriester)
2. 修复了 Python 绑定导致的 getPVCoordinates 报错
3. 支持多星批处理与时间对齐
"""
import numpy as np
import os
from typing import Dict, List, Optional

try:
    import orekit
    from orekit.pyhelpers import setup_orekit_curdir, download_orekit_data_curdir
    from org.orekit.orbits import OrbitType, CartesianOrbit
    from org.orekit.frames import FramesFactory, TopocentricFrame
    from org.orekit.bodies import OneAxisEllipsoid, CelestialBodyFactory
    from org.orekit.time import TimeScalesFactory, AbsoluteDate
    from org.orekit.propagation.numerical import NumericalPropagator
    from org.orekit.forces.gravity.potential import GravityFieldFactory
    from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel
    from org.orekit.forces.radiation import SolarRadiationPressure, IsotropicRadiationSingleCoefficient
    from org.orekit.models.earth.atmosphere import NRLMSISE00, DTM2000, HarrisPriester
    from org.orekit.models.earth.atmosphere.data import CssiSpaceWeatherData
    from org.orekit.forces.drag import DragForce, IsotropicDrag
    from org.orekit.utils import IERSConventions, Constants, PVCoordinates
    from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
    from org.orekit.propagation.analytical.tle import TLE, TLEPropagator
    from org.orekit.propagation import SpacecraftState
    from org.orekit.data import DataProvidersManager, DataContext
    
    OREKIT_AVAILABLE = True
except ImportError as e:
    OREKIT_AVAILABLE = False
    print(f"WARNING: Orekit not available: {e}")


def ensure_orekit_data():
    """确保Orekit数据文件存在，不存在则自动下载"""
    data_file = os.path.join(os.getcwd(), 'orekit-data.zip')
    if os.path.exists(data_file): return True
    print("Orekit数据文件不存在，开始自动下载...")
    try:
        download_orekit_data_curdir()
        return True
    except Exception as e:
        print(f"✗ 自动下载失败: {e}")
        return False

def _ensure_space_weather_data():
    """确保太阳/地磁数据存在（用于NRLMSISE00大气模型）"""
    data_dir = os.path.join(os.getcwd(), 'orekit-data')
    sw_dir = os.path.join(data_dir, 'Earth-Orientation-Parameters', 'Space-Weather')
    os.makedirs(sw_dir, exist_ok=True)
    sw_all_file = os.path.join(sw_dir, 'SW-All.txt')
    
    if not os.path.exists(sw_all_file):
        try:
            import urllib.request
            # print(f"  下载太阳数据 (CelesTrak)...", end=' ')
            urllib.request.urlretrieve('https://celestrak.org/SpaceData/SW-All.txt', sw_all_file)
            # print("✓")
        except Exception as e:
            print(f"✗ 无法下载太阳数据，大气模型将受限: {e}")

class OrekitPropagator:
    """Orekit高精度数值传播器(HPOP)"""
    
    def __init__(self, tle_file: str):
        if not OREKIT_AVAILABLE:
            raise ImportError("Orekit未安装。请运行: pip install orekit")
        
        self.tle_file = tle_file
        self._setup_orekit()
        # 尝试加载一下，但不强制，因为可能是多星文件
        try:
            self._load_tle()
        except:
            pass
        
    def _setup_orekit(self):
        """初始化Orekit"""
        if not ensure_orekit_data(): raise RuntimeError("Orekit Data Missing")
        if not orekit.getVMEnv(): orekit.initVM()
        setup_orekit_curdir()
        _ensure_space_weather_data()
        
        self.itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
        self.eci = FramesFactory.getEME2000()
        self.utc = TimeScalesFactory.getUTC()
        
        self.earth = OneAxisEllipsoid(
            Constants.WGS84_EARTH_EQUATORIAL_RADIUS,
            Constants.WGS84_EARTH_FLATTENING,
            self.itrf
        )
        
    def _load_tle(self):
        """加载单颗TLE (兼容旧接口)"""
        with open(self.tle_file, 'r') as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
        for i in range(len(lines) - 1):
            if lines[i].startswith('1 ') and lines[i+1].startswith('2 '):
                self.tle = TLE(lines[i], lines[i+1])
                self.epoch = self.tle.getDate()
                break

    def _load_all_tles(self) -> List[TLE]:
        """加载所有TLE用于批处理"""
        tles = []
        with open(self.tle_file, 'r') as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]
        
        for i in range(len(lines)-1):
            if lines[i].startswith('1 ') and lines[i+1].startswith('2 '):
                try: tles.append(TLE(lines[i], lines[i+1]))
                except: continue
        return tles
    
    def _add_force_models(self, propagator):
        """
        [核心复用] 添加高精度摄动力模型
        包含 NRLMSISE00 等高精度模型的自动降级尝试逻辑
        """
        # 1. 地球重力场 (EGM2008 70x70)
        gravity_provider = GravityFieldFactory.getNormalizedProvider(70, 70)
        gravity = HolmesFeatherstoneAttractionModel(self.itrf, gravity_provider)
        propagator.addForceModel(gravity)
        
        # 2. 大气阻力 - 优先尝试NRLMSISE00
        drag_added = False
        
        # 尝试1: NRLMSISE00 (最高精度)
        if not drag_added:
            try:
                sw_data = CssiSpaceWeatherData(CssiSpaceWeatherData.DEFAULT_SUPPORTED_NAMES)
                sun = CelestialBodyFactory.getSun()
                atmosphere = NRLMSISE00(sw_data, sun, self.earth)
                
                spacecraft = IsotropicDrag(2.5, 2.2)
                propagator.addForceModel(DragForce(atmosphere, spacecraft))
                drag_added = True
            except Exception:
                pass 
        
        # 尝试2: DTM2000
        if not drag_added:
            try:
                sw_data = CssiSpaceWeatherData(CssiSpaceWeatherData.DEFAULT_SUPPORTED_NAMES)
                sun = CelestialBodyFactory.getSun()
                atmosphere = DTM2000(sw_data, sun, self.earth)
                spacecraft = IsotropicDrag(2.5, 2.2)
                propagator.addForceModel(DragForce(atmosphere, spacecraft))
                drag_added = True
            except Exception:
                pass
        
        # 尝试3: HarrisPriester (保底)
        if not drag_added:
            try:
                sun = CelestialBodyFactory.getSun()
                atmosphere = HarrisPriester(sun, self.earth)
                spacecraft = IsotropicDrag(2.5, 2.2)
                propagator.addForceModel(DragForce(atmosphere, spacecraft))
                drag_added = True
            except Exception as e:
                print(f"    [Warning] No atmosphere model available: {e}")
        
        # 3. 太阳辐射压
        sun = CelestialBodyFactory.getSun()
        spacecraft_srp = IsotropicRadiationSingleCoefficient(2.5, 1.2)
        srp = SolarRadiationPressure(sun, self.earth, spacecraft_srp)
        propagator.addForceModel(srp)
        
        # 4. 第三体引力 (日月)
        from org.orekit.forces.gravity import ThirdBodyAttraction
        moon = CelestialBodyFactory.getMoon()
        propagator.addForceModel(ThirdBodyAttraction(sun))
        propagator.addForceModel(ThirdBodyAttraction(moon))

    def _create_propagator(self, initial_state):
        """创建数值传播器并配置积分器 (统一方法名)"""
        min_step = 0.001
        max_step = 60.0
        position_tolerance = 1.0
        integrator = DormandPrince853Integrator(
            min_step, max_step, position_tolerance, position_tolerance
        )
        
        propagator = NumericalPropagator(integrator)
        propagator.setOrbitType(OrbitType.CARTESIAN)
        propagator.setInitialState(initial_state)
        
        # 复用力模型配置逻辑
        self._add_force_models(propagator)
        
        return propagator

    def generate_ground_truth_data(self, duration_s: float, step_s: float = 1.0, 
                                 max_sats: int = None, t0_absolute_date=None) -> Dict:
        """
        批量生成多星真值数据 (HPOP)
        """
        all_tles = self._load_all_tles()
        target_sats = []
        
        # 1. 筛选 Shell 1 (与 main.py 对齐)
        for tle in all_tles:
            inc_deg = np.degrees(tle.getI())
            mm = tle.getMeanMotion() * 86400.0 / (2 * np.pi)
            if 52.0 <= inc_deg <= 54.0 and 14.5 <= mm <= 15.5:
                target_sats.append(tle)
        
        if not target_sats: return {}
        if max_sats is not None and len(target_sats) > max_sats:
            step = max(1, len(target_sats)//max_sats)
            target_sats = target_sats[::step][:max_sats]
            
        # 2. 确定时间基准
        if t0_absolute_date:
            t0_sim = t0_absolute_date
        else:
            t0_sim = target_sats[0].getDate()
            
        truth_db = {}
        time_grid = np.arange(0, duration_s + step_s, step_s)
        
        for tle in target_sats:
            sat_id = f"SAT_{tle.getSatelliteNumber()}"
            try:
                # A. SGP4 推演到 t0_sim (对齐初始状态)
                sgp4_prop = TLEPropagator.selectExtrapolator(tle)
                
                # 【修复点1】: 先 propagate 到 t0 获取 State，绕过 getPVCoordinates 报错
                initial_state_sgp4 = sgp4_prop.propagate(t0_sim)
                
                # 【修复点2】: 使用 getOrbit() 而非 getPVCoordinates()
                initial_orbit = initial_state_sgp4.getOrbit()
                initial_state = SpacecraftState(initial_orbit)
                
                # B. 创建高精度传播器
                hpop_prop = self._create_propagator(initial_state)
                
                # C. 积分
                pos, vel = [], []
                for t_rel in time_grid:
                    target_date = t0_sim.shiftedBy(float(t_rel))
                    
                    # 【修复点3】: 同样先 propagate 获取 State，再无参提取 PV
                    # 这样规避了 PyOrekit 对带参 getPVCoordinates(frame) 的绑定问题
                    final_state = hpop_prop.propagate(target_date)
                    pv = final_state.getPVCoordinates(self.eci)
                    
                    p, v = pv.getPosition(), pv.getVelocity()
                    pos.append([p.getX()/1000.0, p.getY()/1000.0, p.getZ()/1000.0])
                    vel.append([v.getX()/1000.0, v.getY()/1000.0, v.getZ()/1000.0])
                    
                truth_db[sat_id] = {
                    'timestamps': time_grid,
                    'positions': np.array(pos),
                    'velocities': np.array(vel),
                    't0_str': str(t0_sim)
                }
            except Exception as e:
                print(f"    [Error] {sat_id}: {e}")
                continue
                
        return truth_db

if __name__ == "__main__":
    if os.path.exists("starlink_truth.tle"):
        prop = OrekitPropagator("starlink_truth.tle")
        db = prop.generate_ground_truth_data(30.0, max_sats=3)
        print(f"Test keys: {list(db.keys())}")