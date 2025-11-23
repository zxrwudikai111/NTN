# check_truth_coverage.py
"""
诊断脚本：检查用户 TLE 文件中的卫星是否全部被真值库 (pkl) 覆盖
"""
import pickle
import os
import sys

# ================= 配置区域 =================
# 1. 真值数据库路径 (由 main.py 或 generate_hpop_truth 生成)
TRUTH_DB_PATH = 'truth_data/hpop_truth_cache.pkl'

# 2. 你想检查的那个用户星历文件 (从你刚才的运行日志里挑一个报错或跑过的)
# 例如: 'starlink_clean_tle/starlink_20241226_1833_1380.txt'
USER_TLE_PATH = 'starlink_clean_tle\starlink_20241229_1233_1282.txt' 
# ===========================================

def check_coverage():
    print("="*60)
    print("   真值覆盖率自查工具")
    print("="*60)

    # 1. 加载真值数据库
    if not os.path.exists(TRUTH_DB_PATH):
        print(f"[Error] 真值文件不存在: {TRUTH_DB_PATH}")
        print("请先运行一次主程序生成缓存，或检查路径。")
        return

    print(f"正在加载真值库: {TRUTH_DB_PATH} ...")
    try:
        with open(TRUTH_DB_PATH, 'rb') as f:
            truth_db = pickle.load(f)
    except Exception as e:
        print(f"[Error] 无法读取真值库: {e}")
        return

    truth_keys = set(truth_db.keys())
    print(f"-> 真值库加载成功，共包含 {len(truth_keys)} 颗卫星数据。")
    
    # 打印前几个 Key 供格式确认
    sample_keys = list(truth_keys)[:5]
    print(f"-> Key 格式示例: {sample_keys}")

    # 2. 遍历用户 TLE 文件
    if not os.path.exists(USER_TLE_PATH):
        print(f"[Error] 用户星历文件不存在: {USER_TLE_PATH}")
        return

    print(f"\n正在扫描用户星历: {USER_TLE_PATH} ...")
    
    total_user_sats = 0
    found_count = 0
    missing_ids = []
    
    with open(USER_TLE_PATH, 'r') as f:
        lines = f.readlines()

    # TLE 解析逻辑
    for line in lines:
        line = line.strip()
        if line.startswith('1 '):
            total_user_sats += 1
            
            # 提取卫星编号 (第2-7位)
            # 例如: "1 44713U ..." -> "44713"
            sat_num_str = line[2:7].strip()
            
            try:
                # Orekit 通常使用整数 ID，去除前导零
                sat_id_int = int(sat_num_str)
                # 拼接成 main.py 中使用的 Key 格式
                target_key = f"SAT_{sat_id_int}"
                
                if target_key in truth_keys:
                    found_count += 1
                else:
                    missing_ids.append(target_key)
                    
            except ValueError:
                print(f"[Warning] 无法解析卫星编号: '{sat_num_str}'")

    # 3. 输出统计报告
    print("\n" + "-"*30)
    print("统计结果")
    print("-"*30)
    print(f"用户星历卫星总数: {total_user_sats}")
    print(f"真值库覆盖数量  : {found_count}")
    print(f"缺失数量 (Missing): {len(missing_ids)}")
    
    if total_user_sats > 0:
        coverage_rate = (found_count / total_user_sats) * 100
        print(f"覆盖率: {coverage_rate:.2f}%")
    
    print("-"*30)

    # 4. 诊断结论
    if len(missing_ids) == 0:
        print("✅ 检查通过！所有用户卫星都在真值库中。")
        print("如果此时仿真成功率仍为 100%，请检查 entities.py 中的误差注入逻辑是否被其他条件跳过。")
    else:
        print("❌ 检查发现缺失！")
        print(f"警告: 有 {len(missing_ids)} 颗卫星在真值库中找不到。")
        print("示例缺失 ID:", missing_ids[:10])
        print("\n[结论] 这就是为什么你的仿真成功率是 100% 的原因。")
        print("当 main.py 找不到这些 ID 时，默认使用了 SGP4 估算值作为真值 (Error=0)。")
        print("建议: 请在 main.py 中启用我之前给出的 'sat_id in truth_db' 过滤逻辑。")

if __name__ == "__main__":
    check_coverage()