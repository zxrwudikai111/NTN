import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib


# 设置全局字体为中文（按你的系统情况选一个有的）
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题


# ============================
# 基本配置（按需改）
# ============================
csv_path = "analysis_aoe_results/aoe_analysis_data_tle2tle.csv"  # 你的 CSV 文件路径


beamwidth_deg = 5.0                 # Ka 波段波束宽度 (度)
pointing_frac = 0.1                 # 指向误差阈值 = 波束宽度的 1/10
pointing_thresh_deg = beamwidth_deg * pointing_frac  # 0.5 度

doppler_thresh_hz = 50_000          # 50 kHz 阈值
doppler_thresh_khz = doppler_thresh_hz / 1e3

# 斜距，用来把位置误差近似换成指向误差的代表性距离 (km)
slant_range_km = 1200.0

# ============================
# 3. 工具函数：寻找与水平线交点
# ============================
def find_first_intersection(x, y, y_thresh):
    """
    在离散点 (x, y) 中，查找与水平线 y = y_thresh 的第一次交点（线性插值）
    返回 (x_int, y_thresh)，如果没有交点则返回 (None, None)
    """
    x = np.asarray(x)
    y = np.asarray(y)

    if np.all(y < y_thresh) or np.all(y > y_thresh):
        return None, None

    for i in range(len(x) - 1):
        y1, y2 = y[i], y[i+1]
        x1, x2 = x[i], x[i+1]

        # 恰好有点在阈值线上
        if y1 == y_thresh:
            return x1, y_thresh
        if y2 == y_thresh:
            return x2, y_thresh

        # 检查是否跨越阈值
        if (y1 - y_thresh) * (y2 - y_thresh) < 0:
            # 线性插值
            x_int = x1 + (y_thresh - y1) * (x2 - x1) / (y2 - y1)
            return x_int, y_thresh

    return None, None

# ============================
# 4. 读数据并计算指向误差
# ============================
df = pd.read_csv(csv_path)
df = df.sort_values("AoE_hours")

# 位置第90百分位误差 -> 指向误差（度）
df["PointErr_P90_deg"] = np.degrees(df["PosErr_P90_km"] / slant_range_km)

# AoE 和两种误差
x_aoe = df["AoE_hours"].values
y_point = df["PointErr_P90_deg"].values
y_dopp_khz = (df["DopErr_P90_Hz"].values) / 1e3

# ============================
# 5. 图一：指向误差 vs 星历年龄
# ============================
x_int_p, y_int_p = find_first_intersection(x_aoe, y_point, pointing_thresh_deg)

plt.figure(figsize=(10, 6))
plt.plot(x_aoe, y_point, marker="o", linestyle="-",
         label="指向误差第90百分位")

# 横线1：接入失败阈值（0.5°）
plt.axhline(pointing_thresh_deg, linestyle="--", color="red",
            label=f"接入判据 <= {pointing_thresh_deg:.2f}°")

# 横线2：指向误差等于一条完整波束宽度（5°）
plt.axhline(beamwidth_deg, linestyle=":", color="orange",
            label=f"指向误差达到波束宽度 = {beamwidth_deg:.1f}°")

# 高亮 0.5° 阈值的交点并用中文标注
if x_int_p is not None:
    plt.scatter([x_int_p], [y_int_p], color="red", zorder=5)
    ax = plt.gca()

    if x_int_p is not None:
        # 交点位置仍然在数据坐标系
        ax.scatter([x_int_p], [y_int_p], color="red", zorder=5)

        ax.annotate(
            f"接入失败分界点：\n星历年龄 ≈ {x_int_p:.1f} 小时\n指向误差 ≈ {y_int_p:.2f}°",
            xy=(x_int_p, y_int_p),             # 箭头指向交点（数据坐标）
            xycoords="data",
            xytext=(0.04, 0.22),               # 文字框位置：坐标轴比例(0~1)
            textcoords="axes fraction",        # 说明 xytext 用的是坐标轴比例
            arrowprops=dict(arrowstyle="->", color="red"),
            fontsize=10,
            bbox=dict(
                boxstyle="round,pad=0.3",
                fc="white",
                ec="red",
                alpha=0.7,                     # 半透明一点
            ),
        )

else:
    plt.text(
        0.05, 0.95,
        "在当前星历年龄范围内，\n指向误差未达到接入失败阈值（0.5°）。",
        transform=plt.gca().transAxes,
        va="top", ha="left",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8),
    )

plt.xlabel("星历年龄（小时）")
plt.ylabel("指向误差第90百分位（度）")
plt.title(
    "星历时效对指向误差的影响\n"
    f"（波束宽度 = {beamwidth_deg:.1f}°，接入判据 <= {pointing_thresh_deg:.2f}°）"
)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="upper left")
plt.tight_layout()
plt.savefig("指向误差_星历时效.png", dpi=300)

# ============================
# 6. 图二：多普勒误差 vs 星历年龄
# ============================
x_int_d, y_int_d = find_first_intersection(x_aoe, y_dopp_khz, doppler_thresh_khz)

plt.figure(figsize=(10, 6))
plt.plot(x_aoe, y_dopp_khz, marker="s", linestyle="-",
         label="多普勒频率误差第90百分位")

plt.axhline(doppler_thresh_khz, linestyle="--", color="red",
            label=f"接入判据 <= {doppler_thresh_khz:.1f} kHz")

if x_int_d is not None:
    plt.scatter([x_int_d], [y_int_d], color="red", zorder=5)
    plt.annotate(
        f"\n星历年龄 ≈ {x_int_d:.1f} 小时\n多普勒误差 ≈ {y_int_d:.1f} kHz",
        xy=(x_int_d, y_int_d),
        xytext=(x_int_d + 5, y_int_d + 5),
        arrowprops=dict(arrowstyle="->", color="red"),
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="red", alpha=0.8),
    )
else:

    plt.text(
        0.95, 0.85,
        "在当前星历年龄范围内，\n多普勒误差未超过接入判据阈值（50 kHz）。",
        va="top", ha="right",
        transform=plt.gca().transAxes,
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8),
    )

plt.xlabel("星历年龄（小时）")
plt.ylabel("多普勒频率误差第90百分位（kHz）")
plt.title("星历时效对多普勒频率误差的影响\n（接入判据 <= 50 kHz）")
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="upper left")
plt.tight_layout()
plt.savefig("多普勒误差_星历时效.png", dpi=300)

print("两张中文图已生成：")
print("  指向误差_星历时效.png")
print("  多普勒误差_星历时效.png")
