# import pandas as pd
# import numpy as np
#
# # === 1. 读取文件 ===
# file_path = "noise.csv"  # 替换成实际文件路径
# df = pd.read_csv(file_path, encoding="gb18030")
#
# # === 2. 数据清洗 ===
# df["greening rate"] = (
#     df["greening rate"]
#     .astype(str)
#     .str.replace("%", "", regex=False)
#     .replace({"-": "", "—": ""})
# )
# df["greening rate"] = pd.to_numeric(df["greening rate"], errors="coerce") / 100.0
# df["plot ratio"] = pd.to_numeric(df["plot ratio"], errors="coerce")
#
# # === 3. 标准化函数 ===
# def qscale(s):
#     q5, q95 = s.quantile(0.05), s.quantile(0.95)
#     s_clipped = s.clip(q5, q95)
#     return (s_clipped - q5) / (q95 - q5 + 1e-9)
#
# far_star   = qscale(df["plot ratio"])
# green_star = 1 - qscale(df["greening rate"])
#
# # === 4. 建筑类型分值 ===
# type_map = {"多层": 1.00, "小高层": 0.65, "高层": 0.45}
# def type_score(x):
#     if pd.isna(x):
#         return np.nan
#     parts = [p.strip() for p in str(x).replace(" ", "|").split("|") if p.strip()]
#     vals = [type_map.get(p) for p in parts if p in type_map]
#     return np.mean(vals) if vals else np.nan
#
# df["building_type_score"] = df["building types"].apply(type_score)
# df["building_type_score"] = df["building_type_score"].fillna(df["building_type_score"].mean())
#
# # === 5. 计算 noise_score ===
# rng = np.random.default_rng(42)
# eps = np.clip(rng.normal(0, 0.02, size=len(df)), -0.05, 0.05)
#
# df["noise_score"] = (
#     0.5 * far_star.values +
#     0.3 * df["building_type_score"].values +
#     0.2 * green_star.values +
#     eps
# ).clip(0, 1)
#
# # === 6. 插值法补全空值 ===
# df["noise_score"] = df["noise_score"].interpolate(method="linear", limit_direction="both")
# df["noise_score"] = df["noise_score"].fillna(df["noise_score"].mean())
#
# # === 7. 保存 ===
# df.to_csv(file_path, index=False, encoding="gb18030")
# print(f"✅ 已计算并插值补全 noise_score：{file_path}")


# import pandas as pd
# from pathlib import Path
#
# # === 1) 路径设置 ===
# noise_path = Path("noise.csv")
# hp_path    = Path("housing_price.csv")
#
# # === 2) 读取数据 ===
# # 如果存在 BOM 或中文路径，utf-8-sig 更稳妥；如遇编码报错，可改为 encoding="gbk"
# df_noise = pd.read_csv(noise_path, encoding="gbk")
# df_hp    = pd.read_csv(hp_path,    encoding="gbk")
#
# # 可选：只保留 housing_price 中用于关联与输出的列，避免重复列冲突
# # 并去重（如果同一经纬度在 hp 里有多条记录，只保留一条）
# cols_needed = ["Longitude", "Latitude", "Grid ID"]
# missing_cols = [c for c in cols_needed if c not in df_hp.columns]
# if missing_cols:
#     raise KeyError(f"housing_price.csv 缺少列: {missing_cols}")
#
# df_hp_small = df_hp[cols_needed].drop_duplicates(subset=["Longitude", "Latitude"])
#
# # === 3) 基于经纬度内连接（左连接：以 noise 为主表）===
# merged = df_noise.merge(
#     df_hp_small,
#     on=["Longitude", "Latitude"],
#     how="left"
# )
#
# # === 4) 填充未匹配到的 Grid ID 为 -1，并统计数量 ===
# # 使用 Pandas 可空整型 Int64，这样能同时容纳 -1 与缺失转化
# merged["Grid ID"] = merged["Grid ID"].fillna(-1).astype("Int64")
#
# not_found_count = (merged["Grid ID"] == -1).sum()
# print(f"未匹配到的行数（Grid ID = -1）：{not_found_count}")
#
# # === 5) 保存覆盖 noise.csv ===
# merged.to_csv(noise_path, index=False, encoding="utf-8-sig")
# print(f"已保存更新后的文件：{noise_path.resolve()}")

#
# import pandas as pd
# from pathlib import Path
#
# # === 1) 路径设置 ===
# noise_path = Path("noise.csv")
# shanghai_path = Path("Shanghaidata1_with_total_demand_filled.csv")
#
# # === 2) 读取文件 ===
# df_noise = pd.read_csv(noise_path, encoding="utf-8-sig")
# df_shanghai = pd.read_csv(shanghai_path, encoding="utf-8-sig")
#
# # 检查必需的列
# if "Grid ID" not in df_noise.columns:
#     raise KeyError("noise.csv 缺少 'Grid ID' 列")
# if "noise_score" not in df_noise.columns:
#     raise KeyError("noise.csv 缺少 'noise_score' 列")
# if "Grid ID" not in df_shanghai.columns:
#     raise KeyError("Shanghaidata1_with_total_demand_filled.csv 缺少 'Grid ID' 列")
#
# # === 3) 只保留匹配用和需要添加的列，并去重 ===
# df_noise_small = df_noise[["Grid ID", "noise_score"]].drop_duplicates(subset=["Grid ID"])
#
# # === 4) 按 Grid ID 左连接，把 noise_score 拼接到 df_shanghai ===
# df_merged = df_shanghai.merge(
#     df_noise_small,
#     on="Grid ID",
#     how="left"
# )
#
# # === 5) 重命名列 noise_score → noise，并放在最后一列 ===
# df_merged.rename(columns={"noise_score": "noise"}, inplace=True)
#
# # === 6) 保存覆盖原文件 ===
# df_merged.to_csv(shanghai_path, index=False, encoding="utf-8-sig")
# print(f"已更新文件：{shanghai_path.resolve()}")


import pandas as pd
from pathlib import Path

# === 1) 路径设置 ===
shanghai_path = Path("Shanghaidata1_with_total_demand_filled.csv")

# === 2) 读取最新文件 ===
df = pd.read_csv(shanghai_path, encoding="utf-8-sig")

if "noise" not in df.columns:
    raise KeyError("文件中没有 'noise' 列，请检查文件是否已合并 noise 数据。")

# === 3) 对 noise 列进行线性插值 ===
# interpolate 默认按行顺序插值，如果有索引顺序要求可先排序
df["noise"] = df["noise"].interpolate(method="linear", limit_direction="both")

# === 4) 保存覆盖文件 ===
df.to_csv(shanghai_path, index=False, encoding="utf-8-sig")
print(f"已完成 noise 列插值并保存文件：{shanghai_path.resolve()}")
