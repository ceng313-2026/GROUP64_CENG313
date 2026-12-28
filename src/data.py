import os
import pandas as pd
import numpy as np

# Modelin kullanacağı gelişmiş özellik listesi (tek kaynak)
ADVANCED_FEATURE_COLS = [
    # Son kare kinematikleri (normalize edilmiş koordinatlar)
    "last_s", "last_a", "vx_norm", "vy_norm", "ox_norm", "oy_norm",
    "ax_est", "ay_est", "ds_last3", "ds_last5", "ddir_last3",
    "s_mean_last5", "s_std_last5", "a_mean_last5",
    # Topun düşüş noktası geometrisi ve yönelim
    "dx_to_ball", "dy_to_ball", "dist_to_ball_land",
    "ux_ball", "uy_ball", "vel_ball_dot", "vel_ball_cos", "vel_ball_perp",
    "orient_ball_cos", "ang_diff_dir_ball", "ang_diff_o_dir",
    # Saha sınırlarına ve bağlama dair özellikler
    "dist_sideline", "dist_endzone", "is_offense",
    "is_targeted_receiver", "is_def_coverage", "pos_code", "has_ball_land",
    # Rakip / takım arkadaşı etkileşim (spatial context)
    "dist_nearest_opp", "dx_nearest_opp", "dy_nearest_opp",
    "dist_nearest_mate", "opp_dist_to_ball_min", "def_advantage",
    "n_opp_within_3y", "n_opp_within_5y",
    # Zaman ufku ve fizik etkileşim terimleri
    "dt", "dt_sq", "sqrt_dt", "total_dt", "flight_progress", "remaining_dt",
    "req_speed_to_ball", "speed_ratio",
    "vx_dt", "vy_dt", "ax_dt2", "ay_dt2", "acc_along_dir_dt2",
    "dist_kin_to_ball", "frac_dx_ball", "frac_dy_ball",
    "blend_dx", "blend_dy", "vel_ball_proj_dt", "dx_ball_dt", "dy_ball_dt"
]

POS_MAP = {
    "WR": 1, "TE": 2, "RB": 3, "FB": 3, "QB": 4,
    "CB": 5, "DB": 5, "SS": 6, "FS": 7, "S": 7,
    "ILB": 8, "OLB": 9, "MLB": 10, "LB": 10
}


def load_week_data(data_dir: str, week: int = 1):
    """Belirtilen haftanın input ve output tracking verilerini yükler."""
    input_path = os.path.join(data_dir, "train", f"input_2023_w{week:02d}.csv")
    output_path = os.path.join(data_dir, "train", f"output_2023_w{week:02d}.csv")

    if not os.path.exists(input_path):
        input_path = os.path.join(data_dir, f"input_2023_w{week:02d}.csv")
        output_path = os.path.join(data_dir, f"output_2023_w{week:02d}.csv")

    df_in = pd.read_csv(input_path)
    df_out = pd.read_csv(output_path)
    return df_in, df_out


def _downcast_floats(df: pd.DataFrame) -> pd.DataFrame:
    """Colab RAM kullanımını düşürmek için float64 sütunlarını float32 yapar."""
    float_cols = df.select_dtypes(include=["float64"]).columns
    for col in float_cols:
        df[col] = df[col].astype("float32")
    return df


def load_multiple_weeks(data_dir: str, weeks: list):
    """Birden fazla haftayı RAM dostu şekilde tek tabloda birleştirir."""
    in_list, out_list = [], []
    for w in weeks:
        try:
            df_in, df_out = load_week_data(data_dir, week=w)
            in_list.append(_downcast_floats(df_in))
            out_list.append(_downcast_floats(df_out))
            print(f"Loaded week {w:02d}: input={len(df_in):,}, output={len(df_out):,}")
        except FileNotFoundError:
            print(f"Warning: Week {w:02d} not found, skipping.")

    if not in_list:
        raise FileNotFoundError(f"No training week CSV files found in {data_dir}")

    return pd.concat(in_list, ignore_index=True), pd.concat(out_list, ignore_index=True)


def get_dataset_summary(df_in: pd.DataFrame, df_out: pd.DataFrame) -> dict:
    """Veri setinin temel istatistiklerini döndürür."""
    pred_mask = (
        df_in["player_to_predict"].astype(str).str.lower() == "true"
        if "player_to_predict" in df_in.columns
        else pd.Series(True, index=df_in.index)
    )
    return {
        "input_rows": len(df_in),
        "output_rows": len(df_out),
        "unique_games": int(df_in["game_id"].nunique()),
        "unique_plays": int(df_in.groupby(["game_id", "play_id"]).ngroups),
        "unique_players": int(df_in["nfl_id"].nunique()),
        "players_to_predict": int(df_in.loc[pred_mask, "nfl_id"].nunique()),
        "missing_values_in": int(df_in.isnull().sum().sum()),
        "missing_values_out": int(df_out.isnull().sum().sum()),
    }


def _angular_diff_deg(a, b):
    """İki açı (derece) arasındaki en kısa yönlü farkı [-180, 180] aralığında döndürür."""
    return ((a - b + 180.0) % 360.0) - 180.0


def prepare_baseline_features(df_in: pd.DataFrame, df_out: pd.DataFrame = None, is_train: bool = True) -> pd.DataFrame:
    """Assignment 1 baseline modellerinin kullandığı temel kinematik özellikleri hazırlar."""
    if "player_to_predict" in df_in.columns:
        mask = df_in["player_to_predict"].astype(str).str.lower() == "true"
        df_in_pred = df_in[mask].copy()
        if df_in_pred.empty:
            df_in_pred = df_in.copy()
    else:
        df_in_pred = df_in.copy()

    last_frames = (
        df_in_pred.sort_values("frame_id")
        .groupby(["game_id", "play_id", "nfl_id"], as_index=False)
        .last()
    )

    dir_rad = np.deg2rad(last_frames["dir"].fillna(0.0))
    last_frames["vx"] = last_frames["s"].fillna(0.0) * np.sin(dir_rad)
    last_frames["vy"] = last_frames["s"].fillna(0.0) * np.cos(dir_rad)

    if "ball_land_x" in last_frames.columns and "ball_land_y" in last_frames.columns:
        last_frames["dx_to_ball"] = last_frames["ball_land_x"].fillna(60.0) - last_frames["x"]
        last_frames["dy_to_ball"] = last_frames["ball_land_y"].fillna(26.65) - last_frames["y"]
        last_frames["dist_to_ball_land"] = np.hypot(last_frames["dx_to_ball"], last_frames["dy_to_ball"])
    else:
        last_frames["dist_to_ball_land"] = 0.0
        last_frames["dx_to_ball"] = 0.0
        last_frames["dy_to_ball"] = 0.0

    last_frames = last_frames.rename(columns={
        "x": "last_x", "y": "last_y", "s": "last_s",
        "a": "last_a", "dir": "last_dir", "o": "last_o",
        "frame_id": "last_frame_id"
    })

    keep_cols = [
        "game_id", "play_id", "nfl_id", "last_frame_id",
        "last_x", "last_y", "last_s", "last_a", "last_dir", "last_o",
        "vx", "vy", "dist_to_ball_land", "dx_to_ball", "dy_to_ball"
    ]
    for col in ["ball_land_x", "ball_land_y", "player_position", "player_side"]:
        if col in last_frames.columns:
            keep_cols.append(col)

    last_frames = last_frames[keep_cols]

    if df_out is not None:
        out = df_out.copy()
        out["_row_order"] = np.arange(len(out))
        out_min_frame = out.groupby(["game_id", "play_id", "nfl_id"])["frame_id"].transform("min")
        out["_is_reset"] = (out_min_frame <= 1)

        merged = pd.merge(
            out,
            last_frames,
            on=["game_id", "play_id", "nfl_id"],
            how="left"
        ).sort_values("_row_order").reset_index(drop=True)

        frames_ahead = np.where(
            merged["_is_reset"],
            merged["frame_id"],
            merged["frame_id"] - merged["last_frame_id"].fillna(0)
        )
        merged["frames_ahead"] = np.clip(frames_ahead, 1, 150)
        merged["dt"] = merged["frames_ahead"] * 0.1
        merged = merged.drop(columns=["_row_order", "_is_reset"])
        return merged

    return last_frames


def _compute_spatial_context(last_all: pd.DataFrame) -> pd.DataFrame:
    """
    Her oyunun son karesindeki TÜM oyuncuları (saha içi ~22 oyuncu) kullanarak
    en yakın rakip, en yakın takım arkadaşı ve top düşüş noktasına göre avantaj hesaplar.
    """
    has_side = "player_side" in last_all.columns
    rows_g, rows_p, rows_n = [], [], []
    d_opp, dx_opp, dy_opp, d_mate = [], [], [], []
    opp_ball_min_list, def_adv_list = [], []
    n_opp_3, n_opp_5 = [], []

    for (gid, pid), grp in last_all.groupby(["game_id", "play_id"], sort=False):
        xs = grp["x_norm"].fillna(60.0).to_numpy(dtype=np.float32)
        ys = grp["y_norm"].fillna(26.65).to_numpy(dtype=np.float32)
        ids = grp["nfl_id"].to_numpy()
        bxs = grp["bx_norm"].fillna(60.0).to_numpy(dtype=np.float32)
        bys = grp["by_norm"].fillna(26.65).to_numpy(dtype=np.float32)
        sides = (
            grp["player_side"].fillna("Unknown").astype(str).to_numpy()
            if has_side else np.full(len(grp), "Unknown")
        )

        n = len(xs)
        dx_mat = xs[None, :] - xs[:, None]
        dy_mat = ys[None, :] - ys[:, None]
        dist_mat = np.hypot(dx_mat, dy_mat)
        np.fill_diagonal(dist_mat, np.inf)

        ball_dists = np.hypot(bxs - xs, bys - ys)

        for i in range(n):
            rows_g.append(gid)
            rows_p.append(pid)
            rows_n.append(ids[i])

            if has_side and sides[i] != "Unknown":
                opp_mask = (sides != sides[i]) & (sides != "Unknown")
                mate_mask = (sides == sides[i])
            else:
                opp_mask = np.ones(n, dtype=bool)
                mate_mask = np.zeros(n, dtype=bool)
            opp_mask[i] = False
            mate_mask[i] = False

            if np.any(opp_mask):
                opp_dists = np.where(opp_mask, dist_mat[i], np.inf)
                j = int(np.argmin(opp_dists))
                d_opp.append(float(opp_dists[j]))
                dx_opp.append(float(dx_mat[i, j]))
                dy_opp.append(float(dy_mat[i, j]))
                n_opp_3.append(int(np.sum(opp_dists <= 3.0)))
                n_opp_5.append(int(np.sum(opp_dists <= 5.0)))
                obm = float(np.min(ball_dists[opp_mask]))
                opp_ball_min_list.append(obm)
                def_adv_list.append(float(ball_dists[i] - obm))
            else:
                d_opp.append(15.0)
                dx_opp.append(0.0)
                dy_opp.append(0.0)
                n_opp_3.append(0)
                n_opp_5.append(0)
                opp_ball_min_list.append(float(ball_dists[i]))
                def_adv_list.append(0.0)

            if np.any(mate_mask):
                mate_dists = np.where(mate_mask, dist_mat[i], np.inf)
                d_mate.append(float(np.min(mate_dists)))
            else:
                d_mate.append(15.0)

    return pd.DataFrame({
        "game_id": rows_g,
        "play_id": rows_p,
        "nfl_id": rows_n,
        "dist_nearest_opp": d_opp,
        "dx_nearest_opp": dx_opp,
        "dy_nearest_opp": dy_opp,
        "dist_nearest_mate": d_mate,
        "opp_dist_to_ball_min": opp_ball_min_list,
        "def_advantage": def_adv_list,
        "n_opp_within_3y": n_opp_3,
        "n_opp_within_5y": n_opp_5,
    })


def prepare_advanced_features(df_in: pd.DataFrame, df_out: pd.DataFrame = None) -> pd.DataFrame:
    """
    Assignment 2 için gelişmiş özellik mühendisliği pipeline'ı:
    - Oyun yönü normalizasyonu (her hücum soldan sağa oynayacak şekilde)
    - Son 5 karedeki hız/ivme/yön değişim dinamikleri
    - Topun düşeceği noktaya göre takip açıları ve hizalama vektörleri
    - Saha içi çoklu oyuncu etkileşim mesafeleri (spatial context)
    - Zaman ufku (flight_progress) ve fiziksel yer değiştirme etkileşimleri
    """
    df = df_in.copy()

    # Oyun yönü normalizasyonu (180 derece dönüş: play_direction == 'left')
    if "play_direction" in df.columns:
        is_flipped = df["play_direction"].astype(str).str.lower() == "left"
    else:
        is_flipped = pd.Series(False, index=df.index)
    df["is_flipped"] = is_flipped.astype(np.int8)

    df["x_norm"] = np.where(is_flipped, 120.0 - df["x"], df["x"])
    df["y_norm"] = np.where(is_flipped, 53.3 - df["y"], df["y"])
    dir_raw = df["dir"].fillna(0.0)
    o_raw = df["o"].fillna(0.0)
    df["dir_norm"] = np.where(is_flipped, (dir_raw + 180.0) % 360.0, dir_raw)
    df["o_norm"] = np.where(is_flipped, (o_raw + 180.0) % 360.0, o_raw)

    s_raw = df["s"].fillna(0.0)
    df["vx_norm"] = s_raw * np.sin(np.deg2rad(df["dir_norm"]))
    df["vy_norm"] = s_raw * np.cos(np.deg2rad(df["dir_norm"]))

    has_ball = ("ball_land_x" in df.columns) and ("ball_land_y" in df.columns)
    if has_ball:
        bx_raw = df["ball_land_x"].fillna(60.0)
        by_raw = df["ball_land_y"].fillna(26.65)
        df["bx_norm"] = np.where(is_flipped, 120.0 - bx_raw, bx_raw)
        df["by_norm"] = np.where(is_flipped, 53.3 - by_raw, by_raw)
    else:
        df["bx_norm"] = 60.0
        df["by_norm"] = 26.65

    df = df.sort_values(["game_id", "play_id", "nfl_id", "frame_id"]).reset_index(drop=True)

    # Spatial context için TÜM oyuncuların son karesini al
    last_all = df.groupby(["game_id", "play_id", "nfl_id"], as_index=False).last()
    spatial_df = _compute_spatial_context(last_all)

    # Tahmin edilecek oyuncuları filtrele
    if "player_to_predict" in df.columns:
        pred_mask = df["player_to_predict"].astype(str).str.lower() == "true"
        df_pred = df[pred_mask].copy()
        if df_pred.empty:
            df_pred = df.copy()
    else:
        df_pred = df.copy()

    # Son kareler arası hız/ivme değişimleri (gecikmeli özellikler)
    g = df_pred.groupby(["game_id", "play_id", "nfl_id"], sort=False)
    df_pred["vx_lag1"] = g["vx_norm"].shift(1)
    df_pred["vy_lag1"] = g["vy_norm"].shift(1)
    df_pred["frame_lag1"] = g["frame_id"].shift(1)
    df_pred["s_lag3"] = g["s"].shift(3)
    df_pred["s_lag5"] = g["s"].shift(5)
    df_pred["dir_lag3"] = g["dir_norm"].shift(3)

    dt_lag1 = (df_pred["frame_id"] - df_pred["frame_lag1"]).clip(lower=1) * 0.1
    df_pred["ax_est"] = ((df_pred["vx_norm"] - df_pred["vx_lag1"]) / dt_lag1).fillna(0.0).clip(-15.0, 15.0)
    df_pred["ay_est"] = ((df_pred["vy_norm"] - df_pred["vy_lag1"]) / dt_lag1).fillna(0.0).clip(-15.0, 15.0)
    df_pred["ds_last3"] = (df_pred["s"].fillna(0.0) - df_pred["s_lag3"].fillna(df_pred["s"].fillna(0.0))).fillna(0.0)
    df_pred["ds_last5"] = (df_pred["s"].fillna(0.0) - df_pred["s_lag5"].fillna(df_pred["s"].fillna(0.0))).fillna(0.0)
    df_pred["ddir_last3"] = _angular_diff_deg(
        df_pred["dir_norm"], df_pred["dir_lag3"].fillna(df_pred["dir_norm"])
    )

    # Son 5 kare özet istatistikleri
    tail5 = df_pred.groupby(["game_id", "play_id", "nfl_id"], sort=False).tail(5)
    tail5_stats = tail5.groupby(["game_id", "play_id", "nfl_id"], as_index=False).agg(
        s_mean_last5=("s", "mean"),
        s_std_last5=("s", "std"),
        a_mean_last5=("a", "mean"),
    )
    tail5_stats["s_std_last5"] = tail5_stats["s_std_last5"].fillna(0.0)
    tail5_stats["s_mean_last5"] = tail5_stats["s_mean_last5"].fillna(0.0)
    tail5_stats["a_mean_last5"] = tail5_stats["a_mean_last5"].fillna(0.0)

    # Her oyuncunun pas atıldığı son karesi
    last_frames = df_pred.groupby(["game_id", "play_id", "nfl_id"], as_index=False).last()
    last_frames = last_frames.merge(tail5_stats, on=["game_id", "play_id", "nfl_id"], how="left")
    last_frames = last_frames.merge(spatial_df, on=["game_id", "play_id", "nfl_id"], how="left")

    last_frames = last_frames.rename(columns={
        "x": "last_x", "y": "last_y",
        "x_norm": "last_x_norm", "y_norm": "last_y_norm",
        "s": "last_s", "a": "last_a",
        "frame_id": "last_frame_id"
    })
    last_frames["last_s"] = last_frames["last_s"].fillna(0.0)
    last_frames["last_a"] = last_frames["last_a"].fillna(0.0)

    # Yönelim birim vektörleri
    last_frames["ox_norm"] = np.sin(np.deg2rad(last_frames["o_norm"]))
    last_frames["oy_norm"] = np.cos(np.deg2rad(last_frames["o_norm"]))

    # Topun düşüş noktası geometrisi
    last_frames["dx_to_ball"] = last_frames["bx_norm"] - last_frames["last_x_norm"]
    last_frames["dy_to_ball"] = last_frames["by_norm"] - last_frames["last_y_norm"]
    last_frames["dist_to_ball_land"] = np.hypot(last_frames["dx_to_ball"], last_frames["dy_to_ball"])
    last_frames["ux_ball"] = last_frames["dx_to_ball"] / (last_frames["dist_to_ball_land"] + 1e-5)
    last_frames["uy_ball"] = last_frames["dy_to_ball"] / (last_frames["dist_to_ball_land"] + 1e-5)

    last_frames["vel_ball_dot"] = (
        last_frames["vx_norm"] * last_frames["ux_ball"] +
        last_frames["vy_norm"] * last_frames["uy_ball"]
    )
    last_frames["vel_ball_cos"] = last_frames["vel_ball_dot"] / (last_frames["last_s"] + 1e-5)
    last_frames["vel_ball_perp"] = (
        last_frames["vx_norm"] * (-last_frames["uy_ball"]) +
        last_frames["vy_norm"] * last_frames["ux_ball"]
    )
    last_frames["orient_ball_cos"] = (
        last_frames["ox_norm"] * last_frames["ux_ball"] +
        last_frames["oy_norm"] * last_frames["uy_ball"]
    )
    angle_to_ball = (np.rad2deg(np.arctan2(last_frames["dx_to_ball"], last_frames["dy_to_ball"])) + 360.0) % 360.0
    last_frames["ang_diff_dir_ball"] = np.abs(_angular_diff_deg(last_frames["dir_norm"], angle_to_ball))
    last_frames["ang_diff_o_dir"] = np.abs(_angular_diff_deg(last_frames["o_norm"], last_frames["dir_norm"]))

    # Saha sınır mesafeleri ve oyuncu rol/pozisyon bayrakları
    last_frames["dist_sideline"] = np.minimum(last_frames["last_y_norm"], 53.3 - last_frames["last_y_norm"])
    last_frames["dist_endzone"] = np.minimum(last_frames["last_x_norm"], 120.0 - last_frames["last_x_norm"])
    last_frames["has_ball_land"] = np.int8(1 if has_ball else 0)

    if "player_side" in last_frames.columns:
        last_frames["is_offense"] = (last_frames["player_side"].astype(str) == "Offense").astype(np.int8)
    else:
        last_frames["is_offense"] = np.int8(0)

    if "player_role" in last_frames.columns:
        last_frames["is_targeted_receiver"] = (last_frames["player_role"].astype(str) == "Targeted Receiver").astype(np.int8)
        last_frames["is_def_coverage"] = (last_frames["player_role"].astype(str) == "Defensive Coverage").astype(np.int8)
    else:
        last_frames["is_targeted_receiver"] = np.int8(0)
        last_frames["is_def_coverage"] = np.int8(0)

    if "player_position" in last_frames.columns:
        last_frames["pos_code"] = last_frames["player_position"].map(POS_MAP).fillna(0).astype(np.int8)
    else:
        last_frames["pos_code"] = np.int8(0)

    keep_cols = [
        "game_id", "play_id", "nfl_id", "last_frame_id", "is_flipped",
        "last_x", "last_y", "last_x_norm", "last_y_norm",
        "bx_norm", "by_norm",
        "last_s", "last_a", "vx_norm", "vy_norm", "ox_norm", "oy_norm",
        "ax_est", "ay_est", "ds_last3", "ds_last5", "ddir_last3",
        "s_mean_last5", "s_std_last5", "a_mean_last5",
        "dx_to_ball", "dy_to_ball", "dist_to_ball_land",
        "ux_ball", "uy_ball", "vel_ball_dot", "vel_ball_cos", "vel_ball_perp",
        "orient_ball_cos", "ang_diff_dir_ball", "ang_diff_o_dir",
        "dist_sideline", "dist_endzone", "is_offense",
        "is_targeted_receiver", "is_def_coverage", "pos_code", "has_ball_land",
        "dist_nearest_opp", "dx_nearest_opp", "dy_nearest_opp",
        "dist_nearest_mate", "opp_dist_to_ball_min", "def_advantage",
        "n_opp_within_3y", "n_opp_within_5y",
    ]
    if "num_frames_output" in last_frames.columns:
        keep_cols.append("num_frames_output")
    if "player_position" in last_frames.columns:
        keep_cols.append("player_position")

    last_frames = last_frames[keep_cols]

    if df_out is None:
        return last_frames

    out = df_out.copy()
    out["_row_order"] = np.arange(len(out))
    grp_out = out.groupby(["game_id", "play_id", "nfl_id"])["frame_id"]
    out["_out_min_frame"] = grp_out.transform("min")
    out["_out_max_frame"] = grp_out.transform("max")

    merged = pd.merge(
        out,
        last_frames,
        on=["game_id", "play_id", "nfl_id"],
        how="left"
    ).sort_values("_row_order").reset_index(drop=True)

    is_reset = (merged["_out_min_frame"] <= 1)
    frames_ahead = np.where(
        is_reset,
        merged["frame_id"],
        merged["frame_id"] - merged["last_frame_id"].fillna(0)
    )
    merged["frames_ahead"] = np.clip(frames_ahead, 1, 150)
    merged["dt"] = merged["frames_ahead"].astype(np.float32) * 0.1
    merged["dt_sq"] = merged["dt"] ** 2
    merged["sqrt_dt"] = np.sqrt(merged["dt"])

    # Toplam havada kalma süresi
    derived_total_frames = np.where(
        is_reset,
        merged["_out_max_frame"],
        merged["_out_max_frame"] - merged["last_frame_id"].fillna(0)
    )
    if "num_frames_output" in merged.columns:
        nfo = merged["num_frames_output"].fillna(0)
        total_frames = np.where(nfo > 0, nfo, derived_total_frames)
    else:
        total_frames = derived_total_frames

    total_frames = np.maximum(total_frames, merged["frames_ahead"])
    merged["total_dt"] = np.clip(total_frames, 1, 150).astype(np.float32) * 0.1
    merged["flight_progress"] = np.clip(merged["dt"] / (merged["total_dt"] + 1e-5), 0.0, 1.0)
    merged["remaining_dt"] = np.maximum(merged["total_dt"] - merged["dt"], 0.0)

    merged["req_speed_to_ball"] = merged["dist_to_ball_land"] / (merged["total_dt"] + 1e-5)
    merged["speed_ratio"] = merged["last_s"] / (merged["req_speed_to_ball"] + 0.5)

    # Dinamik fizik & zaman etkileşim terimleri
    merged["vx_dt"] = merged["vx_norm"] * merged["dt"]
    merged["vy_dt"] = merged["vy_norm"] * merged["dt"]
    merged["ax_dt2"] = 0.5 * merged["ax_est"] * merged["dt_sq"]
    merged["ay_dt2"] = 0.5 * merged["ay_est"] * merged["dt_sq"]
    merged["acc_along_dir_dt2"] = 0.5 * merged["last_a"] * merged["dt_sq"]

    merged["dist_kin_to_ball"] = np.hypot(
        merged["bx_norm"] - (merged["last_x_norm"] + merged["vx_dt"]),
        merged["by_norm"] - (merged["last_y_norm"] + merged["vy_dt"])
    )
    merged["frac_dx_ball"] = merged["dx_to_ball"] * merged["flight_progress"]
    merged["frac_dy_ball"] = merged["dy_to_ball"] * merged["flight_progress"]
    merged["blend_dx"] = (1.0 - merged["flight_progress"]) * merged["vx_dt"] + merged["flight_progress"] * merged["frac_dx_ball"]
    merged["blend_dy"] = (1.0 - merged["flight_progress"]) * merged["vy_dt"] + merged["flight_progress"] * merged["frac_dy_ball"]
    merged["vel_ball_proj_dt"] = merged["vel_ball_dot"] * merged["dt"]
    merged["dx_ball_dt"] = merged["dx_to_ball"] * merged["dt"]
    merged["dy_ball_dt"] = merged["dy_to_ball"] * merged["dt"]

    # Eğitim/doğrulama hedefleri (normalize edilmiş yer değiştirme)
    if "x" in merged.columns and "y" in merged.columns:
        is_f = merged["is_flipped"].fillna(0).astype(bool)
        merged["x_norm"] = np.where(is_f, 120.0 - merged["x"], merged["x"])
        merged["y_norm"] = np.where(is_f, 53.3 - merged["y"], merged["y"])
        merged["y_target_dx"] = merged["x_norm"] - merged["last_x_norm"]
        merged["y_target_dy"] = merged["y_norm"] - merged["last_y_norm"]

    merged = merged.drop(columns=["_row_order", "_out_min_frame", "_out_max_frame"])
    return merged
