import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd


def set_plot_style():
    """Grafikler için standart görsel tema ayarlar."""
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams["figure.figsize"] = (12, 6)
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 12


def plot_kinematic_distributions(df_in: pd.DataFrame):
    """Hız (s), İvme (a), Yönelim (o) ve Hareket Yönü (dir) dağılımlarını çizer."""
    set_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    sns.histplot(df_in["s"].dropna(), bins=40, kde=True, ax=axes[0, 0], color="royalblue")
    axes[0, 0].set_title("Speed (s) Distribution [yards/sec]")

    sns.histplot(df_in["a"].dropna(), bins=40, kde=True, ax=axes[0, 1], color="crimson")
    axes[0, 1].set_title("Acceleration (a) Distribution [yards/sec²]")

    sns.histplot(df_in["dir"].dropna(), bins=36, kde=False, ax=axes[1, 0], color="seagreen")
    axes[1, 0].set_title("Motion Direction (dir) Distribution [degrees]")

    sns.histplot(df_in["o"].dropna(), bins=36, kde=False, ax=axes[1, 1], color="darkorange")
    axes[1, 1].set_title("Player Orientation (o) Distribution [degrees]")

    plt.tight_layout()
    plt.show()


def plot_position_speeds(df_in: pd.DataFrame):
    """Oyuncu pozisyonlarına göre hız dağılımlarını kutu grafiği ile gösterir."""
    if "player_position" not in df_in.columns:
        return
    set_plot_style()
    plt.figure(figsize=(14, 6))
    order = df_in.groupby("player_position")["s"].median().sort_values(ascending=False).index
    sns.boxplot(data=df_in, x="player_position", y="s", order=order, palette="viridis")
    plt.title("Player Speed Distribution by Position")
    plt.xlabel("Player Position")
    plt.ylabel("Speed (yards/sec)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def plot_play_trajectory(df_in: pd.DataFrame, df_out: pd.DataFrame, game_id: int, play_id: int):
    """Seçilen bir oyunda oyuncuların pas öncesi ve pas sonrası gerçek yörüngelerini çizer."""
    play_in = df_in[(df_in["game_id"] == game_id) & (df_in["play_id"] == play_id)]
    play_out = df_out[(df_out["game_id"] == game_id) & (df_out["play_id"] == play_id)]

    fig, ax = plt.subplots(figsize=(12, 6.33))
    ax.set_facecolor("#2e7d32")

    for x in range(10, 111, 10):
        ax.axvline(x, color="white", linestyle="--", alpha=0.5, linewidth=1)
    ax.axvline(10, color="white", linewidth=2)
    ax.axvline(110, color="white", linewidth=2)

    target_ids = play_out["nfl_id"].unique()
    for pid in target_ids:
        p_in = play_in[play_in["nfl_id"] == pid].sort_values("frame_id")
        p_out = play_out[play_out["nfl_id"] == pid].sort_values("frame_id")

        ax.plot(p_in["x"], p_in["y"], linestyle=":", color="yellow", alpha=0.8,
                label="Pre-Pass (Input)" if pid == target_ids[0] else "")
        ax.plot(p_out["x"], p_out["y"], linestyle="-", marker="o", markersize=3, color="cyan",
                label="In-Air (Target Output)" if pid == target_ids[0] else "")
        if not p_in.empty:
            ax.scatter(p_in["x"].iloc[-1], p_in["y"].iloc[-1], color="orange", s=60, zorder=5)

    if "ball_land_x" in play_in.columns and not play_in.empty:
        bx = play_in["ball_land_x"].iloc[0]
        by = play_in["ball_land_y"].iloc[0]
        ax.scatter(bx, by, color="red", marker="X", s=150, zorder=6, label="Ball Landing Spot")

    ax.set_xlim(0, 120)
    ax.set_ylim(0, 53.3)
    ax.set_title(f"NFL Field Trajectory — Game: {game_id}, Play: {play_id}")
    ax.set_xlabel("Field Length (Yards)")
    ax.set_ylabel("Field Width (Yards)")
    ax.legend(loc="upper right", facecolor="white")
    plt.tight_layout()
    plt.show()


def plot_model_comparison(results_df: pd.DataFrame):
    """Baseline modeller ile Assignment 2 modellerinin RMSE karşılaştırma grafiğini çizer."""
    set_plot_style()
    df_plot = results_df.sort_values("Validation RMSE (Yards)", ascending=False)
    colors = ["#90a4ae" if "Baseline" in m else "#1e88e5" for m in df_plot["Model"]]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.barh(df_plot["Model"], df_plot["Validation RMSE (Yards)"], color=colors)
    ax.set_xlabel("Validation RMSE (Yards) — Lower is Better")
    ax.set_title("Assignment 1 Baselines vs. Assignment 2 Proposed Solutions")

    for bar, val in zip(bars, df_plot["Validation RMSE (Yards)"]):
        ax.text(val + 0.03, bar.get_y() + bar.get_height() / 2, f"{val:.4f}",
                va="center", fontsize=10, fontweight="bold")

    ax.set_xlim(0, df_plot["Validation RMSE (Yards)"].max() * 1.15)
    plt.tight_layout()
    plt.show()


def plot_feature_importance(model_x, model_y, feature_names: list, title: str = "Top 20 Features", top_n: int = 20):
    """X ve Y ekseni modellerinin birleştirilmiş özellik önem grafiğini çizer."""
    set_plot_style()
    imp_x = np.asarray(model_x.feature_importances_, dtype=float)
    imp_y = np.asarray(model_y.feature_importances_, dtype=float)
    imp_x = imp_x / (imp_x.sum() + 1e-9)
    imp_y = imp_y / (imp_y.sum() + 1e-9)
    imp_total = 0.5 * (imp_x + imp_y)

    fi_df = pd.DataFrame({
        "feature": feature_names,
        "importance": imp_total
    }).sort_values("importance", ascending=False).head(top_n)

    plt.figure(figsize=(10, 7))
    sns.barplot(data=fi_df, x="importance", y="feature", palette="mako")
    plt.title(title)
    plt.xlabel("Normalized Mean Importance (X & Y)")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.show()


def plot_error_by_horizon(val_df: pd.DataFrame, preds_dict: dict):
    """Pas havadayken geçen süreye (dt) göre modellerin RMSE hata artışını çizer."""
    set_plot_style()
    plt.figure(figsize=(11, 5.5))
    tmp = pd.DataFrame({
        "dt_bin": np.round(val_df["dt"].values, 1),
        "x_true": val_df["x"].values,
        "y_true": val_df["y"].values
    })

    for name, (px, py) in preds_dict.items():
        tmp["sq_err"] = (tmp["x_true"] - px) ** 2 + (tmp["y_true"] - py) ** 2
        grouped = tmp.groupby("dt_bin")["sq_err"].mean().apply(np.sqrt)
        grouped = grouped[grouped.index <= 3.5]
        plt.plot(grouped.index, grouped.values, marker="o", markersize=4, linewidth=2, label=name)

    plt.title("Prediction RMSE Over Time Horizon After Pass Release")
    plt.xlabel("Time After Pass Release (seconds)")
    plt.ylabel("RMSE (Yards)")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_error_by_position(val_df: pd.DataFrame, pred_x, pred_y, base_pred_x=None, base_pred_y=None):
    """Oyuncu pozisyonlarına göre RMSE hata dağılımını (Baseline vs Final) karşılaştırır."""
    if "player_position" not in val_df.columns:
        return
    set_plot_style()
    df_err = pd.DataFrame({
        "pos": val_df["player_position"].fillna("UNK").values,
        "final_sq": (val_df["x"].values - pred_x) ** 2 + (val_df["y"].values - pred_y) ** 2
    })
    if base_pred_x is not None and base_pred_y is not None:
        df_err["base_sq"] = (val_df["x"].values - base_pred_x) ** 2 + (val_df["y"].values - base_pred_y) ** 2

    counts = df_err["pos"].value_counts()
    valid_pos = counts[counts >= 200].index
    df_err = df_err[df_err["pos"].isin(valid_pos)]

    pos_final = df_err.groupby("pos")["final_sq"].mean().apply(np.sqrt).rename("Proposed Ensemble")
    plot_df = pd.DataFrame(pos_final)

    if "base_sq" in df_err.columns:
        pos_base = df_err.groupby("pos")["base_sq"].mean().apply(np.sqrt).rename("Baseline (Ridge)")
        plot_df["Baseline (Ridge)"] = pos_base

    plot_df = plot_df.sort_values("Proposed Ensemble", ascending=False)
    plot_df.plot(kind="bar", figsize=(12, 5.5), color=["#1e88e5", "#90a4ae"])
    plt.title("Validation RMSE by Player Position")
    plt.xlabel("Player Position")
    plt.ylabel("RMSE (Yards)")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()


def plot_trajectory_comparison(df_in: pd.DataFrame, val_df_with_preds: pd.DataFrame, game_id: int, play_id: int):
    """Bir oyun için Gerçek, Baseline ve Önerilen Final Model yörüngelerini saha üzerinde kıyaslar."""
    play_in = df_in[(df_in["game_id"] == game_id) & (df_in["play_id"] == play_id)]
    play_res = val_df_with_preds[
        (val_df_with_preds["game_id"] == game_id) & (val_df_with_preds["play_id"] == play_id)
    ]

    fig, ax = plt.subplots(figsize=(12, 6.33))
    ax.set_facecolor("#2e7d32")
    for x in range(10, 111, 10):
        ax.axvline(x, color="white", linestyle="--", alpha=0.5, linewidth=1)
    ax.axvline(10, color="white", linewidth=2)
    ax.axvline(110, color="white", linewidth=2)

    target_ids = play_res["nfl_id"].unique()
    for idx, pid in enumerate(target_ids):
        p_in = play_in[play_in["nfl_id"] == pid].sort_values("frame_id")
        p_out = play_res[play_res["nfl_id"] == pid].sort_values("frame_id")

        ax.plot(p_in["x"], p_in["y"], linestyle=":", color="white", alpha=0.7,
                label="Pre-Pass (Input)" if idx == 0 else "")
        ax.plot(p_out["x"], p_out["y"], linestyle="-", marker="o", markersize=3, color="#00e5ff",
                label="Ground Truth" if idx == 0 else "")
        if "base_x" in p_out.columns:
            ax.plot(p_out["base_x"], p_out["base_y"], linestyle="--", color="#ffab40", alpha=0.9,
                    label="Baseline (Ridge)" if idx == 0 else "")
        ax.plot(p_out["pred_x"], p_out["pred_y"], linestyle="-", marker="x", markersize=4, color="#ffeb3b",
                label="Proposed Ensemble" if idx == 0 else "")

    if "ball_land_x" in play_in.columns and not play_in.empty:
        ax.scatter(play_in["ball_land_x"].iloc[0], play_in["ball_land_y"].iloc[0],
                   color="red", marker="X", s=160, zorder=6, label="Ball Landing Spot")

    ax.set_xlim(0, 120)
    ax.set_ylim(0, 53.3)
    ax.set_title(f"Trajectory Comparison — Game: {game_id}, Play: {play_id}")
    ax.set_xlabel("Field Length (Yards)")
    ax.set_ylabel("Field Width (Yards)")
    ax.legend(loc="upper right", facecolor="white")
    plt.tight_layout()
    plt.show()
