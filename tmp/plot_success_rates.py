#!/usr/bin/env python3
"""
Plot Success Rate, Collision Rate, and Timeout Rate curves for:
1. U-Net Only baseline: logs/previous/using-unet-only/ppo_10-best/goal_success_rate.csv
2. LiDAR + U-Net proposed: logs/lidar-and-unet/best/goal_success_rate.csv

Saves individual plots and a comparative side-by-side figure.
"""

import os
import csv
import matplotlib
# Use a non-interactive backend suitable for headless scripts
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure writable matplotlib cache dir
os.environ["MPLCONFIGDIR"] = "/tmp"

# Base directory: repo root (one level up from this script in tmp/)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)

UNET_CSV = os.path.join(BASE_DIR, "logs", "previous", "using-unet-only", "ppo_10-best", "goal_success_rate.csv")
LIDAR_UNET_CSV = os.path.join(BASE_DIR, "logs", "lidar-and-unet", "best", "goal_success_rate.csv")
OUTPUT_DIR = SCRIPT_DIR


def load_metrics(csv_path):
    """
    Load goal_success_rate.csv and return parsed lists.
    Handles run concatenations by adjusting cumulative episode indexing.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    episodes = []
    success_rates = []
    collision_rates = []
    timeout_rates = []
    mean_final_distances = []

    cumulative_offset = 0
    prev_end = 0

    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            start = float(row["episode_start"])
            end = float(row["episode_end"])
            
            # Detect if training was restarted or appended from episode 1
            if end <= prev_end:
                cumulative_offset += prev_end

            current_cum_end = end + cumulative_offset
            episodes.append(current_cum_end)
            prev_end = end

            success_rates.append(float(row["success_rate"]))
            collision_rates.append(float(row["collision_rate"]))
            timeout_rates.append(float(row["timeout_rate"]))
            if "mean_final_distance" in row:
                mean_final_distances.append(float(row["mean_final_distance"]))

    return {
        "episodes": episodes,
        "success": success_rates,
        "collision": collision_rates,
        "timeout": timeout_rates,
        "final_dist": mean_final_distances,
    }


def plot_single(data, title, save_path, subtitle=None):
    """Plot Success, Collision, and Timeout rates for a single model run."""
    plt.figure(figsize=(10, 5.5), dpi=300)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    episodes = data["episodes"]
    
    plt.plot(episodes, data["success"], label="Success Rate (%)", color="#2ca02c", linewidth=2.5, marker="o", markersize=4, alpha=0.9)
    plt.plot(episodes, data["collision"], label="Collision Rate (%)", color="#d62728", linewidth=2.5, marker="s", markersize=4, alpha=0.9)
    plt.plot(episodes, data["timeout"], label="Timeout Rate (%)", color="#ff7f0e", linewidth=2.0, marker="^", markersize=4, linestyle="--", alpha=0.8)

    # Shading under curves
    plt.fill_between(episodes, data["success"], color="#2ca02c", alpha=0.08)
    plt.fill_between(episodes, data["collision"], color="#d62728", alpha=0.08)

    plt.title(title, fontsize=14, fontweight="bold", pad=12)
    if subtitle:
        plt.suptitle(subtitle, fontsize=10, color="#555555", y=0.92)

    plt.xlabel("Training Episodes", fontsize=12, fontweight="medium")
    plt.ylabel("Rate (%)", fontsize=12, fontweight="medium")
    plt.ylim(-2, 105)
    plt.xlim(min(episodes), max(episodes))
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="center right", fontsize=11, frameon=True, facecolor="white", edgecolor="#cccccc", shadow=True)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_comparison(unet_data, lidar_data, save_path):
    """Plot side-by-side comparison for U-Net Only vs. LiDAR + U-Net."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.5), dpi=300, sharey=True)

    # Left: U-Net Only
    ax1.plot(unet_data["episodes"], unet_data["success"], label="Success Rate (%)", color="#2ca02c", linewidth=2.2, marker="o", markersize=3.5)
    ax1.plot(unet_data["episodes"], unet_data["collision"], label="Collision Rate (%)", color="#d62728", linewidth=2.2, marker="s", markersize=3.5)
    ax1.plot(unet_data["episodes"], unet_data["timeout"], label="Timeout Rate (%)", color="#ff7f0e", linewidth=1.8, marker="^", markersize=3.5, linestyle="--")
    ax1.fill_between(unet_data["episodes"], unet_data["success"], color="#2ca02c", alpha=0.08)
    ax1.set_title("Baseline: U-Net Only", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Training Episodes", fontsize=11)
    ax1.set_ylabel("Rate (%)", fontsize=11)
    ax1.set_ylim(-2, 105)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="center right", fontsize=10, frameon=True, facecolor="white")

    # Right: LiDAR + U-Net
    ax2.plot(lidar_data["episodes"], lidar_data["success"], label="Success Rate (%)", color="#2ca02c", linewidth=2.2, marker="o", markersize=3.5)
    ax2.plot(lidar_data["episodes"], lidar_data["collision"], label="Collision Rate (%)", color="#d62728", linewidth=2.2, marker="s", markersize=3.5)
    ax2.plot(lidar_data["episodes"], lidar_data["timeout"], label="Timeout Rate (%)", color="#ff7f0e", linewidth=1.8, marker="^", markersize=3.5, linestyle="--")
    ax2.fill_between(lidar_data["episodes"], lidar_data["success"], color="#2ca02c", alpha=0.08)
    ax2.set_title("Proposed: LiDAR + U-Net Multi-Modal", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Training Episodes", fontsize=11)
    ax2.set_ylim(-2, 105)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="center right", fontsize=10, frameon=True, facecolor="white")

    fig.suptitle("Performance Comparison: Success, Collision, and Timeout Rates across Training", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def main():
    print(f"Loading U-Net Only data from:\n  {UNET_CSV}")
    unet_data = load_metrics(UNET_CSV)

    print(f"Loading LiDAR + U-Net data from:\n  {LIDAR_UNET_CSV}")
    lidar_data = load_metrics(LIDAR_UNET_CSV)

    out_unet = os.path.join(OUTPUT_DIR, "unet_only_success_collision_timeout.png")
    out_lidar = os.path.join(OUTPUT_DIR, "lidar_unet_success_collision_timeout.png")
    out_comp = os.path.join(OUTPUT_DIR, "navigation_performance_comparison.png")

    # 1. Plot U-Net Only
    plot_single(
        unet_data,
        title="UAV Navigation Rates — U-Net Only (Baseline)",
        save_path=out_unet,
        # subtitle="Evaluated across 4,000 training episodes (5x5 occupancy grid only)"
    )

    # 2. Plot LiDAR + U-Net
    plot_single(
        lidar_data,
        title="UAV Navigation Rates — LiDAR + U-Net (Proposed)",
        save_path=out_lidar,
        # subtitle="Evaluated with complementary 16-channel metric LiDAR + 5x5 occupancy"
    )

    # 3. Combined comparison
    plot_comparison(unet_data, lidar_data, out_comp)

    print("\nAll plots generated successfully!")
    print(f"1. U-Net Only plot:    {out_unet}")
    print(f"2. LiDAR + U-Net plot: {out_lidar}")
    print(f"3. Comparison plot:    {out_comp}")


if __name__ == "__main__":
    main()
