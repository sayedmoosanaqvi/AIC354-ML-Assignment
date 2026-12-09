import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from scipy.cluster.hierarchy import linkage, dendrogram

# Create output folder
OUT_DIR = "Images"
os.makedirs(OUT_DIR, exist_ok=True)

# Global styling
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 1.0

NAVY = "#1B365D"
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#D97706"
CRIMSON = "#DC2626"
PURPLE = "#7C3AED"
SLATE = "#334155"
LIGHT_BG = "#F8FAFC"

# ==========================================
# SHARED SAMPLE DATASETS
# ==========================================
np.random.seed(42)
c1 = np.random.randn(28, 2) * [7, 6] + [28, 22]    # Budget Browsers
c2 = np.random.randn(28, 2) * [8, 7] + [65, 58]    # Mid-Tier Shoppers
c3 = np.random.randn(28, 2) * [7, 6] + [92, 85]    # VIP Loyalists
centroids = np.array([c1.mean(axis=0), c2.mean(axis=0), c3.mean(axis=0)])

np.random.seed(11)
t1 = np.linspace(0.2, 2.7, 26)
core1 = np.column_stack([
    2.6 + 1.15 * np.cos(t1) + np.random.randn(26) * 0.11,
    5.5 + 0.95 * np.sin(t1) + np.random.randn(26) * 0.11
])
border1 = np.array([[1.25, 5.45], [3.95, 5.35], [2.55, 6.78]])

t2 = np.linspace(0, 1, 22)
core2 = np.column_stack([
    6.1 + 2.3 * t2 + np.random.randn(22) * 0.15,
    2.4 + 1.5 * t2 + np.random.randn(22) * 0.15
])
border2 = np.array([[5.72, 2.15], [8.78, 4.18], [7.55, 2.78]])
noise = np.array([[1.4, 3.85], [4.6, 8.2], [8.8, 7.6], [5.1, 4.9], [9.4, 1.4]])
eps = 0.65

students = np.array([
    [94, 92, 95, 91],  # S1 High
    [90, 88, 91, 89],  # S2 High
    [87, 85, 88, 86],  # S3 High
    [74, 70, 72, 69],  # S4 Mid
    [70, 66, 68, 71],  # S5 Mid
    [68, 64, 65, 66],  # S6 Mid
    [45, 42, 48, 40],  # S7 At-Risk
    [40, 38, 44, 36],  # S8 At-Risk
])
student_labels = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]
Z = linkage(students, method="complete")


# ==========================================
# 1. Q1: K-Means & Elbow Method
# ==========================================
def make_fig1_kmeans_elbow():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)
    fig.patch.set_facecolor("white")

    ax1.set_facecolor(LIGHT_BG)
    ax1.scatter(c1[:, 0], c1[:, 1], c=TEAL, s=42, alpha=0.85, edgecolors="white", lw=0.5, label="Cluster 1: Budget Browsers")
    ax1.scatter(c2[:, 0], c2[:, 1], c=AMBER, s=42, alpha=0.85, edgecolors="white", lw=0.5, label="Cluster 2: Mid-Tier Shoppers")
    ax1.scatter(c3[:, 0], c3[:, 1], c=BLUE, s=42, alpha=0.85, edgecolors="white", lw=0.5, label="Cluster 3: VIP Loyalists")
    ax1.scatter(centroids[:, 0], centroids[:, 1], c=CRIMSON, marker="X", s=190, edgecolors="black", lw=1.0, zorder=5, label="Cluster Centroids")

    for ctr, col in zip(centroids, [TEAL, AMBER, BLUE]):
        ax1.add_patch(Circle(ctr, radius=19, fill=False, ls="--", lw=1.3, ec=col, alpha=0.75))

    ax1.set_title("K-Means Customer Segmentation (K = 3)", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax1.set_xlabel("Annual Income ($ Thousands)", fontsize=10, color=SLATE, fontweight="bold")
    ax1.set_ylabel("Average Spending Score (0–100)", fontsize=10, color=SLATE, fontweight="bold")
    ax1.set_xlim(5, 118)
    ax1.set_ylim(0, 112)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.95)

    ks = np.arange(1, 9)
    wcss = np.array([1150, 510, 195, 148, 122, 106, 95, 88])
    ax2.set_facecolor(LIGHT_BG)
    ax2.plot(ks, wcss, color=NAVY, lw=2.4, marker="o", markersize=7, markerfacecolor=BLUE, markeredgecolor="white")
    ax2.scatter([3], [195], color=CRIMSON, s=140, zorder=5)
    ax2.annotate(
        "Optimal Elbow (K = 3)\nDiminishing WCSS drop after K=3",
        xy=(3, 195), xytext=(4.3, 520),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.8),
        fontsize=9.2, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FEF2F2", edgecolor=CRIMSON, lw=1.0)
    )
    ax2.set_title("Choosing Optimal K via Elbow Method", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax2.set_xlabel("Number of Clusters (K)", fontsize=10, color=SLATE, fontweight="bold")
    ax2.set_ylabel("Within-Cluster Sum of Squares (WCSS)", fontsize=10, color=SLATE, fontweight="bold")
    ax2.set_xticks(ks)
    ax2.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout(pad=2.0)
    plt.savefig(os.path.join(OUT_DIR, "fig1_kmeans_elbow.png"), dpi=300, bbox_inches="tight")
    plt.close()


# ==========================================
# 2. Q2: DBSCAN Waste Complaints
# ==========================================
def make_fig2_dbscan_waste():
    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor(LIGHT_BG)

    for sc in [core1[12], core2[10]]:
        ax.add_patch(Circle(sc, eps, facecolor="#CCFBF1", edgecolor=TEAL, ls="--", lw=1.6, alpha=0.45, zorder=1))
        ax.annotate("", xy=(sc[0] + eps, sc[1]), xytext=(sc[0], sc[1]),
                    arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.4))
        ax.text(sc[0] + eps * 0.48, sc[1] + 0.14, "ε", fontsize=10.5, fontweight="bold", color=NAVY)

    ax.scatter(core1[:, 0], core1[:, 1], c=TEAL, s=68, edgecolors="white", lw=0.7, zorder=3, label="Core Points (≥ MinPts within ε)")
    ax.scatter(core2[:, 0], core2[:, 1], c=TEAL, s=68, edgecolors="white", lw=0.7, zorder=3)
    ax.scatter(border1[:, 0], border1[:, 1], c=AMBER, s=82, marker="s", edgecolors="black", lw=0.7, zorder=4, label="Border Points (< MinPts, inside a Core's ε)")
    ax.scatter(border2[:, 0], border2[:, 1], c=AMBER, s=82, marker="s", edgecolors="black", lw=0.7, zorder=4)
    ax.scatter(noise[:, 0], noise[:, 1], c=CRIMSON, s=95, marker="X", edgecolors="black", lw=0.6, zorder=5, label="Noise Points (Isolated Complaints)")

    ax.text(2.6, 7.35, "Hotspot Cluster 1\n(Dense Market Zone)", ha="center", fontsize=9.2, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=TEAL, alpha=0.95))
    ax.text(7.35, 1.45, "Hotspot Cluster 2\n(Dense Residential Corridor)", ha="center", fontsize=9.2, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=TEAL, alpha=0.95))
    ax.annotate(
        "Isolated Complaint\n(Flagged as Noise)", xy=(4.6, 8.2), xytext=(5.55, 8.0),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.5),
        fontsize=8.8, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor=CRIMSON)
    )

    ax.set_title("DBSCAN on City Waste-Disposal GPS Complaints (ε-Neighborhood & Point Types)", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax.set_xlabel("City GPS Coordinate — East–West (km)", fontsize=10, color=SLATE, fontweight="bold")
    ax.set_ylabel("City GPS Coordinate — North–South (km)", fontsize=10, color=SLATE, fontweight="bold")
    ax.set_xlim(0.3, 10.1)
    ax.set_ylim(0.7, 9.2)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", fontsize=8.6, frameon=True, facecolor="white", framealpha=0.96)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_dbscan_waste.png"), dpi=300, bbox_inches="tight")
    plt.close()


# ==========================================
# 3. Q3: Hierarchical Dendrogram & Linkage
# ==========================================
def make_fig3_hierarchical():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7), dpi=300, gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.patch.set_facecolor("white")

    ax1.set_facecolor(LIGHT_BG)
    dendrogram(Z, labels=student_labels, ax=ax1, color_threshold=28, above_threshold_color=NAVY)
    ax1.axhline(y=28, color=CRIMSON, ls="--", lw=2.0, label="Horizontal Cut Line (3 Clusters)")
    ax1.text(40, 32.5, "Cut across longest vertical branches → 3 Groups", ha="center", fontsize=8.7, fontweight="bold", color=CRIMSON,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=CRIMSON, alpha=0.92, lw=0.8))

    ax1.text(10, -16, "At-Risk\n(S7–S8)", ha="center", fontsize=8.4, fontweight="bold", color=CRIMSON)
    ax1.text(35, -16, "Mid Performers\n(S4–S6)", ha="center", fontsize=8.4, fontweight="bold", color=AMBER)
    ax1.text(65, -16, "High Achievers\n(S1–S3)", ha="center", fontsize=8.4, fontweight="bold", color=TEAL)

    ax1.set_title("Student Grouping Dendrogram (Complete Linkage)", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax1.set_xlabel("Students (S1–S8)", fontsize=9.8, color=SLATE, fontweight="bold", labelpad=24)
    ax1.set_ylabel("Euclidean Dissimilarity Distance", fontsize=9.8, color=SLATE, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    ax2.set_facecolor(LIGHT_BG)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title("Single Linkage vs. Complete Linkage", fontsize=11, fontweight="bold", color=NAVY, pad=10)

    # Single Linkage panel
    ax2.add_patch(FancyBboxPatch((0.3, 5.4), 9.4, 4.1, boxstyle="round,pad=0.2", facecolor="white", edgecolor=BLUE, lw=1.4))
    ax2.text(5.0, 9.05, "Single Linkage (Minimum Distance)", ha="center", fontsize=9.6, fontweight="bold", color=BLUE)
    gA = np.array([[1.4, 7.2], [2.1, 7.9], [2.7, 6.8], [3.3, 7.4]])
    gB = np.array([[6.6, 7.4], [7.4, 8.0], [8.1, 6.9], [8.6, 7.6]])
    ax2.scatter(gA[:, 0], gA[:, 1], c=TEAL, s=65, zorder=4)
    ax2.scatter(gB[:, 0], gB[:, 1], c=AMBER, s=65, zorder=4)
    ax2.add_patch(Circle((2.3, 7.3), 1.3, fill=False, ls=":", ec=TEAL, lw=1.3))
    ax2.add_patch(Circle((7.7, 7.4), 1.3, fill=False, ls=":", ec=AMBER, lw=1.3))
    ax2.annotate("", xy=(6.6, 7.4), xytext=(3.3, 7.4), arrowprops=dict(arrowstyle="<->", color=CRIMSON, lw=2.0))
    ax2.text(4.95, 7.75, "min dist", ha="center", fontsize=8.5, fontweight="bold", color=CRIMSON)
    ax2.text(5.0, 5.75, "Can cause 'chaining' (long, stretched clusters)", ha="center", fontsize=8.4, color=SLATE, style="italic")

    # Complete Linkage panel
    ax2.add_patch(FancyBboxPatch((0.3, 0.5), 9.4, 4.1, boxstyle="round,pad=0.2", facecolor="white", edgecolor=PURPLE, lw=1.4))
    ax2.text(5.0, 4.15, "Complete Linkage (Maximum Distance)", ha="center", fontsize=9.6, fontweight="bold", color=PURPLE)
    gA2 = gA - [0, 4.9]
    gB2 = gB - [0, 4.9]
    ax2.scatter(gA2[:, 0], gA2[:, 1], c=TEAL, s=65, zorder=4)
    ax2.scatter(gB2[:, 0], gB2[:, 1], c=AMBER, s=65, zorder=4)
    ax2.add_patch(Circle((2.3, 2.4), 1.3, fill=False, ls=":", ec=TEAL, lw=1.3))
    ax2.add_patch(Circle((7.7, 2.5), 1.3, fill=False, ls=":", ec=AMBER, lw=1.3))
    ax2.annotate("", xy=(8.6, 2.7), xytext=(1.4, 2.3), arrowprops=dict(arrowstyle="<->", color=CRIMSON, lw=2.0))
    ax2.text(5.0, 2.95, "max dist", ha="center", fontsize=8.5, fontweight="bold", color=CRIMSON)
    ax2.text(5.0, 0.85, "Produces compact, evenly sized spherical groups", ha="center", fontsize=8.4, color=SLATE, style="italic")

    plt.tight_layout(pad=1.8)
    plt.savefig(os.path.join(OUT_DIR, "fig3_hierarchical_dendrogram.png"), dpi=300, bbox_inches="tight")
    plt.close()


# ==========================================
# 4. Q4: Student Pass/Fail ANN Architecture
# ==========================================
def make_fig4_ann_student():
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    ax.text(7.0, 7.25, "Artificial Neural Network for Student Pass/Fail Prediction", ha="center", fontsize=12.5, fontweight="bold", color=NAVY)

    in_y = [5.8, 4.7, 3.6, 2.5]
    in_names = ["Attendance", "Assignment Marks", "Quiz Scores", "Study Hours"]
    in_syms = [r"$x_1$", r"$x_2$", r"$x_3$", r"$x_4$"]
    hid_y = [5.25, 4.15, 3.05]
    out_y = [4.15]
    x_in, x_hid, x_out, x_loss = 2.7, 6.4, 9.6, 12.2

    for iy in in_y:
        for hy in hid_y:
            ax.plot([x_in + 0.38, x_hid - 0.44], [iy, hy], color="#94A3B8", lw=1.1, zorder=1)
    ax.text(4.55, 6.08, r"Weights ($w_{ij}$)", ha="center", fontsize=9.5, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor=BLUE, lw=0.9))

    for hy in hid_y:
        ax.plot([x_hid + 0.44, x_out - 0.45], [hy, out_y[0]], color="#94A3B8", lw=1.3, zorder=1)
    ax.text(8.0, 5.25, "Weights\n+ Bias (b)", ha="center", fontsize=8.8, fontweight="bold", color=NAVY)

    for iy, nm, sym in zip(in_y, in_names, in_syms):
        ax.add_patch(Circle((x_in, iy), 0.35, facecolor="#DBEAFE", edgecolor=BLUE, lw=1.8, zorder=3))
        ax.text(x_in, iy, sym, ha="center", va="center", fontsize=10.5, fontweight="bold", color=NAVY, zorder=4)
        ax.text(x_in - 0.55, iy, nm, ha="right", va="center", fontsize=9.3, fontweight="bold", color=SLATE)

    for idx, hy in enumerate(hid_y, 1):
        ax.add_patch(Circle((x_hid, hy), 0.40, facecolor="#CCFBF1", edgecolor=TEAL, lw=1.8, zorder=3))
        ax.text(x_hid, hy, rf"$h_{idx}$", ha="center", va="center", fontsize=10.5, fontweight="bold", color=NAVY, zorder=4)

    ax.annotate("Bias (+b)", xy=(x_hid, 5.70), xytext=(x_hid, 6.45), ha="center",
                arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.6),
                fontsize=9.2, fontweight="bold", color=PURPLE)

    ax.add_patch(Circle((x_out, out_y[0]), 0.44, facecolor="#FEF3C7", edgecolor=AMBER, lw=1.9, zorder=3))
    ax.text(x_out, out_y[0], r"$\hat{y}$", ha="center", va="center", fontsize=12.0, fontweight="bold", color=NAVY, zorder=4)
    ax.text(x_out, 3.45, "Pass / Fail\nProbability\n(Sigmoid)", ha="center", va="top", fontsize=8.4, fontweight="bold", color=SLATE)

    ax.annotate("", xy=(x_loss - 1.05, out_y[0]), xytext=(x_out + 0.48, out_y[0]),
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=2.0))
    ax.add_patch(FancyBboxPatch((x_loss - 1.0, 3.50), 2.35, 1.3, boxstyle="round,pad=0.18", facecolor="#FEE2E2", edgecolor=CRIMSON, lw=1.7, zorder=3))
    ax.text(x_loss + 0.17, 4.35, "Loss Function", ha="center", fontsize=9.3, fontweight="bold", color=CRIMSON)
    ax.text(x_loss + 0.17, 3.86, r"$L(y, \hat{y})$" + "\n(Binary Cross-Entropy)", ha="center", fontsize=8.1, color=SLATE)

    ax.text(x_in, 1.75, "Input Layer", ha="center", fontsize=9.5, fontweight="bold", color=BLUE)
    ax.text(x_hid, 2.05, "Hidden Layer\n" + r"($z = \Sigma w_i x_i + b$, ReLU)", ha="center", fontsize=8.8, fontweight="bold", color=TEAL)
    ax.text(x_out, 2.05, "Output Layer", ha="center", fontsize=9.5, fontweight="bold", color=AMBER)

    ax.plot([x_loss + 0.17, x_loss + 0.17], [3.32, 1.15], color=CRIMSON, lw=2.4, linestyle="--")
    ax.add_patch(FancyArrowPatch((x_loss + 0.17, 1.15), (2.7, 1.15),
                                 arrowstyle="-|>,head_length=9,head_width=5",
                                 color=CRIMSON, lw=2.4, linestyle="--"))
    ax.text(7.55, 0.45, r"Backpropagation: Propagate Error Gradients ($\partial L/\partial w,\ \partial L/\partial b$) Backward $\rightarrow$ Update Weights & Biases",
            ha="center", fontsize=9.0, fontweight="bold", color=CRIMSON,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor=CRIMSON, lw=1.0))

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig4_ann_student.png"), dpi=300, bbox_inches="tight")
    plt.close()


# ==========================================
# 5. Q5d: Learning Rate Comparison
# ==========================================
def make_fig5_learning_rate():
    w = np.linspace(-3.2, 3.2, 300)
    loss = 0.5 * w**2 + 0.4

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.8), dpi=300)
    fig.patch.set_facecolor("white")

    # Too Low
    ax = axes[0]
    ax.set_facecolor(LIGHT_BG)
    ax.plot(w, loss, color=NAVY, lw=2.2)
    pts_low = [-2.7, -2.4, -2.12, -1.86, -1.62, -1.40]
    for i in range(len(pts_low) - 1):
        ax.annotate("", xy=(pts_low[i + 1], 0.5 * pts_low[i + 1]**2 + 0.4),
                    xytext=(pts_low[i], 0.5 * pts_low[i]**2 + 0.4),
                    arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.8))
    ax.scatter(pts_low, [0.5 * x**2 + 0.4 for x in pts_low], color=AMBER, s=36, zorder=4)
    ax.set_title("Learning Rate Too Low (η ≪ 1)\nVery Slow Convergence", fontsize=10.2, fontweight="bold", color=AMBER, pad=8)
    ax.set_xlabel("Weight (w)", fontsize=9.2, color=SLATE, fontweight="bold")
    ax.set_ylabel("Loss L(w)", fontsize=9.2, color=SLATE, fontweight="bold")
    ax.set_ylim(0, 6.2)
    ax.grid(True, linestyle=":", alpha=0.5)

    # Optimal
    ax = axes[1]
    ax.set_facecolor(LIGHT_BG)
    ax.plot(w, loss, color=NAVY, lw=2.2)
    pts_opt = [-2.7, -1.6, -0.75, -0.25, 0.0]
    for i in range(len(pts_opt) - 1):
        ax.annotate("", xy=(pts_opt[i + 1], 0.5 * pts_opt[i + 1]**2 + 0.4),
                    xytext=(pts_opt[i], 0.5 * pts_opt[i]**2 + 0.4),
                    arrowprops=dict(arrowstyle="->", color=TEAL, lw=2.0))
    ax.scatter(pts_opt, [0.5 * x**2 + 0.4 for x in pts_opt], color=TEAL, s=42, zorder=4)
    ax.scatter([0], [0.4], color=CRIMSON, marker="*", s=160, zorder=5)
    ax.text(0, 1.1, "Global Minimum", ha="center", fontsize=8.5, fontweight="bold", color=TEAL)
    ax.set_title("Optimal Learning Rate (Balanced η)\nSmooth Convergence to Minimum", fontsize=10.2, fontweight="bold", color=TEAL, pad=8)
    ax.set_xlabel("Weight (w)", fontsize=9.2, color=SLATE, fontweight="bold")
    ax.set_ylim(0, 6.2)
    ax.grid(True, linestyle=":", alpha=0.5)

    # Too High
    ax = axes[2]
    ax.set_facecolor(LIGHT_BG)
    ax.plot(w, loss, color=NAVY, lw=2.2)
    pts_hi = [-1.4, 1.85, -2.35, 2.9]
    for i in range(len(pts_hi) - 1):
        ax.annotate("", xy=(pts_hi[i + 1], 0.5 * pts_hi[i + 1]**2 + 0.4),
                    xytext=(pts_hi[i], 0.5 * pts_hi[i]**2 + 0.4),
                    arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.9))
    ax.scatter(pts_hi, [0.5 * x**2 + 0.4 for x in pts_hi], color=CRIMSON, s=42, zorder=4)
    ax.set_title("Learning Rate Too High (η ≫ 1)\nOvershooting & Divergence", fontsize=10.2, fontweight="bold", color=CRIMSON, pad=8)
    ax.set_xlabel("Weight (w)", fontsize=9.2, color=SLATE, fontweight="bold")
    ax.set_ylim(0, 6.2)
    ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout(pad=1.5)
    plt.savefig(os.path.join(OUT_DIR, "fig5_learning_rate.png"), dpi=300, bbox_inches="tight")
    plt.close()


# ==========================================
# 6. GitHub & Q6: Clustering.png
# ==========================================
def make_clustering_overview():
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=300)
    fig.patch.set_facecolor("white")
    fig.suptitle("Comparison of Core Unsupervised Clustering Paradigms", fontsize=13.5, fontweight="bold", color=NAVY, y=1.02)

    # K-Means
    ax = axes[0]
    ax.set_facecolor(LIGHT_BG)
    ax.scatter(c1[:, 0], c1[:, 1], c=TEAL, s=30, alpha=0.85)
    ax.scatter(c2[:, 0], c2[:, 1], c=AMBER, s=30, alpha=0.85)
    ax.scatter(c3[:, 0], c3[:, 1], c=BLUE, s=30, alpha=0.85)
    ax.scatter(centroids[:, 0], centroids[:, 1], c=CRIMSON, marker="X", s=130, edgecolors="black", lw=0.8, zorder=5)
    ax.set_title("1. K-Means (Centroid-Based)\nFixed K, Spherical Clusters", fontsize=10.2, fontweight="bold", color=NAVY)
    ax.set_xlabel("Feature 1 (e.g., Income)", fontsize=9, color=SLATE)
    ax.set_ylabel("Feature 2 (e.g., Spending)", fontsize=9, color=SLATE)
    ax.grid(True, linestyle=":", alpha=0.5)

    # DBSCAN
    ax = axes[1]
    ax.set_facecolor(LIGHT_BG)
    ax.scatter(core1[:, 0], core1[:, 1], c=TEAL, s=36, label="Core")
    ax.scatter(core2[:, 0], core2[:, 1], c=TEAL, s=36)
    ax.scatter(border1[:, 0], border1[:, 1], c=AMBER, s=46, marker="s", edgecolors="black", lw=0.5, label="Border")
    ax.scatter(border2[:, 0], border2[:, 1], c=AMBER, s=46, marker="s", edgecolors="black", lw=0.5)
    ax.scatter(noise[:, 0], noise[:, 1], c=CRIMSON, s=60, marker="X", label="Noise")
    ax.add_patch(Circle(core1[12], eps, facecolor="#CCFBF1", edgecolor=TEAL, ls="--", lw=1.2, alpha=0.45))
    ax.set_title("2. DBSCAN (Density-Based)\nArbitrary Shapes & Noise Isolation", fontsize=10.2, fontweight="bold", color=NAVY)
    ax.set_xlabel("Longitude (km)", fontsize=9, color=SLATE)
    ax.set_ylabel("Latitude (km)", fontsize=9, color=SLATE)
    ax.set_xlim(0.5, 10.0)
    ax.set_ylim(0.8, 9.0)
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white")
    ax.grid(True, linestyle=":", alpha=0.5)

    # Hierarchical
    ax = axes[2]
    ax.set_facecolor(LIGHT_BG)
    dendrogram(Z, labels=student_labels, ax=ax, color_threshold=28, above_threshold_color=NAVY)
    ax.axhline(y=28, color=CRIMSON, ls="--", lw=1.8)
    ax.text(40, 32.5, "Cut Line → 3 Groups", ha="center", fontsize=8.3, fontweight="bold", color=CRIMSON,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=CRIMSON, alpha=0.92, lw=0.7))
    ax.set_title("3. Hierarchical (Tree-Based)\nNested Clusters via Dendrogram", fontsize=10.2, fontweight="bold", color=NAVY)
    ax.set_xlabel("Students (S1–S8)", fontsize=9, color=SLATE)
    ax.set_ylabel("Distance", fontsize=9, color=SLATE)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout(pad=1.6)
    plt.savefig(os.path.join(OUT_DIR, "Clustering.png"), dpi=300, bbox_inches="tight")
    plt.close()


# ==========================================
# 7. GitHub & Q5/Q7: ANN-Backpropagation.png
# ==========================================
def make_ann_backprop_overview():
    fig, ax = plt.subplots(figsize=(11.8, 6.0), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    ax.text(7.5, 7.85, "Artificial Neural Network (ANN): Forward Propagation & Backpropagation Cycle",
            ha="center", fontsize=13, fontweight="bold", color=NAVY)

    ax.add_patch(FancyArrowPatch((1.6, 7.05), (13.3, 7.05), arrowstyle="-|>,head_length=10,head_width=6", color=BLUE, lw=2.8))
    ax.text(7.45, 7.28, "FORWARD PROPAGATION:  Inputs (x)  →  Weighted Sum + Bias (z = Σwᵢxᵢ + b)  →  Activation f(z)  →  Prediction (ŷ)  →  Loss L(y, ŷ)",
            ha="center", fontsize=9.0, fontweight="bold", color=BLUE)

    lx_in, lx_h1, lx_h2, lx_out, lx_loss = 1.8, 4.9, 8.0, 10.7, 13.4
    ys_in = [5.7, 4.5, 3.3]
    ys_h1 = [6.05, 5.0, 3.95, 2.9]
    ys_h2 = [5.5, 4.45, 3.4]
    ys_out = [4.45]

    for y1 in ys_in:
        for y2 in ys_h1:
            ax.plot([lx_in + 0.36, lx_h1 - 0.36], [y1, y2], color="#94A3B8", lw=1.0, zorder=1)
    for y1 in ys_h1:
        for y2 in ys_h2:
            ax.plot([lx_h1 + 0.36, lx_h2 - 0.36], [y1, y2], color="#94A3B8", lw=1.0, zorder=1)
    for y1 in ys_h2:
        ax.plot([lx_h2 + 0.36, lx_out - 0.42], [y1, ys_out[0]], color="#94A3B8", lw=1.2, zorder=1)

    for i, y in enumerate(ys_in, 1):
        ax.add_patch(Circle((lx_in, y), 0.35, facecolor="#DBEAFE", edgecolor=BLUE, lw=1.8, zorder=3))
        ax.text(lx_in, y, f"x{i}", ha="center", va="center", fontsize=10, fontweight="bold", color=NAVY, zorder=4)

    for i, y in enumerate(ys_h1, 1):
        ax.add_patch(Circle((lx_h1, y), 0.35, facecolor="#CCFBF1", edgecolor=TEAL, lw=1.8, zorder=3))
        ax.text(lx_h1, y, f"h{i}", ha="center", va="center", fontsize=9.5, fontweight="bold", color=NAVY, zorder=4)

    for i, y in enumerate(ys_h2, 1):
        ax.add_patch(Circle((lx_h2, y), 0.35, facecolor="#E0E7FF", edgecolor=PURPLE, lw=1.8, zorder=3))
        ax.text(lx_h2, y, f"a{i}", ha="center", va="center", fontsize=9.5, fontweight="bold", color=NAVY, zorder=4)

    ax.add_patch(Circle((lx_out, ys_out[0]), 0.42, facecolor="#FEF3C7", edgecolor=AMBER, lw=2.0, zorder=3))
    ax.text(lx_out, ys_out[0], "ŷ", ha="center", va="center", fontsize=11.5, fontweight="bold", color=NAVY, zorder=4)

    ax.annotate("", xy=(lx_loss - 1.12, ys_out[0]), xytext=(lx_out + 0.45, ys_out[0]),
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=2.0))
    ax.add_patch(FancyBboxPatch((lx_loss - 1.08, 3.65), 2.22, 1.6, boxstyle="round,pad=0.16", facecolor="#FEE2E2", edgecolor=CRIMSON, lw=1.8, zorder=3))
    ax.text(lx_loss + 0.03, 4.75, "Loss Function", ha="center", fontsize=9.5, fontweight="bold", color=CRIMSON)
    ax.text(lx_loss + 0.03, 4.25, "Compare ŷ vs. y", ha="center", fontsize=8.4, color=SLATE)
    ax.text(lx_loss + 0.03, 3.85, "Error = L(y, ŷ)", ha="center", fontsize=8.8, fontweight="bold", color=NAVY)

    ax.text(lx_in, 2.30, "Input Layer\n(Raw Features)", ha="center", va="top", fontsize=8.8, fontweight="bold", color=BLUE)
    ax.text(lx_h1, 2.30, "Hidden Layer 1\n(Weights w, Bias b,\nReLU Activation)", ha="center", va="top", fontsize=8.6, fontweight="bold", color=TEAL)
    ax.text(lx_h2, 2.30, "Hidden Layer 2\n(Deep Feature\nExtraction)", ha="center", va="top", fontsize=8.6, fontweight="bold", color=PURPLE)
    ax.text(lx_out, 3.65, "Output Layer\n(Normal vs.\nAbnormal / Pass)", ha="center", va="top", fontsize=8.6, fontweight="bold", color=AMBER)

    ax.add_patch(FancyArrowPatch((13.3, 1.05), (1.6, 1.05), arrowstyle="-|>,head_length=10,head_width=6", color=CRIMSON, lw=2.8, linestyle="--"))
    ax.text(7.45, 0.35, "BACKPROPAGATION (Chain Rule):   Compute Gradients (∂L/∂w, ∂L/∂b)   →   Gradient Descent Update:   w_new = w_old − η·(∂L/∂w) ,   b_new = b_old − η·(∂L/∂b)",
            ha="center", fontsize=8.9, fontweight="bold", color=CRIMSON,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#FEF2F2", edgecolor=CRIMSON, lw=1.1))

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "ANN-Backpropagation.png"), dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    make_fig1_kmeans_elbow()
    make_fig2_dbscan_waste()
    make_fig3_hierarchical()
    make_fig4_ann_student()
    make_fig5_learning_rate()
    make_clustering_overview()
    make_ann_backprop_overview()
    print(f"Done! All 7 diagrams saved inside ./{OUT_DIR}/")