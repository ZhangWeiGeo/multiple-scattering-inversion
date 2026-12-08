import numpy as np
import matplotlib.pyplot as plt

vp = 3000.0
vs = 2000.0
rho = 2000.0

theta_deg = np.linspace(0.0, 360.0, 1441)
theta = np.deg2rad(theta_deg)

# Radiation patterns
Rpp_vp = 2.0 * rho * vp * np.ones_like(theta)
Rps_vp = np.zeros_like(theta)

Rpp_vs = -4.0 * rho * vs * np.sin(theta)**2
Rps_vs =  2.0 * rho * vs * np.sin(2.0 * theta)

Rpp_rho = vp**2 - 2.0 * vs**2 * np.sin(theta)**2 - vp**2 * np.cos(theta)
Rps_rho = vs**2 * np.sin(2.0 * theta) - vp**2 * np.sin(theta)

def plot_signed_polar(ax, theta, values, label):
    pos = values >= 0
    neg = values < 0

    ax.plot(theta[pos], np.abs(values[pos]), label=label + " (+)")
    ax.plot(theta[neg], np.abs(values[neg]), '--', label=label + " (-)")

def save_polar_plot(theta, y1, y2, title, filename):
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection='polar')

    plot_signed_polar(ax, theta, y1, "P-P")
    plot_signed_polar(ax, theta, y2, "P-SV")

    ax.set_theta_zero_location("N")   # 0° at top
    ax.set_theta_direction(-1)        # clockwise
    ax.set_title(title, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.15))
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close()

save_polar_plot(
    theta, Rpp_vp, Rps_vp,
    rf"$V_p$ parameter radiation pattern ($V_{{p0}}={vp:.0f}$, $V_{{s0}}={vs:.0f}$, $\rho_0={rho:.0f}$)",
    "radiation_pattern_vp_polar_360.png"
)

save_polar_plot(
    theta, Rpp_vs, Rps_vs,
    rf"$V_s$ parameter radiation pattern ($V_{{p0}}={vp:.0f}$, $V_{{s0}}={vs:.0f}$, $\rho_0={rho:.0f}$)",
    "radiation_pattern_vs_polar_360.png"
)

save_polar_plot(
    theta, Rpp_rho, Rps_rho,
    rf"$\rho$ parameter radiation pattern ($V_{{p0}}={vp:.0f}$, $V_{{s0}}={vs:.0f}$, $\rho_0={rho:.0f}$)",
    "radiation_pattern_rho_polar_360.png"
)