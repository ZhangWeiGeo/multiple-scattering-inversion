import numpy as np
import matplotlib.pyplot as plt

vp  = 1
vs  = 0.5
rho = 1

vp_vs_ratio  = vp / vs
vp_den_ratio = vp / rho

theta_deg = np.linspace(0.0, 360.0, 1441)
theta = np.deg2rad(theta_deg)

# Radiation patterns
Rpp_vp  = 2.0 * rho * vp * np.ones_like(theta)
Rps_vp  = np.zeros_like(theta)

Rpp_vs  = -4.0 * rho * vs * np.sin(theta)**2
Rps_vs  =  2.0 * rho * vs * np.sin(2.0 * theta)

Rpp_rho = vp**2 - 2.0 * vs**2 * np.sin(theta)**2 + vp**2 * np.cos(theta)
Rps_rho = vs**2 * np.sin(2.0 * theta) + vp**2 * np.sin(theta)

def plot_signed_polar(ax, theta, values, label):
    pos = values >= 0
    neg = values < 0

    line_pos, = ax.plot(
        theta[pos],
        np.abs(values[pos]),
        '-',
        linewidth=2.5,
        label=label + " (+)"
    )
    color = line_pos.get_color()

    ax.plot(
        theta[neg],
        np.abs(values[neg]),
        '--',
        color=color,
        linewidth=2.5,
        label=label + " (-)"
    )

def save_combined_polar_plot(theta, curves, title, filename):
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection='polar')

    max_amp = 0.0
    for values, label in curves:
        plot_signed_polar(ax, theta, values, label)
        max_amp = max(max_amp, np.max(np.abs(values)))
    
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    
    rticks = np.linspace(0, max_amp, 4)[1:]
    ax.set_rticks(rticks)

    ax.set_title(title, pad=20, fontsize=16)
    ax.legend(loc="lower right", bbox_to_anchor=(1.11, -0.03))
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close()

title_info = rf"$V_{{p0}}/V_{{s0}}={vp_vs_ratio:.0f},\ V_{{p0}}/\rho_{{0}}={vp_den_ratio:.0f}$"

save_combined_polar_plot(
    theta,
    [
        (Rpp_vp,  r"$\delta V_p$"),
        (Rpp_vs,  r"$\delta V_s$"),
        (Rpp_rho, r"$\delta \rho$")
    ],
    rf"PP radiation patterns ({title_info})",
    "radiation_pattern_PP_all_polar_360.png"
)

save_combined_polar_plot(
    theta,
    [
        (Rps_vp,  r"$\delta V_p$"),
        (Rps_vs,  r"$\delta V_s$"),
        (Rps_rho, r"$\delta \rho$")
    ],
    rf"PS radiation patterns ({title_info})",
    "radiation_pattern_PS_all_polar_360.png"
)