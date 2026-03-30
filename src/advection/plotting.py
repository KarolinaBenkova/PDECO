import numpy as np
import matplotlib.pyplot as plt
from advection.initial_conditions import u_init

def plot_comparison(exact_re, no_fct_re, low_order_re, fct_re, plot_time, theta, 
                    out_path, a1, a2, X, Y):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), constrained_layout=True)
    fields = [
        (exact_re, "Exact rotated profile", False),
        (no_fct_re, "Backward Euler", True),
        (low_order_re, "Artificial diffusion only", True),
        (fct_re, "FCT", True),
    ]

    vmin = min(np.min(field) for field, _, _ in fields)
    vmax = max(np.max(field) for field, _, _ in fields)

    for ax, (field, title, add_outline) in zip(axes, fields):
        im = ax.imshow(
            field,
            extent=[a1, a2, a1, a2],
            origin="lower",
            vmin=vmin,
            vmax=vmax,
            cmap="viridis",
        )
        if add_outline:
            ax.contour(
                X,
                Y,
                exact_re,
                levels=[0.5],
                colors="white",
                linewidths=1.2,
            )
        ax.set_title(title)
        ax.set_xlabel("$x_1$")
        ax.set_ylabel("$x_2$")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"Solid body rotation with slot at t={plot_time:.3f}, "
        f"theta={np.degrees(theta):.1f} deg"
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def save_thesis_subfigure(field, out_path, a1, a2, X, Y, contour_field=None):
    fig, ax = plt.subplots(figsize=(4.4, 4.0), constrained_layout=True)
    extent = [a1, a2, a1, a2]
    ticks = [-1, -0.5, 0, 0.5, 1]

    im = ax.imshow(
        field,
        cmap="viridis",
        origin="lower",
        extent=extent,
    )

    if contour_field is not None:
        ax.contour(
            X,
            Y,
            contour_field,
            levels=[0.5],
            colors="white",
            linewidths=1.2,
        )

    ax.set_aspect("equal")
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")

    fig.colorbar(
        im,
        ax=ax,
        fraction=0.04,
        pad=0.03,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def rotate_to_initial_frame(X, Y, theta):
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    X0 = cos_theta * X + sin_theta * Y
    Y0 = -sin_theta * X + cos_theta * Y
    return X0, Y0


def exact_rotated_profile(X, Y, slit_width, theta):
    X0, Y0 = rotate_to_initial_frame(X, Y, theta)
    return u_init(X0, Y0, slit_width)


def make_reference_grid(a1, a2, deltax, refine_factor=8):
    fine_dx = deltax / refine_factor
    X_fine_1d = np.arange(a1, a2 + fine_dx, fine_dx)
    Y_fine_1d = np.arange(a1, a2 + fine_dx, fine_dx)
    return np.meshgrid(X_fine_1d, Y_fine_1d)


def save_reconstructed_sbr_plots(data_dir, exact_re, u_no_fct_re, u_low_order_re,
                                 u_fct_re, metadata, refine_factor=8):
    a1 = metadata["a1"]
    a2 = metadata["a2"]
    plot_time = metadata["plot_time"]
    theta = metadata["theta"]
    slit_width = metadata["slit_width"]
    deltax = metadata["deltax"]

    X_fine, Y_fine = make_reference_grid(a1, a2, deltax, refine_factor=refine_factor)
    initial_fine = u_init(X_fine, Y_fine, slit_width)
    exact_fine = exact_rotated_profile(X_fine, Y_fine, slit_width, theta)

    figure_path = data_dir / f"sbr_comparison_t{plot_time:.3f}.png"
    plot_comparison(
        exact_fine, u_no_fct_re, u_low_order_re, u_fct_re,
        plot_time, theta, figure_path, a1, a2, X_fine, Y_fine
    )

    save_thesis_subfigure(
        initial_fine,
        data_dir / "sbr_initial_notitle.pdf",
        a1, a2, X_fine, Y_fine,
    )
    save_thesis_subfigure(
        exact_fine,
        data_dir / f"sbr_exact_t{plot_time:.3f}_notitle.pdf",
        a1, a2, X_fine, Y_fine,
    )
    save_thesis_subfigure(
        u_no_fct_re,
        data_dir / f"sbr_no_fct_t{plot_time:.3f}_notitle.pdf",
        a1, a2, X_fine, Y_fine,
        contour_field=exact_fine,
    )
    save_thesis_subfigure(
        u_low_order_re,
        data_dir / f"sbr_low_order_t{plot_time:.3f}_notitle.pdf",
        a1, a2, X_fine, Y_fine,
        contour_field=exact_fine,
    )
    save_thesis_subfigure(
        u_fct_re,
        data_dir / f"sbr_fct_t{plot_time:.3f}_notitle.pdf",
        a1, a2, X_fine, Y_fine,
        contour_field=exact_fine,
    )

    return figure_path
