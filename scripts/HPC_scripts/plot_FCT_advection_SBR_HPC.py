import numpy as np
from pathlib import Path

from advection.plotting import save_reconstructed_sbr_plots

# Load saved HPC outputs and recreate the same plots as the low-resolution script.
script_dir = Path.cwd()
data_dir = script_dir.parent / "outputs" / "example1_cylinder_rotation" / "om_pi" / "eddie_highres"
out_dir = data_dir

exact_re = np.load(data_dir / "exact_re.npy")
u_no_fct_re = np.load(data_dir / "u_no_fct_re.npy")
u_low_order_re = np.load(data_dir / "u_low_order_re.npy")
u_fct_re = np.load(data_dir / "u_fct_re.npy")
metadata = np.load(data_dir / "plot_metadata.npy", allow_pickle=True).item()

figure_path = save_reconstructed_sbr_plots(
    out_dir,
    exact_re,
    u_no_fct_re,
    u_low_order_re,
    u_fct_re,
    metadata,
    refine_factor=8,
)

print(f"Saved comparison figure to {figure_path}")
print(f"Saved thesis subfigures to {out_dir}")
