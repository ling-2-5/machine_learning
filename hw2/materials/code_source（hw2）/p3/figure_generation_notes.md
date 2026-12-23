# Where the P3 figures are generated

The assignment says to leave `framework.py` unchanged, so the original file was
not edited. This note points to the exact figure-generating statements and
provides an annotated reference copy of those statements.

## Call chain

- `p3/run.py` calls `framework.run_experiment(output_dir)`.
- `p3/framework.py:191` calls `save_plots(output_dir, mean_q, mean_v)`.
- `p3/framework.py:111-133` defines `save_plots`, which writes the figures.
- `p3/framework.py:96-108` defines `_panel`, which draws one heat-map panel.

## Exact figure-producing statements

### 1. `_panel()`: draws one heat map and its zero contour

```python
# p3/framework.py:96-108 (annotated reference copy)
def _panel(ax, vertical, mean_rho, title, ylabel):
    # pcolormesh converts the 2-D mean_rho array into colored grid cells.
    # mean_rho has shape (len(SAMPLE_COUNTS), len(vertical)), so .T makes the
    # vertical grid setting the row axis and n the column axis.
    # shading="nearest" gives one color per grid cell without interpolation.
    # RdBu_r maps positive rho to red and negative rho to blue.
    # TwoSlopeNorm pins zero to white and saturates the display at +/-0.25.
    mesh = ax.pcolormesh(SAMPLE_COUNTS, vertical, mean_rho.T,
                         shading="nearest", cmap="RdBu_r",
                         norm=TwoSlopeNorm(vmin=-COLOR_LIMIT, vcenter=0,
                                           vmax=COLOR_LIMIT))

    # Draw the black mean-zero contour only if the plotted values span zero.
    # This line creates the black boundary between red and blue regions.
    if mean_rho.min() < 0 < mean_rho.max():
        ax.contour(SAMPLE_COUNTS, vertical, mean_rho.T, levels=[0],
                   colors="black", linewidths=1.4)

    # Add the panel title and axis labels.
    ax.set(title=title, xlabel="Number of training points n", ylabel=ylabel)

    # Set the displayed tick positions and axis limits.
    ax.set_xticks([20, 40, 60, 80, 100, 120])
    ax.set_xlim(20, 120)
    ax.set_ylim(float(vertical[0]), float(vertical[-1]))

    # Return the mesh so save_plots() can attach a shared colorbar.
    return mesh
```

### 2. `save_plots()`: creates the two required heat maps

```python
# p3/framework.py:111-125 (annotated reference copy)
def save_plots(output_dir, mean_q, mean_v):
    """Plot the arithmetic mean; no smoothing, outlier removal, or interpolation."""
    # Set the figure-wide font size for readability.
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 13})

    # Each tuple contains:
    #   vertical axis values,
    #   corresponding mean-rho matrix,
    #   panel title,
    #   y-axis label,
    #   output filename.
    panels = [(TARGET_DEGREES, mean_q, r"Noise variance $\sigma^2=0.1$",
               r"Target degree $Q_g$", "target_complexity.png"),
              (NOISE_VARIANCES, mean_v, r"Target degree $Q_g=20$",
               r"Noise variance $\sigma^2$", "noise_variance.png")]

    # Loop over the two required figures and save each one separately.
    for vertical, values, title, ylabel, filename in panels:
        # Create a new single-panel figure.
        fig, ax = plt.subplots(figsize=(6.8, 4.4), layout="constrained")

        # Draw the heat map and black zero contour.
        mesh = _panel(ax, vertical, values, title, ylabel)

        # Add the colorbar and its label.
        colorbar = fig.colorbar(mesh, ax=ax, extend="both")
        colorbar.set_label(r"Mean $\rho_e=E_{out}(f_{10})-E_{out}(f_2)$")

        # Add the figure-level title describing the fixed experiment.
        fig.suptitle("1,000 trials | seed 666 | black line: mean = 0", fontsize=11)

        # This is the statement that writes the actual PNG file.
        fig.savefig(output_dir/filename, dpi=200)

        # Release the figure from memory.
        plt.close(fig)
```

### 3. `save_plots()`: creates the combined comparison figure

```python
# p3/framework.py:126-133 (annotated reference copy)
    # Create one figure with two side-by-side panels.
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7), layout="constrained")

    # Draw both heat maps into the two axes.
    for ax, (vertical, values, title, ylabel, _) in zip(axes, panels):
        mesh = _panel(ax, vertical, values, title, ylabel)

    # Add one shared colorbar for the two panels.
    colorbar = fig.colorbar(mesh, ax=axes, extend="both")
    colorbar.set_label(r"Mean $\rho_e$ (red: $f_{10}$ worse; blue: $f_{10}$ better)")

    # Add the combined figure title.
    fig.suptitle("1,000 trials | seed 666 | black line: mean = 0 | color saturation at +/-0.25", fontsize=12)

    # This statement writes comparison.png.
    fig.savefig(output_dir/"comparison.png", dpi=200)

    # Release the figure from memory.
    plt.close(fig)
```

### 4. The call that triggers figure generation

```python
# p3/framework.py:191
    save_plots(output_dir, mean_q, mean_v)
```

## Generated files

- `p3/results/target_complexity.png` — target-degree heat map
- `p3/results/noise_variance.png` — noise-variance heat map
- `p3/results/comparison.png` — both heat maps side by side
