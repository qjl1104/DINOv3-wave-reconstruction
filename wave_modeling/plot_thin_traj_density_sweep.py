"""Plot independent stereo fragment retention (q=p²), optionally overlaying framewise misses."""
if __package__:
    from .plot_thin_density_sweep import main
else:
    from plot_thin_density_sweep import main


if __name__ == "__main__":
    main(joint=True)
