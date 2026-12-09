"""Canonical SJTU products shared by the production pipeline and its readers."""
from pathlib import Path

_PROJECT = Path(__file__).resolve().parents[1]
PKL = str(_PROJECT / "data" / "trajectories" / "trajectories_3d_v3nf_hung_dino.pkl")
OUT = str(_PROJECT / "wave_modeling" / "real_run")
