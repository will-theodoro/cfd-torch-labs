import matplotlib.pyplot as plt
import numpy as np


def plot_velocity_magnitude(x: np.ndarray, y: np.ndarray, u: np.ndarray, v: np.ndarray, save_path: str):
    """Salva o mapa de magnitude de velocidade."""
    speed = np.sqrt(u**2 + v**2)
    plt.figure(figsize=(6, 5))
    plt.tricontourf(x, y, speed, levels=50, cmap="viridis")
    plt.colorbar(label="|u|")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Velocity Magnitude")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
