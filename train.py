import numpy as np
import torch

from src.data.dataset import sample_boundary_points, sample_collocation_points
from src.models.pinn import CFDNet
from src.physics.navier_stokes import navier_stokes_2d_residual
from src.utils.visualization import plot_velocity_magnitude


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Treinando em: {device}")

    model = CFDNet(in_dim=2, out_dim=3, hidden_dim=64, num_layers=5).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    nu = 0.01          # Re = 100 (para U=1, L=1)
    lambda_bc = 10.0   # Peso maior para forçar o contorno
    p_ref_pt = torch.zeros((1, 2), device=device)

    for epoch in range(1, 2001):
        optimizer.zero_grad()

        # 1. Resíduo das equações de Navier-Stokes no interior
        xy_col = sample_collocation_points(2048, device)
        r_cont, r_mom_x, r_mom_y = navier_stokes_2d_residual(model, xy_col, nu)
        loss_pde = (r_cont**2).mean() + (r_mom_x**2).mean() + (r_mom_y**2).mean()

        # 2. Condições de contorno (Lid-Driven Cavity)
        xy_bc, uv_bc = sample_boundary_points(256, device)
        pred_bc = model(xy_bc)
        loss_bc = ((pred_bc[:, 0:2] - uv_bc) ** 2).mean()

        # 3. Referência de pressão p(0, 0) = 0
        p_ref = model(p_ref_pt)[:, 2:3]
        loss_p = (p_ref**2).mean()

        # Loss total
        loss = loss_pde + lambda_bc * loss_bc + loss_p
        loss.backward()
        optimizer.step()

        if epoch % 200 == 0:
            print(
                f"Epoch {epoch:04d} | Total: {loss.item():.4e} "
                f"| PDE: {loss_pde.item():.4e} | BC: {loss_bc.item():.4e}"
            )

    # Avaliação em malha 100x100 e geração do gráfico
    model.eval()
    lin = np.linspace(0.0, 1.0, 100)
    X, Y = np.meshgrid(lin, lin)
    grid = np.stack([X.ravel(), Y.ravel()], axis=1)

    with torch.no_grad():
        pred = model(torch.tensor(grid, dtype=torch.float32, device=device)).cpu().numpy()

    plot_velocity_magnitude(
        grid[:, 0],
        grid[:, 1],
        pred[:, 0],
        pred[:, 1],
        "outputs/figures/cavity_velocity.png",
    )
    print("Gráfico salvo em outputs/figures/cavity_velocity.png")


if __name__ == "__main__":
    main()