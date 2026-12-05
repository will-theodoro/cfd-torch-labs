import torch
from src.data.dataset import sample_collocation_points
from src.models.pinn import CFDNet
from src.physics.navier_stokes import navier_stokes_2d_residual


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Treinando em: {device}")

    model = CFDNet(in_dim=2, out_dim=3, hidden_dim=64, num_layers=5).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    nu = 0.01

    for epoch in range(1, 1001):
        optimizer.zero_grad()

        xy_col = sample_collocation_points(2048, device)
        r_cont, r_mom_x, r_mom_y = navier_stokes_2d_residual(model, xy_col, nu)

        loss_pde = (r_cont**2).mean() + (r_mom_x**2).mean() + (r_mom_y**2).mean()
        # TODO: Somar aqui a loss das condições de contorno (loss_bc)

        loss_pde.backward()
        optimizer.step()

        if epoch % 200 == 0:
            print(f"Epoch {epoch:04d} | Loss PDE: {loss_pde.item():.6e}")


if __name__ == "__main__":
    main()
