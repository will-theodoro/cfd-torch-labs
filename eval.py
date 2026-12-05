import torch
from src.models.pinn import CFDNet


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CFDNet(in_dim=2, out_dim=3, hidden_dim=64, num_layers=5).to(device)
    model.eval()
    print("Modelo pronto para avaliação em:", device)


if __name__ == "__main__":
    main()
