import torch


def sample_collocation_points(n_points: int, device: torch.device) -> torch.Tensor:
    """Amostra pontos aleatórios no interior do domínio [0, 1] x [0, 1]."""
    return torch.rand((n_points, 2), device=device)


def sample_boundary_points(n_per_edge: int, device: torch.device):
    """Retorna coordenadas (xy_bc) e velocidades alvo (uv_bc) das 4 paredes."""
    s = torch.rand((n_per_edge, 1), device=device)
    zeros = torch.zeros_like(s)
    ones = torch.ones_like(s)

    # Coordenadas das 4 paredes
    top = torch.cat([s, ones], dim=1)       # y = 1
    bottom = torch.cat([s, zeros], dim=1)   # y = 0
    left = torch.cat([zeros, s], dim=1)     # x = 0
    right = torch.cat([ones, s], dim=1)     # x = 1

    # Velocidades alvo (u, v)
    uv_top = torch.cat([ones, zeros], dim=1)              # u = 1, v = 0
    uv_wall = torch.zeros((n_per_edge, 2), device=device) # u = 0, v = 0

    xy_bc = torch.cat([top, bottom, left, right], dim=0)
    uv_bc = torch.cat([uv_top, uv_wall, uv_wall, uv_wall], dim=0)

    return xy_bc, uv_bc