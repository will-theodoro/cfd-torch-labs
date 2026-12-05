import torch


def sample_collocation_points(n_points: int, device: torch.device) -> torch.Tensor:
    """Amostra pontos aleatórios no domínio [0, 1] x [0, 1]."""
    return torch.rand((n_points, 2), device=device)
