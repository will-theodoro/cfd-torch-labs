import torch


def grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
    )[0]


def navier_stokes_2d_residual(model: torch.nn.Module, xy: torch.Tensor, nu: float):
    """Retorna os resíduos de continuidade e momento (x, y)."""
    xy.requires_grad_(True)
    pred = model(xy)
    u, v, p = pred[:, 0:1], pred[:, 1:2], pred[:, 2:3]

    u_grad = grad(u, xy)
    v_grad = grad(v, xy)
    p_grad = grad(p, xy)

    u_x, u_y = u_grad[:, 0:1], u_grad[:, 1:2]
    v_x, v_y = v_grad[:, 0:1], v_grad[:, 1:2]
    p_x, p_y = p_grad[:, 0:1], p_grad[:, 1:2]

    u_xx = grad(u_x, xy)[:, 0:1]
    u_yy = grad(u_y, xy)[:, 1:2]
    v_xx = grad(v_x, xy)[:, 0:1]
    v_yy = grad(v_y, xy)[:, 1:2]

    r_cont = u_x + v_y
    r_mom_x = (u * u_x + v * u_y) + p_x - nu * (u_xx + u_yy)
    r_mom_y = (u * v_x + v * v_y) + p_y - nu * (v_xx + v_yy)

    return r_cont, r_mom_x, r_mom_y
