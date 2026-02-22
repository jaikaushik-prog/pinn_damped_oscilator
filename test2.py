import torch
from torch import nn

class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(1, 1)
    def forward(self, z):
        return self.fc(z)

def _grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
    )[0]

model = PINN()
# mimic sobol
points = torch.rand(10, 2)
z = points[:, 0:1] * 20.0
z.requires_grad_(True)

adam = torch.optim.Adam(model.parameters(), lr=0.1)

def pinn_loss():
    x = model(z)
    dx = _grad(x, z)
    return torch.mean(dx**2)

print("Adam step")
adam.zero_grad()
loss = pinn_loss()
loss.backward()
adam.step()

# Now L-BFGS
print("LBFGS step")
lbfgs = torch.optim.LBFGS(model.parameters(), lr=0.1)
def closure():
    lbfgs.zero_grad()
    loss = pinn_loss()
    print("closure loss.requires_grad:", loss.requires_grad)
    loss.backward()
    return loss

lbfgs.step(closure)
print("done")
