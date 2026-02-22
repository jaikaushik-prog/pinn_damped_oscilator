import torch
from torch import nn

class Simple(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(1, 1)
    def forward(self, x):
        return self.fc(x)

def _grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
    )[0]

model = Simple()
z = torch.randn(10, 1, requires_grad=True)
xi = torch.randn(10, 1)

def pinn_loss(model, z):
    x = model(z)
    dx = _grad(x, z)
    loss = torch.mean(dx**2)
    return loss

optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
loss = pinn_loss(model, z)
loss.backward()
optimizer.step()

lbfgs = torch.optim.LBFGS(model.parameters(), lr=0.1)
def closure():
    # If I don't zero z.grad, what happens?
    lbfgs.zero_grad()
    loss = pinn_loss(model, z)
    print("requires_grad:", loss.requires_grad)
    loss.backward()
    return loss

lbfgs.step(closure)
print("done")
