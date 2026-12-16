"""3D picture of the loss around your trained model.  Run: python plot_loss_3d.py"""
import matplotlib.pyplot as plt
import numpy as np
import tiktoken
import torch

from gpt.config import DATA_DIR, PLOTS_DIR, pick_device
from gpt.training import calc_loss_batch, load_trained_model

DATA = DATA_DIR / "stories.txt"  # text used to measure the loss
STEPS = 21                     # grid points per side (fewer = faster)
SPAN = 1.0                     # how far to move away from the trained weights

device = pick_device()
model = load_trained_model(device)[0]

tokenizer = tiktoken.get_encoding("gpt2")
with open(DATA, encoding="utf-8") as f:
    text = f.read()[-20000:]  # end of the file
ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
x = torch.tensor([ids[i * 256:i * 256 + 256] for i in range(4)])
y = torch.tensor([ids[i * 256 + 1:i * 256 + 257] for i in range(4)])

torch.manual_seed(123)
params = list(model.parameters())
original = [p.detach().clone() for p in params]


def random_direction():
    """A random direction, scaled to the size of each weight matrix."""
    out = []
    for p in original:
        d = torch.randn(p.shape).to(p.device)
        out.append(d * p.norm() / d.norm() if p.dim() > 1 else torch.zeros_like(p))
    return out


d1, d2 = random_direction(), random_direction()
points = np.linspace(-SPAN, SPAN, STEPS)
loss = np.zeros((STEPS, STEPS))

with torch.no_grad():
    for i, a in enumerate(points):
        for j, b in enumerate(points):
            for p, o, u, v in zip(params, original, d1, d2):
                p.copy_(o + float(a) * u + float(b) * v)
            loss[j, i] = calc_loss_batch(x, y, model, device).item()
        print(f"row {i + 1}/{STEPS}")

X, Y = np.meshgrid(points, points)
try:
    plt.switch_backend("macosx")  # a window you can rotate with the mouse
except Exception:
    pass
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(X, Y, loss, cmap="viridis")
mid = STEPS // 2
ax.scatter(0, 0, loss[mid, mid], color="red", s=60, label="your model")
ax.set_xlabel("direction 1")
ax.set_ylabel("direction 2")
ax.set_zlabel("loss")
ax.legend()
PLOTS_DIR.mkdir(exist_ok=True)
fig.savefig(PLOTS_DIR / "loss-3d.png", dpi=150)
print("Saved plots/loss-3d.png")
plt.show()
