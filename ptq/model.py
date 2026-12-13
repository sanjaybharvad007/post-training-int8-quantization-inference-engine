"""A small convolutional network with batch normalization, and its training."""
import numpy as np
import torch
import torch.nn as nn

WIDTHS = (16, 32, 64)


class Net(nn.Module):
    def __init__(self, widths=WIDTHS):
        super().__init__()
        c1, c2, c3 = widths
        self.conv1, self.bn1 = nn.Conv2d(1, c1, 3, padding=1, bias=False), nn.BatchNorm2d(c1)
        self.conv2, self.bn2 = nn.Conv2d(c1, c2, 3, padding=1, bias=False), nn.BatchNorm2d(c2)
        self.conv3, self.bn3 = nn.Conv2d(c2, c3, 3, padding=1, bias=False), nn.BatchNorm2d(c3)
        self.fc = nn.Linear(c3, 10)

    def forward(self, x):  # x: [n, 1, 8, 8]
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = torch.max_pool2d(x, 2)
        x = torch.relu(self.bn3(self.conv3(x)))
        return self.fc(x.mean(dim=(2, 3)))


def to_torch(x):
    """[n, h, w, c] numpy to [n, c, h, w] tensor."""
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


def train(x, y, seed, epochs=30, batch=64, lr=2e-3):
    """Train on one thread so that a seed gives the same network every time."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * ((len(x) + batch - 1) // batch))
    xt, yt = to_torch(x), torch.from_numpy(y)
    for _ in range(epochs):
        net.train()
        order = rng.permutation(len(x))
        for i in range(0, len(x), batch):
            idx = order[i:i + batch]
            xb = xt[idx]
            dx, dy = rng.integers(-1, 2, size=2)  # shift by up to one pixel
            xb = torch.roll(xb, (int(dy), int(dx)), dims=(2, 3))
            loss = nn.functional.cross_entropy(net(xb), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    return net


@torch.no_grad()
def predict(net, x):
    return net(to_torch(x)).numpy()
