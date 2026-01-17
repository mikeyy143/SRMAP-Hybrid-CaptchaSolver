import os
import torch
import pandas as pd
from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHAR2IDX = {c: i + 1 for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1


class CaptchaDataset(Dataset):
    def __init__(self, roots):
        self.samples = []

        for root in roots:
            df = pd.read_csv(os.path.join(root, "labels.csv"), header=None)
            img_dir = os.path.join(root, "captchas")

            for img, label in df.values:
                label = str(label).strip().upper()
                if not label or not all(c in CHARS for c in label):
                    continue

                path = os.path.join(img_dir, img)
                if os.path.exists(path):
                    self.samples.append((path, label))

        self.tf = T.Compose([
            T.Grayscale(),
            T.Resize((32, 240)),
            T.ToTensor(),
            T.Normalize((0.5,), (0.5,))
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = self.tf(Image.open(path).convert("L"))
        target = torch.tensor([CHAR2IDX[c] for c in label], dtype=torch.long)
        return img, target, len(target)


def collate_fn(batch):
    imgs, labels, lengths = zip(*batch)
    return torch.stack(imgs), torch.cat(labels), torch.tensor(lengths)


class CRNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d((2, 1)),

            nn.Conv2d(256, 512, 3, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d((2, 1))
        )

        self.pool = nn.AdaptiveAvgPool2d((1, None))
        self.rnn = nn.LSTM(512, 256, bidirectional=True, num_layers=2)
        self.fc = nn.Linear(512, NUM_CLASSES)

    def forward(self, x):
        x = self.cnn(x)
        x = self.pool(x)

        b, c, _, w = x.size()
        x = x.view(b, c, w).permute(2, 0, 1)

        x, _ = self.rnn(x)
        return self.fc(x)


torch.backends.cudnn.benchmark = True
device = "cuda" if torch.cuda.is_available() else "cpu"

dataset = CaptchaDataset(["parent", "student"])
loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True,
    collate_fn=collate_fn
)

model = CRNN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CTCLoss(blank=0, zero_infinity=True)

for epoch in range(12):
    model.train()
    total_loss = 0

    for imgs, labels, lengths in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(imgs)
        log_probs = outputs.log_softmax(2)

        input_lengths = torch.full(
            (imgs.size(0),),
            log_probs.size(0),
            dtype=torch.long,
            device=device
        )

        loss = criterion(log_probs, labels, input_lengths, lengths)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch + 1} Loss {total_loss:.4f}")

torch.save(model.state_dict(), "captcha_crnn.pth")
