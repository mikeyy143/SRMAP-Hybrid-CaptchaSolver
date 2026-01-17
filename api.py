import torch
from fastapi import FastAPI, UploadFile, File
from PIL import Image
from torch import nn
import torchvision.transforms as T

CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
IDX2CHAR = {i + 1: c for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1

class CRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1,64,3,1,1), nn.ReLU(), nn.MaxPool2d(2,2),
            nn.Conv2d(64,128,3,1,1), nn.ReLU(), nn.MaxPool2d(2,2),
            nn.Conv2d(128,256,3,1,1), nn.ReLU(),
            nn.Conv2d(256,256,3,1,1), nn.ReLU(), nn.MaxPool2d((2,1)),
            nn.Conv2d(256,512,3,1,1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.MaxPool2d((2,1))
        )
        self.pool = nn.AdaptiveAvgPool2d((1,None))
        self.rnn = nn.LSTM(512,256,bidirectional=True,num_layers=2)
        self.fc = nn.Linear(512,NUM_CLASSES)

    def forward(self,x):
        x = self.pool(self.cnn(x))
        b,c,_,w = x.shape
        x = x.view(b,c,w).permute(2,0,1)
        x,_ = self.rnn(x)
        return self.fc(x)

device = "cuda" if torch.cuda.is_available() else "cpu"

model = CRNN().to(device)
model.load_state_dict(torch.load("captcha_crnn.pth", map_location=device))
model.eval()

tf = T.Compose([
    T.Grayscale(),
    T.Resize((32,240)),
    T.ToTensor(),
    T.Normalize((0.5,), (0.5,))
])

app = FastAPI()

def decode(preds):
    preds = preds.softmax(2).argmax(2)
    preds = preds.permute(1,0)
    texts = []
    for p in preds:
        prev = 0
        s = ""
        for c in p:
            c = c.item()
            if c != prev and c != 0:
                s += IDX2CHAR[c]
            prev = c
        texts.append(s)
    return texts

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img = Image.open(file.file).convert("L")
    img = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(img)
    text = decode(out)[0]
    return {"text": text}
