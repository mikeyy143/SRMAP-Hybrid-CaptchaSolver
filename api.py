import asyncio
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import PlainTextResponse
from PIL import Image
from torch import nn
import torchvision.transforms as T
import uvicorn

MAX_QUEUE_SIZE = 64
INFERENCE_TIMEOUT = 10

CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
IDX2CHAR = {i + 1: c for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1

device = "cuda" if torch.cuda.is_available() else "cpu"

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

    def forward(self, x):
        x = self.pool(self.cnn(x))
        b,c,_,w = x.shape
        x = x.view(b,c,w).permute(2,0,1)
        x,_ = self.rnn(x)
        return self.fc(x)

model = CRNN().to(device)
model.load_state_dict(torch.load("captcha_crnn.pth", map_location=device))
model.eval()

with torch.no_grad():
    model(torch.zeros(1,1,32,240).to(device))

tf = T.Compose([
    T.Grayscale(),
    T.Resize((32,240)),
    T.ToTensor(),
    T.Normalize((0.5,), (0.5,))
])

request_queue = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)

app = FastAPI()

def decode(preds):
    preds = preds.softmax(2).argmax(2).permute(1,0)
    out = []
    for p in preds:
        s, prev = "", 0
        for c in p.tolist():
            if c != prev and c != 0:
                s += IDX2CHAR[c]
            prev = c
        out.append(s)
    return out

@app.on_event("startup")
async def start_worker():
    asyncio.create_task(worker())

async def worker():
    while True:
        img, future = await request_queue.get()
        try:
            with torch.no_grad():
                out = model(img)
            future.set_result(decode(out)[0])
        except Exception as e:
            future.set_exception(e)
        finally:
            request_queue.task_done()

@app.post("/captcha", response_class=PlainTextResponse)
async def predict(file: UploadFile = File(...)):
    if request_queue.full():
        raise HTTPException(status_code=503, detail="busy")

    img = Image.open(file.file).convert("L")
    img = tf(img).unsqueeze(0).to(device)

    loop = asyncio.get_running_loop()
    future = loop.create_future()
    await request_queue.put((img, future))

    try:
        text = await asyncio.wait_for(future, timeout=INFERENCE_TIMEOUT)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="timeout")
    return text

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=6000, workers=1, reload=False)