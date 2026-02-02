import torch
from model import MNISTNet
from fastapi import FastAPI, UploadFile, File
from PIL import Image
from pillow_heif import register_heif_opener
import torchvision.transforms as transforms
# import matplotlib
# matplotlib.use("Agg")  # 非 GUI backend
# import matplotlib.pyplot as plt


register_heif_opener()

app = FastAPI()

# Load the trained model
model = MNISTNet()
state_dict= torch.load('mnist_cnn.pth', map_location= 'cpu')
model.load_state_dict(state_dict)
model.eval()

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

@app.get("/")
def root():
    return {"message": "Model running..."}

@app.post("/predict")
def predict(file: UploadFile = File(...)):
    image = Image.open(file.file)
    x = transform(image).unsqueeze(0)
    x = 1.0 - x  # Invert colors

    # plt.imshow(x[0, 0], cmap="gray")
    # plt.savefig("debug_input.png")
    # plt.close()

    with torch.no_grad():
        pred = model(x).argmax(dim=1).item()

    return {"prediction": pred}