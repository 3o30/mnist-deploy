import torch
from model import MNISTNet

def main():
    # Load the trained model
    model = MNISTNet()
    
    #Load weights
    state_dict = torch.load('mnist_cnn.pth', map_location= 'cpu')
    model.load_state_dict(state_dict)

    #inference mode
    model.eval()
    print("Model loaded and set to evaluation mode.")

    #Fake test input
    x = torch.randn(1, 1, 28, 28)
    with torch.no_grad():
        logits= model(x)
        pred= logits.argmax().item()
    
    print(f'Prediction: {pred}')

if __name__ == "__main__":
    main()

