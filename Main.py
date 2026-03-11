import numpy as np
import pathlib
import matplotlib.image as ReadImg
from PIL import Image
import matplotlib.pyplot as plt

# --- Load MNIST Data --- #
def Get_Mnist_Data(Mnist_Data_Path):
    with np.load(Mnist_Data_Path) as f:
        # Images Shape: (No. Of Images, Height, Width) = (60000, 28, 28)
        # Labels Shape: (No. Of labels,) = (60000,)
        images, labels = f["x_train"], f["y_train"]

    images = images.astype("float32") / 255 # Normalizing Between (0 and 1)
    
    # Converts 2D Array Into 1D Array ((28x28) = 784) 
    images = np.reshape(images, (images.shape[0], images.shape[1] * images.shape[2]))
    labels = np.eye(10)[labels] # Creates 60,000 (1x10 identity matrix)
    return images, labels

# --- Load MY Data --- #
def Get_My_Data(My_Data_Path):

    Img_Folder = pathlib.Path(My_Data_Path)
    Images = np.array([], dtype='float32').reshape(0, 784)  
    Labels = np.array([], dtype='float32').reshape(0, 10) 
    
    # Looping Through All Images
    for Img_File in Img_Folder.glob('*'):

        Img = Image.open(Img_File).convert("L") # Convert to grayscale
        Img = np.array(Img).astype("float32") # Convert PIL Image to numpy array        
        
        # Normalizing 0-1 (Jpg, Jpeg contains Values till 0-255)
        if Img.max() > 2: Img = Img / 255

        # --- RESIZE IMAGE TO 28x28 IF NEEDED AND SAVE IT --- #
        if Img.shape[0] != 28 or Img.shape[1] != 28:
            # Convert to PIL Image so we can use high-quality resize
            img_pil = Image.fromarray((Img * 255).astype(np.uint8))  # Scale 0-1 to 0-255 for PIL
            img_resized = img_pil.resize((28, 28), Image.Resampling.LANCZOS)  # Resize with quality
            img_resized.save(Img_File)  # Save resized image back to directory so next time it's fast
            Img = np.array(img_resized).astype('float32') / 255  # Convert back to 0-1 range

        # PNG: Replace Transparent Pixels With White
        if len(Img.shape) == 3 and Img.shape[2] == 4:
            alpha = Img[:, :, 3]
            Img = Img[:, :, :3] * alpha[:, :, None] + (1 - alpha[:, :, None])

        # Detect Background: Use Corner Pixels
        Corners = [Img[0, 0], Img[-1, 0], Img[0, -1], Img[-1, -1]]
        BG = np.mean(Corners)

        # If Background Is Light Close To 1, Invert
        # Because in MNIST Dataset (BG = 0 (Black), Digit = 1 (White))
        if BG > 0.5: Img = 1 - Img

        Digit = int(Img_File.stem.split(' ')[0]) # Gets The File Name (2.png -> 2)
        Label = np.eye(10)[Digit] # (1x10 identity matrix)

        # Convert Shape (28, 28) -> (784,)
        Img = Img.reshape(-1)
    
        Images = np.vstack([Images, Img])    # Stack images vertically
        Labels = np.vstack([Labels, Label])  # Stack labels vertically

    return Images, Labels

class Model_Training:
    learn_rate = 0.01  # How much weights adjust per step (smaller = slower but steadier)
    epochs = 30        # Number of times the network sees the entire dataset

    def __init__(self, images , labels):
        self.images = images
        self.labels = labels

        # Weights: random small values so each neuron learns differently
        self.w_i_h = np.random.uniform(-0.5, 0.5, (128, 784))   # Input(784) -> Hidden(128)
        self.w_h_o = np.random.uniform(-0.5, 0.5, (10, 128))    # Hidden(128) -> Output(10)

        # Biases: start at 0, one per neuron in that layer
        self.b_i_h = np.zeros((128, 1))   # Hidden layer biases
        self.b_h_o = np.zeros((10, 1))    # Output layer biases

    def train(self):
        for epoch in range(Model_Training.epochs):
            nr_correct = 0 # Tracks correct predictions per epoch
            total_error = 0

            # Shuffle indices so both images & labels stay paired
            order = np.random.permutation(self.images.shape[0])

            for i in order:
                img = self.images[i].reshape(784, 1)  # (784,) -> (784, 1)
                lbl = self.labels[i].reshape(10, 1)    # (10,) -> (10, 1)

                # Forward propagation input -> hidden (y = mx + C)
                h_pre =  self.w_i_h @ img + self.b_i_h  # (hidden_prediction)
                h = 1 / (1 + np.exp(-h_pre)) # Sigmoid Function: (squeezed between 0 and 1)

                # Forward propagation hidden -> output (y= mx + c)
                o_pre = self.w_h_o @ h + self.b_h_o # (otuput_prediction)
                o_pre -= np.max(o_pre) # Prevent overflow in exp()
                o = np.exp(o_pre) / np.sum(np.exp(o_pre)) # SoftMax Function:

                # Cost / Error calculation (Mean Squared Error (MSE))
                total_error += 1 / len(o) * np.sum((o - lbl) ** 2) # Error
                nr_correct += int(np.argmax(o) == np.argmax(lbl)) # Accuracy

                # Back propagation output -> hidden (cost function derivative)
                delta_o = o - lbl  # Calculate Distance Between (Predicted Output & Real Output)
                self.w_h_o += -Model_Training.learn_rate * delta_o @ np.transpose(h) # Fix Weights
                self.b_h_o += -Model_Training.learn_rate * delta_o # Fix Biases

                # Back propagation Hidden -> Input (active function derivative)
                delta_h = np.transpose(self.w_h_o) @ delta_o * (h * (1 - h))
                self.w_i_h += -Model_Training.learn_rate * delta_h @ np.transpose(img) # Fix Weights
                self.b_i_h += -Model_Training.learn_rate * delta_h # Fix Biases

            avg_error = round(float(total_error / self.images.shape[0]), 4)
            Accuracy = round((nr_correct / self.images.shape[0]) * 100, 2)
            print(f"Epoch: {epoch}, Acc: {Accuracy} %, Error: {avg_error}")

    def Save_Model_Weights(self, file_path="./model_params_1.npz"):
        np.savez(file_path,
                 w_i_h=self.w_i_h, b_i_h=self.b_i_h,
                 w_h_o=self.w_h_o, b_h_o=self.b_h_o)
        print(f"Model saved to {file_path}")

    def Load_Model_Weights(self, file_path="./model_params_1.npz"):
        data = np.load(file_path)
        self.w_i_h = data["w_i_h"]
        self.b_i_h = data["b_i_h"]
        self.w_h_o = data["w_h_o"]
        self.b_h_o = data["b_h_o"]
        print(f"Model loaded from {file_path}")

    def Test_Model(self, load_weights=False, file_path="./model_params_1.npz"):
        if load_weights:
            self.Load_Model_Weights(file_path)
        while True:
            Index = input(f"\nEnter a number (0 - {self.images.shape[0] - 1}) or 'Q' to quit: ")
            if Index.upper() == 'Q': break

            img = self.images[int(Index)]
            lbl = self.labels[int(Index)]

            # Show the image
            plt.imshow(img.reshape(28, 28), cmap="Greys")

            # Forward propagation (predict)
            img = img.reshape(784, 1)
            h_pre = self.w_i_h @ img + self.b_i_h
            h = 1 / (1 + np.exp(-h_pre))
            o_pre = self.w_h_o @ h + self.b_h_o
            o = np.exp(o_pre) / np.sum(np.exp(o_pre))

            plt.title(f"Prediction: {o.argmax()}, Actual: {lbl.argmax()}")
            plt.show()


# --- Define Paths --- #
Mnist_Data_PATH = f"{pathlib.Path(__file__).parent.absolute()}/Training_Data/MNIST_Data/mnist.npz"
MY_Data_PATH = f"{pathlib.Path(__file__).parent.absolute()}/Training_Data/My Data"
HANDWRITTEN_PATH = f"{pathlib.Path(__file__).parent.absolute()}/Training_Data/Handwritten_Digits/HandWritten.npz"

# --- Load and Combine Data --- #
def Load_All_Data():
    # Load MNIST Data
    mnist_images, mnist_labels = Get_Mnist_Data(Mnist_Data_PATH)
    print(f"✓ MNIST Data Loaded: {mnist_images.shape[0]} images")

    # Load HANDWRITTEN Data
    handwritten_images, handwritten_labels = Get_Mnist_Data(HANDWRITTEN_PATH)
    print(f"HandWritten Data Loaded: {handwritten_images.shape[0]} images")

    # Load My Data
    my_images, my_labels = Get_My_Data(MY_Data_PATH)
    print(f"My Data Loaded: {my_images.shape[0]} images")

    # Combine all datasets
    all_sets = [(mnist_images, mnist_labels), (handwritten_images, handwritten_labels)]
    if my_images.shape[0] > 0: all_sets.append((my_images, my_labels))

    All_Images = np.vstack([s[0] for s in all_sets])
    All_Labels = np.vstack([s[1] for s in all_sets])
    print(f"✓ Combined data: {All_Images.shape[0]} images")

    return All_Images, All_Labels
   

if __name__ == "__main__":
    Images, Labels = Load_All_Data()
    #model = Model_Training(Images, Labels)
    #model.train()
    #model.Save_Model_Weights()
    #model.Test_Model(True)
