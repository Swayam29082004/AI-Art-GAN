import torch
import os
from PIL import Image
import torchvision.transforms as transforms
from cyclegan import Generator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
G = Generator().to(device)
G.load_state_dict(torch.load("generator.pth", map_location=device))
G.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# ✅ Auto-pick image from dataset
folder = "dataset/train/trainA"
files = [f for f in os.listdir(folder) if f.endswith(".jpg")]

if len(files) == 0:
    raise Exception("❌ No images found in dataset folder")

img_path = os.path.join(folder, files[0])
print(f"Using image: {img_path}")

img = Image.open(img_path).convert("RGB")
img = transform(img).unsqueeze(0).to(device)

# Generate output
with torch.no_grad():
    output = G(img)

output = output.squeeze().cpu()

# Save output
os.makedirs("output", exist_ok=True)
transforms.ToPILImage()(output).save("output/output.jpg")

print("✅ Output saved as output/output.jpg")