🎨 AI Art Generator using CycleGAN
📌 Overview

This project implements an AI-based Image-to-Image Translation system using CycleGAN (Generative Adversarial Network).
It transforms images from one domain to another (e.g., real photos → artistic images) without requiring paired datasets.

🧠 Technology Stack
Python 3
PyTorch
Torchvision
PIL (Python Imaging Library)
🏗️ Project Structure
AI-Art-GAN/
│── train.py
│── test.py
│── cyclegan.py
│── generator.pth
│── requirements.txt
│── dataset/
│ └── train/
│ ├── trainA/
│ └── trainB/
│── test.jpg
│── output.jpg
📸 Example Output
🔹 Input Image

🔹 Generated Output

👉 Transformation:

Input → AI Model → Artistic Output
⚙️ Installation
1️⃣ Clone Repository
git clone https://github.com/Swayam29082004/AI-Art-GAN
cd AI-Art-GAN
2️⃣ Install Dependencies
pip install -r requirements.txt

OR manually:

pip install torch torchvision pillow
📂 Dataset Setup
dataset/train/trainA/
dataset/train/trainB/
trainA → Input domain
trainB → Target domain
🏋️ Training
python train.py

✔ Output:

Epoch logs
Saved model → generator.pth
🧪 Testing
Add test image:
test.jpg
Run:
python test.py

✔ Output:

output.jpg
📊 How It Works
Generator (A → B)
Generator (B → A)
Discriminators check real vs fake
Loss Function:
Total Loss = GAN Loss + 10 × Cycle Loss
⚠️ Common Errors
❌ test.jpg not found

Multiple styles
👨‍💻 Author

Swayam S. Chaudhary
