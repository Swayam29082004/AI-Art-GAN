import torch
import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.utils as vutils
from cyclegan import Generator, Discriminator

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Dataset
class CustomDataset(Dataset):
    def __init__(self, root, transform=None):
        self.files = [os.path.join(root, f) for f in os.listdir(root) if f.endswith(".jpg")]
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        img = Image.open(self.files[index]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img

# Transform
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# Paths
dataset_A = CustomDataset("dataset/train/trainA", transform)
dataset_B = CustomDataset("dataset/train/trainB", transform)

loader_A = DataLoader(dataset_A, batch_size=1, shuffle=True)
loader_B = DataLoader(dataset_B, batch_size=1, shuffle=True)

# Models
G_AB = Generator().to(device)
G_BA = Generator().to(device)
D_A = Discriminator().to(device)
D_B = Discriminator().to(device)

# Loss
criterion_GAN = torch.nn.MSELoss()
criterion_cycle = torch.nn.L1Loss()

# Optimizers
optimizer_G = torch.optim.Adam(list(G_AB.parameters()) + list(G_BA.parameters()), lr=0.0002)
optimizer_D_A = torch.optim.Adam(D_A.parameters(), lr=0.0002)
optimizer_D_B = torch.optim.Adam(D_B.parameters(), lr=0.0002)

# Output folder
os.makedirs("output", exist_ok=True)

# Training
for epoch in range(5):
    for i, (real_A, real_B) in enumerate(zip(loader_A, loader_B)):

        real_A = real_A.to(device)
        real_B = real_B.to(device)

        # ---- Train Generator ----
        optimizer_G.zero_grad()

        fake_B = G_AB(real_A)
        fake_A = G_BA(real_B)

        loss_G = criterion_GAN(D_B(fake_B), torch.ones_like(D_B(fake_B))) + \
                 criterion_GAN(D_A(fake_A), torch.ones_like(D_A(fake_A)))

        rec_A = G_BA(fake_B)
        rec_B = G_AB(fake_A)

        loss_cycle = criterion_cycle(rec_A, real_A) + criterion_cycle(rec_B, real_B)

        total_G_loss = loss_G + 10 * loss_cycle
        total_G_loss.backward()
        optimizer_G.step()

        # ---- Train Discriminator A ----
        optimizer_D_A.zero_grad()
        loss_D_A = criterion_GAN(D_A(real_A), torch.ones_like(D_A(real_A))) + \
                   criterion_GAN(D_A(fake_A.detach()), torch.zeros_like(D_A(fake_A)))
        loss_D_A.backward()
        optimizer_D_A.step()

        # ---- Train Discriminator B ----
        optimizer_D_B.zero_grad()
        loss_D_B = criterion_GAN(D_B(real_B), torch.ones_like(D_B(real_B))) + \
                   criterion_GAN(D_B(fake_B.detach()), torch.zeros_like(D_B(fake_B)))
        loss_D_B.backward()
        optimizer_D_B.step()

        # ✅ Save sample output
        if i == 0:
            vutils.save_image(fake_B, f"output/epoch_{epoch+1}.png", normalize=True)

    print(f"✅ Epoch {epoch+1} completed")

# Save model
torch.save(G_AB.state_dict(), "generator.pth")
print("🎉 Training complete, model saved as generator.pth")