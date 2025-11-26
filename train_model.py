import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import copy
from tqdm import tqdm
from model_cnn import EmotionCNN

# --- Config ---
TRAIN_DIR = "data/train" #đường dẫn train
TEST_DIR = "data/test" #đường dẫn test
MODEL_PATH = "cnn_emotion_rgb.pth" #đường dẫn model
IMG_SIZE = 48 #image resize
NUM_CLASSES = 7 # số lớp ảnh
BATCH_SIZE = 32
EPOCHS = 50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Data augmentation --- 
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)), #Resize ảnh về (48,48).
    transforms.RandomRotation(20), #xoay ngẫu nhiên ±20° → tăng đa dạng.
    transforms.RandomHorizontalFlip(), #lật ngang ngẫu nhiên → chống overfit.
    transforms.ToTensor(),
])

test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform) #đọc ảnh the thư mục con (mỗi folder là 1 class )
test_dataset = datasets.ImageFolder(TEST_DIR, transform=test_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- Model ---
model = EmotionCNN(num_classes=NUM_CLASSES).to(DEVICE)

# --- Loss & Optimizer ---
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# --- Train Loop ---
best_acc = 0.0
best_model_wts = copy.deepcopy(model.state_dict())

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0 #dùng để cộng dồn loss của tất cả batch trong epoch.
    correct = 0 #đếm tổng số ảnh đoán đúng trong epoch.
    total = 0 #đếm tổng số ảnh trong epoch (bằng size của train_dataset).
    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        #Tính tổng loss và số mẫu đoán đúng
        running_loss += loss.item() * images.size(0) #loss.item(): lấy loss dạng số float (do CrossEntropyLoss trả loss trung bình 1 batch).
        #images.size(0): batch_size (vd 32). -> Bạn nhân lại để ra tổng loss của tất cả mẫu trong batch
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_loss = running_loss / total
    train_acc = correct / total

    # --- Validation ---
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_loss /= val_total
    val_acc = val_correct / val_total
    print(f"Epoch [{epoch+1}/{EPOCHS}] "
          f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

    # --- Save best model ---
    if val_acc > best_acc:
        best_acc = val_acc
        best_model_wts = copy.deepcopy(model.state_dict())

model.load_state_dict(best_model_wts)
torch.save(model.state_dict(), MODEL_PATH)
print("Saved best model with val acc:", best_acc)
