from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "fabric_classifier.pth"
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
BATCH_SIZE = 16
EPOCHS = 20

# Veri klasörünü, adı uzun olsa da proje içinde bulur.
dataset_candidates = [
    folder
    for folder in PROJECT_DIR.rglob("Fabric Classification.v2")
    if all((folder / split).is_dir() for split in ("train", "valid", "test"))
]

if not dataset_candidates:
    raise FileNotFoundError(
        "Veri klasörü bulunamadı. Fabric Classification.v2 klasörünün "
        "proje klasöründe olduğundan emin ol."
    )

DATA_DIR = dataset_candidates[0]
print(f"Veri klasörü: {DATA_DIR}")

mean = (0.485, 0.456, 0.406)
std = (0.229, 0.224, 0.225)

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

eval_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

train_data = datasets.ImageFolder(DATA_DIR / "train", transform=train_transform)
valid_data = datasets.ImageFolder(DATA_DIR / "valid", transform=eval_transform)
test_data = datasets.ImageFolder(DATA_DIR / "test", transform=eval_transform)

if train_data.classes != valid_data.classes or train_data.classes != test_data.classes:
    raise ValueError("train, valid ve test klasörlerindeki sınıflar aynı değil.")

print("Sınıflar:", train_data.classes)
print(
    f"Görüntü sayısı — train: {len(train_data)}, "
    f"valid: {len(valid_data)}, test: {len(test_data)}"
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Kullanılan cihaz:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

train_loader = DataLoader(
    train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)
valid_loader = DataLoader(
    valid_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)
test_loader = DataLoader(
    test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)

# Hazır ResNet18 ağırlıkları ilk çalıştırmada indirilebilir.
weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

# Önceki katmanları koru; son görüntü özelliklerini ve sınıflandırıcıyı eğit.
for parameter in model.parameters():
    parameter.requires_grad = False

for parameter in model.layer4.parameters():
    parameter.requires_grad = True

model.fc = nn.Linear(model.fc.in_features, len(train_data.classes))
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    (p for p in model.parameters() if p.requires_grad),
    lr=0.0003,
)


def measure_accuracy(loader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total if total else 0


best_valid_accuracy = 0.0

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    valid_accuracy = measure_accuracy(valid_loader)
    average_loss = total_loss / max(len(train_loader), 1)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} — "
        f"Eğitim kaybı: {average_loss:.4f}, "
        f"Doğrulama doğruluğu: {valid_accuracy:.1%}"
    )

    if valid_accuracy >= best_valid_accuracy:
        best_valid_accuracy = valid_accuracy
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "classes": train_data.classes,
            },
            MODEL_PATH,
        )

checkpoint = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
test_accuracy = measure_accuracy(test_loader)

print(f"\nTest doğruluğu: {test_accuracy:.1%}")
print(f"Eğitilmiş model kaydedildi: {MODEL_PATH}")