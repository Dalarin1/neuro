import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms

train_transform = transforms.Compose([
    transforms.ToPILImage(),                          
    transforms.RandomRotation(degrees=45),            
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)), 
    transforms.ToTensor(),                             
])

# Так как датасет каггла это .csv файлы, надо обработать их в читаемый торчем вид
# заодно и аугментировать 
class DigitsDataset(Dataset):
    def __init__(self, csv_path, has_labels=True, transform=None):
        df = pd.read_csv(csv_path)
        self.has_labels = has_labels
        self.transform = transform
        if has_labels:
            self.labels = torch.tensor(df['label'].values, dtype=torch.long)
            pixels = df.drop('label', axis=1).values
        else:
            pixels = df.values
        self.images = torch.tensor(pixels, dtype=torch.uint8).view(-1, 1, 28, 28)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        if self.transform:
            img = self.transform(img)
        else:
            img = img.float() / 255.0

        if self.has_labels:
            return img, self.labels[idx]
        return img

train_ds = DigitsDataset("train.csv", transform=train_transform)

class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1) 
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 16, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm2d(16)
        self.bn2 = nn.BatchNorm2d(32)
        self.bn3 = nn.BatchNorm2d(16)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(16 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 10) 
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = F.relu(self.bn3(self.conv3(x)))
        x = x.flatten(1)               
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x  

model = DigitCNN()
criterion = nn.CrossEntropyLoss()          
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3) 

train_loader = DataLoader(train_ds, batch_size=24, shuffle=True)

epochs = 15

for epoch in range(epochs):
    model.train()
    for index, (images, labels) in enumerate(train_loader):
        optimizer.zero_grad()          
        outputs = model(images)        
        loss = criterion(outputs, labels)
        loss.backward()               

        if index % 500 == 0:
            print(f'step {index}, loss = {loss.item()}')
        optimizer.step()               

model.eval()
predictions = []

with torch.no_grad():   
    test_ds = DigitsDataset("test.csv", has_labels=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)
    for images in test_loader:
        outputs = model(images)
        preds = outputs.argmax(dim=1)
        predictions.extend(preds.tolist())


submission = pd.DataFrame({
    "ImageId": range(1, len(predictions) + 1),   
    "Label": predictions
})
submission.to_csv("submission.csv", index=False)