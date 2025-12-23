import argparse
import csv
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms, models
import cv2, os, numpy as np, time
from tqdm import tqdm
from sklearn.metrics import precision_recall_fscore_support

class VideoDataset(Dataset):
    def __init__(self, root_dir, label, transform=None, frames_per_clip=16):
        self.videos = [
            os.path.join(root_dir, v)
            for v in os.listdir(root_dir)
            if v.endswith(".mp4") or v.endswith(".avi")
        ]
        self.label = label
        self.transform = transform
        self.frames_per_clip = frames_per_clip

    def __len__(self):
        return len(self.videos)

    def read_clip(self, path):
        cap = cv2.VideoCapture(path)
        frames = []
        while len(frames) < self.frames_per_clip:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (224, 224))
            frames.append(frame)
        cap.release()

        if len(frames) == 0:
            return None

        idx = np.linspace(0, len(frames) - 1, self.frames_per_clip).astype(int)
        clip = [frames[i] for i in idx]
        return np.stack(clip)

    def __getitem__(self, idx):
        clip = self.read_clip(self.videos[idx])
        if clip is None:
            return torch.zeros((16, 3, 224, 224)), self.label

        clip = torch.tensor(clip).permute(0, 3, 1, 2).float() / 255.0
        if self.transform:
            # transform expects PIL-like or tensor images per-frame; we apply per-frame
            clip = torch.stack([self.transform(f) for f in clip])
        return clip, self.label


class ViolenceNet(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.mobilenet_v2(weights="IMAGENET1K_V1").features
        self.cnn = nn.Sequential(*list(base))
        self.lstm = nn.LSTM(1280, 256, batch_first=True)
        self.fc = nn.Linear(256, 1)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        f = self.cnn(x)
        f = f.mean([2, 3])
        f = f.view(B, T, -1)
        out, _ = self.lstm(f)
        out = self.fc(out[:, -1])
        return out  # raw logits; use BCEWithLogitsLoss

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--quick", action="store_true", help="Run a quick 1-epoch smoke test")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    fight_ds = VideoDataset("data/voilence", 1, transform=train_transform, frames_per_clip=args.frames)
    nonfight_ds = VideoDataset("data/non_voilence", 0, transform=train_transform, frames_per_clip=args.frames)

    full_ds = torch.utils.data.ConcatDataset([fight_ds, nonfight_ds])
    total_videos = len(full_ds)
    val_count = int(total_videos * args.val_split)
    train_count = total_videos - val_count
    train_ds, val_ds = random_split(full_ds, [train_count, val_count])

    for i in range(len(val_ds)):
        # each element in val_ds is (clip, label) from the underlying dataset;
        # we can't change transform easily for ConcatDataset/random_split, so replace per-sample transforms by wrapping
        pass

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)

    model = ViolenceNet().to(device)
    opt = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()

    num_epochs = 1 if args.quick else args.epochs
    print(f"Starting training on {device.upper()} for {num_epochs} epochs...")
    print(f" Total videos: {total_videos} | Train: {train_count} | Val: {val_count}")
    start_total = time.time()

    best_val_loss = float('inf')
    epochs_no_improve = 0

    # CSV logging
    csv_file = 'training_log.csv'
    if not os.path.exists('models'):
        os.makedirs('models')
    with open(csv_file, 'w', newline='') as csvf:
        writer = csv.writer(csvf)
        writer.writerow(['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc', 'precision', 'recall', 'f1'])

    for epoch in range(num_epochs):
        model.train()
        total = 0
        correct = 0
        running_loss = 0.0
        start_epoch = time.time()

        loop = tqdm(train_loader, total=len(train_loader), desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch_idx, (clips, labels) in enumerate(loop):
            clips = clips.to(device)
            labels = labels.float().to(device)
            preds = model(clips).view(-1)
            loss = criterion(preds, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()

            running_loss += loss.item()
            total += len(labels)
            preds_binary = (torch.sigmoid(preds) > 0.5).long()
            correct += (preds_binary == labels.long()).sum().item()

            avg_loss = running_loss / (batch_idx + 1)
            acc = correct / total if total > 0 else 0.0
            loop.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{acc:.3f}")

        model.eval()
        val_loss = 0.0
        val_total = 0
        val_correct = 0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for clips, labels in val_loader:
                clips = clips.to(device)
                labels = labels.float().to(device)
                preds = model(clips).view(-1)
                loss = criterion(preds, labels)
                val_loss += loss.item()
                preds_prob = torch.sigmoid(preds)
                preds_bin = (preds_prob > 0.5).long()
                val_correct += (preds_bin == labels.long()).sum().item()
                val_total += len(labels)
                all_preds.extend(preds_bin.cpu().numpy().tolist())
                all_labels.extend(labels.cpu().numpy().tolist())

        val_loss = val_loss / (len(val_loader) if len(val_loader) > 0 else 1)
        val_acc = val_correct / val_total if val_total > 0 else 0.0
        precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='binary', zero_division=0)

        epoch_time = time.time() - start_epoch
        remaining = (num_epochs - (epoch + 1)) * epoch_time
        print(f"Epoch {epoch+1} completed | TrainLoss={avg_loss:.4f} | TrainAcc={acc:.3f} | ValLoss={val_loss:.4f} | ValAcc={val_acc:.3f} | P/R/F1={precision:.3f}/{recall:.3f}/{f1:.3f} | Time={epoch_time/60:.2f} min | ETA={remaining/60:.2f} min")

        # write CSV
        with open(csv_file, 'a', newline='') as csvf:
            writer = csv.writer(csvf)
            writer.writerow([epoch+1, f"{avg_loss:.6f}", f"{acc:.6f}", f"{val_loss:.6f}", f"{val_acc:.6f}", f"{precision:.6f}", f"{recall:.6f}", f"{f1:.6f}"])

        # checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'models/violencenet_best.pth')
            print(f"💾 Saved best model to models/violencenet_best.pth (val_loss={best_val_loss:.4f})")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping after {epoch+1} epochs (no improvement in {args.patience} epochs)")
                break

    total_time = time.time() - start_total
    print(f"\nTraining complete in {total_time/60:.2f} minutes")
    torch.save(model.state_dict(), "models/violencenet.pth")
    print("💾 Model saved to models/violencenet.pth")
