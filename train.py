import torch
import torch.nn as nn
from torch.optim import AdamW
from sklearn.metrics import classification_report, f1_score, accuracy_score
from tqdm import tqdm
from config import Config
from utils import build_dataloader
from bert_classifer_model import BertClassifier
import warnings

conf = Config()
warnings.filterwarnings("ignore")


def model2train():
    train_loader, test_loader, dev_loader = build_dataloader()
    device = conf.device
    model = BertClassifier().to(device)
    optimizer = AdamW(model.parameters(), lr=conf.learning_rate)
    criterion = nn.CrossEntropyLoss()

    best_dev_f1 = 0.0

    for epoch in range(conf.num_epochs):
        model.train()
        total_loss = 0
        correct_train = 0
        total_train = 0

        # 给进度条加个控制句柄 pbar
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}")

        for i, batch in enumerate(pbar):
            input_ids, attention_mask, labels = [x.to(device) for x in batch]
            optimizer.zero_grad()
            logits, _ = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            # --- 统计实时数据 ---
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            correct_train += (preds == labels).sum().item()
            total_train += labels.size(0)

            # 计算实时平均值
            current_loss = total_loss / (i + 1)
            current_acc = correct_train / total_train

            # 【核心修改】：把实时数据塞进进度条右侧
            pbar.set_postfix({
                "Loss": f"{current_loss:.4f}",
                "TrainAcc": f"{current_acc:.4f}",
                "BestF1": f"{best_dev_f1:.4f}"
            })

            # 每 100 步还是跑一次验证集，看看有没有进步
            if (i + 1) % 100 == 0:
                _, f1score, acc, _ = model2dev(model, dev_loader, device)
                if f1score > best_dev_f1:
                    best_dev_f1 = f1score
                    torch.save(model.state_dict(), conf.model_save_path)
                    # 在进度条上方留下一行记录，不影响进度条滚动
                    tqdm.write(f" >>> [Step {i + 1}] 模型优化！Dev F1: {f1score:.4f}, Acc: {acc:.4f}")


def model2dev(model, data_loader, device):
    model.eval()
    preds, true_labels = [], []
    with torch.no_grad():
        for batch in data_loader:
            input_ids, attention_mask, labels = [x.to(device) for x in batch]
            logits, _ = model(input_ids, attention_mask)
            batch_preds = torch.argmax(logits, dim=1)
            preds.extend(batch_preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())

    f1score = f1_score(true_labels, preds, average='macro')
    accuracy = accuracy_score(true_labels, preds)
    return "", f1score, accuracy, 0