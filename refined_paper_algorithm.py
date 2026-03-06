import torch
import torch.nn.functional as F
import os
import shutil
from tqdm import tqdm
from config import Config
from bert_classifer_model import BertClassifier
from train import model2train, model2dev
from utils import build_dataloader

conf = Config()
device = conf.device


def get_embeddings(model, texts, tokenizer, desc="特征提取"):
    model.eval()
    all_pooled = []
    # 针对 16G 显存，256 是最稳定的平衡点
    batch_size = 256
    with torch.no_grad():
        pbar = tqdm(range(0, len(texts), batch_size), desc=desc, leave=False)
        for i in pbar:
            batch_texts = texts[i:i + batch_size]
            inputs = tokenizer.batch_encode_plus(
                batch_texts, padding=True, truncation=True,
                max_length=128,  # 限制长度，大幅提速
                return_tensors='pt'
            ).to(device)

            _, pooled = model(inputs['input_ids'], inputs['attention_mask'])
            all_pooled.append(pooled.cpu())  # 及时移回CPU，释放显存
    return torch.cat(all_pooled, dim=0)


def calculate_intra_class_similarity(embeddings):
    """计算类内相似度 s_i"""
    if len(embeddings) < 2: return torch.tensor(1.0)
    norm_emb = F.normalize(embeddings, p=2, dim=1)
    sim_matrix = torch.mm(norm_emb, norm_emb.t())
    mask = ~torch.eye(sim_matrix.size(0), dtype=torch.bool)
    return sim_matrix[mask].mean()


def run_paper_algorithm():
    print(f"\n🚀 RTX 5060 Ti 16G 极速模式启动")
    print(f"🔍 当前 CUDA 状态: {torch.cuda.is_available()} | 设备: {torch.cuda.get_device_name(0)}")

    # 0. 数据初始化
    if os.path.exists('data/train_original.txt'):
        shutil.copy('data/train_original.txt', 'data/train.txt')

    balance_ratio = 0.5
    alpha = 0.92
    max_iter = 10

    with open('data/train.txt', 'r', encoding='utf-8') as f:
        current_train_lines = f.readlines()
    normal_lines = [l for l in current_train_lines if l.strip().endswith('\t0')]
    anom_texts = [l.split('\t')[0] for l in current_train_lines if l.strip().endswith('\t1')]

    # 【核心优化】：缩减无标签池，只取前 10000 条，足够论文复现使用
    with open('data/unlabeled.txt', 'r', encoding='utf-8') as f:
        unlabeled_pool = [line.strip() for line in f if line.strip()][:10000]
    print(f"📦 无标签池已缩减至: {len(unlabeled_pool)} 条 (扫描时间从小时级缩短至秒级！)")

    # 1. 训练基线
    print(f"\n[1] 训练 Baseline (异常样本: {len(anom_texts)})")
    model2train()

    model = BertClassifier().to(device)
    model.load_state_dict(torch.load(conf.model_save_path))
    _, _, dev_loader = build_dataloader()
    _, best_f1, _, _ = model2dev(model, dev_loader, device)
    print(f"📊 初始 Macro-F1: {best_f1:.4f}")

    # 2. 迭代挖掘
    for j in range(1, max_iter + 1):
        print(f"\n>>>> 迭代 {j}/{max_iter} <<<<")

        # A. 提取特征
        anom_embs = get_embeddings(model, anom_texts, conf.tokenizer, desc="[1/2] 分析异常特征")
        s_i = calculate_intra_class_similarity(anom_embs)
        f_i = torch.sqrt(1.0 / s_i)
        rho = 1.0 - best_f1

        # B. 动态配额
        n_needed = int(balance_ratio * len(normal_lines) * f_i * rho / max_iter)
        n_needed = max(min(n_needed, 500), 50)

        print(f"指标统计: f_i={f_i:.4f}, ρ={rho:.4f}, 目标新增={n_needed}")

        # C. 极速扫描池子
        center_vector = torch.mean(anom_embs, dim=0, keepdim=True).to(device)
        unlabeled_embs = get_embeddings(model, unlabeled_pool, conf.tokenizer, desc="[2/2] 扫描无标签池")

        similarities = F.cosine_similarity(unlabeled_embs.to(device), center_vector)
        candidate_indices = torch.where(similarities >= alpha)[0]

        if len(candidate_indices) < 10:
            print(f"⚠️ 阈值 {alpha:.2f} 过高，降低重试...")
            alpha -= 0.05
            continue

        # D. 节流采样并试训练
        actual_add = min(len(candidate_indices), n_needed)
        _, top_rel_idx = torch.topk(similarities[candidate_indices], actual_add)
        final_idx = candidate_indices[top_rel_idx].tolist()
        new_samples = [unlabeled_pool[i] for i in final_idx]

        print(f"📡 试训练: 加入 {len(new_samples)} 条新挖掘样本...")
        with open('data/train.txt', 'w', encoding='utf-8') as f:
            f.writelines(normal_lines)
            f.writelines([t + "\t1\n" for t in anom_texts])
            f.writelines([t + "\t1\n" for t in new_samples])

        model2train()

        # E. 效果评估
        temp_model = BertClassifier().to(device)
        temp_model.load_state_dict(torch.load(conf.model_save_path))
        _, new_f1, _, _ = model2dev(temp_model, dev_loader, device)

        if new_f1 > best_f1:
            print(f"✅ 性能提升! {best_f1:.4f} -> {new_f1:.4f}")
            best_f1 = new_f1
            model = temp_model
            anom_texts.extend(new_samples)
            # 移除已使用的
            unlabeled_pool = [unlabeled_pool[i] for i in range(len(unlabeled_pool)) if i not in final_idx]
            alpha -= 0.02
        else:
            print(f"❌ 性能未提升，本轮放弃")
            alpha += 0.02

    print("\n🏁 算法迭代流程结束！")


if __name__ == '__main__':
    run_paper_algorithm()