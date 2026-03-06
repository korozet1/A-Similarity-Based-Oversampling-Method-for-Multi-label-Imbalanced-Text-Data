import random
import os
import shutil


def parse_csic_file(file_path, label):
    dataset = []
    if not os.path.exists(file_path): return dataset
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
        raw_requests = content.split('\n\n')
        for req in raw_requests:
            req = req.strip()
            if req:
                single_line_req = req.replace('\n', ' ').replace('\r', '').replace('\t', ' ')
                dataset.append((single_line_req, label))
    return dataset


def main():
    print("正在重新平衡并切分数据...")
    normal_data = parse_csic_file('old_data/normalTrafficTraining.txt', 0)
    normal_data += parse_csic_file('old_data/normalTrafficTest.txt', 0)
    anomalous_data = parse_csic_file('old_data/anomalousTrafficTest.txt', 1)

    random.shuffle(normal_data)
    random.shuffle(anomalous_data)

    # --- 重新规划数据比例 ---
    # 1. 训练集 (5000:500)
    train_data = normal_data[:5000] + anomalous_data[:500]

    # 2. 验证集 (1000:500)
    dev_data = normal_data[5000:6000] + anomalous_data[500:1000]

    # 3. 测试集 (1000:500) - 补全这个文件！
    test_data = normal_data[6000:7000] + anomalous_data[1000:1500]

    # 4. 无标签池 (剩下的)
    unlabeled_data = normal_data[7000:] + anomalous_data[1500:]

    os.makedirs('data', exist_ok=True)

    # 写入文件
    def save_file(path, data, has_label=True):
        with open(path, 'w', encoding='utf-8') as f:
            for item in data:
                if has_label:
                    f.write(f"{item[0]}\t{item[1]}\n")
                else:
                    f.write(f"{item[0]}\n")

    save_file('data/train.txt', train_data)
    save_file('data/dev.txt', dev_data)
    save_file('data/test.txt', test_data)  # 生成测试集
    save_file('data/unlabeled.txt', unlabeled_data, has_label=False)

    # 备份原始训练集用于算法重置
    shutil.copy('data/train.txt', 'data/train_original.txt')

    # 写入类别文件
    with open('data/class.txt', 'w', encoding='utf-8') as f:
        f.write("Normal\nAnomalous\n")

    print(f"✅ 所有文件已生成！")
    print(
        f"训练集: {len(train_data)} | 验证集: {len(dev_data)} | 测试集: {len(test_data)} | 无标签池: {len(unlabeled_data)}")


if __name__ == '__main__':
    main()