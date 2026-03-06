import os


def count_labels(file_path):
    if not os.path.exists(file_path):
        print(f"找不到文件: {file_path}，请检查路径。")
        return

    normal_count = 0
    anomalous_count = 0

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # 按照 \t 分割文本和标签
            parts = line.split('\t')
            if len(parts) == 2:
                label = parts[1]
                if label == '0':
                    normal_count += 1
                elif label == '1':
                    anomalous_count += 1

    print(f"📊 【{file_path}】 数据分布统计：")
    print(f"正常流量 (Normal - 标签 0)   : {normal_count} 条")
    print(f"异常流量 (Anomalous - 标签 1): {anomalous_count} 条")
    print("-" * 30)
    print(f"总数据量: {normal_count + anomalous_count} 条")


if __name__ == '__main__':
    # 统计 train.txt
    count_labels('data/train.txt')

    # # 你也可以顺便看看验证集
    count_labels('data/dev.txt')