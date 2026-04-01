import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from transformers import AutoTokenizer, AutoModel
import torch.nn.functional as F

def generate_dior_semantic_matrix_v2():
    print("正在加载语言模型 (BERT) 以提取注入了物理背景的语义先验...")
    local_model_path = "/home/lyp/code/LAE-DINO/weights/bert-base-uncased"
    
    tokenizer = AutoTokenizer.from_pretrained(local_model_path)
    model = AutoModel.from_pretrained(local_model_path)
    model.eval()

    # DIOR 的 20 个类别的严格顺序
    dior_classes = [
        'airplane', 'airport', 'groundtrackfield', 'harbor', 'baseballfield', 
        'overpass', 'basketballcourt', 'ship', 'bridge', 'stadium', 
        'storagetank', 'tenniscourt', 'expressway service area', 'trainstation', 
        'expressway toll station', 'vehicle', 'golffield', 'windmill', 
        'chimney', 'dam'
    ]
    
    # ====== 核心创新：物理背景 Prompt 注入 ======
    # 我们不再只输入 "a photo of a {class}"，而是强制加上遥感场景的物理描述
    prompt_dict = {
        'airplane': "a photo of an airplane parked on the airport tarmac or flying in the sky",
        'airport': "a photo of an airport with runways, tarmac, and airplanes",
        'groundtrackfield': "a photo of a ground track field with running tracks and a central sports field",
        'harbor': "a photo of a harbor with docks, ships, and coastal water",
        'baseballfield': "a photo of a baseball field with a diamond shape and grass",
        'overpass': "a photo of an overpass bridge crossing over intersecting highways, city roads, and traffic", # 强调公路背景
        'basketballcourt': "a photo of a hard-surfaced basketball court",
        'ship': "a photo of a ship sailing on the water or docked at a harbor",
        'bridge': "a photo of a bridge spanning across a natural river, lake, or water body", # 强调水体背景
        'stadium': "a photo of a large stadium structure for sports and events",
        'storagetank': "a photo of circular storage tanks in an industrial area",
        'tenniscourt': "a photo of a rectangular tennis court",
        'expressway service area': "a photo of an expressway service area with parking lots next to a highway",
        'trainstation': "a photo of a train station with railway tracks and platforms",
        'expressway toll station': "a photo of an expressway toll station with toll booths on a highway",
        'vehicle': "a photo of a vehicle or car driving on a road or parked",
        'golffield': "a photo of a golf field with green grass and sand traps",
        'windmill': "a photo of a tall windmill with blades in an open field",
        'chimney': "a photo of a tall industrial chimney emitting smoke",
        'dam': "a photo of a large dam structure holding back water in a reservoir"
    }
    
    embeddings = []
    with torch.no_grad():
        for cls_name in dior_classes:
            # 使用带有丰富背景语义的文本描述
            text = prompt_dict[cls_name]
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
            outputs = model(**inputs)
            cls_embedding = outputs.last_hidden_state[:, 0, :]
            embeddings.append(cls_embedding)

    embeddings = torch.cat(embeddings, dim=0)

    print("正在重新计算注入背景后的余弦相似度矩阵 M...")
    sim_matrix = torch.zeros((20, 20))
    for i in range(20):
        for j in range(20):
            sim_matrix[i, j] = F.cosine_similarity(embeddings[i].unsqueeze(0), embeddings[j].unsqueeze(0))

    # 依然归一化到 [0, 1]
    M = 0.5 * (sim_matrix + 1.0)
    M_np = M.numpy()

    # ====== 重点事实验证 ======
    idx_overpass = dior_classes.index('overpass')
    idx_bridge = dior_classes.index('bridge')
    idx_airplane = dior_classes.index('airplane')
    idx_airport = dior_classes.index('airport')
    
    print("\n" + "="*50)
    print("【引入物理背景描述后的新结果】")
    print(f"事实验证 1 (高度相似类): [airplane] 与 [airport] 的关系系数 M = {M_np[idx_airplane, idx_airport]:.4f}")
    print(f"事实验证 2 (我们想推开的类): [overpass] 与 [bridge] 的关系系数 M = {M_np[idx_overpass, idx_bridge]:.4f}")
    print("="*50 + "\n")

    # 保存路径准备
    output_dir = "/home/lyp/code/LAE-DINO/output/text_sim/"
    os.makedirs(output_dir, exist_ok=True)

    # 绘制热力图
    plt.figure(figsize=(16, 14))
    sns.heatmap(M_np, xticklabels=dior_classes, yticklabels=dior_classes, 
                annot=False, cmap='YlGnBu', fmt=".2f", square=True)
    plt.title("DIOR Dataset Semantic Relationship Matrix $M$ (Background Injected)", fontsize=16)
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, "dior_semantic_matrix_M_v2.png")
    plt.savefig(save_path, dpi=300)

    npy_path = os.path.join(output_dir, "dior_semantic_matrix_v2.npy")
    np.save(npy_path, M_np)
    print(f"✅ 更新后的矩阵权重文件已保存至: {npy_path}")

if __name__ == "__main__":
    generate_dior_semantic_matrix_v2()