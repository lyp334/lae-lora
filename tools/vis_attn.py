import torch
import cv2
import matplotlib.pyplot as plt
import numpy as np
from mmdet.apis import init_detector
from mmcv.transforms import Compose

def visualize_deformable_attention(config_file, checkpoint_file, img_path, target_class_name):
    # 1. 初始化模型
    device = 'cuda:0'
    model = init_detector(config_file, checkpoint_file, device=device)
    model.eval()

    # 2. 准备数据预处理流水线
    cfg = model.cfg
    if 'test_pipeline' in cfg:
        pipeline_cfg = cfg.test_pipeline
    elif 'test_dataloader' in cfg and 'pipeline' in cfg.test_dataloader.dataset:
        pipeline_cfg = cfg.test_dataloader.dataset.pipeline
    elif 'test_dataloader' in cfg and 'dataset' in cfg.test_dataloader.dataset and 'pipeline' in cfg.test_dataloader.dataset.dataset:
        pipeline_cfg = cfg.test_dataloader.dataset.dataset.pipeline
    else:
        raise ValueError("未找到 pipeline 设置。")

    test_pipeline = Compose(pipeline_cfg)
    data_info = dict(img_path=img_path, img_id=0)
    data = test_pipeline(data_info)

    # ====== 核心修复：手动注入文本提示 (Text Prompt) ======
    # 忽略模型自动推断的 COCO 类别，强行使用 Dior 的 20 个类别
    dior_classes = (
        'airplane', 'airport', 'groundtrackfield', 'harbor', 'baseballfield', 
        'overpass', 'basketballcourt', 'ship', 'bridge', 'stadium', 
        'storagetank', 'tenniscourt', 'expressway service area', 'trainstation', 
        'expressway toll station', 'vehicle', 'golffield', 'windmill', 
        'chimney', 'dam'
    )
    
    # 覆盖模型的 class_names
    class_names = dior_classes
    model.dataset_meta['classes'] = dior_classes

    # 视觉-语言模型通常要求将所有类别用点号连接成一句话
    text_prompt = ' . '.join(class_names) + ' .' 
    
    # 强行赋予 data_samples text 属性
    data['data_samples'].text = text_prompt
    # ========================================================

    batch_data = {
        'inputs': [data['inputs']],
        'data_samples': [data['data_samples']]
    }

    # 3. 挂载 Hook 截获原始分类分数
    def head_forward_hook(module, inputs, output):
        if isinstance(output, tuple):
            module.cached_cls_scores = output[0].detach().cpu()
        elif isinstance(output, dict):
            module.cached_cls_scores = output['all_cls_scores'].detach().cpu()
            
    hook_handle = model.bbox_head.register_forward_hook(head_forward_hook)

    # 4. 执行严谨的前向传播
    with torch.no_grad():
        print("正在运行预处理与前向传播...")
        # 经过模型自带的 preprocessor (处理 Normalize 和 Padding)
        processed_data = model.data_preprocessor(batch_data, training=False)
        # 调用 predict 模式，走完完整流程
        _ = model(**processed_data, mode='predict')
        
    hook_handle.remove()

    # 5. 提取分类分数并定位最佳 Query
    # 取最后一层 (-1)，单张图 (0)
    cls_scores = model.bbox_head.cached_cls_scores[-1][0] 
    
    if target_class_name not in class_names:
        raise ValueError(f"类别 '{target_class_name}' 不在列表中！")
    target_class_id = class_names.index(target_class_name)

    target_scores = cls_scores[:, target_class_id].sigmoid()
    best_query_idx = torch.argmax(target_scores).item()
    best_score = target_scores[best_query_idx].item()
    print(f"[{target_class_name}] 最佳 Query 索引: {best_query_idx}, 置信度: {best_score:.4f}")

    # 6. 从底层提取坐标和权重缓存 (第一步中在底层修改的内容)
    try:
        locations = model.bbox_head.cached_sampling_locations[0, best_query_idx].cpu()
        weights = model.bbox_head.cached_attn_weights[0, best_query_idx].cpu()
    except AttributeError:
        raise AttributeError("未能提取到坐标，请确保第一步修改 multi_scale_deform_attn.py 的代码生效。")

    # 7. 绘制反投射图像
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, _ = img.shape

    locs = locations.view(-1, 2).numpy()
    wgts = weights.view(-1).numpy()

    # 恢复到原图尺寸
    locs[:, 0] = locs[:, 0] * w
    locs[:, 1] = locs[:, 1] * h

    plt.figure(figsize=(12, 12))
    plt.imshow(img)

    plt.scatter(locs[:, 0], locs[:, 1], 
                s=wgts * 800,  
                c=wgts, 
                cmap='jet', 
                alpha=0.6, 
                edgecolors='none')

    plt.title(f"Attention Sampling Points for '{target_class_name}'\nQuery ID: {best_query_idx} | Score: {best_score:.3f}")
    plt.axis('off')
    
    save_path = f"attention_map_{target_class_name}.png"
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"✅ 注意力图已生成: {save_path}")
    plt.show()

# ================= 启动逻辑 =================
if __name__ == '__main__':
    # 请确认这些路径正确
    config_file = '/home/lyp/code/LAE-DINO/mmdetection_lae/configs/lae_dino/lae_dino_swin-t_finetune_DIOR.py'
    checkpoint_file = '/home/lyp/code/LAE-DINO/weights/lae_dino_swint_lae1m-28ca3a15.pth'
    image_path = "/home/lyp/code/LAE-DINO/datasets/DIOR/JPEGImages-trainval/01794.jpg" # 找一张你提供的有立交桥的图
    
    visualize_deformable_attention(config_file, checkpoint_file, image_path, 'overpass')
