import laspy
import numpy as np

las = laspy.read(r"data\csl classify.las")

# 检查是否有 classification 字段
if hasattr(las, 'classification'):
    classes = np.asarray(las.classification)
    unique_classes, counts = np.unique(classes, return_counts=True)
    
    print("类别分布：")
    for cls, count in zip(unique_classes, counts):
        print(f"  类别 {cls}: {count} 个点 ({count/len(classes)*100:.1f}%)")
else:
    print("❌ 该LAS文件没有 classification 字段！")