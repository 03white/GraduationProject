import matplotlib.pyplot as plt
import numpy as np

# 数据准备
thresholds = [0.10, 0.15, 0.20, 0.30, 0.40]
typeI = [2.8774, 3.6417, 4.3990, 5.9711, 7.8220]
typeII = [6.0674, 5.6108, 5.2093, 4.5525, 3.8987]
total = [5.2278, 5.0925, 4.9961, 4.9259, None]  # 最后一位缺失

# 创建图表
fig, ax1 = plt.subplots(figsize=(7, 5))

# 左侧轴：绘制Type I和Type II误差
ax1.plot(thresholds, typeI, 'o-', color='#2196F3', linewidth=2, markersize=8, label='Type I Error (地面误删)')
ax1.plot(thresholds, typeII, 's-', color='#FF9800', linewidth=2, markersize=8, label='Type II Error (非地面误留)')
ax1.set_xlabel('P(Ground) Threshold', fontsize=12)
ax1.set_ylabel('Type I / Type II Error (%)', fontsize=12)
ax1.tick_params(axis='y')

# 右侧轴：绘制Total Error
ax2 = ax1.twinx()
# 过滤掉缺失值
valid_x = [0.10, 0.15, 0.20, 0.30]
valid_total = [5.2278, 5.0925, 4.9961, 4.9259]
ax2.plot(valid_x, valid_total, '^--', color='#4CAF50', linewidth=2, markersize=10, label='Total Error')
ax2.set_ylabel('Total Error (%)', fontsize=12)
ax2.tick_params(axis='y')

# 标注最优总误差点
best_idx = valid_total.index(min(valid_total))
ax2.annotate(f'Best: {valid_total[best_idx]:.2f}%',
             xy=(valid_x[best_idx], valid_total[best_idx]),
             xytext=(valid_x[best_idx] + 0.05, valid_total[best_idx] + 0.05),
             arrowprops=dict(arrowstyle='->', color='#4CAF50'),
             fontsize=11, color='#4CAF50')

# 合并图例
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right', fontsize=10)

plt.title('CSF-CR: Error vs. Probability Threshold', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('csf_cr_threshold_analysis.png', dpi=300, bbox_inches='tight')
plt.show()