import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("=" * 60)
print("股票因子分析 - 交互式学习示例")
print("=" * 60)

# 创建示例数据
print("\n### 示例1：理解 groupby 和 transform ###\n")

# 创建简单的示例数据
sample_data = pd.DataFrame({
    'ticker': ['000001', '000001', '000001', '000002', '000002', '000002'],
    'date': ['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-01', '2024-01-02', '2024-01-03'],
    'upshadow': [1.0, 1.5, 2.0, 0.5, 0.7, 0.6],
})

print("原始数据：")
print(sample_data)

print("\n执行：df.groupby('ticker')['upshadow'].transform(lambda x: x.rolling(2).mean())")
result = sample_data.groupby('ticker')['upshadow'].transform(lambda x: x.rolling(2).mean())
print("\n结果（5日滚动平均）：")
print(result)

print("\n\n### 示例2：理解 shift() 计算收益率 ###\n")

price_data = pd.DataFrame({
    'ticker': ['000001', '000001', '000001'],
    'date': ['2024-01-01', '2024-01-02', '2024-01-03'],
    'close': [10.0, 10.5, 10.2],
})

print("原始价格数据：")
print(price_data)

# 计算前一天的收盘价
price_data['prev_close'] = price_data.groupby('ticker')['close'].shift(1)
print("\n执行 shift(1) 后的 prev_close：")
print(price_data[['date', 'close', 'prev_close']])

# 计算收益率
price_data['return'] = (price_data['close'] - price_data['prev_close']) / price_data['prev_close']
print("\n计算出的收益率：")
print(price_data[['date', 'close', 'prev_close', 'return']])

print("\n\n### 示例3：理解 qcut() 分组 ###\n")

factor_data = pd.DataFrame({
    'ticker': ['000001', '000002', '000003', '000004', '000005', 
               '000006', '000007', '000008', '000009', '000010'],
    'factor_value': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    'return': [0.01, 0.02, 0.015, 0.03, 0.025, 0.04, 0.035, 0.05, 0.045, 0.06],
})

print("原始数据：")
print(factor_data)

# 按 factor_value 分成5组（示例用5组而不是10组）
factor_data['group'] = pd.qcut(factor_data['factor_value'], 5, labels=['最低', '低', '中', '高', '最高'])
print("\n执行 pd.qcut(factor_value, 5) 后：")
print(factor_data[['ticker', 'factor_value', 'group', 'return']])

# 计算每组的平均收益
group_return = factor_data.groupby('group')['return'].mean()
print("\n每组的平均收益：")
print(group_return)

print("\n\n### 示例4：理解相关系数 (IC) ###\n")

corr = factor_data['factor_value'].corr(factor_data['return'])
print(f"因子值与收益的相关系数: {corr:.4f}")
print(f"解释：")
if corr > 0.1:
    print("✓ 相关系数为正且较大，因子有较好的预测能力")
    print("  即：因子值高的股票，明日收益倾向于更高")
elif corr > 0:
    print("△ 相关系数为正但较小，因子预测能力一般")
elif corr > -0.1:
    print("△ 相关系数接近0，因子几乎没有预测能力")
else:
    print("✗ 相关系数为负，因子反向预测（可以反向使用）")

# 可视化
print("\n\n### 可视化：因子值 vs 收益 ###\n")
plt.figure(figsize=(10, 6))
scatter = plt.scatter(factor_data['factor_value'], factor_data['return'], s=100, alpha=0.6)
z = np.polyfit(factor_data['factor_value'], factor_data['return'], 1)
p = np.poly1d(z)
plt.plot(factor_data['factor_value'], p(factor_data['factor_value']), 
         "r--", linewidth=2, label=f'趋势线 (相关系数={corr:.3f})')
plt.xlabel('因子值')
plt.ylabel('收益率')
plt.title('因子值与收益的关系')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("\n\n### 总结 ###")
print("1. groupby + transform：用于对分组数据进行同形状的变换")
print("2. shift()：用于获取前一行（时间序列中的前一个时间点）")
print("3. qcut()：用于按分位数将连续变量转换为分组变量")
print("4. corr()：用于衡量两个变量的线性相关性")
print("5. 好因子的特征：分组收益递增，IC值较高")

