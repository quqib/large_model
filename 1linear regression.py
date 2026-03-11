import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# 1. 准备模拟数据：生成y = 2x + 1的带噪声数据（模拟真实场景）
x = np.linspace(-1, 1, 100)  # 生成-1到1之间的100个点
y = 2 * x + 1 + np.random.randn(*x.shape) * 0.2  # 真实值+噪声

# 2. 定义TensorFlow模型（只有1个全连接层，对应y=kx+b）
model = tf.keras.Sequential([
    tf.keras.layers.Dense(1, input_shape=(1,))  # 输入1维，输出1维
])

# 3. 配置训练参数：优化器（梯度下降）、损失函数（均方误差）
model.compile(optimizer='sgd',  # 随机梯度下降（最基础的优化器）
              loss='mse')       # 均方误差（衡量预测值和真实值的差距）

# 4. 训练模型：让TensorFlow自动找k和b的最优值
history = model.fit(x, y, epochs=50, verbose=1)  # 训练50轮

# 5. 用训练好的模型预测
y_pred = model.predict(x)

# 6. 可视化结果：真实数据 vs 模型拟合的直线
plt.scatter(x, y, label='真实数据')
plt.plot(x, y_pred, color='red', label='模型拟合')
plt.legend()
plt.show()

# 打印训练后的参数（接近k=2，b=1）
print("训练得到的参数：", model.layers[0].get_weights())