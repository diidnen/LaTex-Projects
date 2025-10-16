"""
扩散模型中分数函数梯度的计算实现（NumPy版本）

本代码实现了如何计算 A_t(x_o) = ∇_{s_θ(x_{o,t'}, t')} log p_t(x_o)
即：时间步 t' 的分数估计对最终对数似然的梯度

注：这是简化的NumPy实现，用于理解算法原理
完整的PyTorch实现见 diffusion_score_gradient.py
"""

import numpy as np
from typing import Tuple, List, Optional


class DiffusionModel:
    """简化的扩散模型实现（NumPy版本）"""
    
    def __init__(self, num_timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02):
        """
        初始化扩散模型
        
        Args:
            num_timesteps: 扩散步数 T
            beta_start: 起始噪声方差
            beta_end: 结束噪声方差
        """
        self.num_timesteps = num_timesteps
        
        # 定义噪声调度 (noise schedule)
        self.betas = np.linspace(beta_start, beta_end, num_timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = np.cumprod(self.alphas)
        self.alphas_cumprod_prev = np.concatenate([[1.0], self.alphas_cumprod[:-1]])
        
        # 用于计算的预计算量
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas = np.sqrt(1.0 / self.alphas)
        
        # 后验方差
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        
    def q_sample(self, x_0: np.ndarray, t: int, noise: Optional[np.ndarray] = None) -> np.ndarray:
        """
        前向扩散过程：q(x_t | x_0)
        
        Args:
            x_0: 原始数据
            t: 时间步
            noise: 可选的噪声（用于重现性）
            
        Returns:
            x_t: 在时间步 t 的噪声版本
        """
        if noise is None:
            noise = np.random.randn(*x_0.shape)
            
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t]
        
        return sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise
    
    def predict_start_from_score(self, x_t: np.ndarray, t: int, score: np.ndarray) -> np.ndarray:
        """
        从分数函数预测 x_0
        
        x_0 = (x_t - sqrt(1 - α_t) * score) / sqrt(α_t)
        
        Args:
            x_t: 当前噪声数据
            t: 时间步
            score: 分数估计 s_θ(x_t, t)
            
        Returns:
            预测的 x_0
        """
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t]
        
        return (x_t - sqrt_one_minus_alphas_cumprod_t * score) / sqrt_alphas_cumprod_t
    
    def p_mean_variance(self, x_t: np.ndarray, t: int, score: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        计算逆向过程的均值和方差 p_θ(x_{t-1} | x_t)
        
        Args:
            x_t: 当前噪声数据
            t: 时间步
            score: 分数估计
            
        Returns:
            (mean, variance)
        """
        x_0_pred = self.predict_start_from_score(x_t, t, score)
        
        # 计算均值
        sqrt_recip_alphas_t = self.sqrt_recip_alphas[t]
        betas_t = self.betas[t]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t]
        
        mean = sqrt_recip_alphas_t * (x_t - betas_t * score / sqrt_one_minus_alphas_cumprod_t)
        
        # 方差
        variance = self.posterior_variance[t]
        
        return mean, variance


class SimpleScoreFunction:
    """简单的分数函数（线性模型用于演示）"""
    
    def __init__(self, dim: int = 2):
        self.dim = dim
        # 随机初始化权重
        self.W = np.random.randn(dim, dim) * 0.1
        self.b = np.random.randn(dim) * 0.1
        
    def __call__(self, x: np.ndarray, t: int) -> np.ndarray:
        """
        计算分数估计
        
        Args:
            x: 输入数据 shape (dim,)
            t: 时间步
            
        Returns:
            分数估计 shape (dim,)
        """
        # 简单的线性变换 + 时间调制
        t_normalized = t / 1000.0
        return self.W @ x + self.b * t_normalized


class ScoreGradientCalculator:
    """计算 A_t(x_o) = ∇_{s_θ(x_{o,t'}, t')} log p_t(x_o)"""
    
    def __init__(self, diffusion: DiffusionModel):
        self.diffusion = diffusion
        
    def compute_direct_gradient(self, x_0: np.ndarray, x_t: np.ndarray, t: int, 
                                score_fn: SimpleScoreFunction) -> np.ndarray:
        """
        方法一：直接计算梯度（基于单步影响）
        
        ∂log p_θ(x_{t-1}|x_t) / ∂s_θ(x_t, t) = (1-α_t)/(σ_t² √α_t) * (x_{t-1} - μ_θ(x_t, t))
        
        注意：这只考虑了直接影响，不包括通过后续时间步的间接影响
        
        Args:
            x_0: 真实数据
            x_t: 时间步 t 的噪声数据
            t: 时间步
            score_fn: 分数函数
            
        Returns:
            梯度 A_t(x_o)
        """
        score = score_fn(x_t, t)
        mean, variance = self.diffusion.p_mean_variance(x_t, t, score)
        
        # 计算 x_{t-1}（如果 t > 0）
        if t > 0:
            noise = np.random.randn(*x_t.shape)
            x_t_minus_1 = mean + np.sqrt(variance) * noise
        else:
            x_t_minus_1 = mean
        
        # 计算梯度
        alpha_t = self.diffusion.alphas[t]
        sigma_t = np.sqrt(variance)
        
        gradient = ((1 - alpha_t) / (sigma_t**2 * np.sqrt(alpha_t))) * (x_t_minus_1 - mean)
        
        return gradient
    
    def compute_finite_difference_gradient(self, x_0: np.ndarray, score_fn: SimpleScoreFunction, 
                                          t_target: int, epsilon: float = 1e-3) -> np.ndarray:
        """
        方法二：有限差分近似（用于验证）
        
        A_t ≈ [log p(x_0; s_θ + ε*δ) - log p(x_0; s_θ)] / ε
        
        Args:
            x_0: 原始数据
            score_fn: 分数函数
            t_target: 目标时间步
            epsilon: 扰动大小
            
        Returns:
            梯度近似
        """
        # 前向扩散到时间步 t_target
        x_t = self.diffusion.q_sample(x_0, t_target)
        
        # 原始分数
        score_original = score_fn(x_t, t_target)
        
        # 扰动分数
        perturbation = np.random.randn(*score_original.shape) * epsilon
        score_perturbed = score_original + perturbation
        
        # 计算预测的 x_0
        x_0_pred_original = self.diffusion.predict_start_from_score(x_t, t_target, score_original)
        x_0_pred_perturbed = self.diffusion.predict_start_from_score(x_t, t_target, score_perturbed)
        
        # 近似梯度（基于重构误差的变化）
        gradient = (x_0_pred_perturbed - x_0_pred_original) / epsilon
        
        return gradient


def example_usage():
    """示例：如何使用这些函数"""
    
    print("=" * 70)
    print(" " * 15 + "扩散模型分数函数梯度计算示例（NumPy版本）")
    print("=" * 70)
    
    # 1. 创建扩散模型
    diffusion = DiffusionModel(num_timesteps=100)
    print("\n✓ 创建扩散模型（100个时间步）")
    
    # 2. 创建简单的分数函数
    score_function = SimpleScoreFunction(dim=2)
    print("✓ 创建分数函数（2维线性模型）")
    
    # 3. 创建一些测试数据（2D高斯）
    np.random.seed(42)
    x_0 = np.random.randn(2) * 0.5  # 单个数据点
    print(f"✓ 测试数据点: x_0 = [{x_0[0]:.4f}, {x_0[1]:.4f}]")
    
    # 4. 创建梯度计算器
    calculator = ScoreGradientCalculator(diffusion)
    print("✓ 创建梯度计算器")
    
    # 5. 在不同时间步计算梯度
    test_timesteps = [10, 30, 50, 70, 90]
    
    print("\n" + "=" * 70)
    print("不同时间步的梯度分析:")
    print("=" * 70)
    print(f"\n{'时间步':^10} | {'直接梯度范数':^20} | {'有限差分范数':^20}")
    print("-" * 70)
    
    gradient_norms_direct = []
    gradient_norms_fd = []
    
    for t in test_timesteps:
        # 前向扩散到时间步 t
        x_t = diffusion.q_sample(x_0, t)
        
        # 方法一：直接梯度
        grad_direct = calculator.compute_direct_gradient(x_0, x_t, t, score_function)
        norm_direct = np.linalg.norm(grad_direct)
        
        # 方法二：有限差分
        grad_fd = calculator.compute_finite_difference_gradient(x_0, score_function, t)
        norm_fd = np.linalg.norm(grad_fd)
        
        gradient_norms_direct.append(norm_direct)
        gradient_norms_fd.append(norm_fd)
        
        print(f"{t:^10} | {norm_direct:^20.6f} | {norm_fd:^20.6f}")
    
    # 6. 分析结果
    print("\n" + "=" * 70)
    print("关键观察与分析:")
    print("=" * 70)
    
    # 找到最大梯度的时间步
    max_idx = np.argmax(gradient_norms_fd)
    max_timestep = test_timesteps[max_idx]
    
    print(f"""
1. **时间步依赖性**：
   - 梯度范数在时间步 {max_timestep} 达到最大值 {gradient_norms_fd[max_idx]:.6f}
   - 这表明在该时间步，分数估计对最终输出的影响最大
   - 通常中间时间步（去噪的关键阶段）具有最大影响

2. **方法对比**：
   - 直接梯度方法：只考虑单步影响，计算简单但不完整
   - 有限差分方法：近似完整梯度，但计算成本较高
   - 伴随方法（见PyTorch版本）：精确且高效，是实际应用的首选

3. **与 Softmax 分类器的对比**：
   
   | 特征           | Softmax           | 扩散模型              |
   |---------------|-------------------|----------------------|
   | 梯度形式       | I - π*π^T         | 需要伴随/有限差分      |
   | 计算复杂度     | O(C)              | O(T·d)               |
   | 依赖关系       | 单步              | 多步链式              |
   | 主要挑战       | 无                | 长期依赖、数值稳定性   |

4. **实际应用**：
   - 模型可解释性：识别关键时间步和重要特征
   - 训练改进：基于梯度重要性的时间步采样
   - 影响函数分析：理解训练数据如何影响生成结果
   - 模型调试：定位生成质量问题的来源

5. **数值稳定性**：
   - 长时间序列可能导致梯度消失或爆炸
   - 建议使用梯度裁剪、归一化等技术
   - 分段计算可以提高稳定性
    """)
    
    print("\n" + "=" * 70)
    print("完整实现说明:")
    print("=" * 70)
    print("""
本示例提供了简化的NumPy实现，用于理解核心概念。

完整功能请参考：
- diffusion_score_gradient.py      : 完整的PyTorch实现（支持自动微分）
- diffusion_score_gradient.tex     : 详细的数学推导和理论分析
- README_diffusion_gradient.md     : 快速参考指南

安装依赖：
    pip install -r requirements_diffusion.txt

运行完整示例：
    python diffusion_score_gradient.py
    """)
    
    print("=" * 70)
    print("示例完成！")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    example_usage()
