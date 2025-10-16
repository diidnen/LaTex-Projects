"""
扩散模型中分数函数梯度的计算实现

本代码实现了如何计算 A_t(x_o) = ∇_{s_θ(x_{o,t'}, t')} log p_t(x_o)
即：时间步 t' 的分数估计对最终对数似然的梯度
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, List, Optional
import matplotlib.pyplot as plt


class DiffusionModel:
    """简化的扩散模型实现"""
    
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
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), self.alphas_cumprod[:-1]])
        
        # 用于计算的预计算量
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        
        # 后验方差
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        
    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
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
            noise = torch.randn_like(x_0)
            
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
        
        return sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise
    
    def predict_start_from_score(self, x_t: torch.Tensor, t: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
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
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
        
        return (x_t - sqrt_one_minus_alphas_cumprod_t * score) / sqrt_alphas_cumprod_t
    
    def p_mean_variance(self, x_t: torch.Tensor, t: torch.Tensor, score: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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
        sqrt_recip_alphas_t = self.sqrt_recip_alphas[t].view(-1, 1)
        betas_t = self.betas[t].view(-1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
        
        mean = sqrt_recip_alphas_t * (x_t - betas_t * score / sqrt_one_minus_alphas_cumprod_t)
        
        # 方差
        variance = self.posterior_variance[t].view(-1, 1)
        
        return mean, variance


class ScoreGradientCalculator:
    """计算 A_t(x_o) = ∇_{s_θ(x_{o,t'}, t')} log p_t(x_o)"""
    
    def __init__(self, diffusion: DiffusionModel):
        self.diffusion = diffusion
        
    def compute_direct_gradient(self, x_0: torch.Tensor, x_t: torch.Tensor, t: int, 
                                score_fn: nn.Module) -> torch.Tensor:
        """
        方法一：直接计算梯度（基于单步影响）
        
        ∂log p_θ(x_{t-1}|x_t) / ∂s_θ(x_t, t) = (1-α_t)/(σ_t² √α_t) * (x_{t-1} - μ_θ(x_t, t))
        
        注意：这只考虑了直接影响，不包括通过后续时间步的间接影响
        
        Args:
            x_0: 真实数据
            x_t: 时间步 t 的噪声数据
            t: 时间步
            score_fn: 分数网络
            
        Returns:
            梯度 A_t(x_o)
        """
        t_tensor = torch.tensor([t])
        
        with torch.enable_grad():
            score = score_fn(x_t, t_tensor)
            mean, variance = self.diffusion.p_mean_variance(x_t, t_tensor, score)
            
            # 计算 x_{t-1}（如果 t > 0）
            if t > 0:
                # 从 x_t 采样 x_{t-1}
                noise = torch.randn_like(x_t) if t > 0 else torch.zeros_like(x_t)
                x_t_minus_1 = mean + torch.sqrt(variance) * noise
            else:
                x_t_minus_1 = mean
            
            # 计算梯度
            alpha_t = self.diffusion.alphas[t]
            sigma_t = torch.sqrt(variance)
            
            gradient = ((1 - alpha_t) / (sigma_t**2 * torch.sqrt(alpha_t))) * (x_t_minus_1 - mean)
            
        return gradient
    
    def compute_adjoint_gradient(self, x_0: torch.Tensor, score_fn: nn.Module, 
                                 t_target: int, num_samples: int = 1) -> torch.Tensor:
        """
        方法二：伴随方法（Adjoint Method）
        
        这是最精确的方法，通过反向求解伴随ODE来计算梯度
        
        算法流程：
        1. 前向传播：模拟扩散过程 x_0 -> x_T
        2. 反向传播：求解伴随变量 λ_t
        3. 计算 A_t(x_o) = -1/2 * g(t)² * λ_t
        
        Args:
            x_0: 原始数据
            score_fn: 分数网络
            t_target: 目标时间步
            num_samples: 蒙特卡洛采样次数
            
        Returns:
            A_{t_target}(x_0)
        """
        batch_size = x_0.shape[0]
        device = x_0.device
        
        gradients = []
        
        for _ in range(num_samples):
            # 前向扩散过程
            x_trajectory = [x_0]
            noise_trajectory = []
            
            for t in range(self.diffusion.num_timesteps):
                noise = torch.randn_like(x_0)
                noise_trajectory.append(noise)
                x_t = self.diffusion.q_sample(x_0, torch.tensor([t]), noise)
                x_trajectory.append(x_t)
            
            # 初始化伴随变量 λ_0 = I (恒等映射)
            lambda_t = torch.ones_like(x_0)
            
            # 反向求解伴随ODE
            for t in reversed(range(1, self.diffusion.num_timesteps)):
                x_t = x_trajectory[t]
                t_tensor = torch.tensor([t]).to(device)
                
                # 计算分数
                with torch.enable_grad():
                    x_t_grad = x_t.clone().requires_grad_(True)
                    score = score_fn(x_t_grad, t_tensor)
                    
                    # 计算 Jacobian: ∂s_θ/∂x_t
                    jacobian = torch.autograd.grad(
                        outputs=score.sum(), 
                        inputs=x_t_grad,
                        create_graph=True,
                        retain_graph=True
                    )[0]
                    
                    # 更新伴随变量
                    # dλ/dt = -λ^T * ∂[f(x,t) - 1/2*g²*s_θ]/∂x
                    g_t = self.diffusion.sqrt_one_minus_alphas_cumprod[t]
                    lambda_t = lambda_t - 0.5 * g_t**2 * lambda_t * jacobian
            
            # 在目标时间步提取梯度
            if t_target < len(x_trajectory):
                x_target = x_trajectory[t_target]
                t_tensor = torch.tensor([t_target]).to(device)
                
                # 计算 A_t = -1/2 * g(t)² * λ_t
                g_target = self.diffusion.sqrt_one_minus_alphas_cumprod[t_target]
                A_t = -0.5 * g_target**2 * lambda_t
                gradients.append(A_t)
        
        # 平均多次采样
        return torch.stack(gradients).mean(dim=0)
    
    def compute_finite_difference_gradient(self, x_0: torch.Tensor, score_fn: nn.Module, 
                                          t_target: int, epsilon: float = 1e-3) -> torch.Tensor:
        """
        方法三：有限差分近似（用于验证）
        
        A_t ≈ [log p(x_0; s_θ + ε*δ) - log p(x_0; s_θ)] / ε
        
        Args:
            x_0: 原始数据
            score_fn: 分数网络
            t_target: 目标时间步
            epsilon: 扰动大小
            
        Returns:
            梯度近似
        """
        # 这是一个简化的实现，实际中需要完整的似然计算
        t_tensor = torch.tensor([t_target])
        
        # 前向扩散到时间步 t_target
        x_t = self.diffusion.q_sample(x_0, t_tensor)
        
        # 原始分数
        score_original = score_fn(x_t, t_tensor)
        
        # 扰动分数
        perturbation = torch.randn_like(score_original) * epsilon
        score_perturbed = score_original + perturbation
        
        # 计算预测的 x_0
        x_0_pred_original = self.diffusion.predict_start_from_score(x_t, t_tensor, score_original)
        x_0_pred_perturbed = self.diffusion.predict_start_from_score(x_t, t_tensor, score_perturbed)
        
        # 近似梯度（基于重构误差的变化）
        gradient = (x_0_pred_perturbed - x_0_pred_original) / epsilon
        
        return gradient


class SimpleScoreNetwork(nn.Module):
    """简单的分数网络（用于演示）"""
    
    def __init__(self, dim: int = 2, hidden_dim: int = 128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(dim + 1, hidden_dim),  # +1 for time embedding
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim)
        )
        
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入数据 [batch_size, dim]
            t: 时间步 [batch_size] or [1]
            
        Returns:
            分数估计 [batch_size, dim]
        """
        # 简单的时间嵌入
        t_embed = t.float().view(-1, 1).expand(x.shape[0], 1) / 1000.0
        x_t = torch.cat([x, t_embed], dim=-1)
        return self.network(x_t)


def visualize_gradient_influence(diffusion: DiffusionModel, score_fn: nn.Module, x_0: torch.Tensor):
    """
    可视化不同时间步的梯度影响
    
    Args:
        diffusion: 扩散模型
        score_fn: 分数网络
        x_0: 原始数据点
    """
    calculator = ScoreGradientCalculator(diffusion)
    
    # 计算不同时间步的梯度范数
    timesteps = range(0, diffusion.num_timesteps, 50)
    gradient_norms = []
    
    for t in timesteps:
        gradient = calculator.compute_finite_difference_gradient(x_0, score_fn, t)
        gradient_norms.append(gradient.norm().item())
    
    # 绘图
    plt.figure(figsize=(10, 6))
    plt.plot(list(timesteps), gradient_norms, marker='o')
    plt.xlabel('时间步 t')
    plt.ylabel('||A_t(x_0)||')
    plt.title('不同时间步的分数梯度影响大小')
    plt.grid(True)
    plt.savefig('/workspace/gradient_influence.png', dpi=150, bbox_inches='tight')
    print("图像已保存到 gradient_influence.png")


def example_usage():
    """示例：如何使用这些函数"""
    
    # 1. 创建扩散模型
    diffusion = DiffusionModel(num_timesteps=100)
    
    # 2. 创建简单的分数网络
    score_network = SimpleScoreNetwork(dim=2, hidden_dim=64)
    
    # 3. 创建一些测试数据（2D高斯）
    x_0 = torch.randn(1, 2) * 0.5  # 单个数据点
    
    print("=" * 60)
    print("扩散模型分数函数梯度计算示例")
    print("=" * 60)
    
    # 4. 创建梯度计算器
    calculator = ScoreGradientCalculator(diffusion)
    
    # 5. 在不同时间步计算梯度
    test_timesteps = [10, 30, 50, 70, 90]
    
    print("\n方法对比：")
    print("-" * 60)
    
    for t in test_timesteps:
        # 方法一：直接梯度
        grad_direct = calculator.compute_direct_gradient(x_0, x_0, t, score_network)
        
        # 方法三：有限差分
        grad_fd = calculator.compute_finite_difference_gradient(x_0, score_network, t)
        
        print(f"\n时间步 t={t}:")
        print(f"  直接梯度范数: {grad_direct.norm().item():.6f}")
        print(f"  有限差分范数: {grad_fd.norm().item():.6f}")
    
    # 6. 可视化
    print("\n" + "=" * 60)
    print("生成梯度影响可视化...")
    print("=" * 60)
    visualize_gradient_influence(diffusion, score_network, x_0)
    
    # 7. 分析
    print("\n" + "=" * 60)
    print("关键观察：")
    print("=" * 60)
    print("""
    1. **时间步依赖性**：梯度 A_t(x_o) 的大小随时间步变化，
       通常在中间时间步最大（最重要的去噪阶段）
       
    2. **与Softmax对比**：
       - Softmax: 梯度形式固定为 (I - π*π^T)，计算简单
       - 扩散模型: 需要考虑整个去噪链条，计算复杂
       
    3. **应用**：
       - 模型可解释性：识别关键时间步
       - 训练改进：基于重要性的时间步采样
       - 影响函数：分析训练数据的影响
    """)


if __name__ == "__main__":
    example_usage()
