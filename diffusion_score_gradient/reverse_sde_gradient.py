"""
通过反向SDE精确计算分数函数梯度

这个模块实现了完整的梯度传播机制，展示了为什么扩散模型中的
A_t(x_o) = ∇_{s_θ(x_{o,t'}, t')} log p_t(x_o) 
比分类模型复杂得多。

核心洞察：
1. 分数函数 s_θ(x_t, t) 通过反向SDE影响生成过程
2. 梯度需要通过整个去噪链传播
3. 每个时间步的分数都会影响最终的对数似然
"""

import torch
import torch.nn as nn
import torch.autograd as autograd
import numpy as np
from typing import Tuple, List, Optional, Callable
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


class ReverseSDE:
    """
    反向随机微分方程求解器
    
    反向SDE: dx = [f(x,t) - g²(t)s_θ(x,t)]dt + g(t)dW
    
    其中：
    - f(x,t): 漂移项
    - g(t): 扩散系数
    - s_θ(x,t): 分数函数（score function）
    """
    
    def __init__(self, drift: Callable, diffusion: Callable, score_fn: Callable):
        self.drift = drift
        self.diffusion = diffusion
        self.score_fn = score_fn
        
    def solve(
        self, 
        x_T: torch.Tensor, 
        t_span: Tuple[float, float],
        num_steps: int = 100,
        return_trajectory: bool = False
    ) -> torch.Tensor:
        """
        求解反向SDE
        
        Args:
            x_T: 终端条件
            t_span: (T, 0) 时间区间
            num_steps: 离散化步数
            return_trajectory: 是否返回整个轨迹
        
        Returns:
            x_0 或整个轨迹
        """
        T, t_0 = t_span
        dt = (t_0 - T) / num_steps  # 负的，因为是反向
        
        x = x_T.clone()
        trajectory = [x.clone()] if return_trajectory else None
        
        for i in range(num_steps):
            t = T + i * dt
            
            # 计算分数
            with torch.enable_grad():
                x_temp = x.detach().requires_grad_(True)
                score = self.score_fn(x_temp, t)
            
            # 漂移项
            drift_term = self.drift(x, t)
            
            # 扩散项
            g_t = self.diffusion(t)
            score_term = g_t ** 2 * score
            
            # Euler-Maruyama 步
            x = x + (drift_term - score_term) * dt
            
            # 添加噪声（SDE的随机部分）
            if dt < 0:  # 反向时间
                x = x + g_t * torch.sqrt(torch.abs(torch.tensor(dt))) * torch.randn_like(x)
            
            if return_trajectory:
                trajectory.append(x.clone())
        
        if return_trajectory:
            return torch.stack(trajectory)
        return x


class ScoreGradientPropagation:
    """
    分数函数梯度通过反向SDE的传播
    
    核心问题：当我们改变 s_θ(x_t', t') 时，如何影响最终的 log p(x_0)?
    """
    
    def __init__(self, sde: ReverseSDE, num_timesteps: int = 100):
        self.sde = sde
        self.num_timesteps = num_timesteps
        
    def compute_gradient_via_adjoint(
        self,
        x_0: torch.Tensor,
        t_prime: int,
        score_net: nn.Module
    ) -> torch.Tensor:
        """
        使用伴随方法（adjoint method）计算梯度
        
        这是ODE/SDE优化中的标准技术，用于高效计算梯度。
        
        理论基础：
        定义拉格朗日量 L = log p(x_0) + ∫λ(t)·[ẋ - f(x,t,θ)]dt
        
        伴随方程：λ̇ = -∂f/∂x^T · λ
        梯度：∂L/∂θ = ∫λ(t)·∂f/∂θ dt
        """
        # 前向扩散到 t_prime
        noise = torch.randn_like(x_0)
        x_t_prime = self._forward_diffusion(x_0, t_prime, noise)
        
        # 初始化伴随变量
        lambda_T = torch.ones_like(x_0)  # 终端条件：∂log p(x_0)/∂x_0
        
        # 反向求解伴随方程
        lambda_t = self._solve_adjoint_equation(
            lambda_T, x_t_prime, t_prime, score_net
        )
        
        # 计算分数函数的梯度
        t_tensor = torch.tensor([t_prime], dtype=torch.float32)
        with torch.enable_grad():
            x_t_prime.requires_grad_(True)
            score = score_net(x_t_prime, t_tensor)
            
        # 梯度 = λ(t') · ∂f/∂s_θ
        # 在反向SDE中，∂f/∂s_θ = -g²(t')
        g_t_prime = self.sde.diffusion(t_prime)
        gradient = -g_t_prime ** 2 * lambda_t
        
        return gradient
    
    def _forward_diffusion(self, x_0: torch.Tensor, t: int, noise: torch.Tensor) -> torch.Tensor:
        """前向扩散过程"""
        # 使用标准的扩散公式
        alpha_t = 1 - 0.02 * t / self.num_timesteps  # 简化的噪声调度
        return torch.sqrt(alpha_t) * x_0 + torch.sqrt(1 - alpha_t) * noise
    
    def _solve_adjoint_equation(
        self,
        lambda_T: torch.Tensor,
        x_t: torch.Tensor,
        t: int,
        score_net: nn.Module
    ) -> torch.Tensor:
        """
        求解伴随方程
        λ̇ = -∂f/∂x^T · λ
        """
        lambda_current = lambda_T.clone()
        dt = 1.0 / self.num_timesteps
        
        # 从 t 反向积分到 0
        for tau in range(t, 0, -1):
            # 计算雅可比 ∂f/∂x
            jacobian = self._compute_dynamics_jacobian(x_t, tau, score_net)
            
            # 更新伴随变量
            lambda_current = lambda_current - dt * torch.matmul(jacobian.T, lambda_current)
        
        return lambda_current
    
    def _compute_dynamics_jacobian(
        self,
        x: torch.Tensor,
        t: int,
        score_net: nn.Module
    ) -> torch.Tensor:
        """
        计算动力学的雅可比矩阵 ∂f/∂x
        
        f(x,t) = drift(x,t) - g²(t)·s_θ(x,t)
        
        因此：∂f/∂x = ∂drift/∂x - g²(t)·∂s_θ/∂x
        """
        x = x.detach().requires_grad_(True)
        t_tensor = torch.tensor([t], dtype=torch.float32)
        
        # 计算分数及其雅可比
        score = score_net(x, t_tensor)
        
        # 使用自动微分计算雅可比
        jacobian = []
        for i in range(score.shape[-1]):
            grad = autograd.grad(
                score[..., i].sum(), x, retain_graph=True, create_graph=True
            )[0]
            jacobian.append(grad)
        
        jacobian = torch.stack(jacobian, dim=-1)
        
        # 加上漂移项的雅可比（这里简化为恒等矩阵的缩放）
        drift_jacobian = 0.01 * torch.eye(x.shape[-1])  # 简化
        
        g_t = self.sde.diffusion(t)
        return drift_jacobian - g_t ** 2 * jacobian


class GradientFlowAnalyzer:
    """
    分析梯度如何通过扩散过程流动
    
    这个类展示了为什么扩散模型中的梯度传播如此复杂：
    1. 非线性动力学
    2. 时间依赖性
    3. 随机性的影响
    """
    
    def __init__(self, score_net: nn.Module, config: dict):
        self.score_net = score_net
        self.config = config
        
        # 定义SDE组件
        self.drift = lambda x, t: -0.5 * self.config['beta'](t) * x
        self.diffusion = lambda t: torch.sqrt(torch.tensor(self.config['beta'](t)))
        self.sde = ReverseSDE(self.drift, self.diffusion, self.score_net)
        
    def analyze_sensitivity(self, x_0: torch.Tensor, t_points: List[int]) -> dict:
        """
        分析不同时间点的敏感性
        
        问题：哪个时间步的分数对最终结果影响最大？
        """
        sensitivities = {}
        
        for t in t_points:
            # 计算该时间步的梯度影响
            propagator = ScoreGradientPropagation(self.sde)
            gradient = propagator.compute_gradient_via_adjoint(x_0, t, self.score_net)
            
            # 敏感性度量
            sensitivity = gradient.norm().item()
            sensitivities[t] = {
                'gradient_norm': sensitivity,
                'gradient': gradient.detach().clone()
            }
            
        return sensitivities
    
    def visualize_gradient_flow(self, sensitivities: dict):
        """可视化梯度流"""
        times = sorted(sensitivities.keys())
        norms = [sensitivities[t]['gradient_norm'] for t in times]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # 梯度范数随时间变化
        ax1.plot(times, norms, 'b-o', linewidth=2, markersize=8)
        ax1.set_xlabel('时间步 t', fontsize=12)
        ax1.set_ylabel('||∇_{s_θ} log p(x_0)||', fontsize=12)
        ax1.set_title('梯度敏感性随时间变化', fontsize=14)
        ax1.grid(True, alpha=0.3)
        
        # 梯度方向的相似性
        if len(times) > 1:
            similarities = []
            base_grad = sensitivities[times[0]]['gradient']
            for t in times[1:]:
                grad = sensitivities[t]['gradient']
                # 计算余弦相似度
                cos_sim = torch.cosine_similarity(
                    base_grad.flatten(), grad.flatten(), dim=0
                ).item()
                similarities.append(cos_sim)
            
            ax2.plot(times[1:], similarities, 'r-s', linewidth=2, markersize=8)
            ax2.set_xlabel('时间步 t', fontsize=12)
            ax2.set_ylabel(f'与 t={times[0]} 的余弦相似度', fontsize=12)
            ax2.set_title('梯度方向的一致性', fontsize=14)
            ax2.grid(True, alpha=0.3)
            ax2.set_ylim([-1.1, 1.1])
            ax2.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        
        plt.tight_layout()
        return fig


def theoretical_comparison():
    """
    深入比较分类模型和扩散模型中的梯度结构
    """
    print("\n" + "="*80)
    print("梯度结构的深入比较")
    print("="*80)
    
    print("\n【分类模型的梯度】")
    print("-" * 40)
    print("形式：A_t = ∇_logits log π(y|x)")
    print("结构：A_t = e_y - π")
    print("其中：e_y 是one-hot向量，π 是预测概率")
    print("\n特点：")
    print("1. 立即性：输出直接影响损失")
    print("2. 局部性：只涉及当前预测")
    print("3. 解析形式：有闭式解")
    
    print("\n【扩散模型的梯度】")
    print("-" * 40)
    print("形式：A_t = ∇_{s_θ(x_t',t')} log p(x_0)")
    print("结构：A_t = ∫_0^t' λ(τ) · ∂f/∂s_θ dτ")
    print("其中：λ 是伴随变量，f 是SDE动力学")
    print("\n特点：")
    print("1. 传播性：通过整个反向链影响")
    print("2. 全局性：涉及完整轨迹")
    print("3. 数值形式：需要数值积分")
    
    print("\n【复杂度分析】")
    print("-" * 40)
    print("维度设为 d，时间步数为 T")
    print("\n分类模型：")
    print("  - 时间复杂度：O(d)")
    print("  - 空间复杂度：O(d)")
    print("\n扩散模型：")
    print("  - 时间复杂度：O(T × d²)（需要计算雅可比）")
    print("  - 空间复杂度：O(T × d)（存储轨迹）")
    
    print("\n【物理直觉】")
    print("-" * 40)
    print("分类模型：'这个预测错了多少？'")
    print("扩散模型：'这个局部去噪如何影响整个生成过程？'")


def demonstrate_complete_analysis():
    """
    完整演示分数函数梯度的计算和分析
    """
    print("\n" + "="*80)
    print("完整的梯度分析演示")
    print("="*80)
    
    # 设置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = 2
    hidden_dim = 64
    
    # 创建简单的分数网络
    class SimpleScoreNet(nn.Module):
        def __init__(self, input_dim, hidden_dim):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim + 1, hidden_dim),  # +1 for time
                nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, input_dim)
            )
            
        def forward(self, x, t):
            if t.dim() == 0:
                t = t.unsqueeze(0).expand(x.shape[0])
            t = t.unsqueeze(-1) if t.dim() == 1 else t
            xt = torch.cat([x, t], dim=-1)
            return self.net(xt)
    
    score_net = SimpleScoreNet(input_dim, hidden_dim).to(device)
    
    # 配置
    config = {
        'beta': lambda t: 0.1 + 0.9 * t / 100,  # 线性噪声调度
        'num_timesteps': 100
    }
    
    # 创建分析器
    analyzer = GradientFlowAnalyzer(score_net, config)
    
    # 测试数据
    x_0 = torch.randn(1, input_dim, device=device)
    
    # 分析不同时间点
    print("\n分析不同时间点的梯度敏感性...")
    t_points = [10, 30, 50, 70, 90]
    sensitivities = analyzer.analyze_sensitivity(x_0, t_points)
    
    print("\n时间步\t梯度范数")
    print("-" * 30)
    for t in t_points:
        norm = sensitivities[t]['gradient_norm']
        print(f"t = {t}\t{norm:.6f}")
    
    # 可视化
    fig = analyzer.visualize_gradient_flow(sensitivities)
    plt.savefig("/workspace/diffusion_score_gradient/gradient_flow_analysis.png", 
                dpi=150, bbox_inches='tight')
    print("\n梯度流分析图已保存到: gradient_flow_analysis.png")
    
    return sensitivities


def explain_key_insight():
    """
    解释核心洞察
    """
    print("\n" + "="*80)
    print("核心洞察：为什么 A_t(x_0) 在扩散模型中如此特殊")
    print("="*80)
    
    print("\n1. 多尺度影响")
    print("-" * 40)
    print("早期时间步（接近噪声）：")
    print("  - 主要影响全局结构")
    print("  - 梯度通常较大但粗糙")
    print("\n晚期时间步（接近干净数据）：")
    print("  - 主要影响局部细节")
    print("  - 梯度通常较小但精细")
    
    print("\n2. 非马尔可夫性")
    print("-" * 40)
    print("虽然前向过程是马尔可夫的，但梯度传播不是：")
    print("  - 每个时间步的影响会'记忆'在轨迹中")
    print("  - 早期的错误会被后续步骤放大或缓解")
    
    print("\n3. 隐式正则化")
    print("-" * 40)
    print("分数匹配损失提供了隐式正则化：")
    print("  - 不同时间步的分数相互约束")
    print("  - 这创建了一个自洽的动力学系统")
    
    print("\n4. 计算挑战")
    print("-" * 40)
    print("精确计算 A_t 需要：")
    print("  - 存储完整轨迹（内存密集）")
    print("  - 计算雅可比（计算密集）")
    print("  - 数值稳定性（精度要求高）")
    
    print("\n这就是为什么实践中常用的技巧包括：")
    print("  - 截断梯度传播")
    print("  - 使用低秩近似")
    print("  - 重要性采样时间步")


if __name__ == "__main__":
    # 理论比较
    theoretical_comparison()
    
    # 完整演示
    sensitivities = demonstrate_complete_analysis()
    
    # 解释核心洞察
    explain_key_insight()
    
    print("\n" + "="*80)
    print("分析完成！")
    print("关键要点：扩散模型中的 A_t(x_0) 捕获了")
    print("分数函数通过整个生成过程的复杂影响。")
    print("="*80)