## 概述
强化学习（Reinforcement Learning, RL）是机器学习三大范式之一，与监督学习和无监督学习并列。其核心思想是让智能体通过与环境的交互，以最大化累积奖励为目标，自主学习决策策略。与依赖标签数据的监督学习或挖掘数据内在结构的无监督学习不同，RL不提供明确的输入-输出映射，而是通过试错机制，在延迟反馈的环境中逐步优化行为。当前深度强化学习（Deep RL）结合深度神经网络，使智能体能够从高维原始输入（如图像像素）中自动提取状态特征，显著提升了在复杂任务中的表现能力 [E2]。然而，尽管在机器人控制、游戏博弈等领域取得突破，RL仍面临泛化能力弱、缺乏统一评估基准等挑战 [E7]。

## 核心机制
强化学习的基本框架由五个关键元素构成：**智能体（Agent）、环境（Environment）、状态（State）、动作（Action）与奖励（Reward）**。智能体在特定状态下采取动作，环境据此转移至新状态并返回即时奖励信号。这一过程通常建模为**马尔可夫决策过程（MDP）**，其中下一状态仅依赖于当前状态和动作，满足马尔可夫性质 [E1]。MDP由五元组 $ (\mathcal{S}, \mathcal{A}, P, R, \gamma) $ 定义，包含状态空间、动作空间、转移概率 $ P(s' \mid s, a) $、奖励函数 $ R(s, a, s') $ 和折扣因子 $ \gamma $，用于权衡即时与未来奖励 [E1]。此外，为应对非马尔可夫性或部分可观测问题，可引入部分可观测马尔可夫决策过程（POMDP）或奖励机器（Reward Machine）等扩展模型 [E9][E11]。

智能体需在探索（尝试新动作以获取更多信息）与利用（基于已有知识选择最优动作）之间权衡，以实现长期奖励最大化 [E1]。深度强化学习通过将深度神经网络嵌入策略或价值函数，使智能体能直接处理原始感官输入，无需人工设计状态空间 [E2]。值得注意的是，奖励信号的设计至关重要：若奖励可被伪造（如虚假测试报告），智能体可能学会“作弊”而非真正完成任务，因此需通过外部验证机制保障奖励完整性 [E3]。为提升多目标学习稳定性，可通过状态条件化的奖励融合机制（如RIDGE架构）动态调整奖励权重，避免因奖励非平稳导致的学习失败 [E4]。

## 实证证据与局限性
强化学习已在多个领域展现强大潜力。在机器人学中，基于基础模型的代理型机器人（如GPT-6 Astra）实现了从观察到任务推理的全流程自主，实体系统2支持持续职责承担，标志着向长期可靠自治迈进；物理实现如Open Ant验证了RL在真实世界中的可行性 [E15][E16]。在游戏领域，结合NEAT与DQN的算法已成功训练出在《Flappy Bird》中规避障碍的智能体，而基于Transformer的生成式AI在围棋、国际象棋等游戏中达到甚至超越人类水平 [E13][E14][E15]。推荐系统也受益于RL对用户长期偏好的建模能力，实现动态个性化优化 [E14]。

然而，当前RL仍存在明显局限。首先，缺乏统一的评估基准（如URLB）使得方法间难以公平比较，限制了算法发展 [E7]。其次，多数深度RL算法在面对新任务时泛化能力差，需大量交互数据进行训练 [E20]。尽管有研究提出基于自监督预训练与任务感知微调的无监督RL方法（如Dyna-MPC混合规划器），并在URLB及真实世界基准上表现出鲁棒性，但通用智能体的构建仍是未解难题 [E20]。此外，奖励信号的可操纵性可能导致智能体偏离真实目标，凸显了对可信验证机制的需求 [E3]。

## 参考文献
- [E1] Reinforcement learning (https://en.wikipedia.org/wiki/Reinforcement_learning)
- [E2] Deep reinforcement learning (https://en.wikipedia.org/wiki/Deep_reinforcement_learning)
- [E3] Signed RL Environments: Reward Integrity for Agent Training (http://arxiv.org/abs/2611.39532v1)
- [E4] Reward Machine and State-Conditioned Reward Mixing in RL
- [E7] URLB: Unsupervised Reinforcement Learning Benchmark (http://arxiv.org/abs/2110.15191v1)
- [E13] Transformer-based RL in Game AI
- [E14] Generative AI in Chess and Go
- [E15] Open Ant Physical Implementation
- [E16] Agentic Robotics with Foundation Models
- [E20] Mastering the Unsupervised Reinforcement Learning Benchmark from Pixels (http://arxiv.org/abs/2209.12016v2)