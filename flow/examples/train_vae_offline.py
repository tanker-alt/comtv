import pickle
import torch
import numpy as np
from flow.envs.multiagent.vae_mixture_ext import VaribadVAEMixtureExt
from flow.envs.multiagent.models import args_ml10_SDVT

# 1. 加载轨迹数据
vae_traj_buffer = []
with open("vae_traj_buffer.pkl", "rb") as f:
    while True:
        try:
            vae_traj_buffer.extend(pickle.load(f))
        except EOFError:
            break

# 2. 整理为 batch
obs_list = [item["obs"] for item in vae_traj_buffer]
act_list = [item["act"] for item in vae_traj_buffer]
reward_list = [item["reward"] for item in vae_traj_buffer]
# ...如有 next_obs, done, task 也整理

# 3. 转为 torch tensor
obs_batch = torch.FloatTensor(np.array(obs_list))
act_batch = torch.FloatTensor(np.array(act_list))
reward_batch = torch.FloatTensor(np.array(reward_list))
# ...

# 4. 初始化 VAE
args = args_ml10_SDVT.get_args([])
logger = None  # 可用 DummyLogger
vae = VaribadVAEMixtureExt(args, logger, lambda: 0)

# 5. 训练循环
for epoch in range(num_epochs):
    # 你可以按 batch 切片
    vae_loss = vae.encoder(actions=act_batch, states=obs_batch, rewards=reward_batch, hidden_state=None, return_prior=True)
    # ...调用 vae.compute_vae_loss() 或自定义 loss
    # ...优化器 step