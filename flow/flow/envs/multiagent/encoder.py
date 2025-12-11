import os
import pickle
import torch
import numpy as np
import matplotlib.pyplot as plt
from flow.envs.multiagent.model_encoder import RILI_Autoencoder
import datetime
from collections import defaultdict


def setup_config():
    """设置配置参数"""
    config = {
        'device': 'cpu',
        'data_dir': "/home/tk/CoTV/flow/data",
        # 模型超参数
        'timesteps': 1,
        'latent_dim': 5,  # 从10减小到5，减少过拟合
        'hidden_dim': 32,  # 从64减小到32，减少模型容量
        'reward_dim': 1,
        'batch_size': 64,
        'num_epochs': 30,  # 增加训练轮数以观察更长期趋势
        'learning_rate': 1e-4,  # 进一步降低学习率
        'validation_split': 0.2,  # 20% 数据用作验证集
        'weight_decay': 1e-5,   # 添加L2正则化
        'beta': 0.1,            # 增加KL损失权重，防止过拟合
        'dropout_rate': 0.2,    # 添加Dropout
    }
    return config


def find_max_file_idx(data_dir):
    """查找最大文件编号"""
    max_file_idx = 0
    for i in range(1, 200):  # 假设最大文件编号不超过200
        filename = f"transitions_{i}.pkl"
        if os.path.exists(os.path.join(data_dir, filename)):
            max_file_idx = i
        else:
            # 连续找不到3个文件就认为已经到达末尾
            if i > max_file_idx + 3:
                break

    print(f"发现的最大文件编号: {max_file_idx}")
    if max_file_idx == 0:
        raise FileNotFoundError(f"在 {data_dir} 中找不到任何 transitions_*.pkl 文件")
    return max_file_idx


def load_file(file_idx, data_dir):
    """加载指定编号的转换文件"""
    filename = f"transitions_{file_idx}.pkl"
    try:
        with open(os.path.join(data_dir, filename), "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        print(f"警告: 文件 {filename} 不存在")
        return None


def process_transitions(transitions, timesteps):
    """处理单个转换数据文件，提取轨迹"""
    if transitions is None:
        return None, None, None, None
    
    # 初始化存储列表
    tau_lists = [[] for _ in range(4)]
    actions_lists = [[] for _ in range(5)]
    states_lists = [[] for _ in range(5)]
    rewards_lists = [[] for _ in range(5)]
    
    # 按智能体分组轨迹
    agent_traj = defaultdict(list)
    for t in transitions:
        agent_traj[t["agent_id"]].append(t)
    
    # 检测维度
    state_dim = None
    action_dim = None
    if agent_traj:
        first_agent_key = list(agent_traj.keys())[0]
        if agent_traj[first_agent_key]:
            first_traj = agent_traj[first_agent_key][0]
            state_dim = first_traj["state"].shape[-1]
            action_dim = first_traj["action"].shape[-1]
    
    # 处理每个智能体的轨迹
    for traj in agent_traj.values():
        if len(traj) < timesteps + 4:
            continue
        
        for i in range(len(traj) - timesteps - 4):
            def make_tau(idx):
                """创建单个时间步的tau表示"""
                states = np.stack([traj[idx+j]["state"] for j in range(timesteps)], axis=0)
                actions = np.stack([traj[idx+j]["action"] for j in range(timesteps)], axis=0)
                rewards = np.stack([traj[idx+j]["reward"] for j in range(timesteps)], axis=0)
                tau = np.concatenate([states, actions, rewards.reshape(-1,1)], axis=1).reshape(-1)
                return tau, actions, states, rewards
            
            # 提取连续5个时间步的数据
            data_points = [make_tau(i+j) for j in range(5)]
            
            # 将数据添加到对应列表
            for j in range(4):
                tau, actions, states, rewards = data_points[j]
                tau_lists[j].append(tau)
                actions_lists[j].append(actions)
                states_lists[j].append(states)
                rewards_lists[j].append(rewards)
            
            # 第5个时间步不需要tau
            _, actions, states, rewards = data_points[4]
            actions_lists[4].append(actions)
            states_lists[4].append(states)
            rewards_lists[4].append(rewards)
    
    return {
        'tau': tau_lists,
        'actions': actions_lists,
        'states': states_lists,
        'rewards': rewards_lists
    }, state_dim, action_dim


def load_dataset(config):
    """加载并处理完整的训练和验证数据集"""
    data_dir = config['data_dir']
    timesteps = config['timesteps']
    validation_split = config['validation_split']
    
    # 找出最大文件编号
    max_file_idx = find_max_file_idx(data_dir)
    train_files = int(max_file_idx * (1 - validation_split))
    print(f"使用文件 1-{train_files} 训练，文件 {train_files+1}-{max_file_idx} 验证")
    
    # 加载训练数据
    train_data = {
        'tau': [[] for _ in range(4)],
        'actions': [[] for _ in range(5)],
        'states': [[] for _ in range(5)],
        'rewards': [[] for _ in range(5)]
    }
    
    state_dim, action_dim = None, None
    
    print("加载训练数据...")
    for file_idx in range(1, train_files + 1):
        transitions = load_file(file_idx, data_dir)
        data, sd, ad = process_transitions(transitions, timesteps)
        
        if data is None:
            continue
            
        if state_dim is None:
            state_dim = sd
            action_dim = ad
        
        # 合并数据
        for key in train_data:
            for i in range(len(train_data[key])):
                train_data[key][i].extend(data[key][i])
    
    # 加载验证数据
    val_data = {
        'tau': [[] for _ in range(4)],
        'actions': [[] for _ in range(5)],
        'states': [[] for _ in range(5)],
        'rewards': [[] for _ in range(5)]
    }
    
    print("加载验证数据...")
    for file_idx in range(train_files + 1, max_file_idx + 1):
        transitions = load_file(file_idx, data_dir)
        data, _, _ = process_transitions(transitions, timesteps)
        
        if data is None:
            continue
            
        # 合并数据
        for key in val_data:
            for i in range(len(val_data[key])):
                val_data[key][i].extend(data[key][i])
    
    return train_data, val_data, state_dim, action_dim, max_file_idx, train_files


def to_tensor(arr, device='cpu', dtype=torch.float32):
    """将numpy数组转换为PyTorch张量"""
    return torch.tensor(np.array(arr), dtype=dtype, device=device)


def prepare_tensors(data, device):
    """将数据转换为张量形式"""
    tensors = {}
    
    # 转换tau数据
    tensors['tau1'] = to_tensor(data['tau'][0], device)
    tensors['tau2'] = to_tensor(data['tau'][1], device)
    tensors['tau3'] = to_tensor(data['tau'][2], device)
    tensors['tau4'] = to_tensor(data['tau'][3], device)
    
    # 转换states数据
    tensors['states1'] = to_tensor(data['states'][0], device)
    tensors['states2'] = to_tensor(data['states'][1], device)
    tensors['states3'] = to_tensor(data['states'][2], device)
    tensors['states4'] = to_tensor(data['states'][3], device)
    tensors['states5'] = to_tensor(data['states'][4], device)
    
    # 转换actions数据
    tensors['actions1'] = to_tensor(data['actions'][0], device)
    tensors['actions2'] = to_tensor(data['actions'][1], device)
    tensors['actions3'] = to_tensor(data['actions'][2], device)
    tensors['actions4'] = to_tensor(data['actions'][3], device)
    tensors['actions5'] = to_tensor(data['actions'][4], device)
    
    # 转换rewards数据
    tensors['rewards1'] = to_tensor(data['rewards'][0], device)
    tensors['rewards2'] = to_tensor(data['rewards'][1], device)
    tensors['rewards3'] = to_tensor(data['rewards'][2], device)
    tensors['rewards4'] = to_tensor(data['rewards'][3], device)
    tensors['rewards5'] = to_tensor(data['rewards'][4], device)
    
    return tensors


def create_model(config, state_dim, action_dim):
    """创建和初始化自编码器模型"""
    # 创建模型，只传递它接受的参数
    autoencoder = RILI_Autoencoder(
        state_dim=state_dim,
        action_dim=action_dim,
        reward_dim=config['reward_dim'],
        latent_dim=config['latent_dim'],
        hidden_dim=config['hidden_dim'],
        timesteps=config['timesteps']
    ).to(config['device'])
    
    # 添加权重衰减(L2正则化)
    optimizer = torch.optim.Adam(
        autoencoder.parameters(), 
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    return autoencoder, optimizer


def train_epoch(autoencoder, optimizer, train_tensors, batch_size, device):
    """执行一个训练epoch"""
    autoencoder.train()
    num_samples = train_tensors['tau1'].shape[0]
    perm = torch.randperm(num_samples)
    total_loss = 0
    
    for i in range(0, num_samples, batch_size):
        idx = perm[i:i+batch_size]
        
        # 准备批次数据
        batch = {k: v[idx] for k, v in train_tensors.items()}
        
        # 前向传播
        ae_loss, curr_loss, next_loss, kl_loss = autoencoder(
            batch['tau1'], batch['tau2'], batch['tau3'], batch['tau4'],
            batch['states1'], batch['actions1'], batch['rewards1'],
            batch['states2'], batch['actions2'], batch['rewards2'],
            batch['states3'], batch['actions3'], batch['rewards3'],
            batch['states4'], batch['actions4'], batch['rewards4'],
            batch['states5'], batch['actions5'], batch['rewards5']
        )
        
        # 反向传播
        optimizer.zero_grad()
        ae_loss.backward()
        optimizer.step()
        
        total_loss += ae_loss.item() * batch['tau1'].size(0)
    
    return total_loss / num_samples


def validate(autoencoder, val_tensors, batch_size):
    """在验证集上评估模型"""
    autoencoder.eval()
    val_samples = val_tensors['tau1'].shape[0]
    
    total_val_loss = 0
    total_curr_loss = 0
    total_next_loss = 0
    total_kl_loss = 0
    
    with torch.no_grad():
        for i in range(0, val_samples, batch_size):
            end = min(i + batch_size, val_samples)
            
            # 准备批次数据
            batch = {k: v[i:end] for k, v in val_tensors.items()}
            
            # 前向传播
            ae_loss, curr_loss, next_loss, kl_loss = autoencoder(
                batch['tau1'], batch['tau2'], batch['tau3'], batch['tau4'],
                batch['states1'], batch['actions1'], batch['rewards1'],
                batch['states2'], batch['actions2'], batch['rewards2'],
                batch['states3'], batch['actions3'], batch['rewards3'],
                batch['states4'], batch['actions4'], batch['rewards4'],
                batch['states5'], batch['actions5'], batch['rewards5']
            )
            
            # 累计损失
            batch_size = batch['tau1'].size(0)
            total_val_loss += ae_loss.item() * batch_size
            total_curr_loss += curr_loss.item() * batch_size
            total_next_loss += next_loss.item() * batch_size
            total_kl_loss += kl_loss.item() * batch_size
    
    # 计算平均损失
    losses = {
        'val_loss': total_val_loss / val_samples,
        'curr_loss': total_curr_loss / val_samples,
        'next_loss': total_next_loss / val_samples,
        'kl_loss': total_kl_loss / val_samples
    }
    
    return losses


def train_model(autoencoder, optimizer, train_tensors, val_tensors, config):
    """完整的模型训练流程"""
    num_epochs = config['num_epochs']
    batch_size = config['batch_size']
    device = config['device']
    
    # 初始化记录列表
    history = {
        'train_loss': [],
        'val_loss': [],
        'curr_loss': [],
        'next_loss': [],
        'kl_loss': []
    }
    
    for epoch in range(num_epochs):
        # 训练一个epoch
        avg_train_loss = train_epoch(autoencoder, optimizer, train_tensors, batch_size, device)
        history['train_loss'].append(avg_train_loss)
        
        # 验证
        val_losses = validate(autoencoder, val_tensors, batch_size)
        
        # 记录验证损失
        for key, value in val_losses.items():
            history[key].append(value)
        
        # 输出进度
        print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {avg_train_loss:.6f}, Val Loss: {val_losses['val_loss']:.6f}")
        print(f"  - Val Current Loss: {val_losses['curr_loss']:.6f}, Val Next Loss: {val_losses['next_loss']:.6f}, Val KL Loss: {val_losses['kl_loss']:.6f}")
    
    return history


def visualize_training(history, timestamp):
    """可视化训练过程"""
    plt.figure(figsize=(12, 8))
    
    # 训练/验证总损失曲线
    plt.subplot(2, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Total Loss')
    plt.legend()
    plt.grid()
    
    # 各组件损失曲线
    plt.subplot(2, 2, 2)
    plt.plot(history['curr_loss'], label='Current Recon Loss')
    plt.plot(history['next_loss'], label='Next Recon Loss')
    plt.plot(history['kl_loss'], label='KL Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Component Losses')
    plt.legend()
    plt.grid()
    
    return plt.gcf()


def visualize_z_distribution(autoencoder, val_tensors, config, timestamp):
    """简化版z分布可视化，只使用matplotlib"""
    latent_dim = config['latent_dim']  # 获取z的维度
    
    # 创建图形
    plt.figure(figsize=(15, 10))
    
    with torch.no_grad():
        # 从验证集获取多个样本的z编码
        num_samples = min(200, val_tensors['tau1'].shape[0])
        idx = torch.randperm(val_tensors['tau1'].shape[0])[:num_samples]
        sample_tau = val_tensors['tau1'][idx]
        z_encoded = autoencoder.encoder_strategy(sample_tau).detach().cpu().numpy()
        
        # 1. 散点图 (如果z维度>=2)
        if latent_dim >= 2:
            plt.subplot(2, 2, 1)
            plt.scatter(z_encoded[:, 0], z_encoded[:, 1], alpha=0.6)
            plt.xlabel('z[0]')
            plt.ylabel('z[1]')
            plt.title('z Distribution (First 2 Dimensions)')
            plt.grid(True)
        
        # 2. 直方图 (每个维度)
        plt.subplot(2, 2, 2)
        for i in range(min(latent_dim, 5)):
            plt.hist(z_encoded[:, i], bins=30, alpha=0.5, label=f'z{i}')
        plt.title('Distribution of z Dimensions')
        plt.legend()
        plt.grid(True)
        
        # 3. 热力图展示样本
        plt.subplot(2, 2, 3)
        plt.imshow(z_encoded[:50].T, aspect='auto', cmap='viridis')
        plt.colorbar(label='Value')
        plt.xlabel('Sample Index')
        plt.ylabel('z Dimension')
        plt.title('z Values Heatmap (first 50 samples)')
        
        # 4. z随时间的变化 (取几个样本展示连续4个时间步的变化)
        plt.subplot(2, 2, 4)
        sample_idxs = torch.randperm(val_tensors['tau1'].shape[0])[:3]  # 取3个样本
        
        for sample_i, sample_idx in enumerate(sample_idxs):
            # 获取连续时间步的z编码
            z1 = autoencoder.encoder_strategy(val_tensors['tau1'][sample_idx:sample_idx+1]).cpu().numpy()[0]
            z2 = autoencoder.encoder_strategy(val_tensors['tau2'][sample_idx:sample_idx+1]).cpu().numpy()[0]
            z3 = autoencoder.encoder_strategy(val_tensors['tau3'][sample_idx:sample_idx+1]).cpu().numpy()[0]
            z4 = autoencoder.encoder_strategy(val_tensors['tau4'][sample_idx:sample_idx+1]).cpu().numpy()[0]
            
            # 绘制前3个维度随时间变化的曲线
            z_trajectory = np.vstack([z1, z2, z3, z4])
            for dim in range(min(3, latent_dim)):
                plt.plot(range(4), z_trajectory[:, dim], 
                         marker='o', 
                         linestyle='-' if sample_i == 0 else '--' if sample_i == 1 else '-.',
                         label=f'Sample {sample_i}, z{dim}')
        
        plt.xlabel('Time Step')
        plt.ylabel('z Value')
        plt.title('z Evolution over Time Steps')
        if latent_dim <= 3:
            plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(f"models/autoencoder/z_distribution_{timestamp}.png", dpi=150)
    
    return plt.gcf()


def visualize_reconstruction(autoencoder, val_tensors, config):
    """简化版奖励重构可视化"""
    # 可视化重构质量 - 随机选择验证样本
    plt.subplot(2, 2, 3)
    with torch.no_grad():
        # 随机选择10个验证样本
        idx = torch.randperm(val_tensors['tau1'].shape[0])[:10]
        sample_states = val_tensors['states1'][idx]
        sample_actions = val_tensors['actions1'][idx]
        sample_rewards = val_tensors['rewards1'][idx]
        sample_tau = val_tensors['tau1'][idx]
        
        # 编码-解码
        z = autoencoder.encoder_strategy(sample_tau)
        s = torch.flatten(sample_states, 1)
        a = torch.flatten(sample_actions, 1)
        pred_rewards = autoencoder.decoder(torch.cat((s, a, z), 1))
        
        # 计算重构误差
        mse = ((pred_rewards - sample_rewards) ** 2).mean().item()
        
        # 可视化前5个样本的真实vs预测奖励
        for i in range(5):
            plt.plot([i], sample_rewards[i].item(), 'bo', label='True' if i==0 else "")
            plt.plot([i], pred_rewards[i].item(), 'ro', label='Pred' if i==0 else "")
        plt.title(f'Reward Reconstruction (MSE: {mse:.6f})')
        plt.legend()
        plt.grid()


def main():
    """主函数"""
    # 1. 设置配置参数
    config = setup_config()
    
    # 2. 加载数据集
    train_data, val_data, state_dim, action_dim, max_file_idx, train_files = load_dataset(config)
    
    # 3. 准备张量
    print("转换训练数据为张量...")
    train_tensors = prepare_tensors(train_data, config['device'])
    print("转换验证数据为张量...")
    val_tensors = prepare_tensors(val_data, config['device'])
    
    print(f"训练集大小: {train_tensors['tau1'].shape[0]}, 验证集大小: {val_tensors['tau1'].shape[0]}")
    print(f"z维度: {config['latent_dim']}, 隐藏层维度: {config['hidden_dim']}")
    print(f"正则化: L2={config['weight_decay']}, KL权重={config['beta']}, Dropout={config['dropout_rate']}")
    
    # 4. 创建模型和优化器
    autoencoder, optimizer = create_model(config, state_dim, action_dim)
    
    # 5. 训练模型
    history = train_model(autoencoder, optimizer, train_tensors, val_tensors, config)
    
    # 6. 保存模型
    os.makedirs("models/autoencoder", exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = f"models/autoencoder/rili_autoencoder_{timestamp}.pth"
    torch.save({
        'model_state_dict': autoencoder.state_dict(),
        'config': config,  # 保存配置以便复现
        'state_dim': state_dim,
        'action_dim': action_dim
    }, model_path)
    print(f"模型已保存到: {model_path}")
    
    # 7. 可视化训练过程
    visualize_training(history, timestamp)
    visualize_reconstruction(autoencoder, val_tensors, config)
    visualize_z_distribution(autoencoder, val_tensors, config, timestamp)
    
    plt.tight_layout()
    plt.savefig(f"models/autoencoder/validation_{timestamp}.png")
    plt.show()
    
    # 8. 可视化轨迹预测
    visualize_trajectory_prediction(autoencoder, val_tensors, timestamp)
    plt.show()
    
    print("验证完成。模型评估结果已保存。")


if __name__ == "__main__":
    main()