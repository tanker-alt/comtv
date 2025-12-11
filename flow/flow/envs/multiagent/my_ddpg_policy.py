import tensorflow as tf
import numpy as np
from ray.rllib.agents.ddpg.ddpg_policy import DDPGTFPolicy

class PromptModulatedModel:
    """支持 prompt 的 DDPG 模型"""
    
    def __init__(self, obs_space, action_space, config):
        """初始化模型
        
        Args:
            obs_space: 观测空间
            action_space: 动作空间
            config: 配置
        """
        self.action_space = action_space  # 保存 action_space 为实例变量
        with tf.variable_scope("prompt_model", reuse=tf.AUTO_REUSE):
            # 不创建新的占位符，而是在构建网络时接受输入
            # 定义网络结构
            self.features = None
            self.policy_out = None
            self.q_value = None
            self.action_ph = None
    
    def build_network(self, obs_input, action_input=None):
        """构建网络
        
        Args:
            obs_input: 观测输入张量
            action_input: 动作输入张量（可选，用于Q值网络）
        """
        with tf.variable_scope("prompt_model", reuse=tf.AUTO_REUSE):
            # 观测维度分割
            orig_obs_dim = 9  # 原始观测维度
            prompt_dim = 8    # prompt维度
            
            # 分离观测和 prompt
            state_input = obs_input[:, :orig_obs_dim]
            prompt_input = obs_input[:, orig_obs_dim:]
            
            # prompt 编码器
            with tf.variable_scope("prompt_encoder"):
                prompt_out = tf.layers.dense(prompt_input, 16, activation=tf.nn.relu, name="dense1")
                prompt_out = tf.layers.dense(prompt_out, 16, activation=tf.nn.relu, name="dense2")
            
            # 状态编码器
            with tf.variable_scope("state_encoder"):
                state_out = tf.layers.dense(state_input, 64, activation=tf.nn.relu, name="dense")
            
            # 特征融合
            combined = tf.concat([state_out, prompt_out], axis=1)
            
            # 主干网络
            with tf.variable_scope("combined_encoder"):
                hidden = tf.layers.dense(combined, 64, activation=tf.nn.relu, name="dense1")
                self.features = tf.layers.dense(hidden, 64, activation=tf.nn.relu, name="dense2")
            
            # 策略输出
            with tf.variable_scope("policy"):
                self.policy_out = tf.layers.dense(self.features, self.action_space.shape[0], 
                                                  activation=tf.nn.tanh, name="output")
            
            # 如果提供了动作输入，构建Q值网络
            if action_input is not None:
                with tf.variable_scope("q_value"):
                    q_input = tf.concat([self.features, action_input], axis=1)
                    q_hidden = tf.layers.dense(q_input, 64, activation=tf.nn.relu, name="dense")
                    self.q_value = tf.layers.dense(q_hidden, 1, activation=None, name="output")
            
            return self.policy_out, self.q_value

class MyDDPGTFPolicy(DDPGTFPolicy):
    def __init__(self, obs_space, action_space, config):
        # 先保存原始观测空间
        self.orig_obs_space = obs_space
        self.prompt_dim = 8
        
        # 调用父类构造函数
        super().__init__(obs_space, action_space, config)
        
        # 创建自定义模型
        with tf.variable_scope(tf.get_variable_scope(), reuse=tf.AUTO_REUSE):
            self.prompt_model = PromptModulatedModel(obs_space, action_space, config)
            
            # 使用RLlib创建的占位符构建网络
            with self._sess.graph.as_default():
                # 获取RLlib创建的观测占位符 
                obs_input = self.get_placeholder("obs")
                action_input = self.act_t  # 从父类获取动作输入
                
                # 构建网络
                policy_out, q_values = self.prompt_model.build_network(obs_input, action_input)
                
                # 连接到策略
                self._sampler = policy_out  # 替换原来的策略输出
                self._q_values = q_values   # 替换原来的Q值输出
    
    def _build_q_model(self, obs, actions):
        """重写Q模型构建方法，使用自定义模型"""
        # 使用自定义模型直接输出Q值
        return self.prompt_model.q_value
    
    def _build_policy_model(self, obs):
        """重写策略模型构建方法，使用自定义模型"""
        # 使用自定义模型直接输出策略
        return self.prompt_model.policy_out
        
    def compute_actions(self, obs_batch, state_batches=None, prev_action_batch=None, prev_reward_batch=None, info_batch=None, episodes=None, **kwargs):
        # 确保观测包含 prompt (如果没有，添加零向量)
        if obs_batch[0].shape[0] == self.orig_obs_space.shape[0] - self.prompt_dim:
            obs_batch = [np.concatenate([obs, np.zeros(self.prompt_dim)]) for obs in obs_batch]
        
        return super().compute_actions(
            obs_batch, state_batches, prev_action_batch, 
            prev_reward_batch, info_batch, episodes, **kwargs)

    