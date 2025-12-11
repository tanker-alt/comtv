"""Environment for training multi-agent experiments."""

from copy import deepcopy
from collections import deque
import numpy as np
import random
import traceback
from gym.spaces import Box

from traci.exceptions import FatalTraCIError
from traci.exceptions import TraCIException

from ray.rllib.env import MultiAgentEnv

from flow.envs.base import Env
from flow.utils.exceptions import FatalFlowError
from flow.utils.storage_vae import RolloutStorageVAE
from collections import deque

class MultiEnv(MultiAgentEnv, Env):
    """Multi-agent version of base env. See parent class for info."""
    def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.transition_log = []  # 新增：用于保存所有 transition
            self.save_count = 0
            self.tl_history = {}  # 新增：记录每个traffic light最近4步的观测和动作

            # ==== 新增 VAE 轨迹缓冲区 ====
            self.vae_storage = RolloutStorageVAE(
                num_processes=1,  # 单环境或并行环境数
                max_trajectory_len=12960,  # 轨迹最大长度（可根据 horizon 设置）12960
                zero_pad=True,
                max_num_rollouts=1000,  # 缓冲区最大轨迹数
                state_dim=27,           # 状态维度，按你的 traffic light 状态实际设置
                action_dim=1,           # 动作维度
                vae_buffer_add_thresh=1.0,  # 每次都存
                task_dim=None           # 如果有任务信息可填，否则 None
            )
        

    def step(self, rl_actions):
        """Advance the environment by one step.

        Assigns actions to autonomous and human-driven agents (i.e. vehicles,
        traffic lights, etc...). Actions that are not assigned are left to the
        control of the simulator. The actions are then used to advance the
        simulator by the number of time steps requested per environment step.

        Results from the simulations are processed through various classes,
        such as the Vehicle and TrafficLight kernels, to produce standardized
        methods for identifying specific network state features. Finally,
        results from the simulator are used to generate appropriate
        observations.

        Parameters
        ----------
        rl_actions : array_like
            an list of actions provided by the rl algorithm

        Returns
        -------
        observation : dict of array_like
            agent's observation of the current environment
        reward : dict of floats
            amount of reward associated with the previous state/action pair
        done : dict of bool
            indicates whether the episode has ended
        info : dict
            contains other diagnostic information from the previous action
        """
        for _ in range(self.env_params.sims_per_step):
            self.time_counter += 1
            self.step_counter += 1

            # perform acceleration actions for controlled human-driven vehicles
            if len(self.k.vehicle.get_controlled_ids()) > 0:
                accel = []
                for veh_id in self.k.vehicle.get_controlled_ids():
                    accel_contr = self.k.vehicle.get_acc_controller(veh_id)
                    action = accel_contr.get_action(self)
                    accel.append(action)
                self.k.vehicle.apply_acceleration(
                    self.k.vehicle.get_controlled_ids(), accel)

            # perform lane change actions for controlled human-driven vehicles
            if len(self.k.vehicle.get_controlled_lc_ids()) > 0:
                direction = []
                for veh_id in self.k.vehicle.get_controlled_lc_ids():
                    target_lane = self.k.vehicle.get_lane_changing_controller(
                        veh_id).get_action(self)
                    direction.append(target_lane)
                self.k.vehicle.apply_lane_change(
                    self.k.vehicle.get_controlled_lc_ids(),
                    direction=direction)

            # perform (optionally) routing actions for all vehicle in the
            # network, including rl and sumo-controlled vehicles
            routing_ids = []
            routing_actions = []
            for veh_id in self.k.vehicle.get_ids():
                if self.k.vehicle.get_routing_controller(veh_id) is not None:
                    routing_ids.append(veh_id)
                    route_contr = self.k.vehicle.get_routing_controller(veh_id)
                    routing_actions.append(route_contr.choose_route(self))
            self.k.vehicle.choose_routes(routing_ids, routing_actions)

            self.apply_rl_actions(rl_actions)

            self.additional_command()

            # advance the simulation in the simulator by one step
            self.k.simulation.simulation_step()

            # store new observations in the vehicles and traffic lights class
            self.k.update(reset=False)

            # update the colors of vehicles
            if self.sim_params.render:
                self.k.vehicle.update_vehicle_colors()

            # crash encodes whether the simulator experienced a collision
            crash = self.k.simulation.check_collision()

            # stop collecting new simulation steps if there is a collision
            if crash:
                break

        states = self.get_state()
        done = {key: key in self.k.vehicle.get_arrived_ids()
                for key in states.keys()}
        if crash or (self.time_counter >= self.env_params.sims_per_step *
                     (self.env_params.warmup_steps + self.env_params.horizon)):
            done['__all__'] = True
        else:
            done['__all__'] = False
        infos = {key: {} for key in states.keys()}

        # compute the reward
        if self.env_params.clip_actions:
            clipped_actions = self.clip_actions(rl_actions)
            reward = self.compute_reward(clipped_actions, fail=crash)
        else:
            reward = self.compute_reward(rl_actions, fail=crash)
# ------------------------------保存到tl_history，vae缓冲区的代码------------------------------
        # # 记录traffic light智能体的最近1步观测和动作（合成一个batch插入VAE）
        # tl_preobs_list,tl_obs_list, tl_act_list, tl_reward_list =[], [], [], []
        # done_list = []
        # for agent_id in states.keys():
        #     if 'center' in agent_id:  # traffic light智能体
        #         obs = states[agent_id]
        #         act = rl_actions.get(agent_id, None)
        #         reward_value = reward.get(agent_id, None)
        #         done_flag = done.get(agent_id, False)
        #         if agent_id not in self.tl_history:
        #             self.tl_history[agent_id] = []
        #         if act is not None and reward_value is not None:
        #             self.tl_history[agent_id].append({
        #                 "obs": np.array(obs).flatten(),
        #                 "act": np.array(act).flatten(),
        #                 "reward": float(reward_value)
        #             })
        #             # 收集到 batch 列表
        #             tl_obs_list.append(np.array(obs).flatten())
        #             tl_act_list.append(np.array(act).flatten())
        #             tl_reward_list.append([float(reward_value)])
        #             if len(self.tl_history[agent_id]) >= 2:
        #                 tl_preobs_list.append(np.array(self.tl_history[agent_id][-2]["obs"]).flatten())
        #             done_list.append(float(done_flag))

        # # 一次性插入到 VAE 轨迹缓冲区
        # if len(tl_obs_list) > 0:
        #     prev_state = np.array(tl_preobs_list)  # shape: [num_tl, obs_dim]
        #     actions = np.array(tl_act_list)     # shape: [num_tl, act_dim]
        #     next_state = np.array(tl_obs_list) 
        #     rewards = np.array(tl_reward_list, dtype=np.float32)  # shape: [num_tl, 1]
        #     done_arr = np.array(done_list, dtype=np.float32)      # shape: [num_tl]
        #     task = None
        #     self.vae_storage.insert(
        #         prev_state=prev_state,
        #         actions=actions,
        #         next_state=next_state,
        #         rewards=rewards,
        #         done=done_arr,
        #         task=task
        #     )
        
# ------------------------------保存transition_log的代码------------------------------
        for agent_id in states.keys():
            if 'center' in agent_id:
                transition = {
                    "agent_id": agent_id,
                    "state": states[agent_id],
                    "action": rl_actions.get(agent_id, None),
                    "reward": reward.get(agent_id, None),
                    # 你可以根据需要添加更多字段
                }
                self.transition_log.append(transition)

        for rl_id in self.k.vehicle.get_arrived_rl_ids(self.env_params.sims_per_step):
            done[rl_id] = True
            reward[rl_id] = 0
            if self.observation_space_av:
                states[rl_id] = np.zeros(self.observation_space_av.shape[0])
            else:
                states[rl_id] = np.zeros(self.observation_space.shape[0])



        return states, reward, done, infos

    def reset(self, new_inflow_rate=None):
        """Reset the environment.

        This method is performed in between rollouts. It resets the state of
        the environment, and re-initializes the vehicles in their starting
        positions.

        If "shuffle" is set to True in InitialConfig, the initial positions of
        vehicles is recalculated and the vehicles are shuffled.

        Returns
        -------
        observation : dict of array_like
            the initial observation of the space. The initial reward is assumed
            to be zero.
        """
        # reset the time counter
        self.time_counter = 0

        import pickle
        import os
        # 保存 transition_log，每次新建一个文件
        os.makedirs("./data", exist_ok=True)
        filename = f"transitions_{self.save_count}.pkl"
        filepath = os.path.join("./data", filename) 
        with open(filepath, "wb") as f:
            pickle.dump(self.transition_log, f)
        self.save_count += 1

        # Now that we've passed the possibly fake init steps some rl libraries
        # do, we can feel free to actually render things
        if self.should_render:
            self.sim_params.render = True
            # got to restart the simulation to make it actually display anything
            self.restart_simulation(self.sim_params)

        # warn about not using restart_instance when using inflows
        if len(self.net_params.inflows.get()) > 0 and not self.sim_params.restart_instance:
            print(
                "**********************************************************\n"
                "**********************************************************\n"
                "**********************************************************\n"
                "WARNING: Inflows will cause computational performance to\n"
                "significantly decrease after large number of rollouts. In \n"
                "order to avoid this, set SumoParams(restart_instance=True).\n"
                "**********************************************************\n"
                "**********************************************************\n"
                "**********************************************************"
            )

        if self.sim_params.restart_instance or (self.step_counter > 2e6 and self.simulator != 'aimsun'):
            self.step_counter = 0
            # issue a random seed to induce randomness into the next rollout
            self.sim_params.seed = random.randint(0, 1e5)

            self.k.vehicle = deepcopy(self.initial_vehicles)
            self.k.vehicle.master_kernel = self.k
            # restart the sumo instance
            self.restart_simulation(self.sim_params)

        # perform shuffling (if requested)
        elif self.initial_config.shuffle:
            self.setup_initial_state()

        # clear all vehicles from the network and the vehicles class
        if self.simulator == 'traci':
            for veh_id in self.k.kernel_api.vehicle.getIDList():  # FIXME: hack
                try:
                    self.k.vehicle.remove(veh_id)
                except (FatalTraCIError, TraCIException):
                    pass
                    # print(traceback.format_exc())

        # clear all vehicles from the network and the vehicles class
        # FIXME (ev, ak) this is weird and shouldn't be necessary
        for veh_id in list(self.k.vehicle.get_ids()):
            # do not try to remove the vehicles from the network in the first
            # step after initializing the network, as there will be no vehicles
            if self.step_counter == 0:
                continue
            try:
                self.k.vehicle.remove(veh_id)
            except (FatalTraCIError, TraCIException):
                print("Error during start: {}".format(traceback.format_exc()))

        # do any additional resetting of the vehicle class needed
        self.k.vehicle.reset()

        # reintroduce the initial vehicles to the network
        for veh_id in self.initial_ids:
            type_id, edge, lane_index, pos, speed = \
                self.initial_state[veh_id]

            try:
                self.k.vehicle.add(
                    veh_id=veh_id,
                    type_id=type_id,
                    edge=edge,
                    lane=lane_index,
                    pos=pos,
                    speed=speed)
            except (FatalTraCIError, TraCIException):
                # if a vehicle was not removed in the first attempt, remove it
                # now and then reintroduce it
                self.k.vehicle.remove(veh_id)
                if self.simulator == 'traci':
                    self.k.kernel_api.vehicle.remove(veh_id)  # FIXME: hack
                self.k.vehicle.add(
                    veh_id=veh_id,
                    type_id=type_id,
                    edge=edge,
                    lane=lane_index,
                    pos=pos,
                    speed=speed)

        # advance the simulation in the simulator by one step
        self.k.simulation.simulation_step()

        # update the information in each kernel to match the current state
        self.k.update(reset=True)

        # update the colors of vehicles
        if self.sim_params.render:
            self.k.vehicle.update_vehicle_colors()

        # check to make sure all vehicles have been spawned
        if len(self.initial_ids) > self.k.vehicle.num_vehicles:
            missing_vehicles = list(
                set(self.initial_ids) - set(self.k.vehicle.get_ids()))
            msg = '\nNot enough vehicles have spawned! Bad start?\n' \
                  'Missing vehicles / initial state:\n'
            for veh_id in missing_vehicles:
                msg += '- {}: {}\n'.format(veh_id, self.initial_state[veh_id])
            raise FatalFlowError(msg=msg)

        # perform (optional) warm-up steps before training
        for _ in range(self.env_params.warmup_steps):
            observation, _, _, _ = self.step(rl_actions=None)

        # render a frame
        self.render(reset=True)

        return self.get_state()

    def clip_actions(self, rl_actions=None):
        """Clip the actions passed from the RL agent.

        If no actions are provided at any given step, the rl agents default to
        performing actions specified by sumo.

        Parameters
        ----------
        rl_actions : array_like
            list of actions provided by the RL algorithm

        Returns
        -------
        rl_clipped : array_like
            The rl_actions clipped according to the box
        """
        # ignore if no actions are issued
        if rl_actions is None:
            return None

        # clip according to the action space requirements
        if isinstance(self.action_space, Box):
            for key, action in rl_actions.items():
                rl_actions[key] = np.clip(
                    action,
                    a_min=self.action_space.low,
                    a_max=self.action_space.high)
        return rl_actions

    def apply_rl_actions(self, rl_actions=None):
        """Specify the actions to be performed by the rl agent(s).

        If no actions are provided at any given step, the rl agents default to
        performing actions specified by sumo.

        Parameters-
        ----------
        rl_actions : dict of array_like
            dict of list of actions provided by the RL algorithm
        """
        # ignore if no actions are issued
        if rl_actions is None:
            return

        # clip according to the action space requirements
        clipped_actions = self.clip_actions(rl_actions)
        self._apply_rl_actions(clipped_actions)

    # def get_tl_tau(self, agent_id):
    #     """
    #     获取traffic light智能体最近4步的tau输入（state+action+reward拼接），
    #     返回长度为4的list，每个元素shape=[state_dim+action_dim+1]
    #     """
    #     if agent_id not in self.tl_history or len(self.tl_history[agent_id]) < 4:
    #         return None  # 历史不足4步
    #     tau_list = []
    #     for item in list(self.tl_history[agent_id]):
    #         tau = np.concatenate([item["obs"], item["act"], [item["reward"]]])
    #         tau_list.append(tau)
    #     return tau_list  # [tau1, tau2, tau3, tau4]
    def get_tl_tau(self, agent_id):
        """
        获取traffic light智能体当前这一步的tau输入（state+action+reward拼接），
        返回 shape=[state_dim+action_dim+1] 的一维数组
        """
        if agent_id not in self.tl_history or len(self.tl_history[agent_id]) == 0:
            return None  # 没有历史
        item = self.tl_history[agent_id][-1]
        return {
            "obs": item["obs"],
            "act": item["act"],
            "reward": item["reward"]
        }