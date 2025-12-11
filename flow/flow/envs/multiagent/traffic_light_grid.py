"""Multiagent environments for networks with traffic lights.

These environments are used to train traffic lights to regulate traffic flow
through an n x m traffic light grid.
"""
import argparse
import csv
import math
from random import choice
from flow.envs.multiagent.model_encoder import RILI_Autoencoder
import gym
import torch
import numpy as np
from gym.spaces.box import Box
from gym.spaces.discrete import Discrete
import debugpy
from flow.core import rewards
from flow.envs.traffic_light_grid import TrafficLightGridPOEnv
from flow.envs.multiagent import MultiEnv
from flow.utils.tb_logger import TBLogger

from flow.envs.multiagent.vae_mixture_ext import VaribadVAEMixtureExt

from flow.envs.multiagent.models import args_ml10_SDVT

ADDITIONAL_ENV_PARAMS = {
    # num of nearby edges the agent can observe {0, ..., num_edges}
    "num_local_edges": 4,
}
9
ADDITIONAL_ENV_PARAMS_ACCEL = {
    # num of nearby edges the agent can observe {0, ..., num_edges}
    "num_local_edges": 4,
    # maximum acceleration for autonomous vehicles, in m/s^2
    "max_accel": 2.6,
    # maximum deceleration for autonomous vehicles, in m/s^2
    "max_decel": 7.5,
    # desired velocity for all vehicles in the network, in m/s
    "target_velocity": 50,
}

# Index for retrieving ID when splitting node name, e.g. ":center#"
ID_IDX = 1

    
class MultiTrafficLightGridPOEnv(TrafficLightGridPOEnv, MultiEnv):
    """Multiagent shared model version of TrafficLightGridPOEnv.

    Required from env_params: See parent class

    States
        See parent class

    Actions
        See parent class

    Rewards
        See parent class

    Termination
        See parent class
    """

    def __init__(self, env_params, sim_params, network, simulator='traci'):
        super().__init__(env_params, sim_params, network, simulator)


class PressLight(MultiTrafficLightGridPOEnv):

    def __init__(self, env_params, sim_params, network, simulator='traci'):
        super().__init__(env_params, sim_params, network, simulator)

        for p in ADDITIONAL_ENV_PARAMS.keys():
            if p not in env_params.additional_params:
                raise KeyError(
                    'Environment parameter "{}" not supplied'.format(p))

        # number of the incoming edges to observe, defaults to 4
        self.num_local_edges = env_params.additional_params.get(
            "num_local_edges", 4)
        # normalizing constants
        edge_length = []
        edge_length.extend([self.k.network.edge_length(edge) for edge in self.k.network.get_edge_list()])
        self.max_length = max(edge_length)

        self.static = self.env_params.additional_params.get("static", False)
        self.observation_info = {}

    @property
    def action_space(self):
        return Discrete(2)

    @property
    def observation_space(self):
        # each incoming/outgoing lane for one intersection
        # road occupancy
        # current phase
        return Box(low=0., high=math.ceil(self.max_length / 7.5), shape=(4 * self.num_local_edges + 1,))

    def get_state(self):
        obs = {}
        phases = {'GrGr': 0, 'yryr': 1, 'rGrG': 2, 'ryry': 3}

        node_to_edges = self.network.node_mapping
        all_incoming_edges = []
        for i in range(len(self.k.traffic_light.get_ids())):
            all_incoming_edges.extend(node_to_edges[i][1])
        veh_num_per_edge = {}  # {name of each edge: road occupancy}
        veh_num_per_edge_split = {}  # {name of each edge segment: #veh}
        veh_num_per_edge_real = {}  # {name of each edge: #veh}
        for each in self.k.network.get_edge_list():
            veh_list = self.k.vehicle.get_ids_by_edge(each)
            w_nor = math.ceil(self.k.network.edge_length(each) / 7.5)
            veh_num_per_edge.update({each: len(veh_list) / w_nor})
            veh_num_per_edge_real.update({each: len(veh_list)})
            if each in all_incoming_edges:
                for i in range(0, 3):
                    veh_num_per_edge_split.update({each + ':' + str(i): 0})
                for each_veh in veh_list:
                    dis_veh = (self.k.network.edge_length(each) -
                               self.k.vehicle.get_position(each_veh)) / \
                              self.k.network.edge_length(each)
                    if dis_veh < 0.34:
                        veh_num_per_edge_split[each + ':0'] += 1
                    elif dis_veh > 0.66:
                        veh_num_per_edge_split[each + ':2'] += 1
                    else:
                        veh_num_per_edge_split[each + ':1'] += 1

        for rl_id in self.k.traffic_light.get_ids():
            rl_id_num = int(rl_id.split("center")[1])
            local_edges = node_to_edges[rl_id_num][1]
            local_edges_out = ['bot'+local_edges[0][3:5]+str(int(local_edges[0].split('_')[1])+1),  # for bot9_9 -> bot9_10
                               'right'+str(int(local_edges[1].split('_')[0].strip('right'))+1)+'_'+local_edges[1].split('_')[1],
                               'top'+local_edges[2][3:5]+str(int(local_edges[2].split('_')[1])-1),
                               'left'+str(int(local_edges[3].split('_')[0].strip('left'))-1)+'_'+local_edges[3].split('_')[1]
                               ]

            veh_num_per_in_0 = [veh_num_per_edge_split[each + ':0'] for each in local_edges]
            veh_num_per_in_1 = [veh_num_per_edge_split[each + ':1'] for each in local_edges]
            veh_num_per_in_2 = [veh_num_per_edge_split[each + ':2'] for each in local_edges]
            veh_num_per_out = [veh_num_per_edge_real[each] for each in local_edges_out]

            veh_num_per_in_nor = [veh_num_per_edge[each] for each in local_edges]
            veh_num_per_out_nor = [veh_num_per_edge[each] for each in local_edges_out]

            # current phase
            phase = self.k.traffic_light.get_state(rl_id)
            phase_index = phases.get(phase) / 3  # normalisation

            observation = np.array(np.concatenate([veh_num_per_in_0, veh_num_per_in_1, veh_num_per_in_2,
                                                   veh_num_per_out, [phase_index]]))
            obs.update({rl_id: observation})
            self.observation_info.update({rl_id: np.array(np.concatenate([veh_num_per_in_nor, veh_num_per_out_nor]))})

        return obs

    def compute_reward(self, rl_actions, **kwargs):
        if rl_actions is None:
            return {}

        reward = {}
        for rl_id in self.k.traffic_light.get_ids():
            obs = self.observation_info[rl_id]
            w_l_m = []
            for i in range(0, self.num_local_edges):
                w_l_m.append(obs[i] - obs[i + self.num_local_edges])

            reward[rl_id] = -np.abs(np.sum(np.array(w_l_m)))

        return reward

    def _apply_rl_actions(self, rl_actions):
        for rl_id, rl_action in rl_actions.items():
            i = int(rl_id.split("center")[ID_IDX])

            # convert values less than 0.0 to zero and above to 1. 0's
            # indicate that we should not switch the direction
            action = rl_action > 0.0

            non_rl = []
            if self.static:
                non_rl = [i for i in range(0, len(rl_actions.keys()))]

            if self.currently_yellow[i] == 1:  # currently yellow
                self.last_change[i] += self.sim_step
                # Check if our timer has exceeded the yellow phase, meaning it
                # should switch to red
                if self.last_change[i] >= self.min_switch_time:
                    if i not in non_rl:
                        if self.direction[i] == 0:
                            self.k.traffic_light.set_state(
                                node_id='center{}'.format(i), state="GrGr")
                        else:
                            self.k.traffic_light.set_state(
                                node_id='center{}'.format(i), state='rGrG')
                        self.currently_yellow[i] = 0
            else:
                if action:
                    if i not in non_rl:
                        if self.direction[i] == 0:
                            self.k.traffic_light.set_state(
                                node_id='center{}'.format(i), state='yryr')
                        else:
                            self.k.traffic_light.set_state(
                                node_id='center{}'.format(i), state='ryry')
                        self.last_change[i] = 0.0
                        self.direction[i] = not self.direction[i]
                        self.currently_yellow[i] = 1

    def reset(self, **kwargs):
        self.observation_info = {}
        return super().reset()


class CoTV(MultiTrafficLightGridPOEnv):

    def __init__(self, env_params, sim_params, network, simulator='traci'):
        super().__init__(env_params, sim_params, network, simulator)
        


        # debugpy.breakpoint()
        for p in ADDITIONAL_ENV_PARAMS_ACCEL.keys():
            if p not in env_params.additional_params:
                raise KeyError(
                    'Environment parameter "{}" not supplied'.format(p))

        # number of the incoming edges to observe, defaults to 4
        self.num_local_edges = env_params.additional_params.get("num_local_edges", 4)
        self.target_speed = env_params.additional_params.get("target_velocity", 15)

        # individual veh info {veh_id: [speed, accel, dis, edge]} from real observation space
        self.vehs_edges = {i: {} for i in self.k.network.get_edge_list()}  # vehs list for all edges in the network

        self.observation_info = {}
        self.leader = []

        self.controlled_cav = []
        self.inc_road = []
        for _, edges in self.network.node_mapping:
            self.inc_road.extend(edges)
        # traffic - penetration rate
        self.total_veh = env_params.additional_params.get("total_veh", 240)
        self.cav_num = round(env_params.additional_params.get("cav_penetration_rate", 1) * self.total_veh)
        self.veh_type_set = [1] * self.cav_num + [0] * (self.total_veh - self.cav_num)
        self.veh_type = {}


    @property
    def action_space_tl(self):
        return Discrete(2)

    @property
    def action_space_av(self):
        return Box(low=-abs(self.env_params.additional_params["max_decel"]),
                   high=self.env_params.additional_params["max_accel"], shape=(1,))

    @property
    def observation_space_tl(self):
        """State space that is partially observed.

        Velocities, acceleration, distance to intersections,
        edge number (for the nearest vehicles observed) from each direction,
        local edge information (road occupancy),
        and traffic light state (the passable direction, yellow light flag,
        and the remaining number of seconds for the current yellow light).
        """
        return Box(low=0., high=1, shape=(4 * self.num_local_edges * self.num_observed +
                                          2 * self.num_local_edges + 3,))

    @property
    def observation_space_av(self):
        """See class definition."""
        return Box(low=-5, high=5, shape=(9,))

    def choose_cav_agent(self, sorted_veh_id, edge):
        agent = ""
        # delete CAV agent who has driven across the intersection
        for veh in self.controlled_cav:
            if self.k.vehicle.get_edge(veh) not in self.inc_road:
                self.controlled_cav.remove(veh)
        # keep the same CAV agent
        no_exist = True
        for veh in self.controlled_cav:
            if self.k.vehicle.get_edge(veh) == edge:
                no_exist = False
                agent = veh
                break
        # choose the new CAV agent
        if no_exist:
            if sorted_veh_id:
                for i in range(len(sorted_veh_id)):
                    if sorted_veh_id[i] not in self.veh_type.keys():
                        typee = choice(self.veh_type_set)
                        self.veh_type_set.remove(typee)
                        if typee == 1:
                            self.veh_type.update({sorted_veh_id[i]: typee})
                        else:
                            self.veh_type.update({sorted_veh_id[i]: typee})
                    if self.veh_type[sorted_veh_id[i]] == 1:
                        self.controlled_cav.append(sorted_veh_id[i])
                        agent = sorted_veh_id[i]
                        break
        return agent

    def get_observed_info_veh(self, veh_id, max_speed, max_dist, max_accel):
        max_decel = 15  # emergence stop
        accel_norm = max_accel + max_decel

        speed_veh = self.k.vehicle.get_speed(veh_id) / max_speed
        accel_veh = self.k.vehicle.get_realized_accel(veh_id)
        dis_veh = (self.k.network.edge_length(self.k.vehicle.get_edge(veh_id)) -
                   self.k.vehicle.get_position(veh_id)) / max_dist
        edge_veh = self._convert_edge(self.k.vehicle.get_edge(veh_id)) / (self.k.network.network.num_edges - 1)

        # accel normalization
        if accel_veh < -15:
            accel_veh = -15
        accel_veh = (accel_veh + 15) / accel_norm
        return [speed_veh, accel_veh, dis_veh, edge_veh]

    def get_state(self):
        obs = {}

        """Observations for each TL/CAV agent.

        - For the self.num_observed number of vehicles closest and incoming
        towards traffic light agent, gives the vehicle velocity,  acceleration,
        distance to intersection, edge number.
        - For edges in the network, gives the road occupancy.
        - For the signal phase and timing, gives the traffic light information, including the last
        change time, light direction (i.e. phase), and a currently_yellow flag.
        - For one CAV, speed, acceleration, and headway of leader, distance to intersection, 
        ego speed and its approaching TL
        """

        # Normalization factors
        max_speed = self.k.network.max_speed()
        grid_array = self.net_params.additional_params["grid_array"]
        max_dist = max(grid_array["short_length"], grid_array["long_length"],
                       grid_array["inner_length"])
        max_accel = self.env_params.additional_params["max_accel"]

        # vehicles for incoming and outgoing - info map
        w_max = max_dist / 7.5  # normalization for vehicle number, length + min gap
        veh_num_per_edge = {}  # key: name of each edge in the road network
        for each in self.k.network.get_edge_list():
            all_vehs = self.k.vehicle.get_ids_by_edge(each)
            # remove vehicles already left the edge after one step, not restore at this step
            pre_observed_vehs = list(self.vehs_edges[each].keys())
            for each_veh in pre_observed_vehs:
                if each_veh not in all_vehs:
                    del self.vehs_edges[each][each_veh]
            # update at this step
            for veh in all_vehs:  # get the info for updated vehicles
                self.vehs_edges[each].update({veh: self.get_observed_info_veh(veh, max_speed, max_dist, max_accel)})
            veh_num_per_edge.update({each: len(self.vehs_edges[each].keys()) / w_max})

        # Observed vehicle information
        speeds = []
        accels = []
        dist_to_intersec = []
        edge_number = []
        all_observed_ids = []  # [[],[]] observed list for each edge
        for _, edges in self.network.node_mapping:  # each intersection
            local_speeds = []
            local_accels = []
            local_dists_to_intersec = []
            local_edge_numbers = []
            for edge in edges:
                # sort to select the closest vehicle
                veh_id_sort = {}
                for veh in self.vehs_edges[edge].keys():
                    veh_id_sort.update({int(veh.split('.')[1]): veh})
                num_observed = min(self.num_observed, len(self.vehs_edges[edge]))
                sorted_veh_id = []
                for i in range(0, len(veh_id_sort)):
                    sorted_veh_id.append(veh_id_sort[sorted(veh_id_sort.keys())[i]])
                observed_ids = [sorted_veh_id[i] for i in range(0, num_observed)]

                self.choose_cav_agent(sorted_veh_id, edge)

                all_observed_ids.extend(observed_ids)
                local_speeds.extend([self.vehs_edges[edge][veh_id][0] for veh_id in observed_ids])
                local_accels.extend([self.vehs_edges[edge][veh_id][1] for veh_id in observed_ids])
                local_dists_to_intersec.extend([self.vehs_edges[edge][veh_id][2] for veh_id in observed_ids])
                local_edge_numbers.extend([self.vehs_edges[edge][veh_id][3] for veh_id in observed_ids])

                if len(observed_ids) < self.num_observed:
                    diff = self.num_observed - len(observed_ids)
                    local_speeds.extend([1] * diff)
                    local_accels.extend([0] * diff)
                    local_dists_to_intersec.extend([1] * diff)
                    local_edge_numbers.extend([0] * diff)

            speeds.append(local_speeds)
            accels.append(local_accels)
            dist_to_intersec.append(local_dists_to_intersec)
            edge_number.append(local_edge_numbers)
        self.observed_ids = all_observed_ids
        # Traffic light information
        last_change = self.last_change.flatten()  # to control yellow light duration
        direction = self.direction.flatten()
        currently_yellow = self.currently_yellow.flatten()
        # This is a catch-all for when the relative_node method returns a -1
        # (when there is no node in the direction sought). We add a last
        # item to the lists here, which will serve as a default value.
        last_change = np.divide(np.append(last_change, [0]), 3)  # normalization, default is 5 sec yellow light
        direction = np.append(direction, [0])  # default is NS direction (the first in fixed TL cycle)
        currently_yellow = np.append(currently_yellow, [1])  # if there is no traffic light
        # the incoming TL for each CAV
        incoming_tl = {each: "" for each in self.controlled_cav}
        # agent_TL
        node_to_edges = self.network.node_mapping
        for rl_id in self.k.traffic_light.get_ids():
            rl_id_num = int(rl_id.split("center")[ID_IDX])
            local_edges = node_to_edges[rl_id_num][1]
            local_edges_out = ['bot' + local_edges[0][3:5] + str(int(local_edges[0].split('_')[1]) + 1),
                               'right' + str(int(local_edges[1].split('_')[0].strip('right')) + 1) + '_' +
                               local_edges[1].split('_')[1],
                               'top' + local_edges[2][3:5] + str(int(local_edges[2].split('_')[1]) - 1),
                               'left' + str(int(local_edges[3].split('_')[0].strip('left')) - 1) + '_' +
                               local_edges[3].split('_')[1]
                               ]
            veh_num_per_in = [veh_num_per_edge[each] for each in local_edges]
            veh_num_per_out = [veh_num_per_edge[each] for each in local_edges_out]

            for av_id in incoming_tl.keys():
                if self.k.vehicle.get_edge(av_id) in local_edges:
                    incoming_tl[av_id] = rl_id_num  # get the id of the approaching TL

            con = [round(i, 8) for i in np.concatenate(
                [speeds[rl_id_num], accels[rl_id_num], dist_to_intersec[rl_id_num],
                 edge_number[rl_id_num],
                 veh_num_per_in, veh_num_per_out,
                 last_change[[rl_id_num]],
                 direction[[rl_id_num]], currently_yellow[[rl_id_num]]])]

            observation = np.array(con)
            obs.update({rl_id: observation})

        # agent_CAV information
        for rl_id in self.controlled_cav:
            this_pos = self.k.network.edge_length(self.k.vehicle.get_edge(rl_id)) - self.k.vehicle.get_position(
                rl_id)
            this_speed = self.k.vehicle.get_speed(rl_id)
            this_accel = self.k.vehicle.get_realized_accel(rl_id)
            this_accel = (this_accel, -15)[abs(this_accel) >= 15]

            lead_id = self.k.vehicle.get_leader(rl_id)
            self.leader = []

            if incoming_tl[rl_id] != "":
                incoming_tl_id = int(incoming_tl[rl_id])
            else:
                incoming_tl_id = -1  # set default value

            if lead_id in ["", None] or self.k.vehicle.get_speed(lead_id) == -1001:
                # in case leader is not visible
                lead_speed = max_speed + this_speed
                lead_head = max_dist
                lead_accel = 15
            else:
                self.leader.append(lead_id)
                lead_speed = self.k.vehicle.get_speed(lead_id)
                lead_head = self.k.vehicle.get_headway(rl_id)
                lead_head = (lead_head, 1000)[lead_head > 1000]
                lead_accel = self.k.vehicle.get_realized_accel(lead_id)
                lead_accel = (lead_accel, -15)[abs(lead_accel) >= 15]

            obs.update({rl_id: np.array([
                this_pos / max_dist,
                this_speed / max_speed,
                this_accel / max_accel,
                (lead_speed - this_speed) / max_speed,
                lead_head / max_dist,
                lead_accel / max_accel,
                last_change[incoming_tl_id],
                direction[incoming_tl_id],
                currently_yellow[incoming_tl_id]])})

        self.observation_info = obs
        return obs

    def compute_reward(self, rl_actions, **kwargs):
        if rl_actions is None:
            return {}

        reward = {}
        for rl_id in self.k.traffic_light.get_ids():
            obs = self.observation_info[rl_id]
            # pressure
            traffic_start = 4 * self.num_local_edges * self.num_observed
            inc_traffic = np.sum(obs[traffic_start: traffic_start + self.num_local_edges])
            out_traffic = np.sum(obs[traffic_start + self.num_local_edges:
                                     traffic_start + self.num_local_edges * 2])
            reward[rl_id] = -(inc_traffic - out_traffic)

        for rl_id in self.controlled_cav:
            edge = self.k.vehicle.get_edge(rl_id)
            veh_ids = self.k.vehicle.get_ids_by_edge(edge)
            reward[rl_id] = rewards.min_delay_edge(self, veh_ids, self.target_speed) - 1 \
                - rewards.stable_acceleration_positive_edge(self, veh_ids)
        return reward

    def _apply_rl_actions(self, rl_actions):
        for rl_id, rl_action in rl_actions.items():
            if "center" in rl_id:  # TL
                i = int(rl_id.split("center")[ID_IDX])
                action = rl_action > 0.0

                if self.currently_yellow[i] == 1:  # currently yellow
                    self.last_change[i] += self.sim_step
                    # Check if our timer has exceeded the yellow phase, meaning it
                    # should switch to red
                    if round(float(self.last_change[i]), 8) >= self.min_switch_time:
                        if self.direction[i] == 0:
                            self.k.traffic_light.set_state(
                                node_id='center{}'.format(i), state="GrGr")
                        else:
                            self.k.traffic_light.set_state(
                                node_id='center{}'.format(i), state='rGrG')
                        self.currently_yellow[i] = 0
                else:
                    if action.any():
                        if self.direction[i] == 0:
                            self.k.traffic_light.set_state(
                                node_id='center{}'.format(i), state='yryr')
                        else:
                            self.k.traffic_light.set_state(
                                node_id='center{}'.format(i), state='ryry')
                        self.last_change[i] = 0.0
                        self.direction[i] = not self.direction[i]  # direction-GrGr:0; yryr :1
                        self.currently_yellow[i] = 1
            else:
                self.k.vehicle.apply_acceleration(rl_id, rl_actions[rl_id])

    def reset(self, **kwargs):
        """
        In addition, a few variables that are specific to this class are
        emptied before they are used by the new rollout.
        """
        self.leader = []
        self.observation_info = {}
        self.controlled_cav = []
        self.vehs_edges = {i: {} for i in self.k.network.get_edge_list()}
        self.veh_type_set = [1] * self.cav_num + [0] * (self.total_veh - self.cav_num)
        self.veh_type = {}
        return super().reset()

    def additional_command(self):
        # specify observed vehicles
        for veh_id in self.k.vehicle.get_ids():
            self.k.vehicle.set_color(veh_id=veh_id, color=(255, 255, 255))
        for veh_id in self.controlled_cav:
            self.k.vehicle.set_color(veh_id=veh_id, color=(255, 0, 0))


class CoTVAll(CoTV):
    def __init__(self, env_params, sim_params, network, simulator='traci'):
        # debugpy.listen(("localhost", 5678))
        super().__init__(env_params, sim_params, network, simulator)

        for p in ADDITIONAL_ENV_PARAMS_ACCEL.keys():
            if p not in env_params.additional_params:
                raise KeyError(
                    'Environment parameter "{}" not supplied'.format(p))

        # number of the incoming edges to observe, defaults to 4
        self.num_local_edges = env_params.additional_params.get("num_local_edges", 4)
        self.target_speed = env_params.additional_params.get("target_velocity", 15)

        self.observation_info = {}
        self.leader = []

    def get_state(self):
        obs = {}

        # Normalization factors
        max_speed = self.k.network.max_speed()
        grid_array = self.net_params.additional_params["grid_array"]
        max_dist = max(grid_array["short_length"], grid_array["long_length"],
                       grid_array["inner_length"])
        max_accel = self.env_params.additional_params["max_accel"]
        max_decel = 15  # emergence stop
        accel_norm = max_accel + max_decel

        # Observed vehicle information
        speeds = []
        accels = []
        dist_to_intersec = []
        edge_number = []
        all_observed_ids = []
        for _, edges in self.network.node_mapping:  # each intersection
            local_speeds = []
            local_accels = []
            local_dists_to_intersec = []
            local_edge_numbers = []
            for edge in edges:
                observed_ids = \
                    self.get_closest_to_intersection(edge, self.num_observed)
                all_observed_ids.extend(observed_ids)

                local_speeds.extend(
                    [self.k.vehicle.get_speed(veh_id) / max_speed for veh_id in
                     observed_ids])
                local_accels.extend(
                    [self.k.vehicle.get_realized_accel(veh_id) for veh_id in observed_ids])
                local_dists_to_intersec.extend([(self.k.network.edge_length(
                    self.k.vehicle.get_edge(
                        veh_id)) - self.k.vehicle.get_position(
                    veh_id)) / max_dist for veh_id in observed_ids])
                local_edge_numbers.extend([self._convert_edge(
                    self.k.vehicle.get_edge(veh_id)) / (
                                                   self.k.network.network.num_edges - 1) for veh_id in
                                           observed_ids])

                if len(observed_ids) < self.num_observed:
                    diff = self.num_observed - len(observed_ids)
                    local_speeds.extend([1] * diff)
                    local_accels.extend([0] * diff)
                    local_dists_to_intersec.extend([1] * diff)
                    local_edge_numbers.extend([0] * diff)

            # accel normalization
            for i in range(0, len(local_accels)):
                if local_accels[i] < -15:
                    local_accels[i] = -15
                local_accels[i] = (local_accels[i] + 15) / accel_norm

            speeds.append(local_speeds)
            accels.append(local_accels)
            dist_to_intersec.append(local_dists_to_intersec)
            edge_number.append(local_edge_numbers)
        self.observed_ids = all_observed_ids

        # Traffic light information
        last_change = self.last_change.flatten()  # to control yellow light duration
        direction = self.direction.flatten()
        currently_yellow = self.currently_yellow.flatten()
        # This is a catch-all for when the relative_node method returns a -1
        # (when there is no node in the direction sought). We add a last
        # item to the lists here, which will serve as a default value.
        last_change = np.divide(np.append(last_change, [0]), 3)  # normalization, default is 5 sec yellow light
        direction = np.append(direction, [0])  # default is NS direction (the first in fixed TL cycle)
        currently_yellow = np.append(currently_yellow, [1])  # if there is no traffic light

        # the incoming TL for each CAV
        incoming_tl = {each: "" for each in self.k.vehicle.get_rl_ids()}

        # number of vehicles
        edges = self.k.network.get_edge_list()
        w_max = max_dist / 7.5  # normalization for vehicle number
        veh_num_per_edge = {each: len(self.k.vehicle.get_ids_by_edge(each)) / w_max for each in edges}
        # agent_TL
        node_to_edges = self.network.node_mapping
        for rl_id in self.k.traffic_light.get_ids():
            rl_id_num = int(rl_id.split("center")[ID_IDX])
            local_edges = node_to_edges[rl_id_num][1]
            local_edges_out = ['bot' + local_edges[0][3:5] + str(int(local_edges[0][5]) + 1),
                               'right' + str(int(local_edges[1][5]) + 1) + local_edges[1][6:],
                               'top' + local_edges[2][3:5] + str(int(local_edges[2][5]) - 1),
                               'left' + str(int(local_edges[3][4]) - 1) + local_edges[3][5:]]
            veh_num_per_in = [veh_num_per_edge[each] for each in local_edges]
            veh_num_per_out = [veh_num_per_edge[each] for each in local_edges_out]

            for av_id in incoming_tl.keys():
                if self.k.vehicle.get_edge(av_id) in local_edges:
                    incoming_tl[av_id] = rl_id_num  # get the id of the approaching TL

            con = [round(i, 8) for i in np.concatenate(
                [speeds[rl_id_num], accels[rl_id_num], dist_to_intersec[rl_id_num],
                 edge_number[rl_id_num],
                 veh_num_per_in, veh_num_per_out,
                 last_change[[rl_id_num]],
                 direction[[rl_id_num]], currently_yellow[[rl_id_num]]])]

            observation = np.array(con)
            obs.update({rl_id: observation})
        self.observation_info = obs

        # agent_CAV information
        for rl_id in self.k.vehicle.get_rl_ids():
            this_pos = self.k.network.edge_length(self.k.vehicle.get_edge(rl_id)) - self.k.vehicle.get_position(
                rl_id)
            this_speed = self.k.vehicle.get_speed(rl_id)
            this_accel = self.k.vehicle.get_realized_accel(rl_id)
            this_accel = (this_accel, -15)[abs(this_accel) >= 15]
            lead_id = self.k.vehicle.get_leader(rl_id)

            if incoming_tl[rl_id] != "":
                incoming_tl_id = int(incoming_tl[rl_id])
            else:
                incoming_tl_id = -1  # set default value

            if lead_id in ["", None] or self.k.vehicle.get_speed(lead_id) == -1001:
                # in case leader is not visible
                lead_speed = max_speed + this_speed
                lead_head = max_dist
                lead_accel = 15
            else:
                self.leader.append(lead_id)
                lead_speed = self.k.vehicle.get_speed(lead_id)
                lead_head = self.k.vehicle.get_headway(rl_id)
                lead_accel = self.k.vehicle.get_realized_accel(lead_id)
                lead_accel = (lead_accel, -15)[abs(lead_accel) >= 15]

            obs.update({rl_id: np.array([
                this_pos / max_dist,
                this_speed / max_speed,
                this_accel / max_accel,
                (lead_speed - this_speed) / max_speed,
                lead_head / max_dist,
                lead_accel / max_accel,
                last_change[incoming_tl_id],
                direction[incoming_tl_id],
                currently_yellow[incoming_tl_id]])})
        return obs

    def compute_reward(self, rl_actions, **kwargs):
        if rl_actions is None:
            return {}

        reward = {}
        for rl_id in self.k.traffic_light.get_ids():
            obs = self.observation_info[rl_id]
            # pressure
            traffic_start = 4 * self.num_local_edges * self.num_observed
            inc_traffic = np.sum(obs[traffic_start: traffic_start + self.num_local_edges])
            out_traffic = np.sum(obs[traffic_start + self.num_local_edges:
                                     traffic_start + self.num_local_edges * 2])
            reward[rl_id] = -(inc_traffic - out_traffic)

        for rl_id in self.k.vehicle.get_rl_ids():
            edge = self.k.vehicle.get_edge(rl_id)
            veh_ids = self.k.vehicle.get_ids_by_edge(edge)
            reward[rl_id] = rewards.min_delay_edge(self, veh_ids, self.target_speed) - 1 \
                - rewards.stable_acceleration_positive_edge(self, veh_ids)

        return reward

    def _apply_rl_actions(self, rl_actions):
        """
        Issues action for each agent(TL / CAV).
        """
        for rl_id, rl_action in rl_actions.items():
            if "center" in rl_id:  # TL
                i = int(rl_id.split("center")[ID_IDX])
                # convert values less than 0.0 to zero and above to 1. 0's
                # indicate that we should not switch the direction
                action = rl_action > 0.0

                if self.currently_yellow[i] == 1:  # currently yellow
                    self.last_change[i] += self.sim_step
                    # Check if our timer has exceeded the yellow phase, meaning it
                    # should switch to red
                    if round(float(self.last_change[i]), 8) >= self.min_switch_time:
                        if self.direction[i] == 0:
                            self.k.traffic_light.set_state(
                                node_id='center{}'.format(i), state="GrGr")
                        else:
                            self.k.traffic_light.set_state(
                                node_id='center{}'.format(i), state='rGrG')
                        self.currently_yellow[i] = 0
                else:
                    if action:
                        if self.direction[i] == 0:
                            self.k.traffic_light.set_state(
                                node_id='center{}'.format(i), state='yryr')
                        else:
                            self.k.traffic_light.set_state(
                                node_id='center{}'.format(i), state='ryry')
                        self.last_change[i] = 0.0
                        self.direction[i] = not self.direction[i]  # direction-GrGr:0; yryr :1
                        self.currently_yellow[i] = 1
            else:
                self.k.vehicle.apply_acceleration(rl_id, rl_actions[rl_id])

    def reset(self, **kwargs):
        self.leader = []
        self.observation_info = {}
        return super().reset()

    def additional_command(self):
        # specify observed vehicles
        for veh_id in self.k.vehicle.get_ids():
            self.k.vehicle.set_color(veh_id=veh_id, color=(255, 255, 255))
        for veh_id in self.controlled_cav:
            self.k.vehicle.set_color(veh_id=veh_id, color=(255, 0, 0))


class CoTVNOCoord(MultiTrafficLightGridPOEnv):

    def __init__(self, env_params, sim_params, network, simulator='traci'):
        super().__init__(env_params, sim_params, network, simulator)

        for p in ADDITIONAL_ENV_PARAMS_ACCEL.keys():
            if p not in env_params.additional_params:
                raise KeyError(
                    'Environment parameter "{}" not supplied'.format(p))

        # number of the incoming edges to observe, defaults to 4
        self.num_local_edges = env_params.additional_params.get("num_local_edges", 4)
        self.target_speed = env_params.additional_params.get("target_velocity", 15)

        # individual veh info {veh_id: [speed, accel, dis, edge]} from real observation space
        self.vehs_edges = {i: {} for i in self.k.network.get_edge_list()}  # vehs list for all edges in the network

        self.observation_info = {}
        self.leader = []

        self.controlled_cav = []
        self.inc_road = []
        for _, edges in self.network.node_mapping:
            self.inc_road.extend(edges)
        # traffic - penetration rate
        self.total_veh = env_params.additional_params.get("total_veh", 240)
        self.cav_num = round(env_params.additional_params.get("cav_penetration_rate", 1) * self.total_veh)
        self.veh_type_set = [1] * self.cav_num + [0] * (self.total_veh - self.cav_num)
        self.veh_type = {}

    @property
    def action_space_tl(self):
        return Discrete(2)

    @property
    def action_space_av(self):
        return Box(low=-abs(self.env_params.additional_params["max_decel"]),
                   high=self.env_params.additional_params["max_accel"], shape=(1,))

    @property
    def observation_space_tl(self):
        """State space that is partially observed.

        Velocities, acceleration, distance to intersections,
        edge number (for the nearest vehicles observed) from each direction,
        local edge information (road occupancy),
        and traffic light state (the passable direction, yellow light flag,
        and the remaining number of seconds for the current yellow light).
        """
        return Box(low=0., high=1, shape=(2 * self.num_local_edges + 3,))

    @property
    def observation_space_av(self):
        """See class definition."""
        return Box(low=-5, high=5, shape=(6,))

    def choose_cav_agent(self, sorted_veh_id, edge):
        agent = ""
        # delete CAV agent who has driven across the intersection
        for veh in self.controlled_cav:
            if self.k.vehicle.get_edge(veh) not in self.inc_road:
                self.controlled_cav.remove(veh)
        # keep the same CAV agent
        no_exist = True
        for veh in self.controlled_cav:
            if self.k.vehicle.get_edge(veh) == edge:
                no_exist = False
                agent = veh
                break
        # choose the new CAV agent
        if no_exist:
            if sorted_veh_id:
                for i in range(len(sorted_veh_id)):
                    if sorted_veh_id[i] not in self.veh_type.keys():
                        typee = choice(self.veh_type_set)
                        self.veh_type_set.remove(typee)
                        if typee == 1:
                            self.veh_type.update({sorted_veh_id[i]: typee})
                        else:
                            self.veh_type.update({sorted_veh_id[i]: typee})
                    if self.veh_type[sorted_veh_id[i]] == 1:
                        self.controlled_cav.append(sorted_veh_id[i])
                        agent = sorted_veh_id[i]
                        break
        return agent

    def get_observed_info_veh(self, veh_id, max_dist):
        dis_veh = (self.k.network.edge_length(self.k.vehicle.get_edge(veh_id)) -
                   self.k.vehicle.get_position(veh_id)) / max_dist

        return dis_veh

    def get_state(self):
        obs = {}

        """Observations for each TL/CAV agent.

        - For edges in the network, gives the road occupancy.
        - For the signal phase and timing, gives the traffic light information, including the last
        change time, light direction (i.e. phase), and a currently_yellow flag.
        - For one CAV, speed, acceleration, and headway of leader, distance to intersection, 
        ego speed
        """

        # Normalization factors
        max_speed = self.k.network.max_speed()
        grid_array = self.net_params.additional_params["grid_array"]
        max_dist = max(grid_array["short_length"], grid_array["long_length"],
                       grid_array["inner_length"])
        max_accel = self.env_params.additional_params["max_accel"]

        # vehicles for incoming and outgoing - info map
        w_max = max_dist / 7.5  # normalization for vehicle number, length + min gap
        veh_num_per_edge = {}  # key: name of each edge in the road network
        for each in self.k.network.get_edge_list():
            all_vehs = self.k.vehicle.get_ids_by_edge(each)
            # remove vehicles already left the edge after one step, not restore at this step
            pre_observed_vehs = list(self.vehs_edges[each].keys())
            for each_veh in pre_observed_vehs:
                if each_veh not in all_vehs:
                    del self.vehs_edges[each][each_veh]
            # update at this step
            for veh in all_vehs:  # get the info for updated vehicles
                self.vehs_edges[each].update({veh: self.get_observed_info_veh(veh, max_dist)})
            veh_num_per_edge.update({each: len(self.vehs_edges[each].keys()) / w_max})

        # Observed vehicle
        all_observed_ids = []  # [[],[]] observed list for each edge
        for _, edges in self.network.node_mapping:  # each intersection
            for edge in edges:
                # sort to select the closest vehicle
                veh_id_sort = {}
                for veh in self.vehs_edges[edge].keys():
                    veh_id_sort.update({int(veh.split('.')[1]): veh})
                num_observed = min(self.num_observed, len(self.vehs_edges[edge]))
                sorted_veh_id = []
                for i in range(0, len(veh_id_sort)):
                    sorted_veh_id.append(veh_id_sort[sorted(veh_id_sort.keys())[i]])
                observed_ids = [sorted_veh_id[i] for i in range(0, num_observed)]

                self.choose_cav_agent(sorted_veh_id, edge)

                all_observed_ids.extend(observed_ids)

        self.observed_ids = all_observed_ids
        # Traffic light information
        last_change = self.last_change.flatten()  # to control yellow light duration
        direction = self.direction.flatten()
        currently_yellow = self.currently_yellow.flatten()
        # This is a catch-all for when the relative_node method returns a -1
        # (when there is no node in the direction sought). We add a last
        # item to the lists here, which will serve as a default value.
        last_change = np.divide(np.append(last_change, [0]), 3)  # normalization, default is 5 sec yellow light
        direction = np.append(direction, [0])  # default is NS direction (the first in fixed TL cycle)
        currently_yellow = np.append(currently_yellow, [1])  # if there is no traffic light

        # agent_TL
        node_to_edges = self.network.node_mapping
        for rl_id in self.k.traffic_light.get_ids():
            rl_id_num = int(rl_id.split("center")[ID_IDX])
            local_edges = node_to_edges[rl_id_num][1]
            local_edges_out = ['bot' + local_edges[0][3:5] + str(int(local_edges[0][5]) + 1),
                               'right' + str(int(local_edges[1][5]) + 1) + local_edges[1][6:],
                               'top' + local_edges[2][3:5] + str(int(local_edges[2][5]) - 1),
                               'left' + str(int(local_edges[3][4]) - 1) + local_edges[3][5:]]
            veh_num_per_in = [veh_num_per_edge[each] for each in local_edges]
            veh_num_per_out = [veh_num_per_edge[each] for each in local_edges_out]

            con = [round(i, 8) for i in np.concatenate(
                [veh_num_per_in, veh_num_per_out,
                 last_change[[rl_id_num]],
                 direction[[rl_id_num]], currently_yellow[[rl_id_num]]])]

            observation = np.array(con)
            obs.update({rl_id: observation})

        # agent_CAV information
        for rl_id in self.k.vehicle.get_rl_ids():
            this_pos = self.k.network.edge_length(self.k.vehicle.get_edge(rl_id)) - self.k.vehicle.get_position(
                rl_id)
            this_speed = self.k.vehicle.get_speed(rl_id)
            this_accel = self.k.vehicle.get_realized_accel(rl_id)
            this_accel = (this_accel, -15)[abs(this_accel) >= 15]
            lead_id = self.k.vehicle.get_leader(rl_id)

            if incoming_tl[rl_id] != "":
                incoming_tl_id = int(incoming_tl[rl_id])
            else:
                incoming_tl_id = -1  # set default value

            if lead_id in ["", None] or self.k.vehicle.get_speed(lead_id) == -1001:
                # in case leader is not visible
                lead_speed = max_speed + this_speed
                lead_head = max_dist
                lead_accel = 15
            else:
                self.leader.append(lead_id)
                lead_speed = self.k.vehicle.get_speed(lead_id)
                lead_head = self.k.vehicle.get_headway(rl_id)
                lead_accel = self.k.vehicle.get_realized_accel(lead_id)
                lead_accel = (lead_accel, -15)[abs(lead_accel) >= 15]

            obs.update({rl_id: np.array([
                this_pos / max_dist,
                this_speed / max_speed,
                this_accel / max_accel,
                (lead_speed - this_speed) / max_speed,
                lead_head / max_dist,
                lead_accel / max_accel])})
        return obs

    def compute_reward(self, rl_actions, **kwargs):
        if rl_actions is None:
            return {}

        reward = {}
        for rl_id in self.k.traffic_light.get_ids():
            obs = self.observation_info[rl_id]
            # pressure
            inc_traffic = np.sum(obs[:self.num_local_edges])
            out_traffic = np.sum(obs[self.num_local_edges:self.num_local_edges * 2])
            reward[rl_id] = -(inc_traffic - out_traffic)

        for rl_id in self.k.vehicle.get_rl_ids():
            edge = self.k.vehicle.get_edge(rl_id)
            veh_ids = self.k.vehicle.get_ids_by_edge(edge)
            reward[rl_id] = rewards.min_delay_edge(self, veh_ids, self.target_speed) - 1 \
                - rewards.stable_acceleration_positive_edge(self, veh_ids)

        return reward

    def _apply_rl_actions(self, rl_actions):
        """
        Issues action for each agent(TL / CAV).
        """
        for rl_id, rl_action in rl_actions.items():
            if "center" in rl_id:  # TL
                i = int(rl_id.split("center")[ID_IDX])
                # convert values less than 0.0 to zero and above to 1. 0's
                # indicate that we should not switch the direction
                action = rl_action > 0.0

                if self.currently_yellow[i] == 1:  # currently yellow
                    self.last_change[i] += self.sim_step
                    # Check if our timer has exceeded the yellow phase, meaning it
                    # should switch to red
                    if round(float(self.last_change[i]), 8) >= self.min_switch_time:
                        if self.direction[i] == 0:
                            self.k.traffic_light.set_state(
                                node_id='center{}'.format(i), state="GrGr")
                        else:
                            self.k.traffic_light.set_state(
                                node_id='center{}'.format(i), state='rGrG')
                        self.currently_yellow[i] = 0
                else:
                    if action:
                        if self.direction[i] == 0:
                            self.k.traffic_light.set_state(
                                node_id='center{}'.format(i), state='yryr')
                        else:
                            self.k.traffic_light.set_state(
                                node_id='center{}'.format(i), state='ryry')
                        self.last_change[i] = 0.0
                        self.direction[i] = not self.direction[i]  # direction-GrGr:0; yryr :1
                        self.currently_yellow[i] = 1
            else:
                self.k.vehicle.apply_acceleration(rl_id, rl_actions[rl_id])

    def reset(self, **kwargs):
        self.leader = []
        self.observation_info = {}
        return super().reset()

    def additional_command(self):
        # specify observed vehicles
        for veh_id in self.k.vehicle.get_ids():
            self.k.vehicle.set_color(veh_id=veh_id, color=(255, 255, 255))
        for veh_id in self.controlled_cav:
            self.k.vehicle.set_color(veh_id=veh_id, color=(255, 0, 0))
class interTV(MultiTrafficLightGridPOEnv):
    def __init__(self, env_params, sim_params, network, simulator='traci'):
    # def __init__(self, env_params, sim_params, network, simulator='traci'):
        super().__init__(env_params, sim_params, network, simulator)
        self.initial_tl_weights = env_params.additional_params.get("initial_tl_weights", None)
        debugpy.breakpoint()
        for p in ADDITIONAL_ENV_PARAMS_ACCEL.keys():
            if p not in env_params.additional_params:
                raise KeyError(
                    'Environment parameter "{}" not supplied'.format(p))

        # number of the incoming edges to observe, defaults to 4
        self.have_vae = True
        self.num_local_edges = env_params.additional_params.get("num_local_edges", 4)
        self.target_speed = env_params.additional_params.get("target_velocity", 15)

        # individual veh info {veh_id: [speed, accel, dis, edge]} from real observation space
        self.vehs_edges = {i: {} for i in self.k.network.get_edge_list()}  # vehs list for all edges in the network

        self.observation_info = {}
        self.leader = []

        self.controlled_cav = []
        self.inc_road = []
        for _, edges in self.network.node_mapping:
            self.inc_road.extend(edges)
        # traffic - penetration rate
        self.total_veh = env_params.additional_params.get("total_veh", 240)
        self.cav_num = round(env_params.additional_params.get("cav_penetration_rate", 0) * self.total_veh)#1
        self.veh_type_set = [1] * self.cav_num + [0] * (self.total_veh - self.cav_num)
        self.veh_type = {}
        
        #         # === 初始化 autoencoder ===
        self.veh_type = {}

        # === curr_timestep 计数器（CPU 上的 PyTorch LongTensor）===
        # 默认单进程长度为 1；并行时调用 ensure_curr_timestep(n) 扩展
        self.curr_timestep = torch.zeros((1,), dtype=torch.long)  # shape: (num_processes,)
        self._num_processes = 1
        # state_dim = 27  # 你的 traffic light 状态维度
        # action_dim = 1 # traffic light 动作维度
        # reward_dim = 1
        # latent_dim = 10
        # hidden_dim = 64
        # timesteps = 1  # 或你训练时用的步数
        # self.autoencoder = RILI_Autoencoder(
        #     state_dim=state_dim,
        #     action_dim=action_dim,
        #     reward_dim=reward_dim,
        #     latent_dim=latent_dim,
        #     hidden_dim=hidden_dim,
        #     timesteps=timesteps
        # )
        # # 加载训练好的权重
        # checkpoint = torch.load('/home/tk/CoTV/models/autoencoder/rili_autoencoder_20250702_124927.pth', map_location='cpu')
        # self.autoencoder.load_state_dict(checkpoint)
        # self.autoencoder.eval()  # 设置为推理模式

        #----------------------------------------------------
        class Args: pass
        self.args = self.init_sdvt_args()
        self.args.load_dir = None
        self.args.load_iter = None
        
        if self.args.load_dir is None:
            self.frames = 0
            self.iter_idx = -1
        else:
            self.frames = (int(self.args.load_iter)+1) * self.args.policy_num_steps * self.args.num_processes
            self.args.precollect_len = self.args.precollect_len + self.frames
            self.iter_idx = int(self.args.load_iter)
        
        self.recent_train_success = np.zeros(10)
        self.task_count = np.zeros(10)

        self.logger = TBLogger(self.args, self.args.exp_label)

        header = ['iter', 'frames', 'R0', 'R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'R8', 'R9', 'R10', 'R11', 'R12', 'R13', 'R14',
                  'S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9', 'S10', 'S11', 'S12', 'S13', 'S14',
                  'SF0', 'SF1', 'SF2', 'SF3', 'SF4', 'SF5', 'SF6', 'SF7', 'SF8', 'SF9', 'SF10', 'SF11', 'SF12', 'SF13', 'SF14',
                  'RF0', 'RF1', 'RF2', 'RF3', 'RF4', 'RF5', 'RF6', 'RF7', 'RF8', 'RF9', 'RF10', 'RF11', 'RF12', 'RF13', 'RF14',
                  ]#评估日志文件的表头
        with open(self.logger.full_output_folder+'/log_eval.csv', 'w', encoding='UTF8') as f:
            writer = csv.writer(f)
            writer.writerow(header)

        self.train_tasks = None
        self.args.max_trajectory_len = 3000
        # self.args.max_trajectory_len *= 18            #720*18
        self.args.state_dim = 27#策略网络、VAE 编码器等的输入维度
        self.args.task_dim = 0#任务空间的维度（每个任务的编码长度）10
        self.args.belief_dim = 64#环境内部推断的隐藏状态长度
        self.args.num_states = 40
        self.args.action_space = Box(low=-1.0, high=1.0, shape=(1,))
        if isinstance(self.args.action_space, gym.spaces.discrete.Discrete):
            self.args.action_dim = 1
        else:
            self.args.action_dim = self.args.action_space.shape[0]
        self.vae = VaribadVAEMixtureExt(self.args, self.logger, lambda: self.iter_idx)

        # #选择是否让策略网络用独立的 GRU 编码器
        # if self.args.policy_separate_gru:
        #     self.encoder_pol= PolicyEncoder(self.args, self.logger, lambda: self.iter_idx)
        # else:
        #     self.encoder_pol = None
        # self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device("cpu")


    def ensure_curr_timestep(self, n):
        """确保 self.curr_timestep 长度为 n（用于并行 env 数目）。
        n: int >=1
        """
        if not hasattr(self, "curr_timestep") or self.curr_timestep is None:
            self.curr_timestep = torch.zeros((n,), dtype=torch.long)
            self._num_processes = n
            return
        if int(self.curr_timestep.shape[0]) != int(n):
            new = torch.zeros((n,), dtype=torch.long)
            # 拷贝原有的最小长度部分
            copy_n = min(n, int(self.curr_timestep.shape[0]))
            if copy_n > 0:
                new[:copy_n] = self.curr_timestep[:copy_n].clone()
            self.curr_timestep = new
            self._num_processes = n

    def incr_curr_timestep(self, idx=None):
        """每步调用：idx=None 时对所有计数器 +1，否则对指定索引或索引序列 +1（支持 int, list, np.ndarray）"""
        import numpy as _np
        if idx is None:
            self.curr_timestep += 1
            return
        # 处理单个或多个索引
        if isinstance(idx, (int,)):
            self.curr_timestep[int(idx)] += 1
        else:
            idx_arr = _np.asarray(idx, dtype=int).ravel()
            for i in idx_arr:
                self.curr_timestep[int(i)] += 1

    def reset_curr_timestep(self, idx=None):
        """重置计数器：idx None 重置所有，否则重置指定位置"""
        import numpy as _np
        if idx is None:
            self.curr_timestep.zero_()
            return
        if isinstance(idx, (int,)):
            self.curr_timestep[int(idx)] = 0
        else:
            idx_arr = _np.asarray(idx, dtype=int).ravel()
            for i in idx_arr:
                self.curr_timestep[int(i)] = 0

    def record_and_reset_on_done(self, done_mask, store_callback=None):
        """处理 done_mask（布尔列表/数组），对 done=True 的位置：
           - 调用 store_callback(idx, length)（如果提供）以保存轨迹长度
           - 将对应计数器重置为 0
        done_mask 长度应等于 curr_timestep.shape[0]
        """
        import numpy as _np
        mask = _np.asarray(done_mask, dtype=bool).ravel()
        if mask.size == 0:
            return
        for i, d in enumerate(mask):
            if d:
                length = int(self.curr_timestep[int(i)].item())
                if store_callback is not None:
                    try:
                        store_callback(int(i), length)
                    except Exception as e:
                        print(f"⚠️ record_and_reset_on_done: store_callback 出错 idx={i}: {e}")
                self.curr_timestep[int(i)] = 0

    def get_curr_lens(self):
        """返回当前每个进程的步数副本（CPU 上的 torch.LongTensor）"""
        return self.curr_timestep.clone()
    


    @property
    def action_space_tl(self):
        return Box(low=-1.0, high=1.0, shape=(1,))

    @property
    def action_space_av(self):
        return Box(low=-abs(self.env_params.additional_params["max_decel"]),
                   high=self.env_params.additional_params["max_accel"], shape=(1,))

    @property
    def observation_space_tl(self):
        """State space that is partially observed.

        Velocities, acceleration, distance to intersections,
        edge number (for the nearest vehicles observed) from each direction,
        local edge information (road occupancy),
        and traffic light state (the passable direction, yellow light flag,
        and the remaining number of seconds for the current yellow light).
        """
        return Box(low=0., high=1, shape=(4 * self.num_local_edges * self.num_observed +
                                          2 * self.num_local_edges + 3,))

    @property
    def observation_space_av(self):
        """返回车辆的观察空间"""
        base_obs_dim = 9

        #加use_prompt
        # prompt_dim = 8 if self.use_prompt else 0
        # print(f"base_obs_dim: {base_obs_dim}, prompt_dim: {prompt_dim}")
        # return Box(low=-5, high=5, shape=(base_obs_dim + prompt_dim,))
    
        # return Box(low=-5, high=5, shape=(base_obs_dim + 8,))#加入8维prompt
    
        return Box(low=-5, high=5, shape=(base_obs_dim + 25,))
    
        #latent_dim = 10  # 和 autoencoder 保持一致
        # return Box(low=-5, high=5, shape=(9 + 2 * latent_dim,))    #autoencoder的维度
        # return Box(low=-5, high=5, shape=(9,))#正常维度

    def choose_cav_agent(self, sorted_veh_id, edge):
        agent = ""
        # delete CAV agent who has driven across the intersection
        for veh in self.controlled_cav:
            if self.k.vehicle.get_edge(veh) not in self.inc_road:
                self.controlled_cav.remove(veh)
        # keep the same CAV agent
        no_exist = True
        for veh in self.controlled_cav:
            if self.k.vehicle.get_edge(veh) == edge:
                no_exist = False
                agent = veh
                break
        # choose the new CAV agent
        # print(sorted_veh_id)
        # print(self.veh_type_set)
        # print("chooes cav agent")
        # print(self.cav_num)
        if no_exist:
            if sorted_veh_id:
                for i in range(len(sorted_veh_id)):
                    if sorted_veh_id[i] not in self.veh_type.keys():
                        if self.veh_type_set:
                            typee = choice(self.veh_type_set)
                            self.veh_type_set.remove(typee)
                        else:
                            # 处理空序列的情况，例如返回一个默认值或者记录日志
                            typee = "default_vehicle_type"
                            print("Warning: veh_type_set is empty, using default vehicle type.")
                        # typee = choice(self.veh_type_set)
                        if typee == 1:
                            self.veh_type.update({sorted_veh_id[i]: typee})
                        else:
                            self.veh_type.update({sorted_veh_id[i]: typee})
                    if self.veh_type[sorted_veh_id[i]] == 1:
                        self.controlled_cav.append(sorted_veh_id[i])
                        agent = sorted_veh_id[i]
                        break
        return agent

    def get_observed_info_veh(self, veh_id, max_speed, max_dist, max_accel):
        max_decel = 15  # emergence stop
        accel_norm = max_accel + max_decel

        speed_veh = self.k.vehicle.get_speed(veh_id) / max_speed
        accel_veh = self.k.vehicle.get_realized_accel(veh_id)
        dis_veh = (self.k.network.edge_length(self.k.vehicle.get_edge(veh_id)) -
                   self.k.vehicle.get_position(veh_id)) / max_dist
        edge_veh = self._convert_edge(self.k.vehicle.get_edge(veh_id)) / (self.k.network.network.num_edges - 1)

        # accel normalization
        if accel_veh < -15:
            accel_veh = -15
        accel_veh = (accel_veh + 15) / accel_norm
        return [speed_veh, accel_veh, dis_veh, edge_veh]

    def get_tl_z_list(self, agent_id, autoencoder, device='cpu'):
        tau_list = self.get_tl_tau(agent_id)  # 调用 MultiEnv 的方法
        if tau_list is None:
            return None
        z_list = []
        for tau in tau_list:
            tau_tensor = torch.FloatTensor(tau).unsqueeze(0).to(device)
            with torch.no_grad():
                z = autoencoder.encoder_strategy(tau_tensor)
            z_list.append(z)
        return z_list  # [z1, z2, z3, z4]

    def get_state(self):
        obs = {}

        # 确保 curr_timestep 已初始化并具有合理长度（防御性检查）
        try:
            # 使用已记录的并行进程数（若不存在则默认 1）
            self.ensure_curr_timestep(getattr(self, "_num_processes", 1))
        except Exception:
            # 若 ensure_curr_timestep 本身不存在或失败，尝试创建默认计数器
            try:
                if not hasattr(self, "curr_timestep") or self.curr_timestep is None:
                    self.curr_timestep = torch.zeros((1,), dtype=torch.long)
                    self._num_processes = 1
            except Exception:
                pass

        """Observations for each TL/CAV agent.

        - For the self.num_observed number of vehicles closest and incoming
        towards traffic light agent, gives the vehicle velocity,  acceleration,
        distance to intersection, edge number.
        - For edges in the network, gives the road occupancy.
        - For the signal phase and timing, gives the traffic light information, including the last
        change time, light direction (i.e. phase), and a currently_yellow flag.
        - For one CAV, speed, acceleration, and headway of leader, distance to intersection, 
        ego speed and its approaching TL
        """

        # Normalization factors
        max_speed = self.k.network.max_speed()
        grid_array = self.net_params.additional_params["grid_array"]
        max_dist = max(grid_array["short_length"], grid_array["long_length"],
                       grid_array["inner_length"])
        max_accel = self.env_params.additional_params["max_accel"]

        # vehicles for incoming and outgoing - info map
        w_max = max_dist / 7.5  # normalization for vehicle number, length + min gap
        veh_num_per_edge = {}  # key: name of each edge in the road network
        for each in self.k.network.get_edge_list():
            all_vehs = self.k.vehicle.get_ids_by_edge(each)
            # remove vehicles already left the edge after one step, not restore at this step
            pre_observed_vehs = list(self.vehs_edges[each].keys())
            for each_veh in pre_observed_vehs:
                if each_veh not in all_vehs:
                    del self.vehs_edges[each][each_veh]
            # update at this step
            for veh in all_vehs:  # get the info for updated vehicles
                self.vehs_edges[each].update({veh: self.get_observed_info_veh(veh, max_speed, max_dist, max_accel)})
            veh_num_per_edge.update({each: len(self.vehs_edges[each].keys()) / w_max})

        # Observed vehicle information
        speeds = []
        accels = []
        dist_to_intersec = []
        edge_number = []
        all_observed_ids = []  # [[],[]] observed list for each edge
        for _, edges in self.network.node_mapping:  # each intersection
            local_speeds = []
            local_accels = []
            local_dists_to_intersec = []
            local_edge_numbers = []
            for edge in edges:
                # sort to select the closest vehicle
                veh_id_sort = {}
                for veh in self.vehs_edges[edge].keys():
                    veh_id_sort.update({int(veh.split('.')[1]): veh})
                num_observed = min(self.num_observed, len(self.vehs_edges[edge]))
                sorted_veh_id = []
                for i in range(0, len(veh_id_sort)):
                    sorted_veh_id.append(veh_id_sort[sorted(veh_id_sort.keys())[i]])
                observed_ids = [sorted_veh_id[i] for i in range(0, num_observed)]

                self.choose_cav_agent(sorted_veh_id, edge)

                all_observed_ids.extend(observed_ids)
                local_speeds.extend([self.vehs_edges[edge][veh_id][0] for veh_id in observed_ids])
                local_accels.extend([self.vehs_edges[edge][veh_id][1] for veh_id in observed_ids])
                local_dists_to_intersec.extend([self.vehs_edges[edge][veh_id][2] for veh_id in observed_ids])
                local_edge_numbers.extend([self.vehs_edges[edge][veh_id][3] for veh_id in observed_ids])

                if len(observed_ids) < self.num_observed:
                    diff = self.num_observed - len(observed_ids)
                    local_speeds.extend([1] * diff)
                    local_accels.extend([0] * diff)
                    local_dists_to_intersec.extend([1] * diff)
                    local_edge_numbers.extend([0] * diff)

            speeds.append(local_speeds)
            accels.append(local_accels)
            dist_to_intersec.append(local_dists_to_intersec)
            edge_number.append(local_edge_numbers)
        self.observed_ids = all_observed_ids
        # Traffic light information
        last_change = self.last_change.flatten()  # to control yellow light duration
        direction = self.direction.flatten()
        currently_yellow = self.currently_yellow.flatten()
        # This is a catch-all for when the relative_node method returns a -1
        # (when there is no node in the direction sought). We add a last
        # item to the lists here, which will serve as a default value.
        last_change = np.divide(np.append(last_change, [0]), 3)  # normalization, default is 5 sec yellow light
        direction = np.append(direction, [0])  # default is NS direction (the first in fixed TL cycle)
        currently_yellow = np.append(currently_yellow, [1])  # if there is no traffic light
        # the incoming TL for each CAV
        incoming_tl = {each: "" for each in self.controlled_cav}
        # agent_TL
        node_to_edges = self.network.node_mapping
        for rl_id in self.k.traffic_light.get_ids():
            rl_id_num = int(rl_id.split("center")[ID_IDX])
            local_edges = node_to_edges[rl_id_num][1]
            local_edges_out = ['bot' + local_edges[0][3:5] + str(int(local_edges[0].split('_')[1]) + 1),
                               'right' + str(int(local_edges[1].split('_')[0].strip('right')) + 1) + '_' +
                               local_edges[1].split('_')[1],
                               'top' + local_edges[2][3:5] + str(int(local_edges[2].split('_')[1]) - 1),
                               'left' + str(int(local_edges[3].split('_')[0].strip('left')) - 1) + '_' +
                               local_edges[3].split('_')[1]
                               ]
            veh_num_per_in = [veh_num_per_edge[each] for each in local_edges]
            veh_num_per_out = [veh_num_per_edge[each] for each in local_edges_out]

            for av_id in incoming_tl.keys():
                if self.k.vehicle.get_edge(av_id) in local_edges:
                    incoming_tl[av_id] = rl_id_num  # get the id of the approaching TL

            con = [round(i, 8) for i in np.concatenate(
                [speeds[rl_id_num], accels[rl_id_num], dist_to_intersec[rl_id_num],
                 edge_number[rl_id_num],
                 veh_num_per_in, veh_num_per_out,
                 last_change[[rl_id_num]],
                 direction[[rl_id_num]], currently_yellow[[rl_id_num]]])]

            observation = np.array(con)
            obs.update({rl_id: observation})

        # agent_CAV information
        for rl_id in self.controlled_cav:
            this_pos = self.k.network.edge_length(self.k.vehicle.get_edge(rl_id)) - self.k.vehicle.get_position(
                rl_id)
            this_speed = self.k.vehicle.get_speed(rl_id)
            this_accel = self.k.vehicle.get_realized_accel(rl_id)
            this_accel = (this_accel, -15)[abs(this_accel) >= 15]

            lead_id = self.k.vehicle.get_leader(rl_id)
            self.leader = []

            if incoming_tl[rl_id] != "":
                incoming_tl_id = int(incoming_tl[rl_id])
            else:
                incoming_tl_id = -1  # set default value

            if lead_id in ["", None] or self.k.vehicle.get_speed(lead_id) == -1001:
                # in case leader is not visible
                lead_speed = max_speed + this_speed
                lead_head = max_dist
                lead_accel = 15
            else:
                self.leader.append(lead_id)
                lead_speed = self.k.vehicle.get_speed(lead_id)
                lead_head = self.k.vehicle.get_headway(rl_id)
                lead_head = (lead_head, 1000)[lead_head > 1000]
                lead_accel = self.k.vehicle.get_realized_accel(lead_id)
                lead_accel = (lead_accel, -15)[abs(lead_accel) >= 15]

            obs.update({rl_id: np.array([
                this_pos / max_dist,
                this_speed / max_speed,
                this_accel / max_accel,
                (lead_speed - this_speed) / max_speed,
                lead_head / max_dist,
                lead_accel / max_accel,
                last_change[incoming_tl_id],
                direction[incoming_tl_id],
                currently_yellow[incoming_tl_id]])})

        # # ==== 1. traffic light 智能体策略表征 ====
        tl_z_dict = {}  # {tl_id: z_pred}
        tl_obs_list, tl_act_list, tl_reward_list = [], [], []
        tl_lens_list = []
        for tl_id in self.k.traffic_light.get_ids():
            tl_data = self.get_tl_tau(tl_id)
            if tl_data is None:
                continue
            obs1 = tl_data.get("obs")
            act1 = tl_data.get("act")
            reward1 = tl_data.get("reward")
            lens = self.curr_timestep

            tl_obs_list.append(obs1)
            tl_act_list.append(act1)
            # 保证 reward1 是 list
            if isinstance(reward1, (float, int)):
                reward1 = [reward1]
            tl_reward_list.append(reward1)
            tl_lens_list.append(lens)
        if tl_obs_list:  # 至少有一个红绿灯
            act_batch = torch.FloatTensor(np.array(tl_act_list)).to(self.device)
            obs_batch = torch.FloatTensor(np.array(tl_obs_list)).to(self.device)
            reward_batch = torch.FloatTensor(np.array(tl_reward_list)).to(self.device)
            lens_batch = tl_lens_list  # 这里 lens_batch 是列表，后续按原逻辑处理
            if obs1 is not None:
                all_latent_samples, all_latent_means, all_latent_logvars, all_hidden_states,\
                all_y, all_z, all_mu, all_var, all_logits, all_prob = self.vae.encoder(actions=act_batch,states=obs_batch,rewards=reward_batch,hidden_state=None,return_prior=True)
             # 后续处理每个红绿灯的 latent
            for i, tl_id in enumerate(self.k.traffic_light.get_ids()):
                # lens_batch[i] 是当前红绿灯的长度
                idx = min(lens_batch[i][0], all_latent_samples.shape[0] - 1)  # 假设 lens 是 shape (1,)
                latent_sample = all_latent_samples[idx][i].to(self.device)
                latent_mean = all_latent_means[idx][i].to(self.device)
                latent_logvar = all_latent_logvars[idx][i].to(self.device)
                prob = all_prob[idx][i].to(self.device)
                # 保存为二维数组
                tl_z_dict[tl_id] = np.concatenate([
                    latent_sample.detach().cpu().numpy(),
                    latent_mean.detach().cpu().numpy(),
                    latent_logvar.detach().cpu().numpy(),
                    prob.detach().cpu().numpy()
                ], axis=-1)
        # ==== 2. 拼接到车辆观测 ====
        for rl_id in self.controlled_cav:

            # ...原有车辆观测代码...
            # 找到该车对应的 traffic light id
            edge = self.k.vehicle.get_edge(rl_id)
            tl_id = None
            for tid in self.k.traffic_light.get_ids():
                if edge in self.inc_road:  # 或其它判断
                    tl_id = tid
                    break
            # 拼接 GMVAE latent
            if tl_id is not None and tl_id in tl_z_dict and self.have_vae==True:
                z_pred = tl_z_dict[tl_id]
                obs_vec = obs[rl_id] if rl_id in obs else np.zeros(self.observation_space_av.shape)
                obs[rl_id] = np.concatenate([obs_vec, z_pred])
            else:
                obs_vec = obs[rl_id] if rl_id in obs else np.zeros(self.observation_space_av.shape)
                # 0向量长度与 z_pred 一致（如 autoencoder未初始化时也能正常占位）
                zero_dim = len(z_pred) if 'z_pred' in locals() else 25  # 24为兜底默认值 z_pred的维度是多少
                obs[rl_id] = np.concatenate([obs_vec, np.zeros(zero_dim, dtype=np.float32)])

#--------------------------------------------------------------------------------------------------
        # #为车辆观测添加对应红绿灯的 prompt
        # if hasattr(self, 'traffic_light_prompts'):
        #     for rl_id in self.controlled_cav:
        #         # 获取车辆对应的红绿灯
        #         tl_id = None
        #         edge = self.k.vehicle.get_edge(rl_id)
        #         for tl in self.k.traffic_light.get_ids():
        #             tl_num = int(tl.split("center")[-1])
        #             if edge in self.network.node_mapping[tl_num][1]:  # 检查该车是否在此红绿灯控制的入口道路
        #                 tl_id = tl
        #                 break
                
        #         # 在车辆观测中添加红绿灯 prompt
        #         base_obs = obs[rl_id]  # 原始观测
        #         if hasattr(self, 'traffic_light_prompts') and tl_id is not None:
        #             if tl_id not in self.tl_prompt_cache:
        #                 self.tl_prompt_cache[tl_id] = self.traffic_light_prompts.get_prompt(tl_id)
        #             prompt = self.tl_prompt_cache[tl_id]
        #             obs[rl_id] = np.concatenate([base_obs, prompt])
        #         else:
        #             # 如果没有对应红绿灯，添加零向量
        #             obs[rl_id] = np.concatenate([base_obs, np.zeros(8)])  # 使用固定值 8 替代 prompt_dim
#--------------------------------------------------------------------------------------------------
        # # 直接拼接0向量
        # for rl_id in self.controlled_cav:
        #     # 找到该车对应的 traffic light id
        #     edge = self.k.vehicle.get_edge(rl_id)
        #     tl_id = None
        #     for tid in self.k.traffic_light.get_ids():
        #         # 你可以根据实际情况判断该车属于哪个tl
        #         # 这里假设有映射关系
        #         if edge in self.inc_road:  # 或其它判断
        #             tl_id = tid
        #             break
        #     # 拼接策略表征
        #     if tl_id is not None:
        #         prompt_placeholder = np.zeros(8, dtype=np.float32)
        #         obs_vec = obs[rl_id] if rl_id in obs else np.zeros(self.observation_space_av.shape)                
        #         obs[rl_id] = np.concatenate([obs_vec, prompt_placeholder])
        #     else:
        #         pass
#--------------------------------------------------------------------------------------------------
            
        self.observation_info = obs
        return obs

    def compute_reward(self, rl_actions, **kwargs):
        if rl_actions is None:
            return {}

        reward = {}
        for rl_id in self.k.traffic_light.get_ids():
            obs = self.observation_info[rl_id]
            # pressure
            inc_traffic = np.sum(obs[:self.num_local_edges])
            out_traffic = np.sum(obs[self.num_local_edges:self.num_local_edges * 2])
            reward[rl_id] = -(inc_traffic - out_traffic)

        for rl_id in self.controlled_cav:
            edge = self.k.vehicle.get_edge(rl_id)
            veh_ids = self.k.vehicle.get_ids_by_edge(edge)
            reward[rl_id] = rewards.min_delay_edge(self, veh_ids, self.target_speed) - 1 \
                - rewards.stable_acceleration_positive_edge(self, veh_ids)

        return reward

    def _apply_rl_actions(self, rl_actions):
        """
        Issues action for each agent(TL / CAV).
        """
        for rl_id, rl_action in rl_actions.items():
            if "center" in rl_id:  # TL
                i = int(rl_id.split("center")[ID_IDX])
                # action = rl_action > 0.0
                if rl_action[0] < 0:  # SAC 输出的连续动作值小于 0
                    action = 0  # 映射为离散动作 0
                else:  # SAC 输出的连续动作值大于等于 0
                    action = 1  # 映射为离散动作 1
                if self.currently_yellow[i] == 1:  # currently yellow
                    self.last_change[i] += self.sim_step
                    # Check if our timer has exceeded the yellow phase, meaning it
                    # should switch to red]))
                    if round(float(self.last_change[i]), 8) >= self.min_switch_time:
                        if self.direction[i] == 0:
                            self.k.traffic_light.set_state(
                                node_id='center{}'.format(i), state="GrGr")
                        else:
                            self.k.traffic_light.set_state(
                                node_id='center{}'.format(i), state='rGrG')
                        self.currently_yellow[i] = 0
                else:
                    # print("action", action)
                    # if action.any():
                    if action == 1:
                        if self.direction[i] == 0:
                            self.k.traffic_light.set_state(
                                node_id='center{}'.format(i), state='yryr')
                        else:
                            self.k.traffic_light.set_state(
                                node_id='center{}'.format(i), state='ryry')
                        self.last_change[i] = 0.0
                        self.direction[i] = not self.direction[i]  # direction-GrGr:0; yryr :1
                        self.currently_yellow[i] = 1
            else:
                self.k.vehicle.apply_acceleration(rl_id, rl_actions[rl_id])
        # ==== 增加 timestep 计数器更新（每个 env step 调用一次） ====
        # 在单实例（local_mode）下 idx 可省略；若你使用向量化/并行 env，
        # 由外部在创建 env 时调用 ensure_curr_timestep(n) 来设置长度，
        # 并在并行采样框架中为每个子环境传入对应 idx。
        try:
            # defensive: 保证计数器已初始化且长度合理
            self.ensure_curr_timestep(getattr(self, "_num_processes", 1))
            # 单实例或默认对所有位置自增 1
            self.incr_curr_timestep()
        except Exception as e:
            # 不允许计数器更新失败阻断环境执行
            print(f"⚠️ curr_timestep 更新失败: {e}")

    def reset(self, **kwargs):
        """
        In addition, a few variables that are specific to this class are
        emptied before they are used by the new rollout.
        """
        self.leader = []
        self.observation_info = {}
        self.controlled_cav = []
        self.vehs_edges = {i: {} for i in self.k.network.get_edge_list()}
        self.veh_type_set = [1] * self.cav_num + [0] * (self.total_veh - self.cav_num)
        self.veh_type = {}

        try:
            self.curr_timestep.zero_()
        except Exception:
            # 若未初始化则创建默认
            self.curr_timestep = torch.zeros((1,), dtype=torch.long)
            self._num_processes = 1

        return super().reset()

    def additional_command(self):
        # specify observed vehicles
        for veh_id in self.k.vehicle.get_ids():
            self.k.vehicle.set_color(veh_id=veh_id, color=(255, 255, 255))
        for veh_id in self.controlled_cav:
            self.k.vehicle.set_color(veh_id=veh_id, color=(255, 0, 0))

    # def set_prompts(self, prompts):
    #     """设置红绿灯 prompts"""
    #     self.traffic_light_prompts = prompts
    #     self.tl_prompt_cache = {}  # 初始化prompt缓存
    #     print(f"✅ 环境接收到 prompts: {self.traffic_light_prompts is not None}")

    def init_sdvt_args(self):
        """直接用默认值或指定参数初始化 args_ml10_SDVT"""
        # 直接用默认参数
        return args_ml10_SDVT.get_args([])

        # 或者用你指定的参数（举例）
        # custom_args = [
        #     '--latent_dim', '8',
        #     '--policy_layers', '128', '128',
        #     '--exp_label', 'my_exp'
        # ]
        # return args_ml10_SDVT.get_args(custom_args)