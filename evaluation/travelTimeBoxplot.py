import os, sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("please declare environment variable 'SUMO_HOME'")

import sumolib


def collect_data_random(path, exp_list, legend_pair, num_episode, tag, tag_list):
    
    travel_time = []
    exp = []

    for scen in exp_list:
        print(scen)
        file_list = []
        whole_path = os.path.join(path, scen)
        for episode_file in os.listdir(whole_path):
            if os.path.isfile(whole_path+"/"+episode_file):
                this_episode_path = os.path.join(whole_path+"/"+episode_file)
                if episode_file.endswith('tripinfo.xml'):
                    for trip in sumolib.output.parse(this_episode_path, ['tripinfo']):
                        travel_time.append(float(trip.duration))
                        exp.append(legend_pair[scen])
                        tag_list.append(tag)

    return exp, travel_time, tag_list  
#记录每辆车的旅行时间和 episode
def collect_travel_time_per_vehicle(path, exp_list, legend_pair, tag):
    travel_time = []
    exp = []
    tag_list = []
    veh_id_list = []
    episode_list = []

    for scen in exp_list:
        print(scen)
        whole_path = os.path.join(path, scen)
        for episode_file in os.listdir(whole_path):
            if os.path.isfile(os.path.join(whole_path, episode_file)):
                this_episode_path = os.path.join(whole_path, episode_file)
                if episode_file.endswith('tripinfo.xml'):
                    episode_name = episode_file  # 或用编号
                    for trip in sumolib.output.parse(this_episode_path, ['tripinfo']):
                        travel_time.append(float(trip.duration))
                        exp.append(legend_pair[scen])
                        tag_list.append(tag)
                        veh_id_list.append(trip.id)
                        episode_list.append(episode_name)
    return exp, travel_time, tag_list, veh_id_list, episode_list

def draw_box(exp, dataset, tag_list):
    dataframe = pd.DataFrame({'Method':exp,'Travel time (sec)':dataset,'Scenario':tag_list})
    ax = sns.boxplot(x=dataframe["Method"], y=dataframe["Travel time (sec)"], hue=dataframe["Scenario"])
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    ax.set_xlabel("Method", fontsize=18)
    ax.set_ylabel("Travel time (sec)", fontsize=18)
    # plt.setp(ax.get_legend().get_texts(), fontsize=17)
    plt.legend(fontsize='xx-large')
    plt.legend(title='', loc='best', fontsize='14')
    plt.tight_layout()
    plt.savefig("travel_time_boxplot.png", dpi=300)  # 新增：保存图片
    plt.show()
# 新增绘图函数：画散点图或折线图
def draw_scatter(exp, travel_time, tag_list, veh_id_list, episode_list):
    import pandas as pd
    import matplotlib.pyplot as plt
    dataframe = pd.DataFrame({
        'Method': exp,
        'Travel time (sec)': travel_time,
        'Scenario': tag_list,
        'Vehicle': veh_id_list,
        'Episode': episode_list
    })
    plt.figure(figsize=(12, 6))
    # 按 Method 分色
    for method in dataframe['Method'].unique():
        df_sub = dataframe[dataframe['Method'] == method]
        plt.scatter(df_sub['Vehicle'], df_sub['Travel time (sec)'], label=method, alpha=0.6, s=10)
    plt.xlabel('Vehicle ID')
    plt.ylabel('Travel time (sec)')
    plt.legend()
    plt.tight_layout()
    plt.savefig("travel_time_scatter.png", dpi=300)
    plt.show()

if __name__ == '__main__':

    num_episode = 8
    tag_list = []

    path = '/home/tk/CoTV/output/'  # output directory 
    exp_list = ['interTV_1x1grid','CoTV_1x1grid'] # scenario name
    # legend_list = ['FixedTime', 'FlowCAV', 'PressLight', 'GLOSA', 'CoTV']
    legend_list = ['interTV','CoTV']
    legend_pair = {exp_list[i]: legend_list[i] for i in range(0, len(exp_list))}
    exp1, dataset1, tag_list1 = collect_data_random(path, exp_list, legend_pair, num_episode, '1x1 grid', tag_list)

    path = ''  # output directory 
    exp_list = [] # scenario name
    legend_list = ['FixedTime', 'FlowCAV', 'PressLight', 'GLOSA', 'CoTV']
    legend_pair = {exp_list[i]: legend_list[i] for i in range(0, len(exp_list))}

    tag_list = []
    exp2, dataset2, tag_list2 = collect_data_random(path, exp_list, legend_pair, num_episode, '1x6 grid', tag_list)

    path = ''  # output directory 
    exp_list = [] # scenario name
    legend_list = ['FixedTime', 'FlowCAV', 'PressLight', 'GLOSA', 'CoTV']
    legend_pair = {exp_list[i]: legend_list[i] for i in range(0, len(exp_list))}

    tag_list = []
    exp3, dataset3, tag_list3 = collect_data_random(path, exp_list, legend_pair, num_episode, 'Dublin', tag_list)
    draw_box(exp1+exp2+exp3, dataset1+dataset2+dataset3, tag_list1+tag_list2+tag_list3)



# #旅行时间散点图
# if __name__ == '__main__':
#     path = '/home/tk/CoTV/output/'
#     exp_list = ['interTV_1x1grid','CoTV_1x1grid']
#     legend_list = ['interTV','CoTV']
#     legend_pair = {exp_list[i]: legend_list[i] for i in range(len(exp_list))}
#     exp, travel_time, tag_list, veh_id_list, episode_list = collect_travel_time_per_vehicle(path, exp_list, legend_pair, '1x1 grid')
#     draw_scatter(exp, travel_time, tag_list, veh_id_list, episode_list)