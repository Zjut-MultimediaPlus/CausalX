import sys
import os
import numpy as np
import pandas as pd
import dill
import pickle

from environment import Environment, Scene, Node, derivative_of

desired_max_time = 100
pred_indices = [2, 3]
state_dim = 6
frame_diff = 10
desired_frame_diff = 1
dt = 0.4

standardization = {
    'PEDESTRIAN': {
        'position': {
            'x': {'mean': 0, 'std': 1},
            'y': {'mean': 0, 'std': 1}
        },
        'velocity': {
            'x': {'mean': 0, 'std': 2},
            'y': {'mean': 0, 'std': 2}
        },
        'acceleration': {
            'x': {'mean': 0, 'std': 1},
            'y': {'mean': 0, 'std': 1}
        }

        ,
        'intensity': {
            'x': {'mean': 0, 'std': 1},
            'y': {'mean': 0, 'std': 1}
        },
        'velocity_i': {
            'x': {'mean': 0, 'std': 2},
            'y': {'mean': 0, 'std': 2}
        },
        'acceleration_i': {
            'x': {'mean': 0, 'std': 1},
            'y': {'mean': 0, 'std': 1}
        }
    }
}

def maybe_makedirs(path_to_create):
    try:
        os.makedirs(path_to_create)
    except OSError:
        if not os.path.isdir(path_to_create):
            raise

def augment_scene(scene, angle):
    def rotate_pc(pc, alpha):
        M = np.array([[np.cos(alpha), -np.sin(alpha)],
                      [np.sin(alpha), np.cos(alpha)]])
        return M @ pc

    data_columns = pd.MultiIndex.from_product([['position', 'velocity', 'acceleration',
                                                'intensity', 'velocity_i', 'acceleration_i'
                                                # ,'gph'
                                                ], ['x', 'y']])

    scene_aug = Scene(timesteps=scene.timesteps, dt=scene.dt, name=scene.name)

    alpha = angle * np.pi / 180

    for node in scene.nodes:
        x = node.data.position.x.copy()
        y = node.data.position.y.copy()

        x, y = rotate_pc(np.array([x, y]), alpha)

        vx = derivative_of(x, scene.dt)
        vy = derivative_of(y, scene.dt)
        ax = derivative_of(vx, scene.dt)
        ay = derivative_of(vy, scene.dt)

        #pres+wind
        x_i = node.data.intensity.x.copy()
        y_i = node.data.intensity.y.copy()

        x_i, y_i = rotate_pc(np.array([x_i, y_i]), alpha)

        vx_i = derivative_of(x_i, scene.dt)
        vy_i = derivative_of(y_i, scene.dt)
        ax_i = derivative_of(vx_i, scene.dt)
        ay_i = derivative_of(vy_i, scene.dt)

        gph = node.gph_data
        env_data = node.env_data


        data_dict = {('position', 'x'): x,
                     ('position', 'y'): y,
                     ('velocity', 'x'): vx,
                     ('velocity', 'y'): vy,
                     ('acceleration', 'x'): ax,
                     ('acceleration', 'y'): ay,

                     ('intensity', 'x'): x_i,
                     ('intensity', 'y'): y_i,
                     ('velocity_i', 'x'): vx_i,
                     ('velocity_i', 'y'): vy_i,
                     ('acceleration_i', 'x'): ax_i,
                     ('acceleration_i', 'y'): ay_i
                     }

        node_data = pd.DataFrame(data_dict, columns=data_columns)

        node = Node(node_type=node.type, node_id=node.id, data=node_data,
                    gph_data = gph,
                    env_data = env_data,
                    first_timestep=node.first_timestep)

        scene_aug.nodes.append(node)
    return scene_aug


def augment(scene):
    scene_aug = np.random.choice(scene.augmented)
    scene_aug.temporal_scene_graph = scene.temporal_scene_graph
    return scene_aug


nl = 0
l = 0

data_folder_name = 'processed_data_noise_traj_inten_wind_gph_env_other_ocean_test_2023'

maybe_makedirs(data_folder_name)
data_columns = pd.MultiIndex.from_product([['position', 'velocity', 'acceleration',
                                            'intensity','velocity_i', 'acceleration_i'
                                            ], ['x', 'y']])

for desired_source in ['WP']: #'EP','NA','NI','SI','SP',

    print("desired_source:",desired_source)
    for data_class in ['test']: #'train', 'val'
        print("data_class:", data_class)
        env = Environment(node_type_list=['PEDESTRIAN'], standardization=standardization)
        attention_radius = dict()
        attention_radius[(env.NodeType.PEDESTRIAN, env.NodeType.PEDESTRIAN)] = 3.0
        env.attention_radius = attention_radius

        scenes = []
        data_dict_path = os.path.join(data_folder_name, '_'.join([desired_source, data_class]) + '.pkl')
        print(os.path.join('/opt/data/private/global_area_tropicalcyclone_data_1950_2023/TropiCycloneNet/1d_new_1118', desired_source, data_class))

        for subdir, dirs, files in os.walk(os.path.join('/opt/data/private/global_area_tropicalcyclone_data_1950_2023/TropiCycloneNet/1d_new_1118', desired_source, data_class)):
            print("subdir:", subdir)
        # for subdir, dirs, files in os.walk(os.path.join('raw_data', desired_source, data_class)):
            gph_path = os.path.join('/opt/data/private/global_area_tropicalcyclone_data_1950_2023/TropiCycloneNet/all_ocean_gph500', desired_source)
            env_path = os.path.join('/opt/data/private/global_area_tropicalcyclone_data_1950_2023/TropiCycloneNet/all_area_correct_location_includeunder15', desired_source)

            num = 0
            for file in files:
                if file.endswith('.txt'):
                    input_data_dict = dict()
                    full_data_path = os.path.join(subdir, file)
                    print('At', full_data_path)
                    num = num+1
                    print("num:",num)
                    data = pd.read_csv(full_data_path, sep='\t', index_col=False, header=None)
                    data.columns = ['frame_id', 'track_id', 'pos_x', 'pos_y', 'inten_x', 'inten_y',
                                    'yymmddtt', 'name']

                    data['frame_id'] = pd.to_numeric(data['frame_id'], downcast='integer')
                    data['track_id'] = pd.to_numeric(data['track_id'], downcast='integer')
                    #？？？？？？？？？？？？？？？？？？？？？？？
                    data['frame_id'] -= data['frame_id'].min()
                    data['node_type'] = 'PEDESTRIAN'
                    data['node_id'] = data['track_id'].astype(str) #same in one txt file

                    data.sort_values('frame_id', inplace=True)

                    max_timesteps = data['frame_id'].max()

                    scene = Scene(timesteps=max_timesteps+1, dt=dt, name=desired_source + "_" + data_class, aug_func=augment if data_class == 'train' else None)

                    for node_id in pd.unique(data['node_id']):

                        node_df = data[data['node_id'] == node_id]

                        node_values = node_df[['pos_x', 'pos_y']].values

                        node_values_i = node_df[['inten_x', 'inten_y']].values

                        node_ymdt = node_df[['yymmddtt']].values
                        node_name = node_df[['name']].values

                        if node_values.shape[0] < 2:
                            continue

                        new_first_idx = node_df['frame_id'].iloc[0]

                        x = node_values[:, 0]
                        y = node_values[:, 1]
                        vx = derivative_of(x, scene.dt) #dt=0.4
                        vy = derivative_of(y, scene.dt)
                        ax = derivative_of(vx, scene.dt)
                        ay = derivative_of(vy, scene.dt)

                        x_i = node_values_i[:, 0]
                        y_i = node_values_i[:, 1]
                        vx_i = derivative_of(x_i, scene.dt)  # dt=0.4
                        vy_i = derivative_of(y_i, scene.dt)
                        ax_i = derivative_of(vx_i, scene.dt)
                        ay_i = derivative_of(vy_i, scene.dt)

                        gph_data = []
                        env_data = []

                        yy = file[2:6]
                        if(desired_source=='WP' and data_class=='test'):
                            name = file[9:-4]
                        else:
                            name = str(node_name[0])[2:-2]

                        test_env_path = os.path.join(env_path, yy, name)
                        if not os.path.exists(test_env_path):
                            print("not exist:", test_env_path)
                            continue
                        test_gph_path = os.path.join(gph_path, yy, name)
                        if not os.path.exists(test_gph_path):
                            print("not exist:", test_gph_path)
                            continue

                        for i in range(node_ymdt.shape[0]):
                            # yy = str(node_ymdt[0])[1:-1][0:4]
                            yymmddtt = str(node_ymdt[i])[1:-1]
                            npy_name = yymmddtt + '.npy'
                            full_gph_path = os.path.join(gph_path, yy, name, npy_name)
                            # print("full_gph_path:", full_gph_path)

                            gph_alone = np.load(full_gph_path)
                            gph_data.append(gph_alone)

                            full_env_path = os.path.join(env_path, yy, name, npy_name)
                            env_alone = np.load(full_env_path,allow_pickle=True).item()
                            env_data.append(env_alone)

                        gph_data = np.array(gph_data)
                        env_data = np.array(env_data)  #env[0]--env[n]

                        # gph1 = 0

                        data_dict = {('position', 'x'): x,
                                     ('position', 'y'): y,
                                     ('velocity', 'x'): vx,
                                     ('velocity', 'y'): vy,
                                     ('acceleration', 'x'): ax,
                                     ('acceleration', 'y'): ay,

                                     ('intensity', 'x'): x_i,
                                     ('intensity', 'y'): y_i,
                                     ('velocity_i', 'x'): vx_i,
                                     ('velocity_i', 'y'): vy_i,
                                     ('acceleration_i', 'x'): ax_i,
                                     ('acceleration_i', 'y'): ay_i

                                     # ,
                                     # ('gph', 'x'): gph,
                                     # ('gph', 'y'): gph1

                                     }
                        node_data = pd.DataFrame(data_dict, columns=data_columns)
                        node = Node(node_type=env.NodeType.PEDESTRIAN, node_id=node_id, data=node_data
                                    , gph_data = gph_data
                                    , env_data = env_data
                                    )
                        node.first_timestep = new_first_idx

                        scene.nodes.append(node)
                    if data_class == 'train':
                        scene.augmented = list()
                        angles = np.arange(0, 360, 15) if data_class == 'train' else [0]
                        for angle in angles:
                            scene.augmented.append(augment_scene(scene, angle))

                    print(scene)
                    scenes.append(scene)
        print(f'Processed {len(scenes):.2f} scene for data class {data_class}')

        env.scenes = scenes

        if len(scenes) > 0:
            with open(data_dict_path, 'wb') as f:
                dill.dump(env, f, protocol=dill.HIGHEST_PROTOCOL)
exit()
