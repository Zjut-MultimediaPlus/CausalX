import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import binary_dilation
from scipy.stats import gaussian_kde
from .trajectory_utils import prediction_output_to_trajectories
import torch
#import visualization
from matplotlib import pyplot as plt
import pdb

#  <class 'tuple'>: (1, 20, 4, 2)----<class 'tuple'>: (4, 2)
def compute_ade(predicted_trajs, gt_traj):
    #pdb.set_trace() error:<class 'tuple'>: (1, 20, 4)
    error = np.linalg.norm(predicted_trajs - gt_traj, axis=-1)
    ade = np.mean(error, axis=-1)
    return ade.flatten()

#  <class 'tuple'>: (1, 20, 4, 2)----<class 'tuple'>: (4, 2)
def compute_ade_x_y_traj(predicted_trajs, gt_traj):
    predicted_trajs = predicted_trajs[:, :, :, 0:2]
    gt_traj = gt_traj[:, 0:2]
    num_of_trajs = predicted_trajs.shape[1]
    tuples = [gt_traj] * num_of_trajs
    gt_traj_copy = np.array(tuples)

    original_list = np.array(predicted_trajs)
    predicted_trajs = original_list.reshape(num_of_trajs, predicted_trajs.shape[2], 2)

    predicted_trajs[:, :, 0] = predicted_trajs[:, :, 0] / 10 * 500 + 1800
    predicted_trajs[:, :, 1] = predicted_trajs[:, :, 1] / 6 * 300
    gt_traj_copy[:, :, 0] = gt_traj_copy[:, :, 0] / 10 * 500 + 1800
    gt_traj_copy[:, :, 1] = gt_traj_copy[:, :, 1] / 6 * 300

    interpolation = predicted_trajs - gt_traj_copy #(20, 4, 2)
    interpolation[:, :, 0] = (interpolation[:, :, 0] / 10) * 111
    interpolation[:, :, 1] = (interpolation[:, :, 1] / 10) * 111 * np.cos(gt_traj_copy[:, :, 1] / 10 * np.pi / 180)
    #
    interpolation = torch.from_numpy(interpolation) #torch.Size([6, 4, 2])
    interpolation = interpolation ** 2

    loss = torch.sqrt(interpolation[:,:,0]+interpolation[:,:,1])
    sum_tensor = torch.sum(loss, dim=-1)

    min_value, min_index = torch.min(sum_tensor, dim = 0)

    return min_value, min_index, loss[min_index.item(),:], predicted_trajs, gt_traj_copy

def compute_ade_x_y_intensity(predicted_trajs, gt_traj):
    predicted_trajs = predicted_trajs[:,:,:,2:4]
    gt_traj = gt_traj[:, 2:4]

    num_of_trajs = predicted_trajs.shape[1]
    tuples = [gt_traj] * num_of_trajs
    gt_traj_copy = np.array(tuples)

    original_list = np.array(predicted_trajs)
    predicted_trajs = original_list.reshape(num_of_trajs, predicted_trajs.shape[2], 2)

    predicted_trajs[:, :, 0] = predicted_trajs[:, :, 0] * 50 + 960
    predicted_trajs[:, :, 1] = predicted_trajs[:, :, 1] * 25 + 40
    gt_traj_copy[:, :, 0] = gt_traj_copy[:, :, 0] * 50 + 960
    gt_traj_copy[:, :, 1] = gt_traj_copy[:, :, 1] * 25 + 40


    interpolation = predicted_trajs - gt_traj_copy

    interpolation = torch.from_numpy(interpolation)


    loss_intensity = interpolation[:, :, 0]
    loss_wind = interpolation[:, :, 1]

    abs_inten = torch.abs(loss_intensity)
    abs_wind = torch.abs(loss_wind)


    sum_tensor_intensity = torch.sum(abs_inten, dim=-1)
    sum_tensor_wind = torch.sum(abs_wind, dim=-1)

    min_value_intensity, min_index_intensity = torch.min(sum_tensor_intensity, dim = 0)
    min_value_wind, min_index_wind = torch.min(sum_tensor_wind, dim=0)


    return min_value_intensity, min_value_wind, min_index_intensity, min_index_wind, \
           loss_intensity[min_index_intensity.item(),:], loss_wind[min_index_wind.item(),:],\
           predicted_trajs, gt_traj_copy

def compute_ade_x_y_traj_each_time(predicted_trajs, gt_traj):
    predicted_trajs = predicted_trajs[:, :, :, 0:2]
    gt_traj = gt_traj[:, 0:2]
    num_of_trajs = predicted_trajs.shape[1]
    tuples = [gt_traj] * num_of_trajs
    gt_traj_copy = np.array(tuples) #<class 'tuple'>: (20, 4, 2)

    original_list = np.array(predicted_trajs)
    predicted_trajs = original_list.reshape(num_of_trajs, predicted_trajs.shape[2], 2)

    predicted_trajs[:, :, 0] = predicted_trajs[:, :, 0] / 10 * 500 + 1800
    predicted_trajs[:, :, 1] = predicted_trajs[:, :, 1] / 6 * 300
    gt_traj_copy[:, :, 0] = gt_traj_copy[:, :, 0] / 10 * 500 + 1800
    gt_traj_copy[:, :, 1] = gt_traj_copy[:, :, 1] / 6 * 300

    interpolation = predicted_trajs - gt_traj_copy
    interpolation[:, :, 0] = (interpolation[:, :, 0] / 10) * 111
    interpolation[:, :, 1] = (interpolation[:, :, 1] / 10) * 111 * np.cos(gt_traj_copy[:, :, 1] / 10 * np.pi / 180)
    #
    interpolation = torch.from_numpy(interpolation)

    interpolation = interpolation ** 2

    loss = torch.sqrt(interpolation[:,:,0]+interpolation[:,:,1])
    min_value_of_4_time = torch.tensor([0.0, 0.0, 0.0, 0.0])
    min_index = torch.tensor([0, 0, 0, 0])
    for t in range(loss.size(1)):
        min_value_of_4_time[t], min_index[t] = torch.min(loss[:, t], dim=0)

    sum_min_value = torch.sum(min_value_of_4_time, dim=-1)

    return sum_min_value, min_index, min_value_of_4_time, predicted_trajs, gt_traj_copy

# <class 'tuple'>: (1, 6, 4, 4)
def compute_ade_x_y_intensity_each_time(predicted_trajs, gt_traj):
    predicted_trajs = predicted_trajs[:,:,:,2:4]
    gt_traj = gt_traj[:, 2:4]

    num_of_trajs = predicted_trajs.shape[1]
    tuples = [gt_traj] * num_of_trajs
    gt_traj_copy = np.array(tuples)

    original_list = np.array(predicted_trajs)
    predicted_trajs = original_list.reshape(num_of_trajs, predicted_trajs.shape[2], 2)

    predicted_trajs[:, :, 0] = predicted_trajs[:, :, 0] * 50 + 960
    predicted_trajs[:, :, 1] = predicted_trajs[:, :, 1] * 25 + 40
    gt_traj_copy[:, :, 0] = gt_traj_copy[:, :, 0] * 50 + 960
    gt_traj_copy[:, :, 1] = gt_traj_copy[:, :, 1] * 25 + 40


    interpolation = predicted_trajs - gt_traj_copy

    interpolation = torch.from_numpy(interpolation)


    loss_intensity = interpolation[:, :, 0] #torch.
    loss_wind = interpolation[:, :, 1]

    abs_inten = torch.abs(loss_intensity)
    abs_wind = torch.abs(loss_wind)

    min_value_intensity = torch.tensor([0.0, 0.0, 0.0, 0.0])
    min_value_wind = torch.tensor([0.0, 0.0, 0.0, 0.0])
    min_index_intensity = torch.tensor([0.0, 0.0, 0.0, 0.0])
    min_index_wind = torch.tensor([0.0, 0.0, 0.0, 0.0])

    for t in range(abs_inten.size(1)):
        min_value_intensity[t], min_index_intensity[t] = torch.min(abs_inten[:, t], dim=0)

    for t in range(abs_wind.size(1)):
        min_value_wind[t], min_index_wind[t] = torch.min(abs_wind[:, t], dim=0)

    sum_min_value_intensity = torch.sum(min_value_intensity, dim=-1)
    sum_min_value_wind = torch.sum(min_value_wind, dim=-1)

    return sum_min_value_intensity, sum_min_value_wind, min_index_intensity, min_index_wind, \
           min_value_intensity, min_value_wind,\
           predicted_trajs, gt_traj_copy

def compute_ade_x_y_traj_aver(predicted_trajs, gt_traj):
    predicted_trajs = predicted_trajs[:, :, :, 0:2]
    gt_traj = gt_traj[:, 0:2]
    num_of_trajs = predicted_trajs.shape[1]
    tuples = [gt_traj] * num_of_trajs
    gt_traj_copy = np.array(tuples)

    original_list = np.array(predicted_trajs)
    predicted_trajs = original_list.reshape(num_of_trajs, predicted_trajs.shape[2], 2)

    predicted_trajs[:, :, 0] = predicted_trajs[:, :, 0] / 10 * 500 + 1800
    predicted_trajs[:, :, 1] = predicted_trajs[:, :, 1] / 6 * 300

    gt_traj_copy[:, :, 0] = gt_traj_copy[:, :, 0] / 10 * 500 + 1800
    gt_traj_copy[:, :, 1] = gt_traj_copy[:, :, 1] / 6 * 300

    interpolation = predicted_trajs - gt_traj_copy

    interpolation[:, :, 0] = (interpolation[:, :, 0] / 10) * 111
    interpolation[:, :, 1] = (interpolation[:, :, 1] / 10) * 111 * np.cos(gt_traj_copy[:, :, 1] / 10 * np.pi / 180)

    interpolation = torch.from_numpy(interpolation)

    interpolation = interpolation ** 2

    loss = torch.sqrt(interpolation[:,:,0]+interpolation[:,:,1])

    min_value_of_4_time = torch.mean(loss,dim=0)
    min_index = torch.tensor([0, 0, 0, 0])

    sum_min_value = torch.sum(min_value_of_4_time, dim=-1)

    return sum_min_value, min_index, min_value_of_4_time, predicted_trajs, gt_traj_copy

def compute_fde(predicted_trajs, gt_traj):
    final_error = np.linalg.norm(predicted_trajs[:, :, -1] - gt_traj[-1], axis=-1)
    return final_error.flatten()


def compute_kde_nll(predicted_trajs, gt_traj):
    kde_ll = 0.
    log_pdf_lower_bound = -20
    num_timesteps = gt_traj.shape[0]
    num_batches = predicted_trajs.shape[0]

    for batch_num in range(num_batches):
        for timestep in range(num_timesteps):
            try:
                kde = gaussian_kde(predicted_trajs[batch_num, :, timestep].T)
                pdf = np.clip(kde.logpdf(gt_traj[timestep].T), a_min=log_pdf_lower_bound, a_max=None)[0]
                kde_ll += pdf / (num_timesteps * num_batches)
            except np.linalg.LinAlgError:
                kde_ll = np.nan

    return -kde_ll


def compute_obs_violations(predicted_trajs, map):
    obs_map = map.data

    interp_obs_map = RectBivariateSpline(range(obs_map.shape[1]),
                                         range(obs_map.shape[0]),
                                         binary_dilation(obs_map.T, iterations=4),
                                         kx=1, ky=1)

    old_shape = predicted_trajs.shape
    pred_trajs_map = map.to_map_points(predicted_trajs.reshape((-1, 2)))

    traj_obs_values = interp_obs_map(pred_trajs_map[:, 0], pred_trajs_map[:, 1], grid=False)
    traj_obs_values = traj_obs_values.reshape((old_shape[0], old_shape[1]))
    num_viol_trajs = np.sum(traj_obs_values.max(axis=1) > 0, dtype=float)

    return num_viol_trajs

def compute_batch_statistics(prediction_output_dict,
                             dt,
                             max_hl,
                             ph,
                             node_type_enum,
                             kde=True,
                             obs=False,
                             map=None,
                             prune_ph_to_future=False,
                             best_of=False): #True

    (prediction_dict,
     _,
     futures_dict) = prediction_output_to_trajectories(prediction_output_dict,
                                                       dt,
                                                       max_hl,
                                                       ph,
                                                       prune_ph_to_future=prune_ph_to_future)

    batch_error_dict = dict()
    for node_type in node_type_enum:
        batch_error_dict[node_type] = {'ade': list(), 'fde': list(),
                                       'distance': list(),
                                       'inten_di': list(), 'wind_di': list(),
                                       'real_dev': list(),
                                       'real_dev_intensity': list(),'real_dev_wind': list(),
                                       'predicted_trajs': list(),
                                       'predicted_inten_wind': list(),
                                       'gt_trajs': list(),
                                       'gt_inten_wind': list(),
                                       'kde': list(), 'obs_viols': list()}

    for t in prediction_dict.keys(): #[7,8,9]
        for node in prediction_dict[t].keys(): #t=7/8
            min_of_20_value, min_index, real_dev_distance, \
            predicted_trajs, gt_traj_copy = compute_ade_x_y_traj_each_time(prediction_dict[t][node], futures_dict[t][node])

            min_of_20_value_intensity, min_of_20_value_wind,\
            min_index_intensity, min_index_wind, \
            real_dev_distance_intensity, real_dev_distance_wind,\
            predicted_inten_wind, gt_inten_wind_copy = compute_ade_x_y_intensity_each_time(
                prediction_dict[t][node], futures_dict[t][node])

            gt_trajs = gt_traj_copy[0]
            gt_inten_wind = gt_inten_wind_copy[0] #（4，2）
            ade_errors = compute_ade(prediction_dict[t][node], futures_dict[t][node])
            fde_errors = compute_fde(prediction_dict[t][node], futures_dict[t][node])
            if kde:
                kde_ll = compute_kde_nll(prediction_dict[t][node], futures_dict[t][node])
            else:
                kde_ll = 0
            if obs:
                obs_viols = compute_obs_violations(prediction_dict[t][node], map)
            else:
                obs_viols = 0
            if best_of:
                ade_errors = np.min(ade_errors, keepdims=True)
                fde_errors = np.min(fde_errors, keepdims=True)
                kde_ll = np.min(kde_ll)
            batch_error_dict[node.type]['ade'].extend(list(ade_errors))
            batch_error_dict[node.type]['fde'].extend(list(fde_errors))

            batch_error_dict[node.type]['distance'].extend([min_of_20_value])

            batch_error_dict[node.type]['inten_di'].extend([min_of_20_value_intensity])
            batch_error_dict[node.type]['wind_di'].extend([min_of_20_value_wind])

            real_dev_distance_intensity = torch.abs(real_dev_distance_intensity)
            real_dev_distance_wind = torch.abs(real_dev_distance_wind)

            batch_error_dict[node.type]['real_dev'].append(real_dev_distance.tolist())

            batch_error_dict[node.type]['real_dev_intensity'].append(real_dev_distance_intensity.tolist())
            batch_error_dict[node.type]['real_dev_wind'].append(real_dev_distance_wind.tolist())

            batch_error_dict[node.type]['predicted_trajs'].append(list(predicted_trajs))

            batch_error_dict[node.type]['predicted_inten_wind'].append(list(predicted_inten_wind))

            batch_error_dict[node.type]['gt_trajs'].append(list(gt_trajs))
            batch_error_dict[node.type]['gt_inten_wind'].append(list(gt_inten_wind))
            batch_error_dict[node.type]['kde'].extend([kde_ll])
            batch_error_dict[node.type]['obs_viols'].extend([obs_viols])

    return batch_error_dict

def print_batch_errors(batch_errors_list, namespace, curr_iter):
    for node_type in batch_errors_list[0].keys():
        for metric in batch_errors_list[0][node_type].keys():
            metric_batch_error = []
            for batch_errors in batch_errors_list:
                metric_batch_error.extend(batch_errors[node_type][metric])

            if len(metric_batch_error) > 0:
                print(f"{curr_iter}: {node_type.name}/{namespace}/{metric}_mean", np.mean(metric_batch_error))
                print(f"{curr_iter}: {node_type.name}/{namespace}/{metric}_median", np.median(metric_batch_error))

def batch_pcmd(prediction_output_dict,
               dt,
               max_hl,
               ph,
               node_type_enum,
               kde=True,
               obs=False,
               map=None,
               prune_ph_to_future=False,
               best_of=False):

    (prediction_dict,
     _,
     futures_dict) = prediction_output_to_trajectories(prediction_output_dict,
                                                       dt,
                                                       max_hl,
                                                       ph,
                                                       prune_ph_to_future=prune_ph_to_future)

    batch_error_dict = dict()
    for node_type in node_type_enum:
        batch_error_dict[node_type] =  {'ade': list(), 'fde': list(), 'kde': list(), 'obs_viols': list()}

    for t in prediction_dict.keys():
        for node in prediction_dict[t].keys():
            ade_errors = compute_ade(prediction_dict[t][node], futures_dict[t][node])
            fde_errors = compute_fde(prediction_dict[t][node], futures_dict[t][node])
            if kde:
                kde_ll = compute_kde_nll(prediction_dict[t][node], futures_dict[t][node])
            else:
                kde_ll = 0
            if obs:
                obs_viols = compute_obs_violations(prediction_dict[t][node], map)
            else:
                obs_viols = 0
            if best_of:
                ade_errors = np.min(ade_errors, keepdims=True)
                fde_errors = np.min(fde_errors, keepdims=True)
                kde_ll = np.min(kde_ll)
            batch_error_dict[node.type]['ade'].append(np.array(ade_errors))
            batch_error_dict[node.type]['fde'].append(np.array(fde_errors))

    return batch_error_dict
