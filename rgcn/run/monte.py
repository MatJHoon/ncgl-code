import time
import pickle
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, r2_score
import pandas as pd
import numpy as np

import torch

from run.utils import normalize_score, min_max_scaler
from run.dataloader import set_data
from model.gcnnet import GCNNet

def forward_and_save(model: GCNNet, mode: str, maximum: list[float],
                     minimum: list[float], mean: list[float],
                     stdev: list[float], config: dict,
                     device: torch.device, optim_idx: list[int],
                     csv: pd.DataFrame, logfile, nextgen: bool=False) -> tuple[pd.DataFrame,
                                                          list[float],
                                                          list[list[float],
                                                               list[float]],
                                                          list[str]]:
    if mode != 'unc':
        logfile.write(f'Monte Carlo Dropout for {mode} set\n')
    iteration = config['val_iter'] if mode != 'infer' else config['infer_iter']
    if mode == 'unc':
        iteration = 3
    direction = config['optim_dir']
    dir_data = f'./active_learning/cycle_{config["cycle"]}/data'
    if nextgen:
        dir_data = f'./active_learning/cycle_{config["cycle"]}/temp'
    load_dict = set_data(dir_data, config['batch_size'], False,
                         True if mode in ['infer', 'unc'] else False)
    loader = load_dict[mode] if mode != 'unc' else load_dict['infer']

    pro_list = config['target_prop']
    num_prop = len(pro_list)
    total_pred_list = []
    mc_result_list = [[[], []] for _ in range(num_prop + 1)]

    for mc_cycle in range(iteration):
        if mode != 'unc':
            logfile.write(f'MC cycle {mc_cycle+1}/{iteration} | ')
            logfile.flush()
        init_t = time.time()
        y_list = [[] for _ in range(num_prop + 1)]
        pred_y_list = [[] for _ in range(num_prop + 1)]

        for _, data in enumerate(loader):
            data.to(device)
            with torch.no_grad():
                y_pred = model(data.x, data.edge_index,
                               data.edge_feat, data.batch)
            if mode not in ['infer', 'unc']:
                data.y = data.y.view(-1, num_prop)
                data.y = data.y.cpu()
            y_pred = y_pred.cpu()
            for i in range((y_pred.size()[0])):
                for j in range((y_pred.size()[1])):
                    if mode not in ['infer', 'unc']:
                        y_list[j].append(float(data.y[i][j]))
                    pred_y_list[j].append(float(y_pred[i][j]))

        for i in range(len(pred_y_list)):
            for j in range(len(pred_y_list[i])):
                pred_y_list[i][j] = \
                    min_max_scaler(pred_y_list[i][j], minimum[i], maximum[i])
                if mode == 'train':
                    y_list[i][j] = \
                        min_max_scaler(y_list[i][j], minimum[i], maximum[i])

        for i in range(len(pred_y_list[0])):
            optim = []
            for idx in optim_idx:
                optim.append(pred_y_list[idx][i])
            pred_y_list[-1].append(normalize_score(optim, mean,
                                                   stdev, direction))
            if mode not in ['infer', 'unc']:
                optim = []
                for idx in optim_idx:
                    optim.append(y_list[idx][i])
                y_list[-1].append(normalize_score(optim, mean,
                                                  stdev, direction))

        total_pred_list.append(pred_y_list)
        if mode != 'unc':
            logfile.write(f'Elapsed time: {time.time()-init_t :.3f} s\n')
    if mode != 'unc':
        logfile.write('Saving results of MC dropout...\n\n')

    for i in range(len(pred_y_list[0])):
        for j in range(len(pred_y_list)):
            ele_list = []
            for k in range(len(total_pred_list)):
                ele_list.append(total_pred_list[k][j][i])
            mc_result_list[j][0].append(np.mean(ele_list))
            mc_result_list[j][1].append(np.std(ele_list))

    pro_list.append('Score')

    if mode not in ['infer', 'unc']:
        csv['Score'] = y_list[-1]
    if mode != 'unc':
        res_dict = {'MAE': {}, 'R2': {}}
        for i, prop in enumerate(pro_list):
            csv[f'Pred {prop}'] = mc_result_list[i][0]
            csv[f'{prop} uncertainty'] = mc_result_list[i][1]
            if mode not in ['infer', 'unc']:
                mae = mean_absolute_error(y_list[i], mc_result_list[i][0])
                r2 = r2_score(y_list[i], mc_result_list[i][0])
                logfile.write(f'Property: {prop}\n')
                logfile.write(f'MAE: {mae}\n')
                logfile.write(f'R2: {r2}\n\n')
                res_dict['MAE'][prop] = mae
                res_dict['R2'][prop] = r2

        dir_data = f'./active_learning/cycle_{config["cycle"]}'
        if mode not in ['infer', 'unc']:
            with open(f'{dir_data}/others/{mode}_mc_result.pkl', 'wb') as f:
                pickle.dump(res_dict, f)

    return csv, y_list, mc_result_list, pro_list

def save_plot(mode: str, y_list: list[float],
              mc_result_list: list[list[float], list[float]],
              pro_list: list[str], dir_data: str):
    if mode != 'infer':
        for i, prop in enumerate(pro_list):
            fig = plt.figure()
            ax = fig.add_subplot(111)
            plt.scatter(y_list[i], mc_result_list[i][0],
                        marker='o',
                        c=mc_result_list[i][1],
                        s=25,
                        cmap='Oranges'
                        )
            plt.colorbar(label='Uncertainty')
            plt.xlabel(f'Reference {prop}')
            plt.ylabel(f'Predicted {prop}')
            maxi = max(max(y_list[i]), max(mc_result_list[i][0]))
            mini = min(min(y_list[i]), min(mc_result_list[i][0]))
            ran = maxi - mini
            plt.xlim(mini - ran/10, maxi + ran/10)
            plt.ylim(mini - ran/10, maxi + ran/10)
            ax.set_aspect('equal')
            x1 = [mini-ran/10, maxi+ran/10]
            plt.plot(x1, x1, 'k--')
            name = prop.replace(' ', '_')
            filename = f'{dir_data}/result/plot/{mode}_{name}.png'
            plt.savefig(filename)

    else:
        for i, prop in enumerate(pro_list):
            fig = plt.figure()
            ax = fig.add_subplot(111)
            plt.scatter(mc_result_list[i][0], mc_result_list[i][1],
                        marker='o',
                        c=mc_result_list[i][1],
                        s=25,
                        cmap='Oranges'
                        )
            plt.colorbar(label='Uncertainty')
            plt.xlabel(f'Pred {prop}')
            name = prop.replace(' ', '_')
            filename = f'{dir_data}/result/plot/{mode}_{name}.png'
            plt.savefig(filename)

