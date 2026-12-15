import os, torch, numpy as np, random
SEED = int(os.environ.get("TRIAL_SEED", "0"))
torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
torch.cuda.manual_seed_all(SEED)

import argparse
import pickle
import os
import numpy as np

import yaml
from yaml.loader import SafeLoader
import pandas as pd

import torch

_nthreads = os.environ.get('TORCH_THREADS')
if _nthreads:
    torch.set_num_threads(int(_nthreads))

from config.update import check_and_update
from run.train import train
from run.monte import forward_and_save, save_plot
from data.encode import get_feature_len

def main():

    with open('config.yaml') as f:
        config = yaml.load(f, Loader=SafeLoader)

    config = check_and_update(config, 'train')
    config = check_and_update(config, 'model')
    config = check_and_update(config, 'monte')
    config = check_and_update(config, 'infer')
    config = check_and_update(config, 'active')

    active_cycle = config['cycle']
    dir_data = f'./active_learning/cycle_{active_cycle}'

    parser = argparse.ArgumentParser(description="Training/Inference")
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--monte', action='store_true')
    parser.add_argument('--infer', action='store_true')
    parser.add_argument('--test', action='store_true')
    args = vars(parser.parse_args())

    dir_list = os.listdir(dir_data)

    if args['train']:

        if 'model' not in dir_list:
            os.makedirs(f'{dir_data}/model')
        else:
            dir_list2 = os.listdir(dir_data+'/model')
            for dir_ in dir_list2:
                if '.pt' in dir_:
                    raise Exception(f'Model already exist in {dir_data}.\n'
                                    f'You may not change active learning'
                                    f' cycle after step.\n Delete *.pt'
                                    f' files to re-train for this'
                                    f' cycle: {active_cycle}.')
        logfile = open(f'{dir_data}/log/train.log', 'w', buffering=1)

    else:
        if 'result' not in dir_list:
            os.makedirs(f'{dir_data}/result')
            os.makedirs(f'{dir_data}/result/plot')
            os.makedirs(f'{dir_data}/result/csv')
        if 'others' not in dir_list:
            os.makedirs(f'{dir_data}/others')

        dir_list2 = os.listdir(dir_data+'/result/csv')
        if args['monte']:
            if 'train_result.csv' in dir_list2:
                raise Exception(f'Result already exist in {dir_data}.\n'
                                f'You may not change active learning'
                                f' cycle after step.\n Delete *.csv files'
                                f'to re-run for this cycle: '
                                f'{active_cycle}.')
            logfile = open(f'{dir_data}/log/monte.log', 'w', buffering=1)

        elif args['test']:
            if 'test_result.csv' in dir_list2:
                raise Exception(f'Result already exist in {dir_data}.\n'
                                f'Delete test_result.csv to re-run for this'
                                f' cycle: {active_cycle}.')
            logfile = open(f'{dir_data}/log/test.log', 'w', buffering=1)

        elif args['infer']:
            if 'infer_result.csv' in dir_list2:
                raise Exception(f'Result already exist in {dir_data}.\n'
                                f'You may not change active learning'
                                f'cycle after step.\n Delete *.csv files'
                                f'to re-run for this cycle: '
                                f'{active_cycle}.')
            logfile = open(f'{dir_data}/log/infer.log', 'w', buffering=1)
        else:
            raise NotImplementedError

    with open(f'{dir_data}/data/encoder.pkl', 'rb') as f:
        encoder = pickle.load(f)

    feat_len = get_feature_len(encoder)
    out_dim = len(config['target_prop'])
    config.update({'in_dim': feat_len, 'out_dim': out_dim})

    config['pred_dim_com'].append(out_dim)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logfile.write(f'Running model by using device: {device}\n')

    full = pd.read_csv(f'{dir_data}/data/train.csv')
    score_ref = pd.read_csv(config['score_norm_ref'])
    maximum = []
    minimum = []
    mean = []
    stdev = []
    for prop in config['target_prop']:
        maximum.append(max(full[prop]))
        minimum.append(min(full[prop]))

    for prop in config['optim_prop']:
        mean.append(np.mean(score_ref[prop]))
        stdev.append(np.std(score_ref[prop]))

    optim_idx = [config['target_prop'].index(optim)
                 for optim in config['optim_prop']]

    if args['train']:
        train(config, maximum, minimum, mean, stdev, optim_idx, logfile)

    else:
        filelist = os.listdir(f'{dir_data}/model')
        epoch = []
        if config['unc']:
            for file in filelist:
                if 'unc' in file:
                    number = (file.split('_')[-1]).split('.')[0]
                    epoch.append(int(number))
            max_epoch = max(epoch)
            model_name = f'{dir_data}/model/unc_model_{max_epoch}.pt'
        else:
            for file in filelist:
                if '.pt' in file:
                    number = (file.split('_')[-1]).split('.')[0]
                    epoch.append(int(number))
            max_epoch = max(epoch)
            model_name = f'{dir_data}/model/model_{max_epoch}.pt'

        model = torch.load(model_name, weights_only=False)

        if args['monte']:
            valid = pd.read_csv(f'{dir_data}/data/valid.csv')
            f_train, t_y_list, t_mc_result_list, t_pro_list = \
                forward_and_save(model, 'train', maximum, minimum, mean, stdev,
                                 config, device, optim_idx, full, logfile)

            config['target_prop'] = config['target_prop'][:-1]

            f_valid, v_y_list, v_mc_result_list, v_pro_list = \
                forward_and_save(model, 'valid', maximum, minimum, mean, stdev,
                                 config, device, optim_idx, valid, logfile)

            f_train.to_csv(f'{dir_data}/result/csv/train_result.csv',
                           index=False)
            f_valid.to_csv(f'{dir_data}/result/csv/valid_result.csv',
                           index=False)

            logfile.write('Saving figures.\n')

            save_plot('train', t_y_list, t_mc_result_list,
                      t_pro_list, dir_data)
            save_plot('valid', v_y_list, v_mc_result_list,
                      v_pro_list, dir_data)

            logfile.write('Model terminated successfully.\n')

        elif args['test']:
            test = pd.read_csv(f'{dir_data}/data/test.csv')
            f_test, s_y_list, s_mc_result_list, s_pro_list = \
                forward_and_save(model, 'test', maximum, minimum, mean, stdev,
                                 config, device, optim_idx, test, logfile)
            f_test.to_csv(f'{dir_data}/result/csv/test_result.csv', index=False)

            logfile.write('Saving figures.\n')
            save_plot('test', s_y_list, s_mc_result_list, s_pro_list, dir_data)

            logfile.write('\n--- Model terminated successfully. ---\n')

        elif args['infer']:
            total = pd.read_csv(f'{dir_data}/data/infer.csv')
            f_total, t_y_list, t_mc_result_list, t_pro_list = \
                forward_and_save(model, 'infer', maximum, minimum, mean, stdev,
                                 config, device, optim_idx, total, logfile)
            f_total.to_csv(f'{dir_data}/result/csv/infer_result.csv',
                           index=False)

            logfile.write('Saving figures.\n')

            save_plot('infer', t_y_list, t_mc_result_list,
                      t_pro_list, dir_data)

            logfile.write('\n--- Model terminated successfully. ---\n')

        else:
            raise NotImplementedError

if __name__ == "__main__":
    main()

