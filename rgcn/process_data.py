import os
import math
import time
import pickle

import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import yaml
from yaml.loader import SafeLoader

import torch

from config.update import check_and_update
from data.encode import create_encoders, get_feature_len
from data.convert import row2data

def df_to_dataset(df: pd.DataFrame, train: bool, div: int, myrank: int,
                  target_prop: list[str], feat_len: int, encoder: dict,
                  logfile, i_start: int = 0, i_end: int = 0, length: int = 0):
    total_rows = list(df.iterrows())

    if myrank < 0:
        i_start = 0
        i_end = len(total_rows)
        length = i_end
        myrank = 0

    dataset = []
    t = time.time()
    for i in range(i_start, i_end):
        idx, row = total_rows[i]
        if myrank == 0:
            if i % int((length)/div) == 0:
                logfile.write(f'{math.ceil(i/(length)*100)}% done')
                if train:
                    logfile.write('.\n')
                else:
                    logfile.write(f' | Wall time: '
                                  f'{round(time.time() - t, 3)} s\n')

        data = row2data(row, target_prop, train, feat_len,
                        encoder)
        dataset.append(data)

    return dataset

def main():

    with open('config.yaml') as f:
        config = yaml.load(f, Loader=SafeLoader)

    config = check_and_update(config, 'active')
    config = check_and_update(config, 'infer')

    active_cycle = config["cycle"]

    dir_data = f'./active_learning/cycle_{active_cycle}'
    dir_list = os.listdir(dir_data)

    if 'log' not in dir_list:
        os.makedirs(f'{dir_data}/log', exist_ok=True)

    logfile = open(f'{dir_data}/log/data.log', 'w', buffering=1)

    dir_data = f'./active_learning/cycle_{active_cycle}/data'
    dir_list = os.listdir(dir_data)

    for dir_ in dir_list:
        if '.pt' in dir_:
            raise Exception(f'Data already converted in {dir_data}.\n'
                            f'You may not change active learning cycle'
                            f'after step.\n Delete *.pt files to re-convert'
                            f'for this cycle: {active_cycle}.')

    logfile.write('Loading data for RGCN\n')

    logfile.write('Reading csv files...\n')
    full = pd.read_csv(f'{dir_data}/train.csv')
    valid = pd.read_csv(f'{dir_data}/valid.csv')
    total = pd.read_csv(f'{dir_data}/infer.csv')
    test_path = f'{dir_data}/test.csv'
    test = pd.read_csv(test_path) if os.path.exists(test_path) else None

    scaler = MinMaxScaler()

    for ele in full.columns:
        if ele not in ['Num', 'smiles']:
            full[[ele]] = scaler.fit_transform(full[[ele]])

    data_list = os.listdir(f'{dir_data}/')

    if 'encoder.pkl' not in data_list:

        logfile.write('Initializing encoder...\n')

        frames = [full, valid, total] + ([test] if test is not None else [])
        encoder = create_encoders(logfile, pd.concat(frames, ignore_index=True))

        with open(f'{dir_data}/encoder.pkl', 'wb') as f:
            pickle.dump(dict(encoder), f)

    logfile.write('Loading encoder...\n')

    with open(f'{dir_data}/encoder.pkl', 'rb') as f:
        encoder = pickle.load(f)

    feat_len = get_feature_len(encoder)
    logfile.write(f'Node feature: {feat_len},'
                  f' Bond type: {len(encoder["bond_type_stereo"])}\n\n')

    target_prop = config['target_prop']
    logfile.write('Target properties:\n')
    for prop in target_prop:
        logfile.write(f'- {prop}\n')

    logfile.write('\nConverting training set to geometric data\n')
    div = min(20, len(full))
    dataset = df_to_dataset(full, True, div, -1, target_prop,
                            feat_len, encoder, logfile)
    torch.save(dataset, f'{dir_data}/train.pt')
    logfile.write(f'Training set size: {len(dataset)}\n')

    logfile.write('\nConverting validation set to geometric data\n')
    div = min(20, len(valid))
    dataset = df_to_dataset(valid, True, div, -1, target_prop,
                            feat_len, encoder, logfile)
    torch.save(dataset, f'{dir_data}/valid.pt')
    logfile.write(f'Validation set size: {len(dataset)}\n')

    if test is not None:
        logfile.write('\nConverting test set to geometric data\n')
        div = min(20, len(test))
        dataset = df_to_dataset(test, True, div, -1, target_prop,
                                feat_len, encoder, logfile)
        torch.save(dataset, f'{dir_data}/test.pt')
        logfile.write(f'Test set size: {len(dataset)}\n')

    logfile.write('\nConverting inference set to geometric data\n')

    is_mpi = config['MPI']
    if is_mpi:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        myrank = comm.Get_rank()
        world_size = comm.Get_size()
        length_data = len(total)
        part_size = length_data//world_size
        i_start = myrank*part_size
        i_end = i_start + part_size
        div = min(20, part_size)

        if myrank == 0:
            logfile.write(f'Using {world_size} processors for processing.\n')

        if (myrank == (world_size-1)):
            i_end = length_data
    else:
        i_start = 0
        i_end = len(total)
        part_size = len(total)
        myrank = 0
        div = min(20, i_end)
        if i_end > 100000:
            logfile.write('Size of inference set is huge.\n')
            logfile.write('It may takes long time for'
                          ' converting and loading.\n')
            logfile.write('If possible, it is recommended to use'
                          ' set `MPI: True` in config.yaml\n')

    dataset = df_to_dataset(total, False, div, myrank, target_prop, feat_len,
                            encoder, logfile, i_start, i_end, part_size)
    torch.save(dataset, f'{dir_data}/infer_{myrank}.pt')

    len_ = len(dataset)
    if is_mpi:
        len_ = comm.gather(len_, root=0)
    if myrank == 0:
        if is_mpi:
            len_ = sum(len_)
            assert len_ == len(total), 'Somethings wrong with MPI!'
        logfile.write(f'Inference set size: {len_}\n')

        logfile.write('\n--- Successfully save data. ---\n')
        logfile.close()

if __name__ == "__main__":
    main()

