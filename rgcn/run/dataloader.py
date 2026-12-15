import os
import numpy as np

import torch
from torch_geometric.loader import DataLoader

def sorting(lis: list[str], str_type: list[str]) -> dict:
    dict_list = {}
    for string in str_type:
        flag = False
        temp = []
        number = []
        for name in lis:
            if string in name:
                temp.append(name)
                if '_' in name:
                    num = int((name.split('_')[1]).split('.')[0])
                    number.append(num)
                    flag = True
        if flag:
            if len(temp) != len(number):
                raise Exception(f'{string} set contain both {string}.pt'
                                f' and {string}_num.pt')

            indices = np.argsort(number)
            temp = [temp[i] for i in indices]

        dict_list[string] = temp

    return dict_list

def set_data(dir_data: str, batch_size: int, shuffle_train: bool,
             load_infer: bool = True) -> dict:

    load_list = ['train', 'valid', 'test', 'infer'] if load_infer \
        else ['train', 'valid', 'test']
    file_list = os.listdir(dir_data)

    file_list = [file for file in file_list if '.pt' in file]

    file_list = sorting(file_list, load_list)

    data_list = {}

    for (k, v) in file_list.items():
        if not v:
            continue
        dataset = []
        for file in v:
            data = torch.load(f'{dir_data}/{file}', weights_only=False)
            dataset.extend(data)
        dataset = DataLoader(dataset, batch_size=batch_size,
                             shuffle=shuffle_train if k == 'train' else False)
        data_list[k] = dataset

    return data_list
