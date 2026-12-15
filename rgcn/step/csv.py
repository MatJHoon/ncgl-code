import pickle
import os
import matplotlib.pyplot as plt

from rdkit import Chem
import pandas as pd
import numpy as np
from shutil import copyfile

from run.dataloader import sorting
from step.utils import gen_sub
from step.generate import check_sub

def convert_dict(key, value):
    dict_ = {}
    for i, k in enumerate(key):
        dict_.update({k: value[i]})

    return dict_

def make_query_binned(sdf: pd.DataFrame, config: dict, logfile) -> pd.DataFrame:
    if len(config.get('exc_prop', {})) > 0:
        sdf = exclude_key(sdf, config['exc_prop'], logfile)
        sdf = sdf.reset_index(drop=True)

    qb = config.get('query_ea_bins')
    if not (qb and qb.get('enable')):
        return make_query(sdf, config, logfile)

    edges = qb['edges']
    parts = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if i == len(edges) - 2:
            bin_mask = (sdf['Pred EA'] >= lo) & (sdf['Pred EA'] <= hi)
        else:
            bin_mask = (sdf['Pred EA'] >= lo) & (sdf['Pred EA'] < hi)
        bin_df = sdf[bin_mask].sort_values(by='Pred Score', ascending=False)
        bin_df = bin_df.reset_index(drop=True)
        logfile.write(f'\nEA bin [{lo}, {hi}): {len(bin_df)} survivors\n')
        if len(bin_df) == 0:
            logfile.write('  empty bin, skipping.\n')
            continue
        bin_cfg = dict(config)
        nq = qb['n_query_per_bin']
        bin_cfg['n_query'] = nq[i] if isinstance(nq, (list, tuple)) else nq
        bin_cfg['top_score'] = max(1, int(qb['top_score_frac'] * len(bin_df)))
        logfile.write(f"  n_query={bin_cfg['n_query']}  "
                      f"top_score(rank)={bin_cfg['top_score']}\n")
        qdf_bin = make_query(bin_df, bin_cfg, logfile, tag=f'_ea{lo}_{hi}')
        parts.append(qdf_bin)

    qdf = pd.concat(parts, ignore_index=True)
    logfile.write(f'\nTotal binned query set: {len(qdf)} molecules\n')
    return qdf

def make_query(sdf: pd.DataFrame, config: dict, logfile, tag='') -> pd.DataFrame:
    if config['q_weight'] < 0:
        q_score = sdf['Score uncertainty']
        sdf['Query score'] = q_score
        qdf = sdf.sort_values(by='Query score', ascending=False)
        qdf = qdf[:config['n_query']]
        qdf_1 = qdf[qdf.index > config['top_score']]
        number = len(qdf_1)

        if number >= int(config['n_query']/3):
            q_w = 0
            while True:
                logfile.write(f'Trying q_weight = {q_w}')
                q_score = sdf['Pred Score'] + sdf['Score uncertainty']*q_w
                sdf['Query score'] = q_score
                qdf = sdf.sort_values(by='Query score', ascending=False)
                qdf = qdf[:config['n_query']]
                qdf_1 = qdf[qdf.index > config['top_score']]
                number = len(qdf_1)
                if number >= int(config['n_query']/3):
                    logfile.write(': Success!\n')
                    break
                else:
                    q_w += 0.5
                    logfile.write(': Failed\n')
            if q_w == 0:
                logfile.write('q_weight equals zero.\n')
                logfile.write('This might due to low mae of trained model\n')
                logfile.write('You may try config["q_weight"] > 0\n')
        else:
            logfile.write('Inference set can not achieve condition '
                          'even if q_weight = inf\n')
            logfile.write('Setting query set with q_weight = inf\n')
            logfile.write('If you want query set with q_weight = 0, '
                          'set config["q_weight"] = 0.\n')

        no_q_sdf = sdf.drop(qdf.index)
        no_q_sdf_1 = no_q_sdf[no_q_sdf.index > config['top_score']]
        no_q_sdf_2 = no_q_sdf.drop(no_q_sdf_1.index)
        qdf_2 = qdf.drop(qdf_1.index)

        color_list = ['gray', 'r', 'g', 'b']
        alpha_list = [0.5, 0.5, 0.5, 0.5]
        label_list = ['Total', 'High score', 'Query 1', 'Query 2']
        plt.figure()
        for idx, xy in enumerate([no_q_sdf_1, no_q_sdf_2, qdf_1, qdf_2]):
            x = list(xy['Pred Score'])
            y = list(xy['Score uncertainty'])
            plt.scatter(x, y, s=25, c=color_list[idx], alpha=alpha_list[idx],
                        label=label_list[idx])
        plt.legend()
        plt.xlabel('Score')
        plt.ylabel('Uncertainty')
        name = f'./active_learning/cycle_{config["cycle"]}' + \
               f'/result/plot/query{tag}.png'
        plt.savefig(name)

    else:
        logfile.write(f'Generating query set with q_weight = '
                      f'{config["q_weight"]}\n')
        q_score = sdf['Pred Score'] + \
            sdf['Score uncertainty']*config['q_weight']
        sdf['Query score'] = q_score
        qdf = sdf.sort_values(by='Query score', ascending=False)
        qdf = qdf[:config['n_query']]
        logfile.write('Done!\n')

        no_q_sdf = sdf.drop(qdf.index)

        color_list = ['gray', 'b']
        alpha_list = [0.5, 0.5]
        label_list = ['Total', 'Query']
        plt.figure()
        for idx, xy in enumerate([no_q_sdf, qdf]):
            x = list(xy['Pred Score'])
            y = list(xy['Score uncertainty'])
            plt.scatter(x, y, s=25, c=color_list[idx], alpha=alpha_list[idx],
                        label=label_list[idx])
        plt.legend()
        plt.xlabel('Score')
        plt.ylabel('Uncertainty')
        name = f'./active_learning/cycle_{config["cycle"]}' + \
               f'/result/plot/query{tag}.png'
        plt.savefig(name)

    return qdf

def _resolve_prop(full: pd.DataFrame, k: str):
    col = full.columns
    key = 'Pred ' + k
    if key in col:
        return full[key]
    for op in ['+', '-', '*', '/']:
        props = k.split(op)
        if len(props) == 2:
            key1 = 'Pred ' + props[0]
            key2 = 'Pred ' + props[1]
            if key1 in col and key2 in col:
                if op == '+':
                    return full[key1] + full[key2]
                elif op == '-':
                    return full[key1] - full[key2]
                elif op == '*':
                    return full[key1] * full[key2]
                else:
                    return full[key1] / full[key2]
            else:
                raise Exception(f'Key {key1} or {key2} is not'
                                f' appropriate property. Or you'
                                f' might use multiple operations'
                                f' which is not implemented yet.'
                                f' Please add calculation result'
                                f' manually.')
        elif len(props) > 2:
            raise Exception('Calculation over two terms'
                            ' are not implemented yet.'
                            ' Please add calculation result manually.')
    raise Exception('Wrong key.')

def exclude_key(full: pd.DataFrame, exc: dict, logfile) -> pd.DataFrame:
    for k, v in exc.items():
        constraints = v if isinstance(v, list) else [v]
        for c in constraints:
            prop = _resolve_prop(full, k)
            if c['over']:
                logfile.write(f'Excluding molecules with {k} > {c["value"]}\n')
                full = full[prop < c['value']]
            else:
                logfile.write(f'Excluding molecules with {k} < {c["value"]}\n')
                full = full[prop > c['value']]

    return full

def make_g_gen(gen: pd.DataFrame, config: dict, mae: float,
               high_score: pd.DataFrame, logfile) -> pd.DataFrame:
    if config['g_weight'] < 0:
        for idx, row in gen.iterrows():
            if idx <= config['n_gen'][0]:
                max_score = row['Pred Score']

            elif row['Pred Score'] < max_score - 1*mae:
                break
        logfile.write(f'Minimum score of high score set: {max_score}\n')
        logfile.write(f'Minimum score of g_gen set: {max_score - 1*mae}\n')
        logfile.write(f'Maximum rank: {idx}\n')

        if idx == len(gen) - 1:
            logfile.write('All candidate molecules are in error range!\n')
            logfile.write('This may due to low performance of the AI model.\n')

        g_gen = gen[len(high_score):].copy()
        g_w = 0

        g_score = - g_gen['similarity']
        g_gen['G score'] = g_score
        gdf = g_gen.sort_values(by='G score', ascending=False)
        gdf = gdf[:config['n_gen'][1]]
        number = max(gdf.index)

        if number >= idx:
            while True:
                logfile.write(f'Trying g_weight = {g_w}')

                g_score = g_gen['Pred Score'] - g_gen['similarity']*g_w
                g_gen['G score'] = g_score
                gdf = g_gen.sort_values(by='G score', ascending=False)
                gdf = gdf[:config['n_gen'][1]]
                number = max(gdf.index)

                if number >= idx:
                    logfile.write(': Success!\n')
                    break
                else:
                    g_w += 0.2
                    logfile.write(': Failed\n')
            if g_w == 0:
                logfile.write('g_weight equals zero.\n')
                logfile.write('This might due to low mae of trained model\n')
                logfile.write('You may try config["g_weight"] > 0\n')
        else:
            logfile.write('Inference set can not achieve condition'
                          'even if g_weight = inf\n')
            logfile.write('Setting diversity based generation set'
                          'with g_weight = inf\n')

    else:
        logfile.write(f'Generating diversity based generation set'
                      f' with g_weight = {config["g_weight"]}\n')
        g_gen = gen[len(high_score):].copy()
        g_score = g_gen['Pred Score'] - g_gen['similarity']*config['g_weight']
        g_gen['G score'] = g_score
        gdf = g_gen.sort_values(by='G score', ascending=False)
        gdf = gdf[:config['n_gen'][1]]
        logfile.write('Done!\n')

    no_gdf = gen.drop(gdf.index)
    no_gdf = gen.drop(0)

    color_list = ['gray', 'b', 'r']
    alpha_list = [0.5, 0.5, 0.5]
    label_list = ['Total', 'High G-score', 'High S-score']
    high_score = gen[1:len(high_score)].copy()
    plt.figure()
    for idx, xy in enumerate([no_gdf, gdf, high_score]):
        x = list(xy['Pred Score'])
        y = list(xy['similarity'])
        plt.scatter(x, y, s=25, c=color_list[idx], alpha=alpha_list[idx],
                    label=label_list[idx])
    plt.legend()
    plt.xlabel('Score')
    plt.ylabel('Average similarity')
    name = f'./active_learning/cycle_{config["cycle"]}' + \
           '/result/plot/g_score.png'
    plt.savefig(name)

    return gdf

def make_sub_gen(config: dict, random: pd.DataFrame, gdf: pd.DataFrame,
                 high_score: pd.DataFrame, logfile) -> pd.DataFrame:
    n_sub = config['n_gen'][2]
    sub_gen = random.drop(random.index)
    row_set = []
    num = 0
    for i, row in high_score.iterrows():
        smiles = row['smiles']
        mol = Chem.MolFromSmiles(smiles)
        if check_sub(mol, gen_sub, True):
            num += 1
    if gdf is not None:
        for i, row in gdf.iterrows():
            smiles = row['smiles']
            mol = Chem.MolFromSmiles(smiles)
            if check_sub(mol, gen_sub, True):
                num += 1
    logfile.write(f'{num} molecules with substructures are already sampled in'
                  f' high performance / diversity based set.\n')
    if num > n_sub:
        logfile.write(f'This exceeds your setting: {n_sub}\n')
        logfile.write('No additional generation at this point\n')
    else:
        for i, row in random.iterrows():
            smiles = row['smiles']
            mol = Chem.MolFromSmiles(smiles)
            if check_sub(mol, gen_sub, True):
                sub_gen.loc[len(sub_gen.index)] = row
                row_set.append(row.name)
            if len(sub_gen) >= n_sub - num:
                break
        if i == len(random)-1:
            logfile.write('Number of molecules with substructures are'
                          ' less than your setting.\n')
            logfile.write('Setting higher config["gen_ratio"]'
                          ' might be helpful.\n')
    sub_gen.index = row_set

    return sub_gen

def make_next_infer_csv(active_cycle: int, logfile):
    dir_data = f'./active_learning/cycle_{active_cycle}'
    next_data = f'./active_learning/cycle_{active_cycle+1}'
    gen_smiles = []
    gen_origin = []
    dir_list = os.listdir(f'{dir_data}/others/')
    dir_list = [file for file in dir_list if 'smiles' in file]
    dir_list = sorting(dir_list, ['smiles'])['smiles']
    for file in dir_list:
        with open(file=f'{dir_data}/others/{file}', mode='rb') as f:
            smiles = pickle.load(f)
        gen_smiles.extend(smiles)

    dir_list = os.listdir(f'{dir_data}/others/')
    dir_list = [file for file in dir_list if 'origin' in file]
    dir_list = sorting(dir_list, ['origin'])['origin']
    for file in dir_list:
        with open(file=f'{dir_data}/others/{file}', mode='rb') as f:
            origin = pickle.load(f)
        gen_origin.extend(origin)

    full = pd.read_csv(f'./active_learning/cycle_{active_cycle}'
                       f'/data/infer.csv')
    dict_ = convert_dict(gen_smiles, gen_origin)
    kv_list = [[k, v] for (k, v) in dict_.items()]
    kv_list = np.transpose(kv_list)
    name = f'cycle_{active_cycle}'
    df_full = pd.DataFrame({'smiles': kv_list[0],
                            'cluster number': [name for _ in
                                               range(len(kv_list[0]))],
                            'center': kv_list[1]})
    logfile.write(f'Total {len(df_full)} molecules are unique.\n')
    full = pd.concat([full, df_full])

    next_check = os.listdir('./active_learning')
    if f'cycle_{active_cycle+1}' not in next_check:
        os.makedirs(f'{next_data}', exist_ok=True)
        os.makedirs(f'{next_data}/data', exist_ok=True)

    full.to_csv(f'{next_data}/data/infer.csv', index=False)
    copyfile(f'{dir_data}/data/valid.csv', f'{next_data}/data/valid.csv')

    return df_full

def make_next_train_csv(active_cycle: int, qdf: pd.DataFrame):
    dir_data = f'./active_learning/cycle_{active_cycle}'
    next_data = f'./active_learning/cycle_{active_cycle+1}'

    train = pd.read_csv(f'{dir_data}/data/train.csv')
    df = pd.DataFrame({'smiles': qdf['smiles'],
                       'Num': range(len(train) + 1,
                                    len(train) + len(qdf) + 1)})
    train = pd.concat([train, df])
    train.to_csv(f'{next_data}/data/train.csv', index=False)
