import pickle
import math
import time
import os
import torch

from rdkit import Chem
from rdkit.Chem import DataStructs
import yaml
from yaml.loader import SafeLoader
import pandas as pd
import numpy as np

from config.update import check_and_update
from step.utils import fingerprint, similarity
from step.generate import generation
from step.csv import (make_query, make_query_binned, exclude_key, make_g_gen,
                      make_sub_gen, make_next_infer_csv,
                      make_next_train_csv)
from data.encode import update_encoder, get_feature_len
from run.monte import forward_and_save
from process_data import df_to_dataset

def flatten_list(ls: list[list]) -> list:
    flat_list = []
    for sublist in ls:
        for element in sublist:
            flat_list.append(element)
    return flat_list

def convert_finger(smi: str, config):
    mol = Chem.MolFromSmiles(smi)
    method = fingerprint[config['finger']]
    fp = method(mol, fpSize=config['bit'])

    return fp

def compare(fp1, fp2, config):
    metric = similarity[config['simil']]
    simil = DataStructs.FingerprintSimilarity(fp1, fp2, metric=metric)

    return simil

def build_final_seeds(sdf, config, mae, is_mpi, dir_data, logfile, tag=''):
    n_gen = int(len(sdf)*config['gen_ratio'])

    if sum(config['n_gen']) > n_gen:
        raise Exception('Number of generating molecules exceeds full'
                        ' generation pools. Use higher config["gen_ratio"].'
                        ' Or your config["exc_prop"] might be too tight.')
    logfile.write(f'Considering top {n_gen} molecules for generation set.\n')
    phase = 1
    logfile.write(f'\n{phase}) S-score based selection\n')
    phase += 1

    gen = sdf[:n_gen].copy()

    logfile.write(f'Finding top {config["n_gen"][0]} molecules.\n')
    high_score = sdf[:config['n_gen'][0]]
    logfile.write('Done!\n')
    gen_dict = {'high': high_score}

    random = gen.drop(high_score.index)
    n_rand = config['n_gen'][3]
    myrank = 0

    if config['n_gen'][1] > 0:
        logfile.write(f'\n{phase}) G-score based selection\n')
        phase += 1
        if is_mpi:
            from mpi4py import MPI

            comm = MPI.COMM_WORLD
            myrank = comm.Get_rank()
            world_size = comm.Get_size()
            length_data = len(gen)
            part_size = length_data//world_size
            i_start = myrank*part_size
            i_end = i_start + part_size

            if myrank == 0:
                length = part_size
                div = min(20, length)
                logfile.write(f'Using {world_size} processors for'
                              f' getting fingerprint.\n')

            if (myrank == (world_size-1)):
                i_end = length_data
        else:
            i_start = 0
            i_end = len(gen)
            length = i_end
            myrank = 0
            div = min(20, i_end)
            logfile.write('Starts to calculate fingerprint\n')

        total_rows = list(gen.iterrows())
        fp = []
        t = time.time()
        for i in range(i_start, i_end):
            idx, row = total_rows[i]
            smiles = row['smiles']
            if myrank == 0:
                if i % int((length)/div) == 0:
                    logfile.write(f'{math.ceil(i/(length)*100)}% done | ')
                    logfile.write(f'Wall time: '
                                  f'{round(time.time() - t, 3)} s\n')
            fp.append(convert_finger(smiles, config))

        len_fp = len(fp)

        with open(file=f'{dir_data}/others/finger_{myrank}.pkl',
                  mode='wb') as f:
            pickle.dump(fp, f)

        if is_mpi:
            len_fp = comm.gather(len_fp, root=0)
            fp = comm.gather(fp, root=0)
            flat_list = None
            if myrank == 0:
                flat_list = flatten_list(fp)

            fp = comm.bcast(flat_list, root=0)

        if myrank == 0:
            if is_mpi:
                len_fp = sum(len_fp)
                assert len_fp == len(gen), 'Somethings wrong with MPI!'
            logfile.write(f'Making fingerprint Done: Total {len_fp}\n')

        count = 0
        total = int((len(fp)*(len(fp)-1))/2)

        if is_mpi:
            idx = [0]
            num = int(total/world_size)
            count = 0
            for b in range(len(fp)):
                count += b
                if count > num:
                    idx.append(b)
                    count = 0
            i_start = idx[myrank]
            i_end = idx[myrank + 1] if (myrank != world_size - 1) else len(fp)
        else:
            i_start = 0
            i_end = len(fp)

        if myrank == 0:
            logfile.write('Comparing fingerperint to get similarity.\n')
            i_start = 1
            length = int((i_end*(i_end - 1))/2)
            div = min(20, length)
        count = 0
        simil_set = []
        t = time.time()
        for i in range(i_start, i_end):
            simil = []
            for j in range(i):
                simil.append(compare(fp[i], fp[j], config))
                if myrank == 0:
                    if count % int(length/div) == 0:
                        logfile.write(f'{math.ceil(count/length*100)}'
                                      f'% done | ')
                        logfile.write(f'Wall time: {round(time.time() - t, 3)}'
                                      f' s\n')
                    count += 1
            simil_set.append(np.mean(simil))

        if is_mpi:
            simil_set = comm.gather(simil_set, root=0)

            flat_list = None

            if myrank == 0:
                simil_set = flatten_list(simil_set)

        if myrank == 0:
            simil_set.insert(0, 0)

            gen['similarity'] = simil_set

            gen.to_csv(f'{dir_data}/result/csv/similarity{tag}.csv')

            gdf = make_g_gen(gen, config, mae, high_score, logfile)
            gen_dict['g_gen'] = gdf

            random = random.drop(gdf.index)

    final = None
    if config['n_gen'][1] == 0 or (not is_mpi) or myrank == 0:
        logfile.write(f'\n{phase}) Substructure based selection\n')
        phase += 1
        if config['n_gen'][1] == 0:
            gdf = None
        if config['n_gen'][2] > 0:
            sub_gen = make_sub_gen(config, random, gdf,
                                   high_score, logfile)
            gen_dict['sub_gen'] = sub_gen
            if config['n_gen'][3] > 0:
                n_rand += config['n_gen'][2] - len(sub_gen)

            random = random.drop(sub_gen.index)

        if n_rand > 0:
            logfile.write(f'\n{phase}) Random selection\n')
            random = random.sample(n=n_rand)
            gen_dict['rand'] = random

        final = random.drop(random.index)

        for (key, value) in gen_dict.items():
            value = value.copy()
            value['Generates from'] = [key for _ in range(len(value))]
            final = pd.concat([final, value])

        final.to_csv(f'{dir_data}/result/csv/generation{tag}.csv', index=False)
    if myrank != 0:
        final = None
    if is_mpi:
        from mpi4py import MPI
        final = MPI.COMM_WORLD.bcast(final, root=0)

    return final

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

    logfile = open(f'{dir_data}/log/step.log', 'w', buffering=1)
    logfile.write(f'Taking active learning step: {active_cycle}\n')

    infer = pd.read_csv(f'{dir_data}/result/csv/infer_result.csv')

    orig_sdf = infer.sort_values(by='Pred Score', ascending=False)
    orig_sdf = orig_sdf.reset_index(drop=True)

    logfile.write('-'*50 + '\n')
    logfile.write('Phase 1: Generating molecules for next inference set.\n')
    if len(config['exc_prop']) > 0:
        sdf = exclude_key(orig_sdf, config['exc_prop'], logfile)
        sdf.to_csv(f'{dir_data}/result/csv/exclude.csv')
        sdf = sdf.reset_index(drop=True)

    with open(f'{dir_data}/others/valid_mc_result.pkl', 'rb') as f:
        mc_result = pickle.load(f)

    mae = mc_result['MAE']['Score']
    is_mpi = config['MPI']

    qb = config.get('query_ea_bins')
    if qb and qb.get('enable'):
        edges = qb['edges']
        n_bins = len(edges) - 1
        bin_cfg = dict(config)
        bin_cfg['n_gen'] = [x // n_bins for x in config['n_gen']]
        logfile.write(f'\nBinned active augmentation over {n_bins} EA bins.\n')
        logfile.write(f'Per-bin n_gen = {bin_cfg["n_gen"]}\n')
        finals = []
        for i in range(n_bins):
            lo, hi = edges[i], edges[i + 1]
            if i == n_bins - 1:
                m = (sdf['Pred EA'] >= lo) & (sdf['Pred EA'] <= hi)
            else:
                m = (sdf['Pred EA'] >= lo) & (sdf['Pred EA'] < hi)
            sdf_bin = sdf[m].sort_values(by='Pred Score', ascending=False)
            sdf_bin = sdf_bin.reset_index(drop=True)
            logfile.write(f'\n=== EA bin [{lo}, {hi}): {len(sdf_bin)} '
                          f'molecules ===\n')
            if len(sdf_bin) == 0:
                logfile.write('  empty bin, skipping.\n')
                continue
            fb = build_final_seeds(sdf_bin, bin_cfg, mae, is_mpi, dir_data,
                                   logfile, tag=f'_ea{lo}_{hi}')
            if fb is not None:
                finals.append(fb)
        final = pd.concat(finals, ignore_index=True) if finals else None
        if final is not None:
            final.to_csv(f'{dir_data}/result/csv/generation.csv', index=False)
    else:
        final = build_final_seeds(sdf, config, mae, is_mpi, dir_data, logfile)

    redundant = list(infer['smiles'])
    gen_smiles = []
    gen_origin = []

    if is_mpi:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        myrank = comm.Get_rank()
        world_size = comm.Get_size()
        length_data = len(final)
        part_size = length_data//world_size
        i_start = myrank*part_size
        i_end = i_start + part_size

        if myrank == 0:
            length = part_size
            div = min(20, length)
            logfile.write(f'Using {world_size} processors for'
                          f' generating molecules.\n')

        if (myrank == (world_size-1)):
            i_end = length_data
    else:
        i_start = 0
        i_end = len(final)
        length = i_end
        myrank = 0
        div = min(20, i_end)
        logfile.write('Starts to generate molecules.\n')

    total_rows = list(final.iterrows())
    t = time.time()
    for i in range(i_start, i_end):
        idx, row = total_rows[i]
        if myrank == 0:
            if i % int((length)/div) == 0:
                logfile.write(f'{math.ceil(i/(length)*100)}% done | ')
                logfile.write(f'Wall time: {round(time.time() - t, 3)} s\n')
        temp_smiles, origin = generation(row['smiles'], config,
                                         redundant, row['Generates from'])
        gen_smiles.extend(temp_smiles)
        gen_origin.extend(origin)

    len_smiles = len(gen_smiles)

    with open(file=f'{dir_data}/others/smiles_{myrank}.pkl',
              mode='wb') as f:
        pickle.dump(gen_smiles, f)

    with open(file=f'{dir_data}/others/origin_{myrank}.pkl',
              mode='wb') as f:
        pickle.dump(gen_origin, f)

    if is_mpi:
        len_smiles = comm.gather(len_smiles, root=0)
        is_not_updated = None
        encoder = None

    if myrank == 0:
        if is_mpi:
            len_smiles = sum(len_smiles)
        logfile.write(f'Total {len_smiles} molecules generated.\n')

        df_full = make_next_infer_csv(active_cycle, logfile)
        is_not_updated, encoder = update_encoder(logfile, df_full, active_cycle)
    
    if is_mpi:
        is_not_updated = comm.bcast(is_not_updated, root=0)
        encoder = comm.bcast(encoder, root=0)
    
    feat_len = get_feature_len(encoder)

    if not is_not_updated:
        if myrank == 0:
            logfile.write('-'*50 + '\n')
            logfile.write('Phase 2: make query set\n')
            logfile.write('New configuration detected, query set with original molecules\n')
            qdf = make_query_binned(orig_sdf, config, logfile)
            qdf.to_csv(f'{dir_data}/result/csv/query.csv')

            make_next_train_csv(active_cycle, qdf)

            logfile.write('\n--- Normal termination. ---\n')
    else:
        if myrank == 0:
            logfile.write('-'*50 + '\n')
            logfile.write('Phase 2: make query set\n')
            logfile.write('Query set with generated molecules\n')

            os.makedirs(f'{dir_data}/temp', exist_ok=True)
            df_full.to_csv(f'{dir_data}/temp/next_gen.csv', index=False)
        if is_mpi:
            comm.Barrier()

        next_gen = pd.read_csv(f'{dir_data}/temp/next_gen.csv')
        if is_mpi:

            length_data = len(next_gen)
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
            i_end = len(next_gen)
            part_size = len(next_gen)
            myrank = 0
            div = min(20, i_end)
            if i_end > 100000:
                logfile.write('Size of inference set is huge.\n')
                logfile.write('It may takes long time for'
                            ' converting and loading.\n')
                logfile.write('If possible, it is recommended to use'
                            ' set `MPI: True` in config.yaml\n')

        dataset = df_to_dataset(next_gen, False, div, myrank, None, feat_len,
                                encoder, logfile, i_start, i_end, part_size)
        
        torch.save(dataset, f'{dir_data}/temp/infer_{myrank}.pt')
        
        if is_mpi:
            comm.Barrier()

        if myrank == 0:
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

            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = torch.load(model_name, weights_only=False)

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

            f_total, t_y_list, t_mc_result_list, t_pro_list = \
                forward_and_save(model, 'infer', maximum, minimum, mean, stdev,
                                 config, device, optim_idx, next_gen, logfile, True)
            f_total.to_csv(f'{dir_data}/temp/infer_result.csv',
                           index=False)
            new_sdf = pd.concat([orig_sdf, f_total])
            new_sdf = new_sdf.sort_values(by='Pred Score', ascending=False)
            new_sdf = new_sdf.reset_index(drop=True)

            qdf = make_query_binned(new_sdf, config, logfile)

            qdf.to_csv(f'{dir_data}/result/csv/query.csv')
            make_next_train_csv(active_cycle, qdf)

            logfile.write('\n--- Normal termination. ---\n')
            

if __name__ == "__main__":
    main()
