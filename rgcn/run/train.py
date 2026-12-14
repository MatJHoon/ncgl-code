import time

from sklearn.metrics import r2_score
import numpy as np

import torch
from torch_geometric.loader import DataLoader

from model.gcnnet import GCNNet
from run.dataloader import set_data
from run.monte import forward_and_save
from run.utils import loss_dict, optim_dict, min_max_scaler

class RGCNSolver:
    def __init__(
            self,
            model: GCNNet,
            device: torch.device,
            config: dict,
            logfile,
            maximum: list[float],
            minimum: list[float],
            mean: list[float] = None,
            stdev: list[float] = None,
            optim_idx: list[int] = None
            ):
        self.model = model
        self.device = device
        self.config = config
        self.n_epochs = config['epoch']
        self.out_dim = config['out_dim']
        self.r2_set = config['save_r2']
        self.criterion = loss_dict[config['loss']]
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = optim_dict[config['optimizer']](self.params,
                                                         lr=config['lr'])
        self.logfile = logfile
        self.maximum = maximum
        self.minimum = minimum
        self.mean = mean
        self.stdev = stdev
        self.optim_idx = optim_idx

        self.model.to(self.device)
        self.history = {'train_r2': [], 'valid_r2': []}

    def fit(self, train_loader: DataLoader, valid_loader: DataLoader):
        min_unc = 10
        for epoch in range(self.n_epochs):

            self.logfile.write('-'*50+'\n')
            self.logfile.write(f'Epoch: {epoch} | ')
            t = time.time()
            t_r2 = self.train_one_epoch(train_loader)

            v_r2, flag = self.evaluate(valid_loader, epoch)
            fin = time.time()
            self.logfile.write(f'Elapsed time: {round((fin - t), 3)} s\n')

            self.logfile.write('Set   Average')
            for prop in self.config['target_prop']:
                name = prop if len(prop) < 6 else prop[0:6]
                self.logfile.write(f'   {name}')
            self.logfile.write('\n')

            self.logfile.write(f'Train  {round(np.average(t_r2), 3)}')
            for r2 in t_r2:
                self.logfile.write(f'  {r2}')
            self.logfile.write('\n')

            self.logfile.write(f'Valid  {round(np.average(v_r2), 3)}')
            for r2 in v_r2:
                self.logfile.write(f'  {r2}')
            self.logfile.write('\n')
            if flag:
                if self.config['unc']:
                    f_total, t_y_list, t_mc_result_list, t_pro_list = \
                        forward_and_save(self.model, 'unc',
                                         self.maximum, self.minimum,
                                         self.mean, self.stdev,
                                         self.config, self.device,
                                         self.optim_idx, None, None)
                    if 'Score' in self.config['target_prop']:
                        self.config['target_prop'].remove('Score')
                    print(t_mc_result_list)
                    unc_result = t_mc_result_list[-1][1]
                    unc_result.sort(reverse=True)
                    top_unc = unc_result[:10]
                    top_unc = np.average(top_unc)
                    if top_unc < min_unc:
                        min_unc = top_unc
                        torch.save(self.model, f'./active_learning/'
                                   f'cycle_{self.config["cycle"]}'
                                   f'/model/unc_model_{epoch}.pt')
                        self.logfile.write(f'Top 10 uncertainty: {top_unc}\n')

                self.logfile.write('=================== S A V E D')
                self.logfile.write('====================\n')

            self.history['train_r2'] = np.average(t_r2)
            self.history['valid_r2'] = np.average(v_r2)

    def train_one_epoch(self, loader: DataLoader) -> list[float]:
        self.model.train()
        y_list = [[] for _ in range(self.out_dim)]
        pred_y_list = [[] for _ in range(self.out_dim)]
        r2_list = [0 for _ in range(self.out_dim)]

        for _, data in enumerate(loader):
            data.to(self.device)

            self.optimizer.zero_grad()
            y_ref = data.y.view(-1, self.out_dim)
            y_pred = self.model(data.x, data.edge_index,
                                data.edge_feat, data.batch)

            loss = self.criterion(y_pred, y_ref)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.params, 0.2)
            self.optimizer.step()

            y_ref = y_ref.cpu()
            y_pred = y_pred.cpu()

            for i in range((y_ref.size()[0])):
                for j in range((y_ref.size()[1])):
                    y_list[j].append(float(y_ref[i][j]))
                    pred_y_list[j].append(float(y_pred[i][j]))

        for i in range(len(y_list)):
            r2_list[i] = round(float(r2_score(y_list[i], pred_y_list[i])), 3)

        return r2_list

    def evaluate(self, loader: DataLoader, epoch: int) -> tuple[list[float],
                                                                bool]:
        self.model.eval()
        r2_list = [0 for _ in range(self.out_dim)]
        y_list = [[] for _ in range(self.out_dim)]
        pred_y_list = [[] for _ in range(self.out_dim)]

        with torch.no_grad():
            for _, data in enumerate(loader):
                data.to(self.device)

                y_pred = self.model(data.x, data.edge_index,
                                    data.edge_feat, data.batch)

                ref_y = data.y.view(-1, self.out_dim)

                ref_y = ref_y.cpu()
                y_pred = y_pred.cpu()

                for i in range((ref_y.size()[0])):
                    for j in range((ref_y.size()[1])):
                        y_list[j].append(float(ref_y[i][j]))
                        pred_y_list[j].append(float(y_pred[i][j]))

            for i in range(len(y_list)):
                for j in range(len(y_list[i])):
                    pred_y_list[i][j] = min_max_scaler(pred_y_list[i][j],
                                                       self.minimum[i],
                                                       self.maximum[i])

            for i in range(len(y_list)):
                r2_list[i] = round(float(r2_score(y_list[i], pred_y_list[i])), 3)

            flag = False
            if (np.mean(r2_list) > self.r2_set[0] and
                    min(r2_list) > self.r2_set[1]):
                if self.r2_set[2] == 1:
                    self.r2_set[0] = np.mean(r2_list)
                torch.save(self.model, f'./active_learning/'
                           f'cycle_{self.config["cycle"]}'
                           f'/model/model_{epoch}.pt')
                flag = True

        return r2_list, flag

def train(config: dict, maximum: list[float], minimum: list[float],
          mean: list[float], stdev: list[float],
          optim_idx: list[int], logfile):
    active_cycle = config['cycle']
    dir_data = f'./active_learning/cycle_{active_cycle}'

    logfile.write('Loading saved data points...\n')

    loader_dict = set_data(dir_data+'/data', config['batch_size'], True, False)

    train_loader = loader_dict['train']
    valid_loader = loader_dict['valid']

    logfile.write('Done !\n')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logfile.write(f'Training by using device: {device}\n')

    model = GCNNet(config['in_dim'], config['enc_dim'],
                   config['hidden_dim_com'], config['n_layer'],
                   config['num_relations'], config['aggr'],
                   config['sc'], config['pred_dim_com'],
                   config['dropout'], config['act'])
    n_weight = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logfile.write(f'Number of parameters: {n_weight}\n')

    solver = RGCNSolver(model, device, config, logfile, maximum,
                        minimum, mean, stdev, optim_idx)
    solver.fit(train_loader, valid_loader)
    logfile.write('Training terminated successfully.\n')
    logfile.close()

