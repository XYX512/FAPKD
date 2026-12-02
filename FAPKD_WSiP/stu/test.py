from __future__ import print_function
import torch
import numpy as np
from config import *
from tqdm import tqdm
from modelS import AIS
from utils import maskedMSETest
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
from loader import ngsimdata_collect, highddata_collect
from warnings import simplefilter
simplefilter(action="ignore",category=FutureWarning)

def main():
    # initialize the model
    net = AIS(args).to(device)
    net.eval()
    use_intentionGT = False
    # load data
    test_data_path = args['data_root'] / 'TestSet.mat'
    if args['dataset'] == 'ngsim':
        testSet = ngsimdata_collect(test_data_path, args)
    elif args['dataset'] == 'highd':
        testSet = highddata_collect(test_data_path, args)
    testDataloader = DataLoader(testSet, batch_size = args['batch_size'], shuffle = False, 
                              num_workers = args['num_worker'], drop_last = True, 
                              persistent_workers = True, prefetch_factor = 4,
                              collate_fn = testSet.collate_fn, pin_memory = True)
    # load trained model parameters
    net.load_state_dict(torch.load(args['model_path'] / f"{args['dataset']}_best_model_student.pth"))
    # initialize result list
    lat_preds = []
    lon_preds = []
    lat_labels = []
    lon_labels = []
    avg_val_loss = 0
    counts = torch.zeros(25).to(device)
    lossVals = torch.zeros(25).to(device)
    for _, data in enumerate(tqdm(testDataloader)):
        tgt_hist_batch, nbr_hist_batch, nbr_fut_batch, node_mask_batch, lat_enc_batch, lon_enc_batch, fut_batch, fut_mask_batch = data
        tgt_hist_batch = tgt_hist_batch.to(device)
        nbr_hist_batch = nbr_hist_batch.to(device)
        nbr_fut_batch = nbr_fut_batch.to(device)
        node_mask_batch = node_mask_batch.to(device)
        lat_enc_batch = lat_enc_batch.to(device)
        lon_enc_batch = lon_enc_batch.to(device)
        fut_batch = fut_batch.to(device)
        fut_mask_batch = fut_mask_batch.to(device)
        with torch.no_grad():
            pred_traj, lat_pred, lon_pred, _, _, _, _, _ = net(tgt_hist_batch, nbr_hist_batch, node_mask_batch, lat_enc_batch, lon_enc_batch, use_intentionGT)
        pred_lat = torch.argmax(lat_pred, dim=1)
        pred_lon = torch.argmax(lon_pred, dim=1)
        lat_GT = torch.argmax(lat_enc_batch, dim=1)
        lon_GT = torch.argmax(lon_enc_batch, dim=1)
        lat_preds.extend(pred_lat.cpu().numpy())
        lon_preds.extend(pred_lon.cpu().numpy())
        lat_labels.extend(lat_GT.cpu().numpy())
        lon_labels.extend(lon_GT.cpu().numpy())
        l, c, loss = maskedMSETest(pred_traj, fut_batch, fut_mask_batch)
        lossVals += l.detach()
        counts += c.detach()
        avg_val_loss += loss.item()
    conf_matrix_lat = confusion_matrix(lat_labels, lat_preds, labels=np.arange(3))
    conf_matrix_lon = confusion_matrix(lon_labels, lon_preds, labels=np.arange(3))
    print('valmse:', avg_val_loss / len(testDataloader))
    print("lat混淆矩阵:\n", conf_matrix_lat, '\n', "lon混淆矩阵:\n", conf_matrix_lon)
    print(torch.pow(lossVals / counts, 0.5) * 0.3048)

if __name__ == '__main__':
    main()