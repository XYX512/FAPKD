from __future__ import print_function
import torch
from config import *
from modelS import AIS
import matplotlib.pyplot as plt
from loader import ngsimdata_collect
from torch.utils.data import DataLoader
from warnings import simplefilter
simplefilter(action="ignore",category=FutureWarning)

def main():
    # specify GPU 
    device = 'cpu'
    # initialize the model
    net = AIS(args).to(device)
    net.eval()
    # load data
    test_data_path = args['data_root'] / 'TestSet.mat'
    testSet = ngsimdata_collect(test_data_path, args)
    testDataloader = DataLoader(testSet, batch_size = 1, shuffle = False, 
                              num_workers = 1, drop_last = True,  persistent_workers = False, 
                              collate_fn = testSet.collate_fn, pin_memory = True)
    # load trained model parameters
    net.load_state_dict(torch.load(args['model_path'] / f"{args['dataset']}_best_model_student.pth", map_location=torch.device('cpu')))
    # initialize result list
    for _, data in enumerate(testDataloader):
        tgt_hist_batch, nbr_hist_batch, _, node_mask_batch, lat_enc_batch, lon_enc_batch, fut_batch, _ = data
        hist = tgt_hist_batch.clone()
        tgt_hist_batch = tgt_hist_batch.to(device)
        nbr_hist_batch = nbr_hist_batch.to(device)
        node_mask_batch = node_mask_batch.to(device)
        lat_enc_batch = lat_enc_batch.to(device)
        lon_enc_batch = lon_enc_batch.to(device)
        fut_batch = fut_batch.to(device)
        with torch.no_grad():
            pred_traj, lat_pred, lon_pred, _, _, _, _, _ = net(tgt_hist_batch, nbr_hist_batch, node_mask_batch)
        intention = torch.cat([lat_enc_batch, lon_enc_batch], dim=-1)
        pred_intention = torch.zeros([1, 6])
        pred_intention[0, torch.argmax(lat_pred, dim=1).item()] = 1
        pred_intention[0, torch.argmax(lon_pred, dim=1).item() + 3] = 1
        print('真实意图：', intention)
        print('预测意图：', pred_intention)
        fut_batch = fut_batch.squeeze(1)
        pred_traj = pred_traj.squeeze(1)
        pred_traj = torch.tensor(pred_traj.detach().numpy())
        zero1 = torch.zeros([1, 2])
        zero2 = torch.zeros([1, 2])
        fut_batch = torch.cat((zero1, fut_batch), dim = 0)
        pred_traj = torch.cat((zero2, pred_traj[:, 0:2]), dim = 0)
        plt.plot(hist[0, :, 1], hist[0, :, 0], '-o', label='hist', color='green', linewidth=2)
        plt.plot(fut_batch[:,1], fut_batch[:,0], '-o', label='GT', color='red', linewidth=2)
        plt.plot(pred_traj[:,1], pred_traj[:,0], '-o', label='pred', color='blue', linewidth=2)
        plt.plot(nbr_hist_batch[0,:,-1,1], nbr_hist_batch[0,:,-1,0], '*', label='nbrs', color='black')
        plt.legend()
        plt.ylim(-20, 20)
        plt.axis('off')
        plt.savefig("output.png")
        break

if __name__ == '__main__':
    main()