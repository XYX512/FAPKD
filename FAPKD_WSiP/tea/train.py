import torch
from config import *
from model import AI
from tqdm import tqdm
from torch.utils.data import DataLoader
from loader import ngsimdata_collect, highddata_collect
from utils import maskedMSE, maskedNLL, CELoss, maskedMSETest

def main():
    # load data
    train_data_path = args['data_root'] / 'TrainSet.mat'
    test_data_path = args['data_root'] / 'TestSet.mat'
    if args['dataset'] == 'ngsim':
        trainSet = ngsimdata_collect(train_data_path, args)
        testSet = ngsimdata_collect(test_data_path, args)
    elif args['dataset'] == 'highd':
        trainSet = highddata_collect(train_data_path, args)
        testSet = highddata_collect(test_data_path, args)
    trainDataloader = DataLoader(trainSet, batch_size = args['batch_size'], shuffle = True,
                              num_workers = args['num_worker'], drop_last = True,
                              persistent_workers = True, prefetch_factor = 4,
                              collate_fn = trainSet.collate_fn, pin_memory = True)
    testDataloader = DataLoader(testSet, batch_size = args['batch_size'], shuffle = True,
                              num_workers = args['num_worker'], drop_last = True,
                              persistent_workers = True, prefetch_factor = 4,
                              collate_fn = testSet.collate_fn, pin_memory = True)
    # initialization model
    net = AI(args).to(device)
    # initialization optimizer
    optimizer = torch.optim.Adam(net.parameters(), lr = args['learning_rate'])
    # initialization scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer = optimizer, T_max = args['epoch'])
    print('*********************************************************start train*********************************************************')
    best_epoch_list = []
    best_mse = float('inf')
    for epoch in range(args['epoch']):
        net.train()
        use_intentionGT = True
        print("epoch:", epoch + 1, 'lr', optimizer.param_groups[0]['lr'])
        avg_train_loss = 0
        for _, data in enumerate(tqdm(trainDataloader)):
            optimizer.zero_grad()
            tgt_hist_batch, nbr_hist_batch, nbr_fut_batch, node_mask_batch, lat_enc_batch, lon_enc_batch, fut_batch, fut_mask_batch = data
            tgt_hist_batch = tgt_hist_batch.to(device)
            nbr_hist_batch = nbr_hist_batch.to(device)
            nbr_fut_batch = nbr_fut_batch.to(device)
            node_mask_batch = node_mask_batch.to(device)
            lat_enc_batch = lat_enc_batch.to(device)
            lon_enc_batch = lon_enc_batch.to(device)
            fut_batch = fut_batch.to(device)
            fut_mask_batch = fut_mask_batch.to(device)
            pred_traj, lat_pred, lon_pred = net(tgt_hist_batch, nbr_hist_batch, nbr_fut_batch, node_mask_batch, lat_enc_batch, lon_enc_batch, use_intentionGT)
            if epoch < args['pre_epoch']:
                loss1 = maskedMSE(pred_traj, fut_batch, fut_mask_batch)
            else:
                loss1 = maskedNLL(pred_traj, fut_batch, fut_mask_batch)
            loss2 = CELoss(lat_pred, lat_enc_batch)
            loss3 = CELoss(lon_pred, lon_enc_batch)
            loss = loss1 + loss2 + loss3
            loss.backward()
            optimizer.step()
            avg_train_loss = avg_train_loss + loss.item()
        print("loss:", avg_train_loss / len(trainDataloader))
        scheduler.step()
        net.eval()
        use_intentionGT = False
        avg_val_loss = 0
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
                pred_traj, _, _ = net(tgt_hist_batch, nbr_hist_batch, nbr_fut_batch, node_mask_batch, lat_enc_batch, lon_enc_batch, use_intentionGT)
            _, _, loss = maskedMSETest(pred_traj, fut_batch, fut_mask_batch)
            avg_val_loss += loss.item()
        valmse = avg_val_loss / len(testDataloader)
        if valmse < best_mse:
            best_epoch_list.append(str(epoch + 1))
            best_mse = valmse
            args['model_path'].mkdir(parents=True, exist_ok=True)
            torch.save(net.state_dict(), args['model_path'] / f"{args['dataset']}_best_model_teacher.pth")
            print('save best model have been done!')
        print('best_model_epoch:',best_epoch_list[-1])

if __name__ == '__main__':
    main()