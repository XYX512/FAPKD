import torch
from config import *
from tqdm import tqdm
from modelT import AIT
from modelS import AIS
from torch.utils.data import DataLoader
from loader import ngsimdata_collect, highddata_collect
from utils import maskedMSE, maskedNLL, CELoss, kl_feature_distill, mse_cosine_distill, logit_distillation, wavelet_kl_loss, maskedMSETest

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
    netT = AIT(args).to(device)
    netS = AIS(args).to(device)
    netT.load_state_dict(torch.load(args['model_path'] / f"{args['dataset']}_best_model_teacher.pth"))
    netT.eval()
    # initialization optimizer
    optimizer = torch.optim.Adam(netS.parameters(), lr = args['learning_rate'])
    # initialization scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer = optimizer, T_max = args['epoch'])
    # train
    print('*********************************************************start train*********************************************************')
    best_epoch_list = []
    best_mse = float('inf')
    for epoch in range(args['epoch']):
        netS.train()
        use_intentionGT = True
        print("epoch:", epoch + 1, 'lr', optimizer.param_groups[0]['lr'])
        avg_train_loss = 0
        for _, data in enumerate(tqdm(trainDataloader)):
            # clear gradientscl
            optimizer.zero_grad()
            # get data from dataloader
            tgt_hist_batch, nbr_hist_batch, nbr_fut_batch, node_mask_batch, lat_enc_batch, lon_enc_batch, fut_batch, fut_mask_batch = data
            tgt_hist_batch = tgt_hist_batch.to(device)
            nbr_hist_batch = nbr_hist_batch.to(device)
            nbr_fut_batch = nbr_fut_batch.to(device)
            node_mask_batch = node_mask_batch.to(device)
            lat_enc_batch = lat_enc_batch.to(device)
            lon_enc_batch = lon_enc_batch.to(device)
            fut_batch = fut_batch.to(device)
            fut_mask_batch = fut_mask_batch.to(device)
            pred_traj, lat_pred, lon_pred, temporal_feature_S, fut_context_S, lat_S, lon_S, window = netS(tgt_hist_batch, nbr_hist_batch, node_mask_batch, lat_enc_batch, lon_enc_batch, use_intentionGT)
            traj_T, _, _, temporal_feature_T, fut_context_T, lat_T, lon_T, = netT(tgt_hist_batch, nbr_hist_batch, nbr_fut_batch, node_mask_batch, lat_enc_batch, lon_enc_batch, window)
            # remove teacher features' grad
            traj_T = traj_T.detach()
            temporal_feature_T = temporal_feature_T.detach()
            fut_context_T = fut_context_T.detach()
            lat_T = lat_T.detach()
            lon_T = lon_T.detach()
            if epoch < args['pre_epoch']:
                loss1 = maskedMSE(pred_traj, fut_batch, fut_mask_batch)
            else:
                loss1 = maskedNLL(pred_traj, fut_batch, fut_mask_batch)
            loss2 = CELoss(lat_pred, lat_enc_batch)
            loss3 = CELoss(lon_pred, lon_enc_batch)
            loss4 = kl_feature_distill(temporal_feature_S, temporal_feature_T)
            loss5 = mse_cosine_distill(temporal_feature_S, temporal_feature_T)
            loss6 = kl_feature_distill(fut_context_S.unsqueeze(1), fut_context_T.unsqueeze(1))
            loss7 = mse_cosine_distill(fut_context_S.unsqueeze(1), fut_context_T.unsqueeze(1))
            loss8 = logit_distillation(lat_S, lat_T)
            loss9 = logit_distillation(lon_S, lon_T)
            loss10 = wavelet_kl_loss(pred_traj[:,:,:2].permute(1,0,2), traj_T[:,:,:2].permute(1,0,2))
            loss = loss1 + loss2 + loss3 + 20 * (loss4 + loss5 + loss6 + loss7) + 1 * (loss8 + loss9) + 2 * loss10
            loss.backward()
            optimizer.step()
            avg_train_loss = avg_train_loss + loss.item()
        print("loss:", avg_train_loss / len(trainDataloader))
        # update learning rate
        scheduler.step()
        # validate
        netS.eval()
        use_intentionGT = False
        avg_val_loss = 0
        for _, data in enumerate(tqdm(testDataloader)):
            tgt_hist_batch, nbr_hist_batch, _, node_mask_batch, lat_enc_batch, lon_enc_batch, fut_batch, fut_mask_batch = data
            tgt_hist_batch = tgt_hist_batch.to(device)
            nbr_hist_batch = nbr_hist_batch.to(device)
            node_mask_batch = node_mask_batch.to(device)
            lat_enc_batch = lat_enc_batch.to(device)
            lon_enc_batch = lon_enc_batch.to(device)
            fut_batch = fut_batch.to(device)
            fut_mask_batch = fut_mask_batch.to(device)
            with torch.no_grad():
                pred_traj, _, _, _, _, _, _, _ = netS(tgt_hist_batch, nbr_hist_batch, node_mask_batch, lat_enc_batch, lon_enc_batch, use_intentionGT)
            _, _, loss = maskedMSETest(pred_traj, fut_batch, fut_mask_batch)
            avg_val_loss += loss.item()
        valmse = avg_val_loss / len(testDataloader)
        if valmse < best_mse:
            best_epoch_list.append(str(epoch + 1))
            best_mse = valmse
            args['model_path'].mkdir(parents=True, exist_ok=True)
            torch.save(netS.state_dict(), args['model_path'] / f"{args['dataset']}_best_model_student.pth")
            print('save best model have been done!')
        print('best_model_epoch:',best_epoch_list[-1])

if __name__ == '__main__':
    main()