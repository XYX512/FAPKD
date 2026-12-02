from __future__ import print_function, division
import h5py
import torch
import numpy as np
import scipy.io as scp
from torch.utils.data import Dataset

class ngsimdata_collect(Dataset):
    def __init__(self, file, args):
        # load data
        self.traj = scp.loadmat(file)['traj']
        self.tracks = scp.loadmat(file)['tracks']
        # input feature dimension
        self.f_d = 8
        # frame down sample rate
        self.d_s = args['ngsim_sample_rate']
        # history frames length
        self.hist_len = args['ngsim_hist_length']
        # future frames length
        self.fut_len = args['ngsim_fut_length']

    def __len__(self):
        return len(self.traj)

    def __getitem__(self, idx):
        # dataset scene ID
        sceneID = self.traj[idx, 0].astype(int)
        # target vehicle ID
        vehicleID = self.traj[idx, 1].astype(int)
        # frameID
        t = self.traj[idx, 2].astype(int)
        # intention one-hot encode
        lat_enc = np.zeros(3)
        lon_enc = np.zeros(3)
        lat_enc[self.traj[idx, 3].astype(int) - 1] = 1
        lon_enc[self.traj[idx, 4].astype(int) - 1] = 1
        # nbr grid
        grid = np.hstack((vehicleID, self.traj[idx, 5:].astype(int)))
        # get all vehicle hist info
        all_hist, node_mask, grid = self.getHistory(grid, t, sceneID)
        # get nbrs fut info
        nbr_fut = self.getnbrFuture(grid, t, sceneID)
        # get target vehicle traj groudtruth
        tgt_fut = self.getFuture(sceneID, vehicleID, t)
        return all_hist, nbr_fut, tgt_fut, node_mask, lat_enc, lon_enc, grid
    
    def getHistory(self, grid, t, sceneID):
        node_num = len(grid)
        timestep = self.hist_len // self.d_s + 1 
        data = np.zeros([node_num, timestep, self.f_d])
        for i in range(node_num):
            # vehicleID may be 0
            if grid[i] == 0:
                continue
            else:
                refertrack = self.tracks[sceneID - 1][grid[0]- 1].transpose() 
                referpos = refertrack[np.where(refertrack[:, 0] == t)][0, 1:3]
                vehicletrack = self.tracks[sceneID - 1][grid[i] - 1].transpose()  
                startpoint = np.maximum(0, np.argwhere(vehicletrack[:, 0] == t).item() - self.hist_len)
                endpoint = np.argwhere(vehicletrack[:, 0] == t).item() + 1
                datalen = len(vehicletrack[startpoint:endpoint:self.d_s, 0])
                data[i, timestep-datalen:, :2] = vehicletrack[startpoint:endpoint:self.d_s, 1:3] - referpos
                data[i, timestep-datalen:, 2:] = vehicletrack[startpoint:endpoint:self.d_s, 3:]
                if datalen < timestep:
                    grid[i] = 0
                    data[i, :, :] = np.zeros([timestep, self.f_d])
        node_mask = np.array(grid) != 0
        return data, node_mask, grid
    
    def getnbrFuture(self, grid, t, sceneID):
        node_num = len(grid)
        timestep = self.fut_len // self.d_s
        data = np.zeros([node_num - 1, timestep, self.f_d])
        for i in range(1, node_num):
            if grid[i] == 0:
                continue
            else:
                refertrack = self.tracks[sceneID - 1][grid[0]- 1].transpose() 
                referpos = refertrack[np.where(refertrack[:, 0] == t)][0, 1:3]
                vehicletrack = self.tracks[sceneID - 1][grid[i] - 1].transpose()
                startpoint = np.argwhere(vehicletrack[:, 0] == t).item() + self.d_s
                endpoint = np.minimum(len(vehicletrack), np.argwhere(vehicletrack[:, 0] == t).item() + self.fut_len + 1)
                datalen = len(vehicletrack[startpoint:endpoint:self.d_s, 0])
                data[i-1, :datalen, :2] = vehicletrack[startpoint:endpoint:self.d_s, 1:3] - referpos
                data[i-1, :datalen, 2:] = vehicletrack[startpoint:endpoint:self.d_s, 3:]
        return data
    
    def getFuture(self, sceneID, vehicleID, t):
        vehicletrack = self.tracks[sceneID - 1][vehicleID - 1].transpose()
        referpos = vehicletrack[np.where(vehicletrack[:, 0] == t)][0, 1:3]
        startpoint = np.argwhere(vehicletrack[:, 0] == t).item() + self.d_s
        endpoint = np.minimum(len(vehicletrack), np.argwhere(vehicletrack[:, 0] == t).item() + self.fut_len + 1)
        fut = vehicletrack[startpoint:endpoint:self.d_s, 1:3] - referpos
        return fut
    
    def collate_fn(self, samples):
        # initialization batch variable
        batch_size = len(samples)
        fut_len = self.fut_len // self.d_s
        hist_len = self.hist_len // self.d_s + 1
        tgt_hist_batch = torch.zeros(batch_size, hist_len, self.f_d)
        nbr_hist_batch = torch.zeros(batch_size, 39, hist_len, self.f_d)
        nbr_fut_batch = torch.zeros(batch_size, 39, fut_len, self.f_d)
        node_mask_batch = torch.zeros((batch_size, 40), dtype=bool)
        lat_enc_batch = torch.zeros(batch_size, 3)
        lon_enc_batch = torch.zeros(batch_size, 3)
        fut_batch = torch.zeros(fut_len, batch_size, 2)
        fut_mask_batch = torch.zeros(fut_len, batch_size, 2)
        # put sample data into batch variable
        for sampleId, (all_hist, nbr_fut, tgt_fut, node_mask, lat_enc, lon_enc, grid) in enumerate(samples):
            if grid[0] != 0:
                tgt_hist_batch[sampleId, :, :] = torch.from_numpy(all_hist[0, :, :])
                nbr_hist_batch[sampleId, :, :, :] = torch.from_numpy(all_hist[1:, :, :])
                nbr_fut_batch[sampleId, :, :, :] = torch.from_numpy(nbr_fut)
                node_mask_batch[sampleId, :] = torch.from_numpy(node_mask)
                lat_enc_batch[sampleId, :] = torch.from_numpy(lat_enc)
                lon_enc_batch[sampleId, :] = torch.from_numpy(lon_enc)
                fut_batch[0:len(tgt_fut), sampleId, :] = torch.from_numpy(tgt_fut)
                fut_mask_batch[0:len(tgt_fut), sampleId, :] = 1
        return tgt_hist_batch, nbr_hist_batch, nbr_fut_batch, node_mask_batch, lat_enc_batch, lon_enc_batch, fut_batch, fut_mask_batch
    
class highddata_collect(Dataset):
    def __init__(self, file, args): 
        # load data
        with h5py.File(file, 'r') as f:
            self.traj = np.array(f['traj'][:]).T
            cell_refs = f['tracks'][:]
            self.tracks = []
            for scene_refs in cell_refs:
                scene_data = []
                for track_ref in scene_refs:
                    if track_ref:
                        track_data = f[track_ref[0]][:] if isinstance(track_ref, np.ndarray) else f[track_ref][:]
                        scene_data.append(track_data)
                    else:
                        scene_data.append(np.array([]))
                self.tracks.append(scene_data)
            self.tracks = np.array(self.tracks, dtype=object)
        self.tracks = self.tracks.T
        # input feature dimension
        self.f_d = 10
        # frame down sample rate
        self.d_s = args['highd_sample_rate']
        # history frames length
        self.fut_len = args['highd_fut_length']
        # future frames length
        self.hist_len = args['highd_hist_length']
        
    def __len__(self):
        return len(self.traj)
    
    def __getitem__(self, idx): 
        # dataset scene ID
        sceneID = self.traj[idx, 0].astype(int)
        # target vehicle ID
        vehicleID = self.traj[idx, 1].astype(int)
        # frameID
        t = self.traj[idx, 2].astype(int)  
        # intention one-hot encode
        trend = self.traj[idx, 3].astype(int)
        lat = (trend % 3) + 1
        lon = (trend // 3) + 1
        lat_enc = np.zeros(3)
        lon_enc = np.zeros(3)
        lat_enc[lat - 1] = 1
        lon_enc[lon - 1] = 1
        # nbr grid
        grid = np.hstack((vehicleID, self.traj[idx, 4:].astype(int)))
        # get all vehicle hist info
        all_hist, node_mask, grid = self.getHistory(grid, t, sceneID)
        # get all nbrs fut info
        nbr_fut = self.getnbrFuture(grid, t, sceneID)
        # get target vehicle traj groudtruth
        tgt_fut = self.getFuture(sceneID, vehicleID, t)
        return all_hist, nbr_fut, tgt_fut, node_mask, lat_enc, lon_enc, grid

    def getHistory(self, grid, t, sceneID):
        node_num = len(grid)
        timestep = self.hist_len // self.d_s + 1
        data = np.zeros([node_num, timestep, self.f_d])
        for i in range(node_num):
            # neighborID may be -1
            if grid[i] == -1:
                continue
            else:
                refertrack = self.tracks[sceneID - 1][grid[0]- 1].transpose()
                referpos = refertrack[np.where(refertrack[:, 0] == t)][0, 1:3]
                vehicletrack = self.tracks[sceneID - 1][grid[i] - 1].transpose()
                startpoint = np.maximum(0, np.argwhere(vehicletrack[:, 0] == t).item() - self.hist_len)
                endpoint = np.argwhere(vehicletrack[:, 0] == t).item() + 1
                datalen = len(vehicletrack[startpoint:endpoint:self.d_s, 3])
                data[i, timestep-datalen:, :2] = vehicletrack[startpoint:endpoint:self.d_s, 1:3] - referpos
                data[i, timestep-datalen:, 2:] = vehicletrack[startpoint:endpoint:self.d_s, 3:]
                if datalen < timestep:
                    grid[i] = 0
                    data[i,:,:] = np.zeros([timestep,self.f_d])
        node_mask = np.array(grid) != 0
        return data, node_mask, grid

    def getnbrFuture(self, grid, t, sceneID):
        node_num = len(grid)
        timestep = self.fut_len // self.d_s
        data = np.zeros([node_num - 1, timestep, self.f_d])
        for i in range(1, node_num):
            # neighborID may be -1
            if grid[i] == -1:
                continue
            else:
                refertrack = self.tracks[sceneID - 1][grid[0]- 1].transpose()
                referpos = refertrack[np.where(refertrack[:, 0] == t)][0, 1:3]
                vehicletrack = self.tracks[sceneID - 1][grid[i] - 1].transpose()
                startpoint = np.argwhere(vehicletrack[:, 0] == t).item() + self.d_s
                endpoint = np.minimum(len(vehicletrack), np.argwhere(vehicletrack[:, 0] == t).item() + self.fut_len + 1)    
                datalen = len(vehicletrack[startpoint:endpoint:self.d_s, 3])
                data[i-1, :datalen, :2] = vehicletrack[startpoint:endpoint:self.d_s, 1:3] - referpos
                data[i-1, :datalen, 2:] = vehicletrack[startpoint:endpoint:self.d_s, 3:]
        return data
    
    def getFuture(self, sceneID, vehicleID, t):
        vehicletrack = self.tracks[sceneID - 1][vehicleID - 1].transpose()
        referpos = vehicletrack[np.where(vehicletrack[:, 0] == t)][0, 1:3]
        startpoint = np.argwhere(vehicletrack[:, 0] == t).item() + self.d_s
        endpoint = np.minimum(len(vehicletrack), np.argwhere(vehicletrack[:, 0] == t).item() + self.fut_len + 1)
        fut = vehicletrack[startpoint:endpoint:self.d_s, 1:3] - referpos
        return fut
    
    def collate_fn(self, samples):
        # initialization batch variable
        batch_size = len(samples)
        fut_len = self.fut_len // self.d_s
        hist_len = self.hist_len // self.d_s + 1
        tgt_hist_batch = torch.zeros(batch_size, hist_len, self.f_d)
        nbr_hist_batch = torch.zeros(batch_size, 39, hist_len, self.f_d)
        nbr_fut_batch = torch.zeros(batch_size, 39, fut_len, self.f_d)
        node_mask_batch = torch.zeros((batch_size, 40), dtype=bool)
        lat_enc_batch = torch.zeros(batch_size, 3)
        lon_enc_batch = torch.zeros(batch_size, 3)
        fut_batch = torch.zeros(fut_len, batch_size, 2)
        fut_mask_batch = torch.zeros(fut_len, batch_size, 2)
        # put sample data into batch variable
        for sampleId, (all_hist, nbr_fut, tgt_fut, node_mask, lat_enc, lon_enc, grid) in enumerate(samples):
            if grid[0] != 0:
                tgt_hist_batch[sampleId, :, :] = torch.from_numpy(all_hist[0, :, :])
                nbr_hist_batch[sampleId, :, :, :] = torch.from_numpy(all_hist[1:, :, :])
                nbr_fut_batch[sampleId, :, :, :] = torch.from_numpy(nbr_fut)
                node_mask_batch[sampleId, :] = torch.from_numpy(node_mask)
                lat_enc_batch[sampleId, :] = torch.from_numpy(lat_enc)
                lon_enc_batch[sampleId, :] = torch.from_numpy(lon_enc)
                fut_batch[0:len(tgt_fut), sampleId, :] = torch.from_numpy(tgt_fut)
                fut_mask_batch[0:len(tgt_fut), sampleId, :] = 1
        return tgt_hist_batch, nbr_hist_batch, nbr_fut_batch, node_mask_batch, lat_enc_batch, lon_enc_batch, fut_batch, fut_mask_batch