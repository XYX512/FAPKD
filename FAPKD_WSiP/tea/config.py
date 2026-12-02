from pathlib import Path
import torch

args = {}
# ngsim / highd
args['dataset'] = 'ngsim'
dataset_folder = f"{args['dataset']}_processed"
args['data_root'] = Path(__file__).resolve().parents[2] / 'Datasets' / dataset_folder
args['model_path'] = Path(__file__).resolve().parents[1] / 'checkpoints'
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# -------------------------------------------------------------------------
args['epoch'] = 80
args['pre_epoch'] = 4
args['num_worker'] = 30
args['batch_size'] = 512
args['learning_rate'] = 0.0005
args['feature_dim'] = 2
# -------------------------------------------------------------------------
args['ngsim_hist_length'] = 30
args['ngsim_fut_length'] = 50
args['ngsim_sample_rate'] = 2
# -------------------------------------------------------------------------
args['highd_hist_length'] = 75
args['highd_fut_length'] = 125
args['highd_sample_rate'] = 5