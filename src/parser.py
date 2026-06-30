import argparse
import torch

from src.data_utils import normalize_dataset_name

parser = argparse.ArgumentParser(description='Time-Series Anomaly Detection')
parser.add_argument('--dataset',
                    metavar='-d',
                    type=str,
                    required=False,
                    default='synthetic',
                    help="dataset from ['synthetic', 'SMD', 'SWaT', 'SMAP', 'MSL', 'WADI', 'MSDS', 'UCR', 'MBA', 'NAB']")
parser.add_argument('--mode',
                    choices=['train', 'test'],
                    default='train',
                    help='run mode')
parser.add_argument('--model',
                    metavar='-m',
                    type=str,
                    required=False,
                    default='PUC',
                    help="model name")
parser.add_argument('--device',
                    metavar='-D',
                    type=str,
                    required=False,
                    default='auto',
                    help="auto, cpu, cuda, or cuda:<index>")
parser.add_argument('--Device',
                    dest='device_legacy',
                    type=str,
                    required=False,
                    default=None,
                    help=argparse.SUPPRESS)
parser.add_argument('--cuda-index',
                    type=int,
                    default=0,
                    help='CUDA device index when device is cuda or auto')
parser.add_argument('--test',
                    action='store_true',
                    help="test the model")
parser.add_argument('--retrain',
                    action='store_true',
                    help="retrain the model")
parser.add_argument('--less',
                    action='store_true',
                    help="train using less data")
args = parser.parse_args()

args.dataset = normalize_dataset_name(args.dataset)

requested_device = args.device_legacy if args.device_legacy is not None else args.device
requested_device = str(requested_device).strip().lower()
if requested_device == 'auto':
    args.Device = f'cuda:{args.cuda_index}' if torch.cuda.is_available() else 'cpu'
elif requested_device == 'cuda':
    args.Device = f'cuda:{args.cuda_index}'
elif requested_device.startswith('cuda:'):
    args.Device = requested_device
else:
    args.Device = requested_device

args.test = args.test or args.mode == 'test'
args.device = args.Device
