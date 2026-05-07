import os
import sys
import time
import glob
import h5py
import json
import logging
import argparse
import numpy as np
try:
    from icecream import ic
except Exception:
    def ic(*args, **kwargs):
        return args[0] if args else None
from collections import OrderedDict
import torch
import torch.nn as nn
import torch.cuda.amp as amp
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import torch.nn.functional as F


sys.path.append(os.path.dirname(os.path.realpath(__file__)) + '/../')
from my_utils.YParams import YParams
from my_utils.data_loader_nng import get_data_loader

from my_utils import logging_utils
logging_utils.config_logger()


def load_model(model, params, checkpoint_file):
    model.zero_grad()
    checkpoint_fname = checkpoint_file
    if not checkpoint_fname or not os.path.exists(checkpoint_fname):
        logging.warning("Checkpoint not found at %s. Using randomly initialized model.", checkpoint_fname)
        model.eval()
        return model
    try:
        checkpoint = torch.load(checkpoint_fname, map_location="cpu")
    except Exception as exc:
        logging.warning(
            "Failed to load checkpoint from %s (%s). Using randomly initialized model.",
            checkpoint_fname,
            exc,
        )
        model.eval()
        return model
    if 'model_state' not in checkpoint:
        logging.warning(
            "Checkpoint at %s has no model_state key. Using randomly initialized model.",
            checkpoint_fname,
        )
        model.eval()
        return model
    try:
        new_state_dict = OrderedDict()
        for key, val in checkpoint['model_state'].items():
            name = key[7:]
            if name != 'ged':
                new_state_dict[name] = val  
        model.load_state_dict(new_state_dict)
    except Exception:
        try:
            model.load_state_dict(checkpoint['model_state'])
        except Exception as exc:
            logging.warning(
                "Checkpoint state_dict from %s is incompatible (%s). Using randomly initialized model.",
                checkpoint_fname,
                exc,
            )
    model.eval()
    return model

def setup(params):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logging.info("Selected inference device: %s", device)
    if torch.cuda.is_available():
        logging.info("CUDA device name: %s", torch.cuda.get_device_name(device))

    in_channels = np.array(params.in_channels)
    out_channels = np.array(params.out_channels)
    n_in_channels = len(in_channels)
    n_out_channels = len(out_channels)


    params['N_in_channels'] = n_in_channels
    params['N_out_channels'] = n_out_channels

    if params.smoke_mode:
        global_files = glob.glob(os.path.join(params.train_data_path, "*.h5"))
        regional_files = glob.glob(os.path.join(params.train_data_path2, "*.h5"))
        global_files.sort()
        regional_files.sort()
        if not global_files or not regional_files:
            raise FileNotFoundError("smoke_mode requires dummy .h5 files in both global and regional train paths")
        with h5py.File(global_files[0], 'r') as _f:
            params.img_shape_x = 120
            params.img_shape_y = 240
        params.means = np.zeros((1, n_in_channels), dtype=np.float32)
        params.stds = np.ones((1, n_in_channels), dtype=np.float32)
    else:
        valid_data_loader, valid_dataset = get_data_loader(params, params.test_data_path, params.test_data_path2, dist.is_initialized(), train=False)

        img_shape_x = valid_dataset.img_shape_x
        img_shape_y = valid_dataset.img_shape_y
        params.img_shape_x = img_shape_x
        params.img_shape_y = img_shape_y

        if params.normalization == 'zscore': 
            params.means = np.load(params.global_means_path)
            params.stds = np.load(params.global_stds_path)

    if params.nettype == 'OneForecast':
        try:
            from models.OneForecast import OneForecast as model
            if params.ablation_mode == 'full':
                from models.NNG import NNG as model2
            else:
                model2 = None
        except Exception as exc:
            logging.warning("Falling back to pure PyTorch substitutes because DGL-based import failed: %s", exc)
            from models.torch_fallback import OneForecastFallback as model
            if params.ablation_mode == 'full':
                from models.torch_fallback import NNGFallback as model2
            else:
                model2 = None
    else:
        raise Exception("not implemented")

    checkpoint_file  = params['best_checkpoint_path']
    checkpoint_file2  = params['best_checkpoint_path2']
    logging.info('Loading trained model checkpoint from {}'.format(checkpoint_file))
    if params.ablation_mode == 'full':
        logging.info('Loading trained model2 checkpoint from {}'.format(checkpoint_file2))
    else:
        logging.info('Skipping regional refinement checkpoint because ablation_mode=%s', params.ablation_mode)
    
    model = model(params).to(device)
    model = load_model(model, params, checkpoint_file)
    model = model.to(device)
    try:
        first_param = next(model.parameters())
        logging.info("Global model parameter device after load: %s", first_param.device)
    except StopIteration:
        logging.info("Global model has no trainable parameters to inspect.")

    if params.ablation_mode == 'full':
        model2 = model2(params).to(device)
        model2 = load_model(model2, params, checkpoint_file2)
        model2 = model2.to(device)
        try:
            first_param2 = next(model2.parameters())
            logging.info("Regional model parameter device after load: %s", first_param2.device)
        except StopIteration:
            logging.info("Regional model has no trainable parameters to inspect.")
    else:
        model2 = None

    data_path = params.train_data_path if params.smoke_mode else params.test_data_path
    data_path2 = params.train_data_path2 if params.smoke_mode else params.test_data_path2
    files_paths = glob.glob(data_path + "/*.h5")
    files_paths.sort()
    files_paths2 = glob.glob(data_path2 + "/*.h5")
    files_paths2.sort()

    # which year
    yr = 0
    logging.info('Loading inference data')
    logging.info('Inference data from {}'.format(files_paths[yr]))
    logging.info('Inference data2 from {}'.format(files_paths2[yr]))
    valid_data_full = h5py.File(files_paths[yr], 'r')['fields']
    valid_data_full2 = h5py.File(files_paths2[yr], 'r')['fields']

    return valid_data_full, valid_data_full2, model, model2
    
def build_regional_prediction(params, global_pred, regional_history, model2):
    device = global_pred.device
    model2_inp_region = global_pred[:, params.out_channels2, 36:56, 196:236]
    model2_inp_region = F.interpolate(model2_inp_region, size=(120, 240), mode='bilinear', align_corners=False)

    if params.ablation_mode == 'coarse_upsample':
        return model2_inp_region

    model2_inp_regionplus = global_pred[:, params.out_channels2, 34:58, 194:238]
    model2_inp_regionplus = F.interpolate(model2_inp_regionplus, size=(120, 240), mode='bilinear', align_corners=False)
    model2_inp = torch.cat((regional_history.to(device), model2_inp_region, model2_inp_regionplus), axis=1)
    return model2(model2_inp)


def autoregressive_inference_batch(params, init_conditions, valid_data_full, valid_data_full2, model, model2):
    if params.n_history != 0:
        raise ValueError("Batched regional inference currently supports n_history == 0 only.")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    init_conditions = np.asarray(init_conditions, dtype=np.int64)
    batch_size = int(init_conditions.shape[0])

    dt = int(params.dt)
    prediction_length = int(params.prediction_length / dt)
    out_channels2 = np.array(params.out_channels2)
    img_shape_x = params.img_shape_x
    img_shape_y = params.img_shape_y

    seq_real = torch.zeros((batch_size, prediction_length, len(out_channels2), img_shape_x, img_shape_y))
    seq_pred = torch.zeros((batch_size, prediction_length, len(out_channels2), img_shape_x, img_shape_y))
    step_times = []

    start_ic = int(init_conditions[0])
    if not np.array_equal(init_conditions, np.arange(start_ic, start_ic + batch_size)):
        raise ValueError("Batched regional inference expects consecutive initial conditions.")

    logging.info("Begin batched autoregressive inference for initial conditions %s-%s", start_ic, start_ic + batch_size - 1)

    with torch.no_grad():
        first = valid_data_full[start_ic:start_ic + batch_size][:, params.in_channels, :120, :]
        first2 = valid_data_full2[start_ic:start_ic + batch_size][:, params.in_channels2, 216:336, 1176:1416]

        if params.normalization == 'zscore':
            first = (first - params.means[:, params.in_channels]) / params.stds[:, params.in_channels]
            first = np.nan_to_num(first, nan=0)
            first2 = (first2 - params.means[:, params.in_channels2]) / params.stds[:, params.in_channels2]
            first2 = np.nan_to_num(first2, nan=0)

        first = torch.as_tensor(first).to(device, dtype=torch.float)
        first2 = torch.as_tensor(first2).to(device, dtype=torch.float)
        logging.info("Batched global input device: %s", first.device)
        logging.info("Batched regional input device: %s", first2.device)

        seq_real[:, 0] = first2.cpu()
        seq_pred[:, 0] = first2.cpu()

        model1_future_pred = model(first)
        future_pred = build_regional_prediction(
            params=params,
            global_pred=model1_future_pred,
            regional_history=first2,
            model2=model2,
        )
        future_pred0 = model1_future_pred

        for step_idx in range(1, prediction_length):
            future = valid_data_full2[start_ic + step_idx:start_ic + step_idx + batch_size][:, params.out_channels2, 216:336, 1176:1416]
            if params.normalization == 'zscore':
                future = (future - params.means[:, params.out_channels2]) / params.stds[:, params.out_channels2]
                future = np.nan_to_num(future, nan=0)
            future = torch.as_tensor(future)

            inf_one_step_start = time.time()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            model1_future_pred = model(future_pred0)
            future_pred = build_regional_prediction(
                params=params,
                global_pred=model1_future_pred,
                regional_history=future_pred,
                model2=model2,
            )
            future_pred0 = model1_future_pred
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inf_one_step_time = time.time() - inf_one_step_start
            step_times.append(float(inf_one_step_time))
            logging.info("batched inference one step time: %s", inf_one_step_time)

            seq_pred[:, step_idx] = future_pred.cpu()
            seq_real[:, step_idx] = future

    seq_real = seq_real * params.stds[:, out_channels2] + params.means[:, out_channels2]
    seq_pred = seq_pred * params.stds[:, out_channels2] + params.means[:, out_channels2]

    return seq_real.numpy(), seq_pred.numpy(), step_times


def autoregressive_inference(params, init_condition, valid_data_full, valid_data_full2, model, model2): 
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
    icd = int(init_condition) 
    
    # initialize global variables
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    exp_dir = params['experiment_dir'] 
    dt                = int(params.dt)
    prediction_length = int(params.prediction_length/dt)
    n_history      = params.n_history
    img_shape_x    = params.img_shape_x
    img_shape_y    = params.img_shape_y
    in_channels    = np.array(params.in_channels)
    out_channels   = np.array(params.out_channels)
    in_channels2    = np.array(params.in_channels2)
    out_channels2   = np.array(params.out_channels2)
    n_in_channels  = len(in_channels)
    n_out_channels = len(out_channels)
    n_in_channels2  = len(in_channels2)
    n_out_channels2 = len(out_channels2)

    seq_real        = torch.zeros((prediction_length, n_out_channels2, img_shape_x, img_shape_y))
    seq_pred        = torch.zeros((prediction_length, n_out_channels2, img_shape_x, img_shape_y))

    valid_data = valid_data_full[icd:(icd+prediction_length*dt+n_history*dt):dt][:, params.in_channels][:, :, :120, :]
    valid_data2 = valid_data_full2[icd:(icd+prediction_length*dt+n_history*dt):dt][:, params.in_channels2][:, :, 216:336, 1176:1416]
    logging.info(f'valid_data_full: {valid_data_full.shape}')
    logging.info(f'valid_data: {valid_data.shape}')
    logging.info(f'valid_data_full2: {valid_data_full2.shape}')
    logging.info(f'valid_data2: {valid_data2.shape}')
    
    # normalize
    if params.normalization == 'zscore': 
        valid_data = (valid_data - params.means[:,params.in_channels])/params.stds[:,params.in_channels]
        valid_data = np.nan_to_num(valid_data, nan=0)
        valid_data2 = (valid_data2 - params.means[:,params.in_channels2])/params.stds[:,params.in_channels2]
        valid_data2 = np.nan_to_num(valid_data2, nan=0)
        
    valid_data = torch.as_tensor(valid_data)
    valid_data2 = torch.as_tensor(valid_data2)

    step_times = []

    # autoregressive inference
    logging.info('Begin autoregressive inference')
    
    with torch.no_grad():
        for i in range(valid_data.shape[0]): 
            if i==0: # start of sequence, t0 --> t0'
                first = valid_data[0:n_history+1]
                first2 = valid_data2[0:n_history+1]
                ic(valid_data.shape, first.shape)
                ic(valid_data2.shape, first2.shape)
                future = valid_data2[n_history+1]
                ic(future.shape)

                for h in range(n_history+1):
                    seq_real[h] = first2[h*n_in_channels : (h+1)*n_in_channels, :] # extract history from 1st
                    seq_pred[h] = seq_real[h]

                first = first.to(device, dtype=torch.float)
                first2 = first2.to(device, dtype=torch.float)
                logging.info("Initial condition %s global input device: %s", icd, first.device)
                logging.info("Initial condition %s regional input device: %s", icd, first2.device)
                    
                model1_future_pred = model(first)
                future_pred = build_regional_prediction(
                    params=params,
                    global_pred=model1_future_pred,
                    regional_history=first2,
                    model2=model2,
                )
                future_pred0 = model1_future_pred

            else: # (t1) --> (t+1)', (t+1)' --> (t+2)', (t+2)' --> (t+3)' ....
                if i < prediction_length-1:
                    future = valid_data2[n_history+i+1]
               
                inf_one_step_start = time.time()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                model1_future_pred = model(future_pred0) #autoregressive step
                future_pred = build_regional_prediction(
                    params=params,
                    global_pred=model1_future_pred,
                    regional_history=future_pred,
                    model2=model2,
                )
                future_pred0 = model1_future_pred
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                inf_one_step_time = time.time() - inf_one_step_start
                step_times.append(float(inf_one_step_time))

                logging.info(f'inference one step time: {inf_one_step_time}')

            if i < prediction_length - 1: # not on the last step
                
                seq_pred[n_history+i+1] = future_pred.cpu()
                seq_real[n_history+i+1] = future[:]
                history_stack = seq_pred[i+1:i+2+n_history]

            future_pred = history_stack

    seq_real = seq_real * params.stds[:,params.out_channels2] + params.means[:,params.out_channels2]
    seq_real = seq_real.numpy()
    seq_pred = seq_pred * params.stds[:,params.out_channels2] + params.means[:,params.out_channels2]
    seq_pred = seq_pred.numpy()

    return (
        np.expand_dims(seq_real[n_history:], 0),
        np.expand_dims(seq_pred[n_history:], 0),
        step_times,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", default='./exp', type=str)
    parser.add_argument("--config", default='full_field', type=str)
    parser.add_argument("--run_num", default='00', type=str)
    parser.add_argument("--prediction_length", default=30, type=int)
    parser.add_argument("--finetune_dir", default='', type=str)
    parser.add_argument(
        "--ablation_mode",
        default="full",
        choices=["full", "coarse_upsample"],
        type=str,
    )
    parser.add_argument("--smoke_mode", action="store_true")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--max_ics", default=None, type=int)
    parser.add_argument("--ic_batch_size", default=1, type=int)
    parser.add_argument("--test_data_path_override", default="", type=str)
    parser.add_argument("--test_data_path2_override", default="", type=str)
    parser.add_argument("--global_means_path_override", default="", type=str)
    parser.add_argument("--global_stds_path_override", default="", type=str)
    parser.add_argument("--checkpoint_path_override", default="", type=str)
    parser.add_argument("--checkpoint_path2_override", default="", type=str)
    parser.add_argument("--resume_inference", action="store_true")

    parser.add_argument("--ics_type", default='default', type=str)
    parser.add_argument("--year", default=2012, type=int)
    args = parser.parse_args()

    config_path = os.path.join(args.exp_dir, args.config, args.run_num, 'config_nng.yaml')
    params = YParams(config_path, args.config)

    params['resuming']           = False
    params['interp']             = 0 
    params['world_size']         = 1
    params['local_rank']         = 0
    params['global_batch_size']  = params.batch_size
    params['prediction_length']  = 1 if args.smoke_mode else args.prediction_length
    params['multi_steps_finetune'] = 1
    params['ics_type']     = args.ics_type
    params['ablation_mode'] = args.ablation_mode
    params['smoke_mode'] = args.smoke_mode
    params['batch_size'] = 1 if args.smoke_mode else params.batch_size
    params['seed'] = args.seed

    if args.test_data_path_override:
        params['test_data_path'] = args.test_data_path_override
    if args.test_data_path2_override:
        params['test_data_path2'] = args.test_data_path2_override
    if args.global_means_path_override:
        params['global_means_path'] = args.global_means_path_override
    if args.global_stds_path_override:
        params['global_stds_path'] = args.global_stds_path_override

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats()
        logging.info("CUDA is available and peak memory stats were reset.")
    else:
        logging.info("CUDA is not available; inference will run on CPU.")

    # Set up directory
    if args.finetune_dir == '':
        expDir = os.path.join(params.exp_dir, args.config, str(args.run_num))
    else:
        expDir = os.path.join(params.exp_dir, args.config, str(args.run_num), args.finetune_dir)
    logging.info(f'expDir: {expDir}')
    params['experiment_dir']       = expDir 
    params['best_checkpoint_path'] = os.path.join(expDir, 'training_checkpoints/best_ckpt.tar')
    params['best_checkpoint_path2'] = os.path.join(expDir, 'NNG/1_steps_finetune/training_checkpoints/best_ckpt.tar') 
    if args.checkpoint_path_override:
        params['best_checkpoint_path'] = args.checkpoint_path_override
    if args.checkpoint_path2_override:
        params['best_checkpoint_path2'] = args.checkpoint_path2_override

    # set up logging
    logging_utils.log_to_file(logger_name=None, log_filename=os.path.join(expDir, 'inference.log'))
    logging_utils.log_versions()
    params.log()

    # get data and models
    valid_data_full, valid_data_full2, model, model2 = setup(params)

    if params["ics_type"] == 'default':
        usable_len = min(valid_data_full.shape[0], valid_data_full2.shape[0])
        max_start = max(1, usable_len - params.prediction_length - params.n_history + 1)
        logging.info(
            "Initial-condition range uses min(global=%s, regional=%s)=%s timesteps",
            valid_data_full.shape[0],
            valid_data_full2.shape[0],
            usable_len,
        )
        ics = np.arange(0, max_start, 1)
        if args.max_ics is not None:
            ics = ics[: args.max_ics]
        n_ics = len(ics)
        print('init_condition:', ics)
    if args.smoke_mode:
        ics = np.array([0])
        n_ics = 1

    seq_pred = []
    seq_real = []
    all_step_times = []

    results_name = 'results_nng.h5' if args.ablation_mode == 'full' else f'results_nng_{args.ablation_mode}.h5'
    save_dir = os.path.join(params['experiment_dir'], 'NNG/1_steps_finetune')
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, results_name)

    write_index = 0
    resumed_from = 0
    if os.path.exists(save_path):
        if args.resume_inference:
            with h5py.File(save_path, 'r') as f:
                existing_ground_truth = f["ground_truth"].shape[0] if "ground_truth" in f else 0
                existing_predicted = f["predicted"].shape[0] if "predicted" in f else 0
                write_index = min(existing_ground_truth, existing_predicted)
                resumed_from = write_index
            logging.info("Resuming inference from saved index %s in %s", resumed_from, save_path)
        else:
            os.remove(save_path)

    if resumed_from:
        if resumed_from >= n_ics:
            logging.info(
                "Existing result file already contains %s initial conditions, which covers the requested %s. "
                "No new inference steps will be run.",
                resumed_from,
                n_ics,
            )
            ics = np.array([], dtype=np.int64)
            n_ics = 0
        else:
            ics = ics[resumed_from:]
            n_ics = len(ics)
            logging.info(
                "Resuming inference from initial condition offset %s; %s initial conditions remain.",
                resumed_from,
                n_ics,
            )

    logging.info("Inference for {} initial conditions".format(n_ics))

    ic_batch_size = 1 if args.smoke_mode else max(1, args.ic_batch_size)
    batched_mode = ic_batch_size > 1
    if batched_mode and params.n_history != 0:
        raise ValueError("ic_batch_size > 1 is only supported when n_history == 0.")

    # run autoregressive inference for multiple initial conditions
    for batch_start in range(0, n_ics, ic_batch_size):
        batch_ics = ics[batch_start:batch_start + ic_batch_size]
        logging.info("Initial conditions %s to %s of %s", batch_start + 1, batch_start + len(batch_ics), n_ics)

        if batched_mode and len(batch_ics) > 1:
            seq_real, seq_pred, step_times = autoregressive_inference_batch(
                params,
                batch_ics,
                valid_data_full,
                valid_data_full2,
                model,
                model2,
            )
        else:
            seq_real, seq_pred, step_times = autoregressive_inference(
                params,
                int(batch_ics[0]),
                valid_data_full,
                valid_data_full2,
                model,
                model2,
            )
        all_step_times.extend(step_times)

        prediction_length = seq_real.shape[1]
        n_out_channels = seq_real.shape[2]
        img_shape_x = seq_real.shape[3]
        img_shape_y = seq_real.shape[4]

        logging.info("Saving to {}".format(save_path))
        print(f'saving to {save_path}')
        if write_index == 0:
            f = h5py.File(save_path, 'w')
            f.create_dataset(
                    "ground_truth",
                    data=seq_real,
                    maxshape=[None, prediction_length, n_out_channels, img_shape_x, img_shape_y],
                    dtype=np.float32)
            f.create_dataset(
                    "predicted",
                    data=seq_pred,
                    maxshape=[None, prediction_length, n_out_channels, img_shape_x, img_shape_y],
                    dtype=np.float32)
            f.close()
        else:
            f = h5py.File(save_path, 'a')
            batch_count = seq_real.shape[0]
            f["ground_truth"].resize((f["ground_truth"].shape[0] + batch_count), axis=0)
            f["ground_truth"][-batch_count:] = seq_real
            f["predicted"].resize((f["predicted"].shape[0] + batch_count), axis=0)
            f["predicted"][-batch_count:] = seq_pred
            f.close()
        write_index += seq_real.shape[0]

    stats = {
        "ablation_mode": args.ablation_mode,
        "avg_step_time_sec": float(np.mean(all_step_times)) if all_step_times else None,
        "num_timed_steps": len(all_step_times),
        "max_memory_mb": float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0,
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "num_initial_conditions": int(n_ics),
        "prediction_length": params.prediction_length,
        "seed": args.seed,
        "resume_inference": bool(args.resume_inference),
        "resumed_from_initial_condition": int(resumed_from),
        "num_initial_conditions_processed_this_run": int(write_index - resumed_from),
        "test_data_path": params['test_data_path'],
        "test_data_path2": params['test_data_path2'],
        "checkpoint_path": params['best_checkpoint_path'],
        "checkpoint_path2": params['best_checkpoint_path2'] if args.ablation_mode == 'full' else None,
    }
    stats_name = 'results_nng_stats.json' if args.ablation_mode == 'full' else f'results_nng_{args.ablation_mode}_stats.json'
    stats_path = os.path.join(params['experiment_dir'], 'NNG/1_steps_finetune', stats_name)
    with open(stats_path, 'w', encoding='utf-8') as handle:
        json.dump(stats, handle, indent=2, sort_keys=True)
    logging.info("Saved benchmark stats to %s", stats_path)
