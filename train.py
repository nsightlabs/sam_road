from argparse import ArgumentParser
import numpy as np
import torch
import os
import torch.nn as nn
from torch.utils.data import DataLoader

from utils import load_config
from dataset import SatMapDataset, graph_collate_fn
from model import SAMRoad

import wandb

import lightning.pytorch as pl
from lightning.pytorch.utilities import rank_zero_only
from lightning.pytorch.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from lightning.pytorch.callbacks import LearningRateMonitor, TQDMProgressBar


parser = ArgumentParser()
parser.add_argument(
    "--config",
    default=None,
    help="config file (.yml) containing the hyper-parameters for training. "
    "If None, use the nnU-Net config. See /config for examples.",
)
parser.add_argument(
    "--resume", default=None, help="checkpoint of the last epoch of the model"
)
parser.add_argument(
    "--precision", default=16, help="32 or 16"
)
parser.add_argument(
    "--fast_dev_run", default=False, action='store_true'
)
parser.add_argument(
    "--dev_run", default=False, action='store_true'
)
parser.add_argument(
    "--tqdm_pbar", default=False, action='store_true'
)


if __name__ == "__main__":
    args = parser.parse_args()
    config = load_config(args.config)
    dev_run = args.dev_run or args.fast_dev_run

    
    # start a new wandb run to track this script
    # wandb.init(
    #     # set the wandb project where this run will be logged
    #     project="sam_road",
    #     # track hyperparameters and run metadata
    #     config=config,
    #     # disable wandb if debugging
    #     mode='disabled' if dev_run else None
    # )
    if rank_zero_only.rank == 0:
        wandb.init(
            project=os.environ.get("WANDB_PROJECT", "sam_road"),
            config=config,
            mode="disabled" if dev_run else None,
        )


    # Good when model architecture/input shape are fixed.
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True
    

    net = SAMRoad(config)

    train_ds, val_ds = SatMapDataset(config, split='train', dev_run=dev_run), SatMapDataset(config, split='val', dev_run=dev_run)
    test_ds = SatMapDataset(config, split='test', dev_run=dev_run)

    train_loader = DataLoader(
        train_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.DATA_WORKER_NUM,
        pin_memory=True,
        collate_fn=graph_collate_fn,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.DATA_WORKER_NUM,
        pin_memory=True,
        collate_fn=graph_collate_fn,
    )
    
    test_loader = DataLoader(
        test_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.DATA_WORKER_NUM,
        pin_memory=True,
        collate_fn=graph_collate_fn,
    )

    ckpt_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sam_ckpts")
    prefix = f"{config.DATASET}_{config.SAM_VERSION}_{config.PATCH_SIZE}"

    # last epoch
    checkpoint_callback = ModelCheckpoint(
        every_n_epochs=1,
        save_top_k=1,
        dirpath=ckpt_dir,
        filename=f"{prefix}_last_{{epoch:02d}}",
        auto_insert_metric_name=False,
    )

    # best by metric
    best_checkpoint_callback = ModelCheckpoint(
        monitor="val_mask_loss",
        mode="min",
        save_top_k=1,
        dirpath=ckpt_dir,
        filename=f"{prefix}_best_{{epoch:02d}}",
        auto_insert_metric_name=False,
    )
    lr_monitor = LearningRateMonitor(logging_interval='step')

    wandb_logger = WandbLogger()

    # from lightning.pytorch.profilers import AdvancedProfiler
    # profiler = AdvancedProfiler(dirpath='profile', filename='result_fast_matcher')
    callbacks = [checkpoint_callback, best_checkpoint_callback, lr_monitor]
    if args.tqdm_pbar:
        callbacks.append(TQDMProgressBar(refresh_rate=50))
    trainer = pl.Trainer(
        max_epochs=config.TRAIN_EPOCHS,
        check_val_every_n_epoch=1,
        num_sanity_val_steps=2,
        callbacks=callbacks,
        logger=wandb_logger,
        fast_dev_run=args.fast_dev_run,
        # strategy='ddp_find_unused_parameters_true',
        precision=args.precision,
        # profiler=profiler
        )

    trainer.fit(net, train_dataloaders=train_loader, val_dataloaders=val_loader)
    trainer.test(net, dataloaders=test_loader)