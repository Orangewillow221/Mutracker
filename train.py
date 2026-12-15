import math
import inspect
import argparse
import pprint
from distutils.util import strtobool
from pathlib import Path
from loguru import logger as loguru_logger

import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_only
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.plugins import DDPPlugin, NativeMixedPrecisionPlugin

from src.config.default import get_cfg_defaults
from src.utils.misc import get_rank_zero_only_logger, setup_gpus
from src.utils.profiler import build_profiler
from src.lightning.data_ours import OurDataModule
from src.lightning.lightning_loftr_rmse import PL_LoFTR#note: here
import torch

loguru_logger = get_rank_zero_only_logger(loguru_logger)

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:1024"

def parse_args():
    # init a costum parser which will be added into pl.Trainer parser
    # check documentation: https://pytorch-lightning.readthedocs.io/en/latest/common/trainer.html#trainer-flags
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        'data_cfg_path', type=str, help='data config path')
    parser.add_argument(
        'main_cfg_path', type=str, help='main config path')
    parser.add_argument(
        '--exp_name', type=str, default='default_exp_name')
    parser.add_argument(
        '--batch_size', type=int, default=4, help='batch_size per gpu')
    parser.add_argument(
        '--num_workers', type=int, default=4)
    parser.add_argument(
        '--pin_memory', type=lambda x: bool(strtobool(x)),
        nargs='?', default=True, help='whether loading data to pinned memory or not')
    parser.add_argument(
        '--ckpt_path', type=str, default=None,
        help='pretrained checkpoint path, helpful for using a pre-trained coarse-only LoFTR')
    parser.add_argument(
        '--disable_ckpt', action='store_true',
        help='disable checkpoint saving (useful for debugging).')
    parser.add_argument(
        '--ckpt_save_top_k', type=int, default=10,
        help='ModelCheckpoint save_top_k by val_loss (-1 keeps every epoch that runs checkpoint logic; disk heavy).')
    parser.add_argument(
        '--ckpt_every_n_epochs', type=int, default=None,
        help='If set (e.g. 5), also save epoch_periodic-*.ckpt every N epochs (no val_loss ranking), '
        'for offline val/test RMSE sweeps on runs where top-k alone drops middle epochs.')
    parser.add_argument(
        '--ckpt_one_per_epoch', action='store_true',
        help='Save exactly one numbered checkpoint per epoch (plus last.ckpt); disables val_loss top-k files. '
        'Uses interval 1; do not combine with --ckpt_every_n_epochs.')
    parser.add_argument(
        '--no_save_last', action='store_true',
        help='do not write last.ckpt (saves one checkpoint per run; keep off if you want crash-safe resume)')
    parser.add_argument(
        '--profiler_name', type=str, default=None,
        help='options: [inference, pytorch], or leave it unset')
    parser.add_argument(
        '--parallel_load_data', action='store_true',
        help='load datasets in with multiple processes.')
    parser.add_argument(
        '--thr', type=float, default=0.1)
    parser.add_argument(
        '--train_coarse_percent', type=float, default=0.1, help='training tricks: save GPU memory')
    parser.add_argument(
        '--disable_mp', action='store_true', help='disable mixed-precision training')
    parser.add_argument(
        '--deter', action='store_true', help='use deterministic mode for training')
    parser.add_argument(
        '--seed', type=int, default=None,
        help='override TRAINER.SEED (random seed) for reproducibility')
    parser.add_argument(
        '--no_warmup', action='store_true',
        help='disable LR warmup (used by the 20-epoch fine-tune preset)')
    parser.add_argument(
        '--lr_scale', type=float, default=None,
        help='multiply the computed TRUE_LR (e.g. 0.1 for fine-tuning)')

    parser = pl.Trainer.add_argparse_args(parser)
    return parser.parse_args()

def inplace_relu(m):
    classname = m.__class__.__name__
    if classname.find('ReLU') != -1:
        m.inplace=True

def main():
    # parse arguments
    args = parse_args()
    rank_zero_only(pprint.pprint)(vars(args))

    # init default-cfg and merge it with the main- and data-cfg
    get_cfg_default = get_cfg_defaults

    config = get_cfg_default()
    config.merge_from_file(args.main_cfg_path)
    config.merge_from_file(args.data_cfg_path)
    
    if config.LOFTR.COARSE.NPE is None:
        config.LOFTR.COARSE.NPE = [832, 832, 832, 832]  # training at 832 resolution on MegaDepth datasets
    
    if args.deter:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    pl.seed_everything(args.seed if args.seed is not None else config.TRAINER.SEED)  # reproducibility
    # TODO: Use different seeds for each dataloader workers
    # This is needed for data augmentation
    
    # scale lr and warmup-step automatically
    args.gpus = _n_gpus = setup_gpus(args.gpus)
    config.TRAINER.WORLD_SIZE = _n_gpus * args.num_nodes
    config.TRAINER.TRUE_BATCH_SIZE = config.TRAINER.WORLD_SIZE * args.batch_size
    _scaling = config.TRAINER.TRUE_BATCH_SIZE / config.TRAINER.CANONICAL_BS
    config.TRAINER.SCALING = _scaling
    config.TRAINER.TRUE_LR = config.TRAINER.CANONICAL_LR * _scaling
    config.TRAINER.WARMUP_STEP = math.floor(config.TRAINER.WARMUP_STEP / _scaling)
    # Finetune: scale the learning rate and optionally disable warmup (with weights-only loading global_step=0,
    # otherwise LR re-warms from 0.1x and 20 epochs are far from enough to ramp up)
    if args.lr_scale is not None:
        if args.lr_scale <= 0:
            raise ValueError(f'--lr_scale must be > 0, got {args.lr_scale}')
        config.TRAINER.TRUE_LR = config.TRAINER.TRUE_LR * float(args.lr_scale)
        loguru_logger.info(f'LR scaled by {args.lr_scale}: TRUE_LR={config.TRAINER.TRUE_LR:.3e}')
    if args.no_warmup:
        config.TRAINER.WARMUP_STEP = 0
        loguru_logger.info('LR warmup disabled (--no_warmup)')

    if args.thr is not None:
        config.LOFTR.MATCH_COARSE.THR = args.thr
    if args.disable_mp:
        config.LOFTR.MP = False

    # lightning module
    profiler = build_profiler(args.profiler_name)
    model = PL_LoFTR(config, pretrained_ckpt=args.ckpt_path, profiler=profiler)
    loguru_logger.info(f"LoFTR LightningModule initialized!")

    # lightning data
    data_module = OurDataModule(args, config)
    loguru_logger.info(f"LoFTR DataModule initialized!")

    # TensorBoard Logger
    logger = TensorBoardLogger(save_dir='logs/tb_logs', name=args.exp_name, default_hp_metric=False)
    # Explicitly persist full training hyperparameters into hparams.yaml.
    hparams = vars(args).copy()
    config_text = config.dump() if hasattr(config, 'dump') else str(config)
    hparams['full_config'] = config_text
    logger.log_hyperparams(hparams)
    # Keep a standalone yaml artifact for reproducibility across logger/version differences.
    run_hparams_path = Path(logger.log_dir) / 'run_hparams.yaml'
    run_hparams_path.parent.mkdir(parents=True, exist_ok=True)
    run_hparams_lines = ['args:']
    for k, v in sorted(vars(args).items()):
        run_hparams_lines.append(f'  {k}: {repr(v)}')
    run_hparams_lines.append('full_config: |')
    for line in config_text.splitlines():
        run_hparams_lines.append(f'  {line}')
    run_hparams_path.write_text('\n'.join(run_hparams_lines) + '\n', encoding='utf-8')
    ckpt_dir = Path(logger.log_dir) / 'checkpoints'

    # Callbacks
    # TODO: update ModelCheckpoint to monitor multiple metrics
    ckpt_callback = ModelCheckpoint(monitor='val_loss', verbose=True, save_top_k=args.ckpt_save_top_k, mode='min',
                                    save_last=not args.no_save_last,
                                    dirpath=str(ckpt_dir),
                                    filename='{epoch}-{val_loss:.3f}')
    # ckpt_callback = ModelCheckpoint(monitor='auc@10', verbose=True, save_top_k=5, mode='max',
    #                                 save_last=True,
    #                                 dirpath=str(ckpt_dir),
    #                                 filename='{epoch}-{auc@5:.3f}-{auc@10:.3f}-{auc@20:.3f}')
    lr_monitor = LearningRateMonitor(logging_interval='step')
    callbacks = [lr_monitor]
    if not args.disable_ckpt:
        if args.ckpt_one_per_epoch:
            if args.ckpt_every_n_epochs is not None and args.ckpt_every_n_epochs > 0:
                loguru_logger.warning('--ckpt_one_per_epoch ignores --ckpt_every_n_epochs (interval is fixed to 1).')
            _mc_params = inspect.signature(ModelCheckpoint.__init__).parameters
            _one_kw = dict(
                monitor=None,
                verbose=True,
                save_top_k=-1,
                save_last=True,
                dirpath=str(ckpt_dir),
                filename='epoch-{epoch:04d}',
            )
            if 'every_n_epochs' in _mc_params:
                _one_kw['every_n_epochs'] = 1
            elif 'every_n_val_epochs' in _mc_params:
                _one_kw['every_n_val_epochs'] = 1
            else:
                raise RuntimeError('ModelCheckpoint API missing every_n_epochs / every_n_val_epochs')
            callbacks.append(ModelCheckpoint(**_one_kw))
        else:
            callbacks.append(ckpt_callback)
            if args.ckpt_every_n_epochs is not None and args.ckpt_every_n_epochs > 0:
                _mc_params = inspect.signature(ModelCheckpoint.__init__).parameters
                _pkw = dict(
                    monitor=None,
                    verbose=True,
                    save_top_k=-1,
                    dirpath=str(ckpt_dir),
                    filename='epoch_periodic-{epoch:04d}',
                )
                if 'every_n_epochs' in _mc_params:
                    _pkw['every_n_epochs'] = args.ckpt_every_n_epochs
                elif 'every_n_val_epochs' in _mc_params:
                    _pkw['every_n_val_epochs'] = args.ckpt_every_n_epochs
                else:
                    raise RuntimeError('ModelCheckpoint API missing every_n_epochs / every_n_val_epochs')
                callbacks.append(ModelCheckpoint(**_pkw))

    # Lightning Trainer (PL>=1.5 uses DDPStrategy; PL 1.3.x uses DDPPlugin)
    try:
        from pytorch_lightning.strategies import DDPStrategy
        _ddp_kw = {'strategy': DDPStrategy(find_unused_parameters=False)}
    except ImportError:
        _ddp_kw = {'plugins': DDPPlugin(find_unused_parameters=False)}
    import inspect as _inspect
    _tparams = _inspect.signature(pl.Trainer.__init__).parameters
    _reload_kw = {}
    if 'reload_dataloaders_every_n_epochs' in _tparams:
        _reload_kw['reload_dataloaders_every_n_epochs'] = 0
    elif 'reload_dataloaders_every_epoch' in _tparams:
        # PL 1.3.x: bool; False means do not reload the dataloader every epoch
        _reload_kw['reload_dataloaders_every_epoch'] = False

    trainer = pl.Trainer.from_argparse_args(
        args,
        **_ddp_kw,
        gradient_clip_val=config.TRAINER.GRADIENT_CLIPPING,
        callbacks=callbacks,
        logger=logger,
        sync_batchnorm=config.TRAINER.WORLD_SIZE > 0,
        replace_sampler_ddp=False,  # train/val samplers are set explicitly in OurDataModule
        profiler=profiler,
        **_reload_kw)
    loguru_logger.info(f"Trainer initialized!")
    loguru_logger.info(f"Start training!")

    trainer.fit(model, datamodule=data_module)


if __name__ == '__main__':
    main()