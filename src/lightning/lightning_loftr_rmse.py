
from collections import defaultdict
import pprint
from loguru import logger
from pathlib import Path
import os
import torch
import numpy as np
import pytorch_lightning as pl
from matplotlib import pyplot as plt

from src.loftr import our_LoFTR
from src.loftr.utils.supervision import compute_supervision_coarse, compute_supervision_fine,compute_supervision_coarse_ours,compute_supervision_fine_ours
from src.losses.loftr_loss import LoFTRLoss, LoFTRLossAddEps
from src.optimizers import build_optimizer, build_scheduler
from src.utils.metrics import (
    compute_symmetrical_epipolar_errors,
    compute_pose_errors,
    aggregate_metrics
)
from src.utils.plotting import make_matching_figures,make_matching_txts
from src.utils.comm import gather, all_gather
from src.utils.misc import lower_config, flattenList
from src.utils.profiler import PassThroughProfiler
from src.utils.rmse_metrics import nn_endpoint_errors

from torch.profiler import profile

def reparameter(matcher):
    module = matcher.backbone.layer0
    if hasattr(module, 'switch_to_deploy'):
        module.switch_to_deploy()
    for modules in [matcher.backbone.layer1, matcher.backbone.layer2, matcher.backbone.layer3]:
        for module in modules:
            if hasattr(module, 'switch_to_deploy'):
                module.switch_to_deploy()
    for modules in [matcher.fine_preprocess.layer2_outconv2, matcher.fine_preprocess.layer1_outconv2]:
        for module in modules:
            if hasattr(module, 'switch_to_deploy'):
                module.switch_to_deploy()
    return matcher


def save_points_to_txt(point_lists, output_dir='./test_result_txt'):
    os.makedirs(output_dir, exist_ok=True)
    for i, points in enumerate(point_lists):
        assert points.ndim == 2 and points.shape[1] == 2, \
            f"array {i} has shape {points.shape} which is invalid, expected (N,2)"
        filename = f"{output_dir}/points_{i:03d}.txt"
        np.savetxt(filename, points, fmt='%.6f', delimiter=' ')

class PL_LoFTR(pl.LightningModule):
    def __init__(self, config, pretrained_ckpt=None, profiler=None, dump_dir=None):
        """
        TODO:
            - use the new version of PL logging API.
        """
        super().__init__()
        # Misc
        self.config = config  # full config
        _config = lower_config(self.config)
        self.loftr_cfg = lower_config(_config['loftr'])
        self.profiler = profiler or PassThroughProfiler()
        self.n_vals_plot = max(config.TRAINER.N_VAL_PAIRS_TO_PLOT // config.TRAINER.WORLD_SIZE, 1)

        # Matcher: LoFTR
        self.matcher = our_LoFTR(config=_config['loftr'], profiler=self.profiler)
        # Loss: use the additive-eps version (log(p+eps)) to avoid gradient
        # vanishing when conf < 1e-6 (clamp has zero gradient outside [eps, 1-eps]).
        # See src/losses/loftr_loss.py::LoFTRLossAddEps for the scientific rationale.
        self.loss = LoFTRLossAddEps(_config)

        # Pretrained weights
        if pretrained_ckpt:
            state_dict = torch.load(pretrained_ckpt, map_location='cpu')['state_dict']
            # Checkpoints trained in this repo have keys prefixed with matcher. (PL_LoFTR.state_dict),
            # while here they are loaded into self.matcher; without stripping the prefix, strict=False silently ignores them all.
            if state_dict and all(k.startswith('matcher.') for k in state_dict):
                state_dict = {k[len('matcher.'):]: v for k, v in state_dict.items()}
            msg = self.matcher.load_state_dict(state_dict, strict=False)
            logger.info(f"Load \'{pretrained_ckpt}\' as pretrained checkpoint "
                        f"(missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)})")
        
        # Testing
        self.warmup = False
        self.reparameter = False
        self.start_event = torch.cuda.Event(enable_timing=True)
        self.end_event = torch.cuda.Event(enable_timing=True)
        self.total_ms = 0
        # History for TensorBoard overlay figure (rank0 only).
        self._val_hist_step = []
        self._val_hist_rmse = []
        self._val_real_hist_rmse = []

    def configure_optimizers(self):
        # FIXME: The scheduler did not work properly when `--resume_from_checkpoint`
        optimizer = build_optimizer(self, self.config)
        scheduler = build_scheduler(self.config, optimizer)
        return [optimizer], [scheduler]
    
    def optimizer_step(
            self, epoch, batch_idx, optimizer, optimizer_idx,
            optimizer_closure, on_tpu, using_native_amp, using_lbfgs):
        # learning rate warm up
        warmup_step = self.config.TRAINER.WARMUP_STEP
        if self.trainer.global_step < warmup_step:
            if self.config.TRAINER.WARMUP_TYPE == 'linear':
                base_lr = self.config.TRAINER.WARMUP_RATIO * self.config.TRAINER.TRUE_LR
                lr = base_lr + \
                    (self.trainer.global_step / self.config.TRAINER.WARMUP_STEP) * \
                    abs(self.config.TRAINER.TRUE_LR - base_lr)
                for pg in optimizer.param_groups:
                    pg['lr'] = lr
            elif self.config.TRAINER.WARMUP_TYPE == 'constant':
                pass
            else:
                raise ValueError(f'Unknown lr warm-up strategy: {self.config.TRAINER.WARMUP_TYPE}')

        # update params
        optimizer.step(closure=optimizer_closure)
        optimizer.zero_grad()
    
    def _trainval_inference(self, batch):
        # Check if 3-image training mode (image2 present in batch)
        if 'image2' in batch:
            self._trainval_inference_triplet(batch)
        else:
            self._trainval_inference_pair(batch)

    def _trainval_inference_pair(self, batch):
        """Original 2-image training inference."""
        with self.profiler.profile("Compute coarse supervision"):
            with torch.autocast(enabled=False, device_type='cuda'):
                compute_supervision_coarse_ours(batch, self.config)
        
        with self.profiler.profile("LoFTR"):
            with torch.autocast(enabled=self.config.LOFTR.MP, device_type='cuda'):
                self.matcher(batch)
        
        with self.profiler.profile("Compute fine supervision"):
            with torch.autocast(enabled=False, device_type='cuda'):
                compute_supervision_fine_ours(batch, self.config, self.logger)
            
        with self.profiler.profile("Compute losses"):
            with torch.autocast(enabled=self.config.LOFTR.MP, device_type='cuda'):
                self.loss(batch)

    def _trainval_inference_triplet(self, batch):
        """3-image training: extract backbone once, run matching + loss for 3 pairs."""
        B = batch['image0'].size(0)

        # 1. Extract backbone features for all 3 images at once (single backbone pass)
        with self.profiler.profile("Backbone (3 images)"):
            with torch.autocast(enabled=self.config.LOFTR.MP, device_type='cuda'):
                all_images = torch.cat([batch['image0'], batch['image1'], batch['image2']], dim=0)
                backbone_out = self.matcher.backbone(all_images)
                feats_c_all = backbone_out['feats_c']       # [3B, C, h, w]
                feats_x2_all = backbone_out['feats_x2']     # [3B, C2, h2, w2]
                feats_x1_all = backbone_out['feats_x1']     # [3B, C1, h1, w1]

                # Split features for each image
                feat_c = [feats_c_all[i*B:(i+1)*B] for i in range(3)]
                feat_x2 = [feats_x2_all[i*B:(i+1)*B] for i in range(3)]
                feat_x1 = [feats_x1_all[i*B:(i+1)*B] for i in range(3)]

        # 2. Define the 3 pairs to match
        image_keys = ['image0', 'image1', 'image2']
        kpt_keys = ['keypoints0', 'keypoints1', 'keypoints2']
        pairs = [(0, 1), (0, 2), (1, 2)]

        total_loss = None
        total_loss_scalars = {}

        for idx_a, idx_b in pairs:
            # Build a pair-specific data dict with pre-computed backbone features
            pair_batch = {
                'image0': batch[image_keys[idx_a]],
                'image1': batch[image_keys[idx_b]],
                'keypoints0': batch[kpt_keys[idx_a]],
                'keypoints1': batch[kpt_keys[idx_b]],
                # Pre-computed backbone features (skip backbone in forward)
                'feat_c0': feat_c[idx_a],
                'feat_c1': feat_c[idx_b],
                'feats_x2': torch.cat([feat_x2[idx_a], feat_x2[idx_b]], dim=0),
                'feats_x1': torch.cat([feat_x1[idx_a], feat_x1[idx_b]], dim=0),
            }

            # Compute coarse GT supervision from keypoints
            with self.profiler.profile("Compute coarse supervision"):
                with torch.autocast(enabled=False, device_type='cuda'):
                    compute_supervision_coarse_ours(pair_batch, self.config)

            # Run transformer + matching (backbone skipped due to pre-computed features)
            with self.profiler.profile("LoFTR"):
                with torch.autocast(enabled=self.config.LOFTR.MP, device_type='cuda'):
                    self.matcher(pair_batch)

            # Compute fine GT supervision
            with self.profiler.profile("Compute fine supervision"):
                with torch.autocast(enabled=False, device_type='cuda'):
                    compute_supervision_fine_ours(pair_batch, self.config, self.logger)

            # Compute loss for this pair
            with self.profiler.profile("Compute losses"):
                with torch.autocast(enabled=self.config.LOFTR.MP, device_type='cuda'):
                    self.loss(pair_batch)

            # Accumulate loss
            pair_loss = pair_batch['loss']
            if total_loss is None:
                total_loss = pair_loss
            else:
                total_loss = total_loss + pair_loss

            # Accumulate loss scalars
            for k, v in pair_batch['loss_scalars'].items():
                if k not in total_loss_scalars:
                    total_loss_scalars[k] = v
                else:
                    total_loss_scalars[k] = total_loss_scalars[k] + v

        # 3. Average pairwise losses over 3 pairs
        batch['loss'] = total_loss / 3.0
        batch['loss_scalars'] = {k: v / 3.0 for k, v in total_loss_scalars.items()}

        # Copy last pair's matching results to batch for visualization
        for vis_key in ['m_bids', 'mkpts0_f', 'mkpts1_f', 'mconf', 'conf_matrix_gt']:
            if vis_key in pair_batch:
                batch[vis_key] = pair_batch[vis_key]
    
    def _compute_metrics(self, batch):
        compute_symmetrical_epipolar_errors(batch)  # compute epi_errs for each match
        compute_pose_errors(batch, self.config)  # compute R_errs, t_errs, pose_errs for each pair

        rel_pair_names = list(zip(*batch['pair_names']))
        bs = batch['image0'].size(0)
        metrics = {
            # to filter duplicate pairs caused by DistributedSampler
            'identifiers': ['#'.join(rel_pair_names[b]) for b in range(bs)],
            'epi_errs': [(batch['epi_errs'].reshape(-1,1))[batch['m_bids'] == b].reshape(-1).cpu().numpy() for b in range(bs)],
            'R_errs': batch['R_errs'],
            't_errs': batch['t_errs'],
            'inliers': batch['inliers'],
            'num_matches': [batch['mconf'].shape[0]], # batch size = 1 only
            }
        ret_dict = {'metrics': metrics}
        return ret_dict, rel_pair_names
    
    def on_train_epoch_start(self):
        """At the start of each epoch, refresh the training sample set if per-epoch subsampling is enabled."""
        train_ds = getattr(self, 'train_dataset', None)
        if train_ds is None:
            # data_ours creates it during setup; try to obtain it from the datamodule
            dm = getattr(self.trainer, 'datamodule', None)
            train_ds = getattr(dm, 'train_dataset', None) if dm else None
        if train_ds is not None and hasattr(train_ds, 'resample'):
            train_ds.resample()

    def training_step(self, batch, batch_idx):
        self._trainval_inference(batch)
        
        # logging
        if self.trainer.global_rank == 0 and self.global_step % self.trainer.log_every_n_steps == 0:
            # scalars
            for k, v in batch['loss_scalars'].items():
                self.logger.experiment.add_scalar(f'train/{k}', v, self.global_step)

            # figures
            if self.config.TRAINER.ENABLE_PLOTTING:
                if 'T_0to1' in batch:  # Only compute epipolar errors if pose info is available
                    compute_symmetrical_epipolar_errors(batch)  # compute epi_errs for each match
                figures = make_matching_figures(batch, self.config, self.config.TRAINER.PLOT_MODE)
                for k, v in figures.items():
                    self.logger.experiment.add_figure(f'train_match/{k}', v, self.global_step)
        return {'loss': batch['loss']}

    def training_epoch_end(self, outputs):
        avg_loss = torch.stack([x['loss'] for x in outputs]).mean()
        if self.trainer.global_rank == 0:
            self.logger.experiment.add_scalar(
                'train/avg_loss_on_epoch', avg_loss,
                global_step=self.current_epoch)

    def on_validation_epoch_start(self):
        self.matcher.fine_matching.validate = True

    def _nn_endpoint_errors(self, batch):
        """Compute NN-endpoint errors; real test batches use original crop pixels."""
        return nn_endpoint_errors(batch, prefer_native=True)

    def validation_step(self, batch, batch_idx, dataloader_idx: int = 0):
        # Forward + timing
        if self.config.LOFTR.HALF:
            self.start_event.record()
            self.matcher(batch)
            self.end_event.record()
            torch.cuda.synchronize()
            self.total_ms += self.start_event.elapsed_time(self.end_event)
        else:
            with torch.autocast(enabled=self.config.LOFTR.MP, device_type='cuda'):
                self.start_event.record()
                self.matcher(batch)
                self.end_event.record()
                torch.cuda.synchronize()
                self.total_ms += self.start_event.elapsed_time(self.end_event)

        # Visualization (only for the synthetic val set; the real val set only reports RMSE)
        figures = {self.config.TRAINER.PLOT_MODE: []}
        if int(dataloader_idx) == 0:
            val_plot_interval = max(self.trainer.num_val_batches[0] // self.n_vals_plot, 1)
            if batch_idx % val_plot_interval == 0:
                figures = make_matching_figures(batch, self.config, mode=self.config.TRAINER.PLOT_MODE)

        # Compute NN endpoint errors from the GT pairs produced by augmentation (kpts0 <-> kpts1), unit: pixels
        errs = self._nn_endpoint_errors(batch)

        return {
            'figures': figures,
            'errs': errs,
            'dataloader_idx': int(dataloader_idx),
        }

    def validation_epoch_end(self, outputs):
        """
        Support one or two validation dataloaders:
          - idx=0: synthetic/aug val set -> logs val_loss (for ckpt selection) and val/rmse_px
          - idx=1: real labeled val set (anchor) -> logs val_real/rmse_px (correlation study)
        """
        # PL returns List[Dict] for single loader, List[List[Dict]] for multiple loaders.
        if len(outputs) == 0:
            return
        multi = isinstance(outputs[0], list)
        outs_by_loader = outputs if multi else [outputs]

        cur_epoch = self.trainer.current_epoch
        cur_step = int(getattr(self.trainer, "global_step", 0))
        _sanity = getattr(self.trainer, 'sanity_checking', False)
        if not getattr(self.trainer, 'resume_from_checkpoint', None) and _sanity:
            cur_epoch = -1

        rmse_synth = float('nan')

        for dl_idx, outs in enumerate(outs_by_loader):
            if len(outs) == 0:
                continue
            # Aggregate errs across ranks
            local_errs = [o['errs'] for o in outs]
            local_errs = (
                np.concatenate(local_errs, axis=0)
                if len(local_errs) > 0
                else np.zeros((0,), dtype=np.float32)
            )
            gathered = all_gather(local_errs)
            all_errs = (
                np.concatenate([np.asarray(x, dtype=np.float32) for x in gathered if len(x) > 0], axis=0)
                if any(len(x) > 0 for x in gathered)
                else np.zeros((0,), dtype=np.float32)
            )
            if all_errs.size == 0:
                rmse_mean = float('nan')
                mae_mean = float('nan')
            else:
                rmse_mean = float(np.sqrt(np.mean(all_errs.astype(np.float64) ** 2)))
                mae_mean = float(np.mean(all_errs.astype(np.float64)))

            if int(dl_idx) == 0:
                rmse_synth = rmse_mean
                # Figures only for synthetic val set
                _figures = [o['figures'] for o in outs]
                figures = {
                    k: flattenList(gather(flattenList([_me[k] for _me in _figures])))
                    for k in _figures[0]
                }
                if self.trainer.global_rank == 0:
                    # Log both epoch-indexed and step-indexed metrics.
                    self.logger.experiment.add_scalar('val/rmse_px', rmse_mean, global_step=cur_epoch)
                    self.logger.experiment.add_scalar('val/mae_px', mae_mean, global_step=cur_epoch)
                    self.logger.experiment.add_scalar('val/num_keypoints', float(all_errs.size), global_step=cur_epoch)
                    self.logger.experiment.add_scalar('val_step/rmse_px', rmse_mean, global_step=cur_step)
                    for k, v in figures.items():
                        for plot_idx, fig in enumerate(v):
                            self.logger.experiment.add_figure(
                                f'val_match_/{k}/pair-{plot_idx}', fig, cur_epoch, close=True
                            )
                    if self.config.TRAINER.get('ENABLE_VAL_VIS_SAVE', True):
                        val_vis_dir = Path(self.config.TRAINER.get('VAL_VIS_DIR', './val_visualizations'))
                        val_vis_dir.mkdir(parents=True, exist_ok=True)
                        max_vis_to_save = self.config.TRAINER.get('VAL_VIS_COUNT', 10)
                        for old_file in val_vis_dir.glob('*.png'):
                            old_file.unlink()
                        num_saved = 0
                        for mode, fig_list in figures.items():
                            for plot_idx, fig in enumerate(fig_list):
                                if num_saved >= max_vis_to_save:
                                    break
                                save_path = val_vis_dir / f'{mode}_epoch{cur_epoch:04d}_pair{plot_idx:04d}.png'
                                fig.savefig(str(save_path), bbox_inches='tight', dpi=150)
                                num_saved += 1
                            if num_saved >= max_vis_to_save:
                                break
                        if num_saved > 0:
                            logger.info(f'Saved {num_saved} validation visualizations to {val_vis_dir}')
            else:
                if self.trainer.global_rank == 0:
                    # Log both epoch-indexed and step-indexed metrics.
                    self.logger.experiment.add_scalar('val_real/rmse_px', rmse_mean, global_step=cur_epoch)
                    self.logger.experiment.add_scalar('val_real/mae_px', mae_mean, global_step=cur_epoch)
                    self.logger.experiment.add_scalar('val_real/num_keypoints', float(all_errs.size), global_step=cur_epoch)
                    self.logger.experiment.add_scalar('val_real_step/rmse_px', rmse_mean, global_step=cur_step)

                    # Update overlay history and draw a single figure with both curves vs step.
                    # This is for visualization only; does not affect checkpoint selection.
                    if cur_epoch >= 0 and cur_step >= 0 and np.isfinite(rmse_synth):
                        if not self._val_hist_step or self._val_hist_step[-1] != cur_step:
                            self._val_hist_step.append(cur_step)
                            self._val_hist_rmse.append(float(rmse_synth))
                            self._val_real_hist_rmse.append(float(rmse_mean))
                        else:
                            # Same step re-logged: update last.
                            self._val_hist_rmse[-1] = float(rmse_synth)
                            self._val_real_hist_rmse[-1] = float(rmse_mean)
                        try:
                            fig = plt.figure(figsize=(7, 4))
                            ax = fig.add_subplot(1, 1, 1)
                            ax.plot(self._val_hist_step, self._val_hist_rmse, label="val/rmse_px (synthetic)")
                            ax.plot(self._val_hist_step, self._val_real_hist_rmse, label="val_real/rmse_px (real)")
                            ax.set_xlabel("global_step")
                            ax.set_ylabel("RMSE (px)")
                            ax.set_title("Synthetic vs Real RMSE (step)")
                            ax.grid(True, alpha=0.3)
                            ax.legend()
                            self.logger.experiment.add_figure("val_compare/rmse_step_overlay", fig, global_step=cur_step)
                            plt.close(fig)
                        except Exception:
                            pass

        plt.close('all')

        # ModelCheckpoint(monitor='val_loss') must use synthetic val metric.
        self.log('val_loss', rmse_synth, sync_dist=False)



    def test_step(self, batch, batch_idx):
        if (self.config.LOFTR.BACKBONE_TYPE == 'RepVGG') and not self.reparameter:
            self.matcher = reparameter(self.matcher)
            if self.config.LOFTR.HALF:
                self.matcher = self.matcher.eval().half()
            self.reparameter = True

        if not self.warmup:
            if self.config.LOFTR.HALF:
                for i in range(50):
                    self.matcher(batch)
            else:
                with torch.autocast(enabled=self.config.LOFTR.MP, device_type='cuda'):
                    for i in range(50):
                        self.matcher(batch)
            self.warmup = True
            torch.cuda.synchronize()

        # Timed forward pass
        if self.config.LOFTR.HALF:
            self.start_event.record()
            self.matcher(batch)
            self.end_event.record()
            torch.cuda.synchronize()
            self.total_ms += self.start_event.elapsed_time(self.end_event)
        else:
            with torch.autocast(enabled=self.config.LOFTR.MP, device_type='cuda'):
                self.start_event.record()
                self.matcher(batch)
                self.end_event.record()
                torch.cuda.synchronize()
                self.total_ms += self.start_event.elapsed_time(self.end_event)

        # Generate visualization figures (following the style of validation_step)
        figures = make_matching_figures(batch, self.config, mode=self.config.TRAINER.PLOT_MODE)
        txts=make_matching_txts(batch, self.config, mode=self.config.TRAINER.PLOT_MODE)#list of length T, holding N,2 numpy arrays

        return {
            'figures': figures,
            'txts':txts,
        }

    def test_epoch_end(self, outputs):#each element of the end part is a dict equivalent to a batch
        # Collect all visualization figures (following the style of validation_epoch_end)
        _figures = [o['figures'] for o in outputs]
        figures = {k: flattenList(gather(flattenList([_me[k] for _me in _figures]))) for k in _figures[0]}
        # points = [o['txts'] for o in outputs]
        points = [txt for o in outputs for txt in o['txts']]
        save_points_to_txt(points)
        if self.trainer.global_rank == 0:
            # Print the average matching time
            num_pairs = len(outputs)
            avg_time = self.total_ms / num_pairs if num_pairs > 0 else 0
            print(f'Averaged Matching time over {num_pairs} pairs: {avg_time:.2f} ms')

            # Save visualization figures to files
            vis_dir = Path(self.config.TRAINER.get('TEST_VIS_DIR', './test_visualizations'))
            vis_dir.mkdir(parents=True, exist_ok=True)

            for mode, fig_list in figures.items():
                logger.info(f'Saving {len(fig_list)} visualization figures to {vis_dir}')
                for plot_idx, fig in enumerate(fig_list):
                    save_path = vis_dir / f'{mode}_pair_{plot_idx:04d}.png'
                    fig.savefig(str(save_path), bbox_inches='tight', dpi=150)
                    plt.close(fig)

            logger.info(f'All test visualizations saved to {vis_dir}')

        plt.close('all')

    def simple_infer(self, batch):
        self.eval()
        if (self.config.LOFTR.BACKBONE_TYPE == 'RepVGG') and not self.reparameter:
            self.matcher = reparameter(self.matcher)
            if self.config.LOFTR.HALF:
                self.matcher = self.matcher.eval().half()
            self.reparameter = True

        if not self.warmup:
            if self.config.LOFTR.HALF:
                for i in range(50):
                    self.matcher(batch)
            else:
                with torch.autocast(enabled=self.config.LOFTR.MP, device_type='cuda'):
                    for i in range(50):
                        self.matcher(batch)
            self.warmup = True
            torch.cuda.synchronize()

        # Timed forward pass
        if self.config.LOFTR.HALF:
            self.start_event.record()
            self.matcher(batch)
            self.end_event.record()
            torch.cuda.synchronize()
            self.total_ms += self.start_event.elapsed_time(self.end_event)
        else:
            with torch.autocast(enabled=self.config.LOFTR.MP, device_type='cuda'):
                self.start_event.record()
                self.matcher(batch)
                self.end_event.record()
                torch.cuda.synchronize()
                self.total_ms += self.start_event.elapsed_time(self.end_event)

        # Generate visualization figures (following the style of validation_step)
        figures = make_matching_figures(batch, self.config, mode=self.config.TRAINER.PLOT_MODE)
        txts=make_matching_txts(batch, self.config, mode=self.config.TRAINER.PLOT_MODE)

        return {
            'figures': figures,
            'txts':txts,
        }