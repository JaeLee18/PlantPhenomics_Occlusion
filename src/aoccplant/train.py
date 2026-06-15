"""Train the Mask Completion Transformer (MCT).

DDP + FP16, logging to Weights & Biases. Configure the run from the command
line, from a YAML file via ``--config`` (CLI flags override the YAML), or both.

Example::

    python -m aoccplant.train \
        --data_root /path/to/dataset \
        --config configs/default.yaml \
        --checkpoint_dir checkpoints/synthetic
"""

import argparse

import pytorch_lightning as pl
import yaml
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from aoccplant.data.datamodule import PlantDataModule
from aoccplant.module import InpaintingGAN_V3


def build_parser(parents=()):
    parser = argparse.ArgumentParser(
        description="Train the Mask Completion Transformer (MCT)",
        parents=list(parents),
    )

    # Config file
    parser.add_argument('--config', type=str, default=None,
                        help='YAML config file; CLI flags override its values.')

    # Data / checkpointing
    parser.add_argument('--data_root', type=str, default=None,
                        help="Dataset root containing 'complete_renderings/' and "
                             "'generated_occlusions_renderings/'. Falls back to "
                             "$AOCCPLANT_DATA_ROOT.")
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='Directory to write checkpoints into.')

    # General hyperparameters
    parser.add_argument('--lr', type=float, default=0.0002, help='learning rate')
    parser.add_argument('--beta1', type=float, default=0.5, help='adam: beta1')
    parser.add_argument('--beta2', type=float, default=0.999, help='adam: beta2')
    parser.add_argument('--l1_lambda', type=float, default=2.0, help='weight for L1 loss')
    parser.add_argument('--black_pixel_weight', type=float, default=1.0,
                        help='Weight for plant (mask==0) pixels in the loss.')

    # Training config
    parser.add_argument('--batch_size', type=int, default=8, help='batch size')
    parser.add_argument('--image_size', type=int, default=128, help='image size')
    parser.add_argument('--num_workers', type=int, default=4, help='number of data loader workers')
    parser.add_argument('--epochs', type=int, default=50, help='number of epochs')
    parser.add_argument('--project_name', type=str, default='aoccplant', help='wandb project name')
    parser.add_argument('--exp_name', type=str, default='synthetic', help='experiment name (checkpoint subdir)')
    parser.add_argument('--devices', type=str, default="auto", help='Devices to use (e.g., 4 or "auto").')

    # Model architecture
    parser.add_argument('--base_channels', type=int, default=64, help='base channels for model encoder')
    parser.add_argument('--token_dim', type=int, default=256, help='token dimension in transformer')
    parser.add_argument('--num_heads', type=int, default=8, help='number of attention heads')
    parser.add_argument('--num_stages', type=int, default=4, help='stages in the encoder/decoder pyramid')
    parser.add_argument('--num_convs_per_stage', type=int, default=2, help='conv layers per encoder stage')
    parser.add_argument('--num_mct_blocks_per_stage', type=int, default=1, help='MCT blocks per hierarchy level')
    parser.add_argument('--use_pos_emb', action='store_true', help='Use positional embeddings.')
    parser.add_argument('--no_pos_emb', dest='use_pos_emb', action='store_false', help='Disable positional embeddings.')
    parser.set_defaults(use_pos_emb=True)
    parser.add_argument('--use_dropout', action='store_true', help='Use dropout.')
    parser.add_argument('--no_dropout', dest='use_dropout', action='store_false', help='Disable dropout.')
    parser.set_defaults(use_dropout=True)
    parser.add_argument('--resume_from_checkpoint', type=str, default=None,
                        help='Path to a checkpoint to resume training from.')

    return parser


def parse_args():
    # First pass: read only --config so its values can seed the defaults.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--config', type=str, default=None)
    known, _ = pre.parse_known_args()

    parser = build_parser()
    if known.config:
        with open(known.config) as f:
            cfg = yaml.safe_load(f) or {}
        # YAML provides defaults; anything passed on the CLI still wins.
        parser.set_defaults(**cfg)

    return parser.parse_args()


def main():
    args = parse_args()

    dm = PlantDataModule(
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
        data_root=args.data_root,
    )

    model = InpaintingGAN_V3(args)

    wandb_logger = WandbLogger(project=args.project_name)

    checkpoint_callback = ModelCheckpoint(
        monitor='val/lpips',
        dirpath=f'{args.checkpoint_dir}/{args.exp_name}',
        filename='plant-recon-{epoch:02d}',
        save_top_k=-1,
        mode='min',
    )

    try:
        devices = int(args.devices)
    except (ValueError, TypeError):
        devices = args.devices

    trainer = pl.Trainer(
        logger=wandb_logger,
        callbacks=[checkpoint_callback],
        devices=devices,
        accelerator="auto",
        max_epochs=args.epochs,
        precision=16,
        strategy='ddp_find_unused_parameters_true',
        log_every_n_steps=100,
    )

    trainer.fit(model, datamodule=dm, ckpt_path=args.resume_from_checkpoint)


if __name__ == '__main__':
    main()
