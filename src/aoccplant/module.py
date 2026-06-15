"""LightningModule for training the Mask Completion Transformer.

Despite the historical ``InpaintingGAN_V3`` name, the shipped recipe is
**reconstruction-only**: the generator is trained with a weighted BCE + L1
objective. A PatchGAN discriminator is constructed (for architectural parity
and future experiments) but is never stepped.

Checkpoints are saved and loaded through this class -- in particular,
``aoccplant.reconstruct`` calls ``InpaintingGAN_V3.load_from_checkpoint(...)``.
"""

import torch
import torch.nn.functional as F
import pytorch_lightning as pl
import torchvision
import wandb
from torchmetrics import JaccardIndex, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from aoccplant.models.mct import MaskCompletionTransformerV3, PatchGANDiscriminator


class InpaintingGAN_V3(pl.LightningModule):
    def __init__(self, hparams):
        super().__init__()
        self.save_hyperparameters(hparams)
        self.automatic_optimization = False

        self.generator = MaskCompletionTransformerV3(
            base_channels=self.hparams.base_channels,
            token_dim=self.hparams.token_dim,
            num_heads=self.hparams.num_heads,
            num_stages=self.hparams.num_stages,
            num_convs_per_stage=self.hparams.num_convs_per_stage,
            num_mct_blocks_per_stage=self.hparams.num_mct_blocks_per_stage,
            use_pos_emb=self.hparams.use_pos_emb,
            use_dropout=self.hparams.use_dropout,
        )
        self.discriminator = PatchGANDiscriminator(
            in_channels=2,  # partial_img + (complete_img or generated_img)
            base_channels=self.hparams.base_channels
        )

        self.l1_loss = F.l1_loss
        self.bce_loss = F.binary_cross_entropy_with_logits

        # Validation metrics
        self.val_iou = JaccardIndex(task="binary")
        self.val_ssim = StructuralSimilarityIndexMeasure(data_range=1.0)
        self.val_lpips = LearnedPerceptualImagePatchSimilarity(net_type='vgg')

    def forward(self, x):
        return self.generator(x)

    def training_step(self, batch, batch_idx):
        partial_img = batch['partial_img']
        complete_img = batch['complete_img']
        g_opt, d_opt = self.optimizers()

        # train generator
        g_opt.zero_grad()
        generated_img = self(partial_img)

        weight_mask = torch.ones_like(complete_img)
        if self.hparams.black_pixel_weight > 1.0:
            weight_mask[complete_img == 0] = self.hparams.black_pixel_weight

        l1_per_pixel = F.l1_loss(torch.sigmoid(generated_img), complete_img, reduction='none')
        recon_loss_l1 = (l1_per_pixel * weight_mask).mean() * self.hparams.l1_lambda

        bce_per_pixel = F.binary_cross_entropy_with_logits(generated_img, complete_img, reduction='none')
        recon_loss_bce = (bce_per_pixel * weight_mask).mean()

        g_loss = recon_loss_l1 + recon_loss_bce

        self.manual_backward(g_loss)
        g_opt.step()

        self.log('train/g_loss', g_loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('train/recon_loss_l1', recon_loss_l1, on_step=True, on_epoch=True, prog_bar=False, logger=True, sync_dist=True)
        self.log('train/recon_loss_bce', recon_loss_bce, on_step=True, on_epoch=True, prog_bar=False, logger=True, sync_dist=True)

    def validation_step(self, batch, batch_idx):
        partial_img = batch['partial_img']
        complete_img = batch['complete_img']
        with torch.no_grad():
            generated_img_logits = self(partial_img)

        generated_img_sigmoid = torch.sigmoid(generated_img_logits)

        weight_mask = torch.ones_like(complete_img)
        if self.hparams.black_pixel_weight > 1.0:
            weight_mask[complete_img == 0] = self.hparams.black_pixel_weight

        bce_per_pixel = F.binary_cross_entropy_with_logits(generated_img_logits, complete_img, reduction='none')
        recon_loss = (bce_per_pixel * weight_mask).mean()
        l1_per_pixel = F.l1_loss(generated_img_sigmoid, complete_img, reduction='none')
        recon_loss_l1 = (l1_per_pixel * weight_mask).mean() * self.hparams.l1_lambda

        self.log('val/recon_loss_bce', recon_loss, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val/recon_loss_l1', recon_loss_l1, on_epoch=True, prog_bar=True, sync_dist=True)

        # Update metrics
        # Ensure 3 channels for SSIM and LPIPS
        c_img_3_channel = complete_img.repeat(1, 3, 1, 1) if complete_img.shape[1] == 1 else complete_img
        g_img_3_channel = generated_img_sigmoid.repeat(1, 3, 1, 1) if generated_img_sigmoid.shape[1] == 1 else generated_img_sigmoid

        self.val_iou.update(generated_img_sigmoid, complete_img.int())
        self.val_ssim.update(g_img_3_channel, c_img_3_channel)
        # LPIPS expects images in [0,1] range, which sigmoid provides. It normalizes internally.
        self.val_lpips.update(g_img_3_channel, c_img_3_channel)

        if batch_idx < 2:
            p_img, c_img, g_img = partial_img[0].cpu(), complete_img[0].cpu(), generated_img_sigmoid[0].cpu()
            if p_img.dim() == 2: p_img = p_img.unsqueeze(0)
            if c_img.dim() == 2: c_img = c_img.unsqueeze(0)
            if g_img.dim() == 2: g_img = g_img.unsqueeze(0)
            if p_img.shape[0] == 1: p_img = p_img.repeat(3, 1, 1)
            if c_img.shape[0] == 1: c_img = c_img.repeat(3, 1, 1)
            if g_img.shape[0] == 1: g_img = g_img.repeat(3, 1, 1)
            grid = torchvision.utils.make_grid([p_img, g_img, c_img], nrow=3)
            self.logger.experiment.log({"val/examples": [wandb.Image(grid, caption="Partial | Generated | Complete")]})

    def on_validation_epoch_end(self):
        iou = self.val_iou.compute()
        ssim = self.val_ssim.compute()
        lpips = self.val_lpips.compute()

        self.log('val/iou', iou, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val/ssim', ssim, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val/lpips', lpips, on_epoch=True, prog_bar=True, sync_dist=True)

        self.val_iou.reset()
        self.val_ssim.reset()
        self.val_lpips.reset()

    def configure_optimizers(self):
        lr = self.hparams.lr
        b1 = self.hparams.beta1
        b2 = self.hparams.beta2
        opt_g = torch.optim.Adam(self.generator.parameters(), lr=lr, betas=(b1, b2))
        opt_d = torch.optim.Adam(self.discriminator.parameters(), lr=lr, betas=(b1, b2))
        return [opt_g, opt_d], []
