import torch
import torch.nn.functional as F
from torchmetrics.functional import structural_similarity_index_measure as ssim

from model.BrownianBridge.LatentBrownianBridgeModel import LatentBrownianBridgeModel


class LatentBrownianBridgeModelWithPixelLoss(LatentBrownianBridgeModel):
    """LBBDM with the hybrid loss: L1 noise loss in latent space + lambda * SSIM loss in image space."""

    def __init__(self, model_config):
        super().__init__(model_config)
        self.ssim_loss_weight = getattr(model_config.BB.params, 'ssim_loss_weight', 0.15)

    def forward(self, x, x_cond, context=None):
        # x: ground-truth fluorescence image, x_cond: brightfield image, both in [-1, 1]
        with torch.no_grad():
            x_latent = self.encode(x, cond=False)
            x_cond_latent = self.encode(x_cond, cond=True)
        context = x_cond_latent  # brightfield latent z_T, see LatentBrownianBridgeModel.forward
        t = torch.randint(0, self.num_timesteps, (x.shape[0],), device=x.device).long()
        return self.p_losses(x_latent, x_cond_latent, context, t, x0_image=x)

    def decode_with_grad(self, x_latent, cond=False):
        # Same as decode(), but without @torch.no_grad() so the SSIM loss reaches the U-Net.
        # The VQGAN weights stay frozen; gradients only pass through it.
        if self.model_config.normalize_latent:
            if cond:
                x_latent = x_latent * self.cond_latent_std + self.cond_latent_mean
            else:
                x_latent = x_latent * self.ori_latent_std + self.ori_latent_mean
        if self.model_config.latent_before_quant_conv:
            x_latent = self.vqgan.quant_conv(x_latent)
        x_latent_quant, _, _ = self.vqgan.quantize(x_latent)
        return self.vqgan.decode(x_latent_quant)

    def p_losses(self, x0, y, context, t, noise=None, x0_image=None):
        noise = torch.randn_like(x0) if noise is None else noise

        # Latent-space noise loss
        x_t, objective = self.q_sample(x0, y, t, noise)
        objective_recon = self.denoise_fn(x_t, timesteps=t, context=context)
        if self.loss_type == 'l1':
            latent_loss = (objective - objective_recon).abs().mean()
        elif self.loss_type == 'l2':
            latent_loss = F.mse_loss(objective, objective_recon)
        else:
            raise NotImplementedError()

        # Image-space SSIM loss: decoded prediction X0|t vs. ground-truth image X0
        x0_recon = self.predict_x0_from_objective(x_t, y, t, objective_recon)
        pred_image = ((self.decode_with_grad(x0_recon) + 1.) / 2.).clamp(0., 1.)
        if x0_image is None:
            x0_image = self.decode(x0, cond=False)
        gt_image = ((x0_image + 1.) / 2.).clamp(0., 1.)
        ssim_loss = 1. - ssim(pred_image, gt_image, data_range=1.0)

        total_loss = latent_loss + self.ssim_loss_weight * ssim_loss
        log_dict = {
            "loss": total_loss,
            "latent_loss": latent_loss.detach(),
            "ssim_loss": ssim_loss.detach(),
            "x0_recon": x0_recon,
        }
        return total_loss, log_dict
