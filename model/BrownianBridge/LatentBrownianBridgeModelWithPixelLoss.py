import torch
import torch.nn.functional as F
from model.utils import extract
from model.BrownianBridge.LatentBrownianBridgeModel import LatentBrownianBridgeModel
from torchmetrics.functional import structural_similarity_index_measure as ssim


class LatentBrownianBridgeModelWithPixelLoss(LatentBrownianBridgeModel):
    def __init__(self, model_config, ssim_loss_weight=0.1):
        super().__init__(model_config)
        # Pixel loss weight hyperparameter - can be set directly or from config
        self.ssim_loss_weight = 0.15 #getattr(model_config.BB.params, 'pixel_loss_weight', pixel_loss_weight)
       
    def p_losses(self, x0, y, context, t, noise=None):
        """
        Modified loss with pixel-space supervision
        """
        b, c, h, w = x0.shape
        noise = torch.randn_like(x0) if noise is None else noise
        
        # Standard latent loss computation
        x_t, objective = self.q_sample(x0, y, t, noise)
        objective_recon = self.denoise_fn(x_t, timesteps=t, context=context)
        
        if self.loss_type == 'l1':
            latent_loss = (objective - objective_recon).abs().mean()
        elif self.loss_type == 'l2':
            latent_loss = F.mse_loss(objective, objective_recon)
        else:
            raise NotImplementedError()
        
        x0_recon = self.predict_x0_from_objective(x_t, y, t, objective_recon)

        x0_decoded = self.decode(x0).mul_(0.5).add_(0.5).clamp_(0, 1.)
        x0_recon_decoded = self.decode(x0_recon).mul_(0.5).add_(0.5).clamp_(0, 1.)
        
        # print(x0_decoded.min(), x0_decoded.max())
        # print(x0_recon_decoded.min(), x0_recon_decoded.max())
        
        ssim_loss = 1.0 - ssim(x0_recon_decoded, x0_decoded, data_range=1.0)
        

        print(f"SSIM loss: {ssim_loss.item()}")
        print(f"Latent loss: {latent_loss.item()}")
        
        total_loss = latent_loss + self.ssim_loss_weight * ssim_loss
        
        log_dict = {
            "loss": total_loss,
            "latent_loss": latent_loss,
            "ssim_loss": ssim_loss,
            "x0_recon": x0_recon
        }
        return total_loss, log_dict
    
    